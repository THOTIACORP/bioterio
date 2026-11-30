"""Pipeline de análise: segmentação (YOLO-seg) → partes do corpo → comportamento (MABe) → quantificação.

Funciona com vídeo e com imagem, térmicos ou normais, filmados de cima.
"""
from __future__ import annotations

import json
import shutil
import warnings
import subprocess
import threading
import zipfile
from dataclasses import dataclass, asdict, field
from itertools import combinations, permutations
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import pandas as pd

from .rodent_kp import mask_keypoints, orient_track, SlotAssigner, split_detections, apply_parts
from .mabe_features import (canonical_points, mouse_series, self_features, pair_features,
                            to_intervals, resolve_frame_overlaps)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg"}

# Referências por espécie (adulto, vista de cima). Usadas só quando o usuário não informa a escala.
SPECIES = {
    "mouse": {"body_cm": 8.0, "immobile_cm_s": 2.0, "contact_cm": 2.5, "max_speed_cm_s": 150.0, "label": "Camundongo"},
    "rat": {"body_cm": 18.0, "immobile_cm_s": 3.0, "contact_cm": 5.0, "max_speed_cm_s": 250.0, "label": "Rato"},
}
COLORS_BGR = [(228, 111, 47), (79, 128, 20), (26, 123, 224), (246, 92, 139), (119, 39, 219), (178, 145, 8)]

ProgressFn = Callable[[str, float, str], None]


def _noop(stage, frac, msg=""):
    pass


@dataclass
class Params:
    n_animals: int = 2
    species: str = "mouse"
    pix_per_cm: Optional[float] = None
    thermal_to_gray: bool = True
    conf: float = 0.35
    max_seconds: Optional[float] = None
    render: bool = True
    immobile_cm_s: Optional[float] = None
    contact_cm: Optional[float] = None

    def resolved(self):
        sp = SPECIES.get(self.species, SPECIES["mouse"])
        return {
            "body_cm": sp["body_cm"],
            "immobile_cm_s": self.immobile_cm_s or sp["immobile_cm_s"],
            "contact_cm": self.contact_cm or sp["contact_cm"],
            "max_speed_cm_s": sp["max_speed_cm_s"],
        }


# --------------------------------------------------------------------------------------
# Modelos
# --------------------------------------------------------------------------------------
def find_model_dir(path: Path) -> Path:
    """Aceita a pasta do zip (rodent_behavior_model) ou a pasta que a contém."""
    path = Path(path)
    if (path / "seg_model" / "best.pt").exists():
        return path
    for p in sorted(path.glob("*/seg_model/best.pt")):
        return p.parent.parent
    return path


class Models:
    def __init__(self, model_dir):
        self.dir = find_model_dir(model_dir)
        self._seg = None
        self._lock = threading.Lock()
        self.boosters = {}
        cfg_path = self.dir / "behavior_model" / "behavior_config.json"
        self.behavior_cfg = json.load(open(cfg_path)) if cfg_path.exists() else None
        mpath = self.dir / "seg_model" / "metrics.json"
        self.seg_metrics = json.load(open(mpath)) if mpath.exists() else None

    @property
    def seg_path(self):
        return self.dir / "seg_model" / "best.pt"

    def available(self):
        return self.seg_path.exists()

    def seg(self):
        with self._lock:
            if self._seg is None:
                from ultralytics import YOLO
                self._seg = YOLO(str(self.seg_path))
            return self._seg

    def booster(self, kind, act):
        key = (kind, act)
        if key not in self.boosters:
            import lightgbm as lgb
            self.boosters[key] = lgb.Booster(model_file=str(self.dir / "behavior_model" / f"{kind}__{act}.txt"))
        return self.boosters[key]

    def info(self):
        acts = {}
        if self.behavior_cfg:
            for kind in ("pair", "self"):
                acts[kind] = {a: round(v.get("f1_val_frames", 0), 3) for a, v in self.behavior_cfg.get(kind, {}).items()}
        return {
            "dir": str(self.dir),
            "segmentation": self.available(),
            "behavior": bool(self.behavior_cfg),
            "actions": acts,
            "seg_metrics": self.seg_metrics,
        }


def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            return {"available": True, "name": torch.cuda.get_device_name(0), "count": torch.cuda.device_count()}
    except Exception:
        pass
    return {"available": False, "name": None, "count": 0}


def _half():
    return gpu_info()["available"]


# --------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------
def _prep(frame, gray):
    if gray:
        return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return frame


def _mask_stats(gray, poly):
    """Média e máximo da intensidade dentro do polígono (proxy de temperatura relativa)."""
    H, W = gray.shape[:2]
    p = np.round(poly).astype(np.int32)
    x0, y0 = np.clip(p.min(0), 0, [W - 1, H - 1])
    x1, y1 = np.clip(p.max(0) + 1, 1, [W, H])
    if x1 <= x0 or y1 <= y0:
        return np.nan, np.nan, 0
    roi = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(roi, [p - [x0, y0]], 1)
    vals = gray[y0:y1, x0:x1][roi.astype(bool)]
    if vals.size == 0:
        return np.nan, np.nan, 0
    return float(vals.mean()), float(vals.max()), int(vals.size)


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _to_h264(src: Path, dst: Path):
    exe = _ffmpeg()
    if exe:
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], capture_output=True)
        if r.returncode == 0 and dst.exists():
            src.unlink(missing_ok=True)
            return True
    src.replace(dst)
    return False


def _clean(o):
    """Converte numpy/NaN para JSON."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def _downsample(n, max_points=600):
    step = max(1, int(np.ceil(n / max_points)))
    return np.arange(0, n, step)


def _runs(mask, min_len=1):
    """Índices (início, fim) de trechos True com pelo menos min_len elementos."""
    m = np.r_[False, mask.astype(bool), False]
    d = np.flatnonzero(np.diff(m.astype(int)))
    return [(s, e) for s, e in zip(d[::2], d[1::2]) if e - s >= min_len]


# --------------------------------------------------------------------------------------
# Comportamento (modelos treinados na MABe)
# --------------------------------------------------------------------------------------
def classify_behaviors(models: Models, S, present, frames, fps):
    cfg = models.behavior_cfg
    rows, frame_labels = [], {}
    if not cfg:
        return pd.DataFrame(columns=["agent", "target", "action", "start_frame", "stop_frame"]), frame_labels
    jobs = [("self", a, a) for a in S] + [("pair", a, t) for a, t in permutations(S, 2)]
    for kind, a, t in jobs:
        acts = list(cfg.get(kind, {}))
        if not acts:
            continue
        F = self_features(S[a], fps) if kind == "self" else pair_features(S[a], S[t], fps)
        X = F[cfg["features"][kind]]
        valid = present[a] & (present[t] if kind == "pair" else True)
        probs = {act: np.where(valid, models.booster(kind, act).predict(X), 0.0) for act in acts}
        thr = {act: cfg[kind][act]["threshold"] for act in acts}
        probs = resolve_frame_overlaps(probs, thr)
        for act, p in probs.items():
            for s0, s1 in to_intervals(frames, p, thr[act], min_len=max(2, int(0.15 * fps)), smooth=max(3, int(0.2 * fps))):
                rows.append((a, t if kind == "pair" else 0, act, s0, s1))
                lab = f"#{a} → #{t}: {act}" if kind == "pair" else f"#{a}: {act}"
                for fr in range(s0, s1):
                    frame_labels.setdefault(fr, []).append(lab)
    beh = pd.DataFrame(rows, columns=["agent", "target", "action", "start_frame", "stop_frame"])
    return beh.sort_values("start_frame").reset_index(drop=True), frame_labels


# --------------------------------------------------------------------------------------
# Quantificação
# --------------------------------------------------------------------------------------
def quantify(tracking, beh, intens, fps, ppc, n_frames, W, H, params: Params):
    """Métricas por animal, por par, por comportamento + séries temporais e mapas de ocupação."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # trechos sem detecção geram NaN, é esperado
    ref = params.resolved()
    dur = n_frames / fps
    frames = np.arange(n_frames)
    cp = canonical_points(tracking)
    ids = sorted(cp.index.get_level_values(1).unique())
    S = {m: mouse_series(cp, m, frames, ppc, fps) for m in ids}
    win = max(1, int(round(fps / 5)))

    # zona central: 50% central da área ocupada (1º–99º percentil das posições)
    allc = np.concatenate([S[m]["center"] for m in ids])
    allc = allc[~np.isnan(allc).any(1)]
    if len(allc):
        lo, hi = np.percentile(allc, 1, axis=0), np.percentile(allc, 99, axis=0)
    else:
        lo, hi = np.zeros(2), np.ones(2)
    c_lo, c_hi = lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75

    animals, series_speed, series_thermal, trajectories = [], {}, {}, {}
    ds = _downsample(n_frames)
    ds_traj = _downsample(n_frames, 2400)      # trajetórias com mais resolução que as séries
    for m in ids:
        c = pd.DataFrame(S[m]["center"]).rolling(win, center=True, min_periods=1).mean().to_numpy()
        ok = ~np.isnan(c).any(1)
        step = np.full(n_frames, np.nan)
        step[1:] = np.linalg.norm(np.diff(c, axis=0), axis=1)
        step[step * fps > ref["max_speed_cm_s"]] = np.nan     # salto impossível = troca de identidade/erro
        speed = step * fps
        valid_speed = speed[~np.isnan(speed)]
        detected = int(ok.sum())
        moving = valid_speed > ref["immobile_cm_s"]
        immobile_runs = _runs(~moving, min_len=int(fps))           # imobilidade ≥ 1 s
        in_center = ok & (c[:, 0] >= c_lo[0]) & (c[:, 0] <= c_hi[0]) & (c[:, 1] >= c_lo[1]) & (c[:, 1] <= c_hi[1])
        center_runs = _runs(in_center, min_len=1)
        blen = np.linalg.norm(S[m]["nose"] - S[m]["tail"], axis=1)
        th = intens.get(m, {})
        th_mean = np.array([th.get(f, (np.nan, np.nan))[0] for f in frames], float)
        th_max = np.array([th.get(f, (np.nan, np.nan))[1] for f in frames], float)
        first = int(np.argmax(ok)) if detected else None
        animals.append({
            "id": int(m),
            "frames_detected": detected,
            "coverage_pct": 100 * detected / max(n_frames, 1),
            "first_seen_s": None if first is None else first / fps,
            "distance_cm": float(np.nansum(step)),
            "speed_mean_cm_s": float(np.nanmean(speed)) if valid_speed.size else np.nan,
            "speed_p95_cm_s": float(np.nanpercentile(valid_speed, 95)) if valid_speed.size else np.nan,
            "speed_max_cm_s": float(np.nanmax(valid_speed)) if valid_speed.size else np.nan,
            "moving_pct": 100 * moving.mean() if valid_speed.size else np.nan,
            "immobile_pct": 100 * (1 - moving.mean()) if valid_speed.size else np.nan,
            "immobile_bouts": len(immobile_runs),
            "center_pct": 100 * in_center.sum() / max(detected, 1),
            "center_entries": len(center_runs),
            "body_length_cm": float(np.nanmedian(blen)) if np.isfinite(blen).any() else np.nan,
            "thermal_mean": float(np.nanmean(th_mean)) if np.isfinite(th_mean).any() else np.nan,
            "thermal_std": float(np.nanstd(th_mean)) if np.isfinite(th_mean).any() else np.nan,
            "thermal_max": float(np.nanmax(th_max)) if np.isfinite(th_max).any() else np.nan,
        })
        sp = pd.Series(speed).rolling(max(1, int(fps / 2)), center=True, min_periods=1).mean().to_numpy()
        series_speed[int(m)] = sp[ds]

        # deslocamento de cada parte do corpo (cabeça/nariz, corpo, cauda)
        disp, traj_m = {}, {}
        for part in ("nose", "center", "tail"):
            pc = pd.DataFrame(S[m][part]).rolling(win, center=True, min_periods=1).mean().to_numpy()
            st = np.linalg.norm(np.diff(pc, axis=0), axis=1)
            st[st * fps > ref["max_speed_cm_s"]] = np.nan
            d_cm = float(np.nansum(st))
            disp[part] = {"cm": d_cm, "px": d_cm * ppc,
                          "speed_mean_cm_s": float(np.nanmean(st) * fps) if np.isfinite(st).any() else np.nan}
            traj_m[part] = np.round(pc[ds_traj] * ppc, 1)
        animals[-1].update({
            "disp_head_cm": disp["nose"]["cm"], "disp_body_cm": disp["center"]["cm"], "disp_tail_cm": disp["tail"]["cm"],
            "disp_head_px": disp["nose"]["px"], "disp_body_px": disp["center"]["px"], "disp_tail_px": disp["tail"]["px"],
            "head_speed_mean_cm_s": disp["nose"]["speed_mean_cm_s"], "tail_speed_mean_cm_s": disp["tail"]["speed_mean_cm_s"],
        })
        trajectories[int(m)] = traj_m
        series_thermal[int(m)] = pd.Series(th_mean).rolling(max(1, int(fps / 2)), center=True, min_periods=1).mean().to_numpy()[ds]

    # pares
    pairs, series_pair = [], {}
    for a, b in combinations(ids, 2):
        A, B = S[a], S[b]
        d_cc = np.linalg.norm(A["center"] - B["center"], axis=1)
        dmin = np.nanmin(np.stack([np.linalg.norm(A[p] - B[q], axis=1)
                                   for p in ("nose", "center", "tail") for q in ("nose", "center", "tail")]), axis=0)
        both = np.isfinite(d_cc)
        contact = both & (dmin < ref["contact_cm"])
        nose_nose = both & (np.linalg.norm(A["nose"] - B["nose"], axis=1) < ref["contact_cm"])
        runs = _runs(contact, min_len=max(1, int(0.2 * fps)))
        pairs.append({
            "a": int(a), "b": int(b),
            "frames_together": int(both.sum()),
            "mean_distance_cm": float(np.nanmean(d_cc)) if both.any() else np.nan,
            "min_distance_cm": float(np.nanmin(dmin)) if both.any() else np.nan,
            "contact_pct": 100 * contact.sum() / max(both.sum(), 1),
            "contact_s": contact.sum() / fps,
            "contact_episodes": len(runs),
            "nose_nose_s": nose_nose.sum() / fps,
            "first_contact_s": runs[0][0] / fps if runs else None,
        })
        series_pair[f"{a}-{b}"] = pd.Series(d_cc).rolling(max(1, int(fps / 2)), center=True, min_periods=1).mean().to_numpy()[ds]

    # comportamentos
    summary, intervals = [], []
    if len(beh):
        b = beh.copy()
        b["dur_s"] = (b.stop_frame - b.start_frame) / fps
        for (ag, tg, act), g in b.groupby(["agent", "target", "action"]):
            summary.append({
                "agent": int(ag), "target": int(tg) if tg else None, "action": act,
                "episodes": int(len(g)), "total_s": float(g.dur_s.sum()), "pct_time": 100 * g.dur_s.sum() / dur,
                "mean_episode_s": float(g.dur_s.mean()), "latency_s": float(g.start_frame.min() / fps),
            })
        for r in b.itertuples():
            intervals.append({"agent": int(r.agent), "target": int(r.target) if r.target else None, "action": r.action,
                              "start_s": r.start_frame / fps, "stop_s": r.stop_frame / fps})
    summary.sort(key=lambda r: -r["total_s"])
    by_action = {}
    for r in summary:
        by_action.setdefault(r["action"], {"action": r["action"], "total_s": 0.0, "episodes": 0})
        by_action[r["action"]]["total_s"] += r["total_s"]
        by_action[r["action"]]["episodes"] += r["episodes"]

    # mapas de ocupação (em pixels da imagem, para sobrepor ao quadro)
    gx, gy = 32, max(8, int(round(32 * H / max(W, 1))))
    heat = {}
    for m in ids:
        cpx = S[m]["center"] * ppc
        cpx = cpx[~np.isnan(cpx).any(1)]
        h, _, _ = np.histogram2d(cpx[:, 1], cpx[:, 0], bins=[gy, gx], range=[[0, H], [0, W]])
        heat[int(m)] = (h / max(h.max(), 1)).round(3)

    totals = {
        "animals": len(ids),
        "distance_cm": float(sum(a["distance_cm"] for a in animals)),
        "speed_mean_cm_s": float(np.nanmean([a["speed_mean_cm_s"] for a in animals])) if animals else np.nan,
        "contact_s": float(sum(p["contact_s"] for p in pairs)),
        "behavior_episodes": int(sum(r["episodes"] for r in summary)),
        "behavior_s": float(sum(r["total_s"] for r in summary)),
    }
    return {
        "totals": totals,
        "animals": animals,
        "pairs": pairs,
        "behaviors": {"summary": summary, "by_action": sorted(by_action.values(), key=lambda r: -r["total_s"]),
                      "intervals": intervals},
        "series": {"t": (ds / fps), "speed": series_speed, "pair_distance": series_pair, "thermal": series_thermal},
        "heatmaps": {"grid": [gx, gy], "animals": heat},
        "trajectories": {"t": ds_traj / fps, "animals": trajectories, "frame": [W, H],
                         "max_jump_px": ref["max_speed_cm_s"] * ppc * max(1, (ds_traj[1] - ds_traj[0]) if len(ds_traj) > 1 else 1) / fps},
        "zones": {"center_cm": [c_lo, c_hi], "arena_cm": [lo, hi]},
        "thresholds": ref,
    }


# --------------------------------------------------------------------------------------
# Vídeo
# --------------------------------------------------------------------------------------
def run_video(models: Models, video_path, out_dir, params: Params, progress: ProgressFn = _noop):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress("preparando", 0.01, "Carregando o modelo de segmentação")
    model = models.seg()
    half = _half()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Não foi possível abrir o vídeo. Formatos aceitos: mp4, avi, mov, mkv.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not np.isfinite(fps) or fps <= 1:
        fps = 30.0
    nf_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(params.max_seconds * fps) if params.max_seconds else None
    nf_goal = min(nf_total, max_frames) if (nf_total and max_frames) else (max_frames or nf_total or 0)

    slots = SlotAssigner(params.n_animals)
    kps_by_slot = {s: [] for s in range(1, params.n_animals + 1)}
    polys, intens = {}, {s: {} for s in range(1, params.n_animals + 1)}
    snapshot, best_n = None, -1
    f = 0
    every = max(1, int(fps))
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and f >= max_frames):
            break
        res = model.track(_prep(frame, params.thermal_to_gray), persist=f > 0, tracker="bytetrack.yaml",
                          conf=params.conf, half=half, verbose=False)[0]
        n_here = 0
        if res.masks is not None and res.boxes is not None and res.boxes.id is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ids = res.boxes.id.int().cpu().tolist()
            dets, kd = [], {}
            for det in split_detections(res, params.n_animals):   # só animais; cabeça/cauda orientam o nariz
                k = apply_parts(mask_keypoints(det["poly"]), det["parts"])
                if k is None:
                    continue
                i = det["i"]
                dets.append((ids[i], k["center"]))
                kd[ids[i]] = (k, det["poly"])
            for tid, s in slots.assign(f, dets).items():
                k, poly = kd[tid]
                kps_by_slot[s].append((f, k))
                polys.setdefault(f, {})[s] = cv2.approxPolyDP(poly.astype(np.float32).reshape(-1, 1, 2), 1.5, True).reshape(-1, 2)
                mean, mx, _ = _mask_stats(gray, poly)
                intens[s][f] = (mean, mx)
                n_here += 1
        if n_here > best_n:
            best_n, snapshot = n_here, frame.copy()
        f += 1
        if f % every == 0:
            frac = f / nf_goal if nf_goal else 0.5
            progress("segmentando", 0.03 + 0.67 * min(frac, 1.0), f"Quadro {f}" + (f" de {nf_goal}" if nf_goal else ""))
    cap.release()
    n_done = f
    if n_done == 0:
        raise ValueError("O vídeo não tem quadros legíveis.")
    if snapshot is not None:
        cv2.imwrite(str(out / "quadro.jpg"), snapshot, [cv2.IMWRITE_JPEG_QUALITY, 88])

    progress("pontos do corpo", 0.71, "Calculando nariz, centro e base da cauda")
    rows = []
    for s, kps in kps_by_slot.items():
        for fr, nose, cen, tail in orient_track(kps):
            rows += [(fr, s, "nose", *nose), (fr, s, "body_center", *cen), (fr, s, "tail_base", *tail)]
    tracking = pd.DataFrame(rows, columns=["video_frame", "mouse_id", "bodypart", "x", "y"])
    tracking = tracking.sort_values(["video_frame", "mouse_id"]).reset_index(drop=True)
    tracking.to_csv(out / "tracking.csv", index=False)

    meta = {"fps": fps, "frames": n_done, "duration_s": n_done / fps, "width": W, "height": H,
            "frames_in_file": nf_total, "pix_per_cm": params.pix_per_cm, "pix_per_cm_estimated": False}
    if tracking.empty:
        result = {"kind": "video", "video": meta, "warning": "Nenhum animal detectado. Tente diminuir a confiança "
                  "ou desligar a conversão para cinza.", "params": asdict(params)}
        (out / "resultado.json").write_text(json.dumps(_clean(result), ensure_ascii=False))
        return result

    cp = canonical_points(tracking)
    ppc = params.pix_per_cm
    if not ppc:
        blen = np.hypot(cp.nose_x - cp.tail_x, cp.nose_y - cp.tail_y)
        ppc = float(np.nanpercentile(blen, 75) / params.resolved()["body_cm"])
        meta["pix_per_cm_estimated"] = True
    meta["pix_per_cm"] = ppc

    progress("comportamentos", 0.75, "Classificando ações com os modelos treinados na MABe")
    frames = np.arange(n_done)
    S = {m: mouse_series(cp, m, frames, ppc, fps) for m in sorted(cp.index.get_level_values(1).unique())}
    present = {m: ~np.isnan(S[m]["center"][:, 0]) for m in S}
    beh, frame_labels = classify_behaviors(models, S, present, frames, fps)

    progress("quantificando", 0.82, "Calculando métricas")
    q = quantify(tracking, beh, intens, fps, ppc, n_done, W, H, params)

    # CSVs
    b = beh.copy()
    b["agent_id"] = b.agent.map(lambda a: f"mouse{a}")
    b["target_id"] = b.target.map(lambda t: f"mouse{t}" if t else "self")
    b["start_s"], b["stop_s"] = b.start_frame / fps, b.stop_frame / fps
    b["dur_s"] = b.stop_s - b.start_s
    b[["agent_id", "target_id", "action", "start_frame", "stop_frame", "start_s", "stop_s", "dur_s"]].to_csv(
        out / "comportamentos.csv", index=False)
    pd.DataFrame(q["behaviors"]["summary"]).to_csv(out / "resumo_comportamentos.csv", index=False)
    pd.DataFrame(q["animals"]).to_csv(out / "metricas_animais.csv", index=False)
    pd.DataFrame(q["pairs"]).to_csv(out / "metricas_pares.csv", index=False)
    ser = {"t_s": q["series"]["t"]}
    for m, v in q["series"]["speed"].items():
        ser[f"velocidade_cm_s_{m}"] = v
    for m, v in q["series"]["thermal"].items():
        ser[f"intensidade_termica_{m}"] = v
    for k, v in q["series"]["pair_distance"].items():
        ser[f"distancia_cm_{k}"] = v
    pd.DataFrame(ser).to_csv(out / "serie_temporal.csv", index=False)

    files = {"tracking": "tracking.csv", "behaviors": "comportamentos.csv", "behavior_summary": "resumo_comportamentos.csv",
             "animals": "metricas_animais.csv", "pairs": "metricas_pares.csv", "series": "serie_temporal.csv"}
    if (out / "quadro.jpg").exists():
        files["snapshot"] = "quadro.jpg"

    snap = cv2.imread(str(out / "quadro.jpg")) if (out / "quadro.jpg").exists() else None
    files.update(save_displacement_maps(q, out, W, H, snap))

    if params.render:
        _render(video_path, out, n_done, fps, W, H, polys, tracking, frame_labels, params.n_animals, progress)
        if (out / "video_anotado.mp4").exists():
            files["video"] = "video_anotado.mp4"

    files["json"] = "resultado.json"
    files["zip"] = "analise_completa.zip"
    result = {"kind": "video", "video": meta, "params": asdict(params), "files": files, **q}
    (out / "resultado.json").write_text(json.dumps(_clean(result), ensure_ascii=False))
    _zip(out)
    progress("concluído", 1.0, "Análise concluída")
    return _clean(result)


def _render(video_path, out, n_done, fps, W, H, polys, tracking, frame_labels, n_animals, progress):
    pts = {(r.video_frame, r.mouse_id, r.bodypart): (int(r.x), int(r.y)) for r in tracking.itertuples()}
    cap = cv2.VideoCapture(str(video_path))
    tmp = out / "_tmp.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    every = max(1, int(fps))
    scale = max(0.5, min(W, H) / 720)
    for f in range(n_done):
        ok, frame = cap.read()
        if not ok:
            break
        over = frame.copy()
        for s, poly in polys.get(f, {}).items():
            cv2.fillPoly(over, [poly.astype(np.int32)], COLORS_BGR[(s - 1) % len(COLORS_BGR)])
        frame = cv2.addWeighted(over, 0.35, frame, 0.65, 0)
        for s, poly in polys.get(f, {}).items():
            cv2.polylines(frame, [poly.astype(np.int32)], True, COLORS_BGR[(s - 1) % len(COLORS_BGR)], max(1, int(2 * scale)))
        for s in range(1, n_animals + 1):
            col = COLORS_BGR[(s - 1) % len(COLORS_BGR)]
            n, c, t = (pts.get((f, s, b)) for b in ("nose", "body_center", "tail_base"))
            if c is None:
                continue
            cv2.line(frame, n, c, (255, 255, 255), max(1, int(2 * scale)))
            cv2.line(frame, c, t, (255, 255, 255), max(1, int(2 * scale)))
            cv2.circle(frame, n, int(6 * scale), (40, 40, 255), -1)
            cv2.circle(frame, c, int(4 * scale), (255, 255, 255), -1)
            cv2.circle(frame, t, int(4 * scale), (255, 220, 60), -1)
            cv2.putText(frame, f"#{s}", (c[0] + int(10 * scale), c[1] - int(10 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 * scale, col, max(2, int(2 * scale)), cv2.LINE_AA)
        labels = frame_labels.get(f, [])
        hud = [f"{f / fps:6.1f} s"] + [l.replace("→", "->") for l in labels]
        bh = int((28 * len(hud) + 14) * scale)
        cv2.rectangle(frame, (0, 0), (int(360 * scale), bh), (20, 24, 34), -1)
        for j, lab in enumerate(hud):
            cv2.putText(frame, lab, (int(12 * scale), int((28 + 28 * j) * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7 * scale, (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
        vw.write(frame)
        if f % every == 0:
            progress("gerando vídeo", 0.86 + 0.12 * f / max(n_done, 1), f"Quadro {f} de {n_done}")
    cap.release()
    vw.release()
    progress("gerando vídeo", 0.98, "Convertendo para H.264")
    _to_h264(tmp, out / "video_anotado.mp4")


PART_BGR = {"nose": (0, 0, 230), "center": (0, 200, 0), "tail": (230, 0, 0)}
PART_TXT = {"nose": "Cabeca", "center": "Corpo", "tail": "Cauda"}


def draw_displacement(traj, animal, W, H, background=None, title=True, max_jump_px=None):
    """Mapa de deslocamento de um animal: cabeça (vermelho), corpo (verde) e cauda (azul).
    traj: {"nose": [[x,y],...], "center": ..., "tail": ...} em pixels do vídeo."""
    scale = max(1.0, 1100 / max(W, 1))
    w, h = int(W * scale), int(H * scale)
    if background is not None:
        bg = cv2.resize(background, (w, h))
        img = cv2.addWeighted(bg, 0.55, np.full_like(bg, 255), 0.45, 0)
    else:
        img = np.full((h, w, 3), 255, np.uint8)
    th = max(2, int(round(1.5 * scale)))
    for part in ("tail", "center", "nose"):
        pts = np.asarray(traj.get(part, []), float) * scale
        ok = np.isfinite(pts).all(1) if len(pts) else np.zeros(0, bool)
        if max_jump_px and len(pts) > 1:      # salto impossível: não liga os pontos
            jump = np.r_[False, np.linalg.norm(np.diff(pts, axis=0), axis=1) > max_jump_px * scale]
            ok = ok & ~jump
        # desenha trechos contínuos (sem ligar buracos de detecção)
        for s0, e0 in _runs(ok, min_len=2):
            cv2.polylines(img, [pts[s0:e0].astype(np.int32).reshape(-1, 1, 2)], False, PART_BGR[part], th, cv2.LINE_AA)
    for part in ("nose", "center", "tail"):
        pts = np.asarray(traj.get(part, []), float) * scale
        good = pts[np.isfinite(pts).all(1)] if len(pts) else pts
        if len(good):
            cv2.circle(img, tuple(good[0].astype(int)), int(5 * scale) + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(good[-1].astype(int)), int(5 * scale) + 2, (0, 0, 0), max(1, th - 1), cv2.LINE_AA)
    return img


def _legend(img, animal, totals, scale_txt=1.0):
    fs = 0.55 * scale_txt
    box_w, box_h = int(540 * scale_txt), int(140 * scale_txt)
    roi = img[0:box_h, 0:box_w]
    img[0:box_h, 0:box_w] = cv2.addWeighted(roi, 0.25, np.full_like(roi, 255), 0.75, 0)
    y = int(26 * scale_txt)
    cv2.putText(img, f"Mapa de deslocamento - animal #{animal}", (int(14 * scale_txt), y), cv2.FONT_HERSHEY_SIMPLEX,
                fs * 1.25, (20, 20, 20), max(1, int(2 * scale_txt)), cv2.LINE_AA)
    for part in ("nose", "center", "tail"):
        y += int(24 * scale_txt)
        cv2.rectangle(img, (int(14 * scale_txt), y - int(11 * scale_txt)), (int(26 * scale_txt), y + int(1 * scale_txt)),
                      PART_BGR[part], -1)
        cm, px = totals[part]
        cv2.putText(img, f"{PART_TXT[part]}: deslocamento total = {cm:.1f} cm ({px:.0f} px)",
                    (int(34 * scale_txt), y), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), max(1, int(1.5 * scale_txt)), cv2.LINE_AA)
    y += int(22 * scale_txt)
    cv2.putText(img, "ponto cheio = inicio, anel = fim", (int(14 * scale_txt), y), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.85,
                (70, 70, 70), 1, cv2.LINE_AA)
    return img


def save_displacement_maps(q, out: Path, W, H, snapshot=None):
    files = {}
    tr = q.get("trajectories", {}).get("animals", {})
    for a in q.get("animals", []):
        m = a["id"]
        traj = tr.get(m) or tr.get(str(m))
        if not traj:
            continue
        totals = {"nose": (a["disp_head_cm"], a["disp_head_px"]), "center": (a["disp_body_cm"], a["disp_body_px"]),
                  "tail": (a["disp_tail_cm"], a["disp_tail_px"])}
        sc = max(1.0, 1100 / max(W, 1))
        for key, bg in ((f"disp_{m}", None), (f"disp_{m}_quadro", snapshot)):
            if key.endswith("_quadro") and bg is None:
                continue
            img = _legend(draw_displacement(traj, m, W, H, bg, max_jump_px=q["trajectories"].get("max_jump_px")), m, totals, sc)
            name = f"deslocamento_animal{m}" + ("_quadro" if bg is not None else "") + ".png"
            cv2.imwrite(str(out / name), img)
            files[key] = name
    return files


def _zip(out: Path):
    with zipfile.ZipFile(out / "analise_completa.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name not in ("analise_completa.zip", "job.json") and not p.name.startswith(("_", "entrada")):
                z.write(p, p.name)


# --------------------------------------------------------------------------------------
# Imagem
# --------------------------------------------------------------------------------------
def run_image(models: Models, image_path, out_dir, params: Params, progress: ProgressFn = _noop):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress("preparando", 0.05, "Carregando o modelo de segmentação")
    model = models.seg()
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Não foi possível abrir a imagem.")
    if img.dtype != np.uint8:      # térmica 16 bits / radiométrica
        f = img.astype(np.float32)
        lo, hi = np.nanpercentile(f, 1), np.nanpercentile(f, 99)
        img = np.clip((f - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    H, W = img.shape[:2]
    progress("segmentando", 0.3, "Segmentando os animais")
    res = model.predict(_prep(img, params.thermal_to_gray), conf=params.conf, half=_half(), verbose=False)[0]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dets = []
    for det in split_detections(res, max(params.n_animals, 1) * 3):
        poly = det["poly"]
        k = apply_parts(mask_keypoints(poly), det["parts"])
        area = float(cv2.contourArea(poly))
        (_, _), (rw, rh), _ = cv2.minAreaRect(poly)
        mean, mx, npx = _mask_stats(gray, poly)
        length = float(np.linalg.norm(k["end_pos"] - k["end_neg"])) if k else max(rw, rh)
        dets.append({"conf": det["conf"], "poly": poly, "kp": k, "parts": det["parts"], "area_px": area, "length_px": length,
                     "width_px": float(min(rw, rh)), "thermal_mean": mean, "thermal_max": mx})
    dets = dets[:params.n_animals] if params.n_animals else dets
    ppc, est = params.pix_per_cm, False
    if not ppc and dets:
        ppc, est = float(np.median([d["length_px"] for d in dets]) / params.resolved()["body_cm"]), True

    progress("quantificando", 0.7, "Medindo")
    over = img.copy()
    animals = []
    scale = max(0.5, min(W, H) / 720)
    for j, d in enumerate(dets, start=1):
        col = COLORS_BGR[(j - 1) % len(COLORS_BGR)]
        cv2.fillPoly(over, [d["poly"].astype(np.int32)], col)
        for part, pc in (("head", (40, 40, 230)), ("tail", (230, 120, 30))):   # cabeça vermelha, cauda azul
            if part in d["parts"]:
                cv2.fillPoly(over, [d["parts"][part].astype(np.int32)], pc)
    vis = cv2.addWeighted(over, 0.38, img, 0.62, 0)
    for j, d in enumerate(dets, start=1):
        col = COLORS_BGR[(j - 1) % len(COLORS_BGR)]
        cv2.polylines(vis, [d["poly"].astype(np.int32)], True, col, max(1, int(2 * scale)))
        k = d["kp"]
        c = k["center"] if k else d["poly"].mean(0)
        if k:
            a, b = k["end_pos"].astype(int), k["end_neg"].astype(int)
            cv2.line(vis, tuple(a), tuple(b), (255, 255, 255), max(1, int(2 * scale)))
            for p in (a, b):
                cv2.circle(vis, tuple(p), int(5 * scale), (255, 255, 255), -1)
        cv2.putText(vis, f"#{j}", (int(c[0]) + int(10 * scale), int(c[1]) - int(10 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9 * scale, col, max(2, int(2 * scale)), cv2.LINE_AA)
        animals.append({
            "id": j, "conf": d["conf"], "centroid_px": [float(c[0]), float(c[1])],
            "area_px": d["area_px"], "area_cm2": d["area_px"] / ppc ** 2 if ppc else None,
            "length_cm": d["length_px"] / ppc if ppc else None, "width_cm": d["width_px"] / ppc if ppc else None,
            "thermal_mean": d["thermal_mean"], "thermal_max": d["thermal_max"],
            "elongation": float(k["elong"]) if k else None,
            "parts": sorted(d["parts"]),
            "head_area_cm2": float(cv2.contourArea(d["parts"]["head"])) / ppc ** 2 if ppc and "head" in d["parts"] else None,
            "tail_length_cm": float(max(cv2.minAreaRect(d["parts"]["tail"])[1])) / ppc if ppc and "tail" in d["parts"] else None,
            "polygon": d["poly"][:: max(1, len(d["poly"]) // 80)].round(1).tolist(),
        })
    cv2.imwrite(str(out / "imagem_anotada.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    pairs = []
    for a, b in combinations(animals, 2):
        d = np.linalg.norm(np.subtract(a["centroid_px"], b["centroid_px"]))
        pairs.append({"a": a["id"], "b": b["id"], "distance_cm": d / ppc if ppc else None})
    tab = pd.DataFrame([{k: v for k, v in a.items() if k != "polygon"} for a in animals])
    tab.to_csv(out / "metricas_animais.csv", index=False)
    result = {
        "kind": "image",
        "image": {"width": W, "height": H, "pix_per_cm": ppc, "pix_per_cm_estimated": est},
        "params": asdict(params),
        "totals": {"animals": len(animals),
                   "area_cm2": float(sum(a["area_cm2"] or 0 for a in animals)) if ppc else None,
                   "thermal_mean": float(np.nanmean([a["thermal_mean"] for a in animals])) if animals else None},
        "animals": animals, "pairs": pairs,
        "files": {"image": "imagem_anotada.jpg", "animals": "metricas_animais.csv", "json": "resultado.json",
                  "zip": "analise_completa.zip"},
    }
    if not animals:
        result["warning"] = "Nenhum animal detectado. Tente diminuir a confiança ou desligar a conversão para cinza."
    (out / "resultado.json").write_text(json.dumps(_clean(result), ensure_ascii=False))
    _zip(out)
    progress("concluído", 1.0, "Análise concluída")
    return _clean(result)
