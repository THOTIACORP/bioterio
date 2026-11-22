"""Features de comportamento compartilhadas entre o treino (dados MABe) e a análise de vídeo.

Usa só 3 pontos canônicos por animal (nariz, centro do corpo, base da cauda), porque são
os que todos os laboratórios da MABe rastreiam e os que conseguimos extrair de uma máscara
de segmentação (inclusive em vídeo térmico). Distâncias em cm e velocidades em cm/s, para
que o modelo funcione em vídeos com resolução e FPS diferentes.
"""
import re
import numpy as np
import pandas as pd

ALIASES = {
    "nose": ["nose", "snout", "head", "neck"],
    "center": ["body_center", "center", "centroid", "spine_2", "spine2", "mid_body", "midpoint"],
    "tail": ["tail_base", "tailbase", "tail_root", "base_of_tail", "tail"],
}
WINDOWS_SEC = (0.33, 1.0, 2.0)


def mouse_num(x):
    m = re.search(r"\d+", str(x))
    return int(m.group()) if m else -1


def parse_behaviors_labeled(s):
    """'["mouse1,mouse2,sniff", "mouse1,self,selfgroom"]' -> [(1, 2, 'sniff'), (1, -1, 'selfgroom')]
    target -1 = self."""
    out = []
    for a, t, act in re.findall(r"([^\[\]'\",\s;]+),([^\[\]'\",\s;]+),([^\[\]'\",\s;]+)", str(s)):
        aa = mouse_num(a)
        ta = -1 if t.lower() == "self" else mouse_num(t)
        if ta == aa:
            ta = -1
        out.append((aa, ta, act.lower()))
    return out


def canonical_points(trk):
    """trk: DataFrame [video_frame, mouse_id, bodypart, x, y].
    Retorna DataFrame indexado por (video_frame, mouse) com nose_x..tail_y, ou None."""
    t = trk[["video_frame", "mouse_id", "bodypart", "x", "y"]].copy()
    t["mouse"] = t["mouse_id"].map(mouse_num)
    t["bp"] = t["bodypart"].astype(str).str.lower()
    wx = t.pivot_table(index=["video_frame", "mouse"], columns="bp", values="x", aggfunc="mean")
    wy = t.pivot_table(index=["video_frame", "mouse"], columns="bp", values="y", aggfunc="mean")
    out = pd.DataFrame(index=wx.index)
    for c, al in ALIASES.items():
        sel = next((a for a in al if a in wx.columns), None)
        if sel is None:
            if c == "center":
                out["center_x"], out["center_y"] = wx.mean(axis=1), wy.mean(axis=1)
                continue
            return None
        out[f"{c}_x"], out[f"{c}_y"] = wx[sel], wy[sel]
    return out


def mouse_series(cp, mouse, frames, ppc, fps):
    """Arrays (T,2) em cm para nose/center/tail, com buracos curtos interpolados."""
    try:
        d = cp.xs(mouse, level="mouse")
    except KeyError:
        return None
    d = d[~d.index.duplicated()].reindex(frames)
    d = d.interpolate(limit=max(1, int(fps)), limit_direction="both")
    return {k: d[[f"{k}_x", f"{k}_y"]].to_numpy(np.float32) / ppc for k in ("nose", "center", "tail")}


def _norm(v):
    return np.sqrt((v ** 2).sum(-1))


def _speed(p, fps):
    v = np.zeros(len(p), np.float32)
    if len(p) > 1:
        v[1:] = _norm(np.diff(p, axis=0)) * fps
        v[0] = v[1]
    return v


def _cos(a, b):
    return (a * b).sum(-1) / (_norm(a) * _norm(b) + 1e-6)


def _rolling(df, fps):
    cols = list(df.columns)
    parts = [df]
    for w in WINDOWS_SEC:
        n = max(2, int(round(w * fps)))
        r = df[cols].rolling(n, center=True, min_periods=1)
        parts.append(r.mean().add_suffix(f"_m{w}"))
        parts.append(r.std().fillna(0).add_suffix(f"_s{w}"))
    return pd.concat(parts, axis=1).astype(np.float32)


def single_base(P, fps, prefix="a_"):
    nose, cen, tail = P["nose"], P["center"], P["tail"]
    head = nose - tail
    ang = np.unwrap(np.arctan2(head[:, 1], head[:, 0]))
    angv = np.zeros_like(ang)
    if len(ang) > 1:
        angv[1:] = np.diff(ang) * fps
    return {
        prefix + "speed": _speed(cen, fps),
        prefix + "nose_speed": _speed(nose, fps),
        prefix + "tail_speed": _speed(tail, fps),
        prefix + "body_len": _norm(head),
        prefix + "nose_center": _norm(nose - cen),
        prefix + "bend": _cos(nose - cen, cen - tail),
        prefix + "ang_vel": np.abs(angv).astype(np.float32),
    }


def self_features(P, fps):
    return _rolling(pd.DataFrame(single_base(P, fps, "a_")), fps)


def pair_features(A, T, fps):
    f = {}
    f.update(single_base(A, fps, "a_"))
    f.update(single_base(T, fps, "t_"))
    cA, cT = A["center"], T["center"]
    d_cc = _norm(cT - cA)
    f["d_cc"] = d_cc
    f["d_nn"] = _norm(T["nose"] - A["nose"])
    f["d_nA_cT"] = _norm(cT - A["nose"])
    f["d_nA_tT"] = _norm(T["tail"] - A["nose"])
    f["d_nT_cA"] = _norm(cA - T["nose"])
    f["d_nT_tA"] = _norm(A["tail"] - T["nose"])
    f["d_min"] = np.min(np.stack([f["d_nn"], f["d_nA_cT"], f["d_nA_tT"], d_cc]), axis=0)
    approach = np.zeros_like(d_cc)
    if len(d_cc) > 1:
        approach[1:] = -np.diff(d_cc) * fps
    f["approach"] = approach
    hA, hT = A["nose"] - A["tail"], T["nose"] - T["tail"]
    f["face_A_to_T"] = _cos(hA, cT - cA)
    f["face_T_to_A"] = _cos(hT, cA - cT)
    f["heading_align"] = _cos(hA, hT)
    vA = np.zeros_like(cA)
    if len(cA) > 1:
        vA[1:] = np.diff(cA, axis=0) * fps
    f["vA_toward_T"] = (vA * (cT - cA)).sum(-1) / (d_cc + 1e-6)
    return _rolling(pd.DataFrame(f), fps)


def to_intervals(frames, probs, threshold, min_len=3, smooth=5):
    """probs (T,) -> lista de (start_frame, stop_frame) acima do limiar."""
    p = pd.Series(probs).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
    on = p >= threshold
    out, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        if (not v or i == len(on) - 1) and start is not None:
            end = i + 1 if v else i
            if end - start >= min_len:
                out.append((int(frames[start]), int(frames[end - 1]) + 1))
            start = None
    return out


def resolve_frame_overlaps(prob_by_action, thresholds):
    """Para um par (agente, alvo): em cada frame fica só a ação de maior probabilidade acima do limiar.
    prob_by_action: {acao: array(T)} -> {acao: array(T) com zeros onde perdeu}."""
    acts = list(prob_by_action)
    if not acts:
        return {}
    M = np.stack([prob_by_action[a] for a in acts])
    thr = np.array([thresholds[a] for a in acts])[:, None]
    margin = np.where(M >= thr, M - thr, -np.inf)
    win = margin.argmax(0)
    out = {}
    for i, a in enumerate(acts):
        keep = (win == i) & np.isfinite(margin[i])
        out[a] = np.where(keep, M[i], 0.0)
    return out
