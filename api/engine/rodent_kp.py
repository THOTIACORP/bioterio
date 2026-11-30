"""Pontos do corpo (nariz, centro, base da cauda) a partir da máscara de segmentação.
Funciona em vídeo térmico porque usa só a forma do animal, não a textura."""
import numpy as np
import cv2


def mask_keypoints(poly_xy, n_bins=24, thin_ratio=0.35):
    """poly_xy: (N,2) polígono em pixels. Retorna dict com center, end_pos, end_neg,
    tail_side (+1 cauda no lado positivo, -1 negativo, 0 desconhecido), tail_base_pos/neg, elong."""
    poly = np.asarray(poly_xy, np.float32)
    if len(poly) < 3:
        return None
    x0, y0 = np.floor(poly.min(0)).astype(int) - 1
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 2
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    P = np.stack([xs + x0, ys + y0], 1).astype(np.float32)
    c = P.mean(0)
    cov = np.cov((P - c).T)
    evals, evecs = np.linalg.eigh(cov)
    v = evecs[:, 1]
    elong = float(np.sqrt(evals[1] / max(evals[0], 1e-6)))
    t = (P - c) @ v
    s = (P - c) @ np.array([-v[1], v[0]], np.float32)
    edges = np.linspace(t.min(), t.max() + 1e-3, n_bins + 1)
    b = np.clip(np.digitize(t, edges) - 1, 0, n_bins - 1)
    width = np.array([(s[b == i].max() - s[b == i].min()) if np.any(b == i) else 0 for i in range(n_bins)])
    thin = width < thin_ratio * width.max()

    def run(arr):
        n = 0
        for x in arr:
            if not x:
                break
            n += 1
        return n

    r_neg, r_pos = run(thin), run(thin[::-1])
    tail_side = 0
    if r_pos >= 2 and r_neg < 2:
        tail_side = 1
    elif r_neg >= 2 and r_pos < 2:
        tail_side = -1
    body_lo = edges[r_neg if tail_side == -1 else 0]
    body_hi = edges[n_bins - (r_pos if tail_side == 1 else 0)]
    body = (t >= body_lo) & (t <= body_hi)
    cb = P[body].mean(0) if body.sum() > 10 else c
    tb = (P[body] - c) @ v if body.sum() > 10 else t
    return {
        "center": cb,
        "end_pos": c + v * tb.max(),
        "end_neg": c + v * tb.min(),
        "tail_side": tail_side,
        "elong": elong,
    }


def orient_track(kps, max_gap=2, min_elong=1.25, speed_px=1.0):
    """kps: lista ordenada de (frame, dict de mask_keypoints). Escolhe qual ponta é o nariz:
    continuidade entre frames + evidência da cauda fina + o animal anda de frente.
    Retorna lista de (frame, nose, center, tail_base)."""
    if not kps:
        return []
    n = len(kps)
    frames = np.array([f for f, _ in kps])
    A = np.array([k["end_pos"] for _, k in kps])
    B = np.array([k["end_neg"] for _, k in kps])
    C = np.array([k["center"] for _, k in kps])
    tail_side = np.array([k["tail_side"] for _, k in kps])
    elong = np.array([k["elong"] for _, k in kps])

    o = np.ones(n, int)          # +1: nariz = end_pos ; -1: nariz = end_neg
    seg = np.zeros(n, int)
    sid = 0
    for i in range(1, n):
        prev_nose = A[i - 1] if o[i - 1] == 1 else B[i - 1]
        prev_tail = B[i - 1] if o[i - 1] == 1 else A[i - 1]
        keep = np.linalg.norm(A[i] - prev_nose) + np.linalg.norm(B[i] - prev_tail)
        flip = np.linalg.norm(B[i] - prev_nose) + np.linalg.norm(A[i] - prev_tail)
        ambiguous = (frames[i] - frames[i - 1] > max_gap or elong[i] < min_elong
                     or abs(keep - flip) < 0.1 * np.linalg.norm(A[i] - B[i]))
        if ambiguous:
            sid += 1
            o[i] = 1
        else:
            o[i] = o[i - 1] if keep <= flip else -o[i - 1]
        seg[i] = sid

    # evidência por frame, assumindo o[i]
    k = 3
    vel = np.zeros_like(C)
    vel[k:-k] = (C[2 * k:] - C[:-2 * k]) / (2 * k) if n > 2 * k else 0
    sp = np.linalg.norm(vel, axis=1)
    nose = np.where(o[:, None] == 1, A, B)
    tail = np.where(o[:, None] == 1, B, A)
    ax = nose - tail
    vcos = (vel * ax).sum(1) / (sp * np.linalg.norm(ax, axis=1) + 1e-6)
    vscore = np.where(sp > speed_px, vcos, 0.0)
    side_w = np.array([k.get("side_w", 2.0) for _, k in kps])   # 5 quando a cabeça/cauda veio do modelo de partes
    tscore = np.where(tail_side == 0, 0.0, np.where(tail_side == -o, side_w, -side_w))
    score = vscore + tscore
    for s in np.unique(seg):
        idx = seg == s
        if score[idx].sum() < 0:
            o[idx] = -o[idx]
    nose = np.where(o[:, None] == 1, A, B)
    tail = np.where(o[:, None] == 1, B, A)
    return [(int(frames[i]), nose[i], C[i], tail[i]) for i in range(n)]


class SlotAssigner:
    """Mantém IDs estáveis 1..N mesmo quando o rastreador cria IDs novos depois de perder um animal."""

    def __init__(self, n_animals):
        self.n = n_animals
        self.track2slot = {}
        self.last = {}

    def assign(self, frame, dets):
        """dets: lista de (track_id, center). Retorna {track_id: slot}."""
        out, used = {}, set()
        for tid, c in dets:
            s = self.track2slot.get(tid)
            if s is not None and s not in used:
                out[tid] = s
                used.add(s)
        for tid, c in dets:
            if tid in out:
                continue
            free = [s for s in range(1, self.n + 1) if s not in used]
            if not free:
                continue
            seen = [s for s in free if s in self.last]
            if seen:
                s = min(seen, key=lambda s: np.linalg.norm(self.last[s] - c))
            else:
                s = free[0]
            self.track2slot[tid] = s
            out[tid] = s
            used.add(s)
        for tid, c in dets:
            if tid in out:
                self.last[out[tid]] = np.asarray(c)
        return out


# ---------- Partes do corpo (modelo com classes cabeça / corpo / cauda) ----------
PART_ALIASES = {"head": {"cabeca", "cabeça", "head"}, "body": {"corpo", "body"}, "tail": {"cauda", "tail"}}


def part_of(name):
    n = str(name).strip().lower()
    for part, al in PART_ALIASES.items():
        if n in al:
            return part
    return None


def split_detections(res, n_animals=None):
    """Separa animais e partes de um resultado do YOLO-seg.
    Retorna lista de dicts {i, poly, conf, parts: {"head": poly, "body": poly, "tail": poly}} ordenada por confiança.
    Com um modelo de uma classe só (versões antigas), todas as detecções são animais e parts fica vazio."""
    if res.masks is None or res.boxes is None or len(res.masks.xy) == 0:
        return []
    names = getattr(res, "names", {}) or {}
    cls = res.boxes.cls.int().cpu().tolist()
    conf = res.boxes.conf.cpu().numpy()
    polys = res.masks.xy
    animals = [i for i in range(len(cls)) if part_of(names.get(cls[i], "")) is None and len(polys[i]) >= 3]
    animals = sorted(animals, key=lambda i: -conf[i])[: n_animals or None]
    out = [{"i": i, "poly": np.asarray(polys[i], np.float32), "conf": float(conf[i]), "parts": {}} for i in animals]
    if not out:
        return out
    best = {}
    for j in range(len(cls)):
        part = part_of(names.get(cls[j], ""))
        if part is None or len(polys[j]) < 3:
            continue
        c = np.asarray(polys[j], np.float32).mean(0)
        # animal dono da parte: o que contém o centro da parte (ou o mais próximo)
        dist = [cv2.pointPolygonTest(a["poly"].reshape(-1, 1, 2), (float(c[0]), float(c[1])), True) for a in out]
        k = int(np.argmax(dist))
        if dist[k] < -0.25 * np.sqrt(max(cv2.contourArea(out[k]["poly"]), 1.0)):
            continue
        if conf[j] > best.get((k, part), (-1, None))[0]:
            best[(k, part)] = (conf[j], np.asarray(polys[j], np.float32))
    for (k, part), (_, poly) in best.items():
        out[k]["parts"][part] = poly
    return out


def apply_parts(k, parts):
    """Usa a cabeça/cauda detectadas para decidir qual ponta é o nariz (muito mais confiável que só a forma)."""
    if k is None or not parts:
        return k
    ends = (k["end_pos"], k["end_neg"])
    head_side = 0
    if "head" in parts:
        hc = parts["head"].mean(0)
        head_side = 1 if np.linalg.norm(hc - ends[0]) < np.linalg.norm(hc - ends[1]) else -1
    if "tail" in parts:
        tc = parts["tail"].mean(0)
        t_head_side = -1 if np.linalg.norm(tc - ends[0]) < np.linalg.norm(tc - ends[1]) else 1
        if head_side == 0:
            head_side = t_head_side
        elif t_head_side != head_side:
            return k          # cabeça e cauda discordam: fica só a forma
    if head_side:
        k = dict(k)
        k["tail_side"] = -head_side
        k["side_w"] = 5.0
        k["parts"] = parts
    return k

