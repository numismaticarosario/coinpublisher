"""Quitar fondo de fotos de monedas: recorte circular sobre fondo blanco 1200x1200."""
import cv2
import numpy as np

OUT = 1200      # tamaño final (px)
MARGIN = 0.06   # margen blanco alrededor de la moneda
MAX_SIDE = 2000 # se reduce la foto antes de procesar, por velocidad


def paper_distance(img):
    """Distancia de color de cada píxel al color del papel (muestreado en los bordes)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = img.shape[:2]
    b = max(10, int(min(h, w) * 0.04))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    ref = np.median(border, axis=0)
    return np.linalg.norm(lab - ref, axis=2)


def coin_ellipse(dist):
    h, w = dist.shape
    d8 = np.clip(dist * 3, 0, 255).astype(np.uint8)
    t, fg = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = np.ones((9, 9), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best, best_score = None, 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.05 * h * w or len(c) < 20:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        touches = x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
        hull = cv2.convexHull(c)
        solidity = area / max(cv2.contourArea(hull), 1)
        score = area * solidity * (0.3 if touches else 1.0)
        if score > best_score:
            best, best_score = hull, score
    if best is None:
        return None, t / 3.0
    return cv2.fitEllipse(best), t / 3.0


def refine_edge(img, ell):
    """Ajusta la elipse al borde nítido metal/fondo, ignorando sombras difusas."""
    (cx, cy), (ew, eh), ang = ell
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    h, w = g.shape
    t = np.deg2rad(ang)
    pts = []
    for a in np.linspace(0, 2 * np.pi, 720, endpoint=False):
        # radio de la elipse inicial en esta dirección
        ca, sa = np.cos(a), np.sin(a)
        lx, ly = ca * np.cos(t) + sa * np.sin(t), -ca * np.sin(t) + sa * np.cos(t)
        R = 1.0 / np.sqrt((lx / (ew / 2)) ** 2 + (ly / (eh / 2)) ** 2)
        rs = np.linspace(R * 0.86, R * 1.04, 120)
        xs, ys = cx + rs * ca, cy + rs * sa
        ok = (xs >= 0) & (xs < w - 1) & (ys >= 0) & (ys < h - 1)
        if ok.sum() < 20:
            continue
        xi, yi = xs[ok].astype(int), ys[ok].astype(int)
        radial = np.abs(gx[yi, xi] * ca + gy[yi, xi] * sa)  # gradiente en la dirección del rayo
        m = radial.max()
        if m < 25:
            continue
        idx = np.where(radial > 0.45 * m)[0]
        j = idx[-1]  # el borde nítido más externo
        pts.append((xs[ok][j], ys[ok][j]))
    pts = np.array(pts, np.float32)
    if len(pts) < 50:
        return ell
    cur = cv2.fitEllipse(pts)
    for _ in range(4):
        (qx, qy), (qw, qh), qa = cur
        tt = np.deg2rad(qa)
        dx, dy = pts[:, 0] - qx, pts[:, 1] - qy
        lx = dx * np.cos(tt) + dy * np.sin(tt)
        ly = -dx * np.sin(tt) + dy * np.cos(tt)
        rn = np.sqrt((lx / (qw / 2)) ** 2 + (ly / (qh / 2)) ** 2)
        keep = np.abs(rn - 1) < 0.015
        if keep.sum() < 50:
            break
        cur = cv2.fitEllipse(pts[keep])
        pts = pts[keep] if keep.sum() > 0.7 * len(pts) else pts
    return cur


def face_ellipse(img, ell, ref_lab):
    """Recorta el canto y la sombra: busca hacia adentro dónde empieza la cara de la moneda.
    En monedas con color (cobre, bronce, dorado) usa el tono; en plateadas, el brillo."""
    (cx, cy), (ew, eh), ang = ell
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.linalg.norm(lab[..., 1:] - ref_lab[1:], axis=2)
    Lc = lab[..., 0]
    h, w = Lc.shape
    t = np.deg2rad(ang)
    yy, xx = np.ogrid[:h, :w]
    core = np.zeros((h, w), np.uint8)
    cv2.ellipse(core, ((cx, cy), (ew * 0.7, eh * 0.7), ang), 1, -1)
    face_chroma = np.median(chroma[core > 0])
    colored = face_chroma > 12
    feat = chroma if colored else Lc
    ref = np.percentile(feat[core > 0], 50)
    thr = (0.5 if colored else 0.75) * ref
    pts, shr = [], []
    for a in np.linspace(0, 2 * np.pi, 720, endpoint=False):
        ca, sa = np.cos(a), np.sin(a)
        lx, ly = ca * np.cos(t) + sa * np.sin(t), -ca * np.sin(t) + sa * np.cos(t)
        R = 1.0 / np.sqrt((lx / (ew / 2)) ** 2 + (ly / (eh / 2)) ** 2)
        rs = np.linspace(R * 0.995, R * 0.85, 120)
        xs = np.clip((cx + rs * ca).astype(int), 0, w - 1)
        ys = np.clip((cy + rs * sa).astype(int), 0, h - 1)
        v = feat[ys, xs]
        # primer tramo sostenido (4 muestras) por encima del umbral
        ok = np.convolve((v > thr).astype(int), np.ones(4, int), "valid") == 4
        j = int(np.argmax(ok)) if ok.any() else 0
        pts.append((xs[j], ys[j])); shr.append(1 - rs[j] / rs[0])
    shr = np.array(shr)
    face_ellipse.clean_pts = np.array(pts, np.float32)[shr < 0.006]
    if np.percentile(shr, 90) < 0.01:
        return ell
    P = np.ascontiguousarray(np.array(pts, np.float32))
    cur = cv2.fitEllipse(P)
    for _ in range(6):
        (qx, qy), (qw, qh), qa = cur
        tt = np.deg2rad(qa)
        dx, dy = P[:, 0] - qx, P[:, 1] - qy
        lx = dx * np.cos(tt) + dy * np.sin(tt)
        ly = -dx * np.sin(tt) + dy * np.cos(tt)
        rn = np.sqrt((lx / (qw / 2)) ** 2 + (ly / (qh / 2)) ** 2)
        keep = np.abs(rn - 1) < 0.01
        if keep.sum() < 250:
            break
        cur = cv2.fitEllipse(np.ascontiguousarray(P[keep]))
    return cur

def fit_circle(P):
    x, y = P[:, 0].astype(np.float64), P[:, 1].astype(np.float64)
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    sol, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    cx, cy = sol[0], sol[1]
    return cx, cy, np.sqrt(sol[2] + cx ** 2 + cy ** 2)


def lit_side_circle(P, ell):
    """Círculo ajustado solo con el borde iluminado (robusto, con descarte de outliers)."""
    if P is None or len(P) < 120:
        return None
    (ecx, ecy), _, _ = ell
    ang = np.arctan2(P[:, 1] - ecy, P[:, 0] - ecx)
    cover = len(np.unique(((ang + np.pi) / (2 * np.pi) * 36).astype(int)))  # sectores de 10°
    if cover < 16:  # necesitamos al menos ~160° de arco limpio
        return None
    keep = np.ones(len(P), bool)
    for _ in range(5):
        cx, cy, r = fit_circle(P[keep])
        d = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
        keep = d < max(2.0, r * 0.006)
    return fit_circle(P[keep])



def remove_background(data: bytes):
    """Recibe los bytes de una foto y devuelve (jpeg_bytes, ok). Si no detecta la moneda, ok=False."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, False
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    dist = paper_distance(img)
    ell, thr = coin_ellipse(dist)
    if ell is None:
        return None, False
    ell = refine_edge(img, ell)
    lab0 = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    b0 = max(10, int(min(h, w) * 0.04))
    ref_lab = np.median(np.concatenate([lab0[:b0].reshape(-1, 3), lab0[-b0:].reshape(-1, 3),
                                        lab0[:, -b0:].reshape(-1, 3)]), axis=0)
    face_ellipse.clean_pts = None
    sil = ell
    ell = face_ellipse(img, ell, ref_lab)
    (_, _), (fw, fh), _ = ell
    if abs(fw - fh) / max(fw, fh) < 0.03:  # foto perpendicular: la moneda es un círculo
        c = lit_side_circle(face_ellipse.clean_pts, sil)
        if c is not None:
            ccx, ccy, cr = c
            ell = ((ccx, ccy), (2 * cr, 2 * cr), 0.0)
    (cx, cy), (ew, eh), ang = ell
    ew, eh = ew * 0.995, eh * 0.995

    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, ((cx, cy), (ew, eh), ang), 255, -1, cv2.LINE_AA)

    # agujero central (monedas con agujero): zona del color del papel cerca del centro
    inner = np.zeros((h, w), np.uint8)
    cv2.ellipse(inner, ((cx, cy), (ew * 0.5, eh * 0.5), ang), 255, -1)
    cand = ((dist < thr) & (inner > 0)).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(cand)
    r = min(ew, eh) / 2
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if area > np.pi * (r * 0.05) ** 2 and 0.5 < bw / bh < 2 and area / (bw * bh) > 0.55:
            hole = (lbl == i).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if len(cnts[0]) >= 5:
                (hx, hy), (hw, hh), ha = cv2.fitEllipse(cnts[0])
                cv2.ellipse(mask, ((hx, hy), (hw * 1.08, hh * 1.08), ha), 0, -1, cv2.LINE_AA)

    alpha = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0
    comp = (img * alpha[..., None] + 255 * (1 - alpha[..., None])).astype(np.uint8)

    half = max(ew, eh) / 2 * (1 + MARGIN)
    pad = int(half) + 10
    comp = cv2.copyMakeBorder(comp, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x0, y0 = int(cx - half + pad), int(cy - half + pad)
    side = int(half * 2)
    crop = cv2.resize(comp[y0:y0 + side, x0:x0 + side], (OUT, OUT), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return (buf.tobytes(), True) if ok else (None, False)
