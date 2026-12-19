"""Paints the countryside landscape (hills, meadow, path, cottage, tree trunk)."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_art import (  # noqa: E402
    ASSETS, C, H, ROOT, W, blur, col, composite_rgba, fbm, paint_radial_rgb,
    pil_to_float, rgba8, save_rgb, save_rgba, smoothstep,
)

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------

def ridge_noise(x, seed, scale=1.0):
    """Smooth 1D ridge wobble."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(x, dtype=np.float32)
    total = 0.0
    for i in range(4):
        freq = (0.013, 0.031, 0.071, 0.151)[i] * scale
        amp = (1.0, 0.5, 0.26, 0.12)[i]
        out += np.sin(x * freq + rng.uniform(0, 6.28)) * amp
        total += amp
    return out / total


def ridge_far(x):
    return 474 + 20 * np.sin(x / 330 + 1.2) + 12 * np.sin(x / 160 + 0.3) + 7 * np.sin(x / 73 + 2.1) + 8 * ridge_noise(x, 10, 0.55)


def ridge_mid(x):
    return 513 + 24 * np.sin(x / 410 + 2.3) + 14 * np.sin(x / 190 + 0.6) + 8 * np.sin(x / 86 + 1.2) + 10 * ridge_noise(x, 21, 0.6)


def ridge_hill(x):
    return 553 + 20 * np.sin(x / 480 + 0.2) + 13 * np.sin(x / 230 + 1.7) + 7 * np.sin(x / 104 + 0.4) + 10 * ridge_noise(x, 33, 0.5)


def ridge_ground(x):
    return (604 + 11 * np.sin(x / 440 + 0.4) + 7 * np.sin(x / 190 + 1.1) + 4 * np.sin(x / 82 + 0.7)
            - 17 * np.exp(-((x - 1245) / 310) ** 2) + 8 * ridge_noise(x, 47, 0.5))


def smooth_curve(points, n=260):
    """Catmull-Rom interpolation of an (x, y, ...) polyline."""
    pts = np.asarray(points, dtype=np.float32)
    ext = np.vstack([pts[0] * 2 - pts[1], pts, pts[-1] * 2 - pts[-2]])
    out = []
    segs = len(pts) - 1
    per = max(4, n // segs)
    for i in range(segs):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for j in range(per):
            t = j / per
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1])
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# mountains and rolling hills
# ---------------------------------------------------------------------------

def add_ridge_layer(rgb, alpha, ridge, top_color, mid_color, bottom_color, seed,
                    opacity=0.95, soft=2.4, edge=0.22, washes=None, y_bottom=None):
    r = ridge(XX[0])
    r2 = r[None, :]
    mask = smoothstep(-soft, soft, YY - r2)
    if y_bottom is None:
        y_bottom = r2 + 120.0
    t = np.clip((YY - r2) / np.maximum(1.0, y_bottom - r2), 0.0, 1.0)
    n_big = fbm(H, W, base_y=4, base_x=8, octaves=5, seed=seed) + 0.5
    n_mid = fbm(H, W, base_y=11, base_x=22, octaves=5, seed=seed + 31) + 0.5
    n_fine = fbm(H, W, base_y=36, base_x=76, octaves=4, seed=seed + 57) + 0.5
    top, mid, bottom = col(top_color), col(mid_color), col(bottom_color)
    c = np.zeros((H, W, 3), dtype=np.float32)
    for k in range(3):
        c1 = top[k] + (mid[k] - top[k]) * smoothstep(0.0, 0.55, t)
        c2 = mid[k] + (bottom[k] - mid[k]) * smoothstep(0.5, 1.0, t)
        c[..., k] = np.where(t < 0.55, c1, c2)
    c *= (0.88 + 0.24 * n_big[..., None])
    c += (n_mid[..., None] - 0.5) * 0.055
    c += (n_fine[..., None] - 0.5) * 0.028
    if washes:
        for (cx, cy, rx, ry, color, strength, noise_kind) in washes:
            # apply radial bump to c only where mask is active later
            tmp = c.copy()
            paint_radial_rgb(tmp, cx, cy, rx, ry, color, strength, power=1.6,
                             noise=(n_big if noise_kind == "big" else n_mid))
            c = c + (tmp - c) * mask[..., None]
    # pooled pigment along the ridge edge
    edge_band = np.exp(-((YY - r2) / 3.2) ** 2) * (0.55 + 0.6 * n_fine)
    c = c * (1.0 - edge_band[..., None] * edge) + col((157, 119, 156))[None, None, :] * (edge_band[..., None] * edge)
    rgb[:] = rgb * (1.0 - mask[..., None] * opacity) + c * (mask[..., None] * opacity)
    alpha[:] = np.maximum(alpha, np.clip(mask * opacity, 0, 1))
    return n_big, n_mid, n_fine


# ---------------------------------------------------------------------------
# winding path
# ---------------------------------------------------------------------------

PATH_POINTS = [
    (1045, 1120, 330),
    (1060, 1040, 280),
    (1100, 960, 224),
    (1124, 890, 176),
    (1100, 822, 134),
    (1086, 760, 98),
    (1110, 708, 68),
    (1160, 672, 42),
    (1210, 650, 25),
    (1242, 639, 12),
]


def build_path():
    pts = smooth_curve([(x, y, w) for x, y, w in PATH_POINTS], n=300)
    # smooth widths separately to avoid Catmull overshoot
    base = np.array([(x, y, w) for x, y, w in PATH_POINTS], dtype=np.float32)
    dist = np.concatenate([[0], np.cumsum(np.sqrt(np.diff(base[:, 0]) ** 2 + np.diff(base[:, 1]) ** 2))])
    pts_d = np.concatenate([[0], np.cumsum(np.sqrt(np.diff(pts[:, 0]) ** 2 + np.diff(pts[:, 1]) ** 2))])
    widths = np.interp(pts_d, dist, base[:, 2])
    widths = np.maximum(widths, 4.0)
    left = []
    right = []
    for i in range(len(pts)):
        i0, i1 = max(0, i - 2), min(len(pts) - 1, i + 2)
        tx, ty = pts[i1, 0] - pts[i0, 0], pts[i1, 1] - pts[i0, 1]
        L = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / L, tx / L
        w = widths[i] * 0.5
        left.append((float(pts[i, 0] + nx * w), float(pts[i, 1] + ny * w)))
        right.append((float(pts[i, 0] - nx * w), float(pts[i, 1] - ny * w)))
    poly = left + right[::-1]
    mask_im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask_im).polygon(poly, fill=255)
    mask = np.asarray(mask_im.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
    return pts, widths, poly, mask


def paint_path(rgb, path_mask, path_pts, widths, seed=909):
    n_big = fbm(H, W, base_y=5, base_x=10, octaves=5, seed=seed) + 0.5
    n_mid = fbm(H, W, base_y=14, base_x=28, octaves=4, seed=seed + 13) + 0.5
    n_fine = fbm(H, W, base_y=46, base_x=96, octaves=3, seed=seed + 27) + 0.5
    # colour: warm cream fading to blush-beige at the bottom
    tt = np.clip((YY - 630) / 450.0, 0, 1)
    top = col((253, 235, 216))
    bot = col((238, 205, 190))
    pc = top[None, None, :] * (1 - tt[..., None]) + bot[None, None, :] * tt[..., None]
    pc *= (0.90 + 0.22 * n_big[..., None])
    pc += (n_mid[..., None] - 0.5) * 0.055
    pc += (n_fine[..., None] - 0.5) * 0.03
    # subtle pink/lilac watercolor patches across the path
    patch = smoothstep(0.02, 0.25, fbm(H, W, base_y=6, base_x=11, octaves=4, seed=seed + 88))
    pc = pc * (1 - patch[..., None] * 0.22) + col((240, 192, 196))[None, None, :] * (patch[..., None] * 0.22)
    # darker pooled edges
    inner = np.clip(path_mask - blur(path_mask, 5.0), 0, 1)
    pc = pc * (1 - inner[..., None] * 0.65) + col((198, 154, 159))[None, None, :] * (inner[..., None] * 0.65)
    # soften the farthest end so it melts into the meadow
    fade = 0.68 + 0.32 * smoothstep(632, 690, YY)
    a = (path_mask * fade)[..., None]
    rgb[:] = rgb * (1 - a) + pc * a
    return path_mask


def draw_path_details(layer, path_mask, path_pts, widths, rng):
    """Small stones and soft sweep strokes on the path."""
    d = ImageDraw.Draw(layer, "RGBA")
    # lengthwise soft sweep strokes
    n = len(path_pts)
    for _ in range(150):
        i = rng.randint(5, n - 8)
        x, y = float(path_pts[i, 0]), float(path_pts[i, 1])
        w = float(widths[i])
        off = rng.uniform(-0.36, 0.36) * w
        # tangent
        i0, i1 = max(0, i - 2), min(n - 1, i + 2)
        tx, ty = path_pts[i1, 0] - path_pts[i0, 0], path_pts[i1, 1] - path_pts[i0, 1]
        L = math.hypot(tx, ty) or 1
        nx, ny = -ty / L, tx / L
        x += nx * off
        y += ny * off
        ln = rng.uniform(0.08, 0.28) * w + 6
        shade = rng.choice([(252, 226, 208), (226, 188, 176), (247, 210, 203), (207, 169, 165)])
        a = rng.randint(22, 58)
        d.line([(x - tx / L * ln, y - ty / L * ln), (x + tx / L * ln, y + ty / L * ln)],
               fill=rgba8(shade, a / 255), width=rng.choice([1, 2, 2, 3]))
    # pebbles: more/tighter near foreground, tiny near horizon
    for _ in range(260):
        i = rng.randint(20, n - 4)
        x, y = float(path_pts[i, 0]), float(path_pts[i, 1])
        w = float(widths[i])
        off = rng.uniform(-0.42, 0.42) * w
        i0, i1 = max(0, i - 2), min(n - 1, i + 2)
        tx, ty = path_pts[i1, 0] - path_pts[i0, 0], path_pts[i1, 1] - path_pts[i0, 1]
        L = math.hypot(tx, ty) or 1
        nx, ny = -ty / L, tx / L
        x += nx * off
        y += ny * off
        r = max(1.0, w * rng.uniform(0.012, 0.032)) * rng.uniform(0.7, 1.4)
        shade = rng.choice([(229, 203, 188), (211, 184, 172), (243, 220, 203), (200, 168, 165), (232, 190, 181)])
        d.ellipse([x - r, y - r * 0.55, x + r, y + r * 0.55], fill=rgba8(shade, rng.randint(70, 150) / 255))
        d.ellipse([x - r * 0.75, y - r * 0.5, x + r * 0.2, y - r * 0.05], fill=rgba8((255, 242, 224), rng.randint(35, 85) / 255))


# ---------------------------------------------------------------------------
# meadow ground
# ---------------------------------------------------------------------------

def paint_ground(rgb, alpha, ground_ridge, path_mask, seed=555):
    r = ground_ridge(XX[0])
    r2 = r[None, :]
    mask = smoothstep(-1.8, 1.8, YY - r2)
    depth = np.clip((YY - r2) / np.maximum(1.0, H - r2), 0, 1)
    n_big = fbm(H, W, base_y=4, base_x=9, octaves=5, seed=seed) + 0.5
    n_mid = fbm(H, W, base_y=10, base_x=22, octaves=5, seed=seed + 19) + 0.5
    n_fine = fbm(H, W, base_y=38, base_x=80, octaves=4, seed=seed + 41) + 0.5
    top = col((252, 218, 200))
    mid = col((247, 192, 195))
    bot = col((231, 161, 172))
    c = np.zeros((H, W, 3), dtype=np.float32)
    for k in range(3):
        a1 = top[k] + (mid[k] - top[k]) * smoothstep(0.0, 0.38, depth)
        a2 = mid[k] + (bot[k] - mid[k]) * smoothstep(0.35, 1.0, depth)
        c[..., k] = np.where(depth < 0.38, a1, a2)
    c *= (0.87 + 0.26 * n_big[..., None])
    c += (n_mid[..., None] - 0.5) * 0.06
    c += (n_fine[..., None] - 0.5) * 0.03

    # broad loose washes for colour variation
    washes = [
        (250, 720, 880, 150, (252, 220, 195), 0.30, "big"),
        (1520, 850, 650, 230, (248, 172, 190), 0.30, "big"),
        (700, 990, 700, 240, (242, 151, 176), 0.26, "big"),
        (1550, 700, 520, 120, (255, 228, 201), 0.25, "big"),
        (1250, 760, 380, 150, (250, 196, 190), 0.24, "big"),
        (1700, 990, 400, 220, (199, 174, 204), 0.20, "big"),
        (380, 890, 430, 200, (174, 158, 184), 0.28, "big"),  # cool shadow under the tree
        (1180, 1070, 900, 170, (235, 148, 170), 0.22, "mid"),
    ]
    for (cx, cy, rx, ry, color, strength, nk) in washes:
        tmp = c.copy()
        paint_radial_rgb(tmp, cx, cy, rx, ry, color, strength, power=1.55,
                         noise=(n_big if nk == "big" else n_mid))
        c = c + (tmp - c) * mask[..., None]

    # muted sage/olive drifts (kept as minority accents)
    g1 = smoothstep(0.04, 0.25, fbm(H, W, base_y=5, base_x=14, octaves=5, seed=seed + 77))
    g2 = smoothstep(0.05, 0.28, fbm(H, W, base_y=7, base_x=17, octaves=4, seed=seed + 99))
    gw = (0.42 * np.exp(-((YY - 660) / 95) ** 2) + 0.30 * smoothstep(0.55, 1.0, depth))
    gmask = np.clip((g1 * 0.6 + g2 * 0.5) * gw * 1.4, 0, 0.55)
    sage_col = col((170, 176, 137))
    deep_sage = col((133, 148, 118))
    sage_mix = sage_col[None, None, :] * (1 - n_mid[..., None] * 0.55) + deep_sage[None, None, :] * (n_mid[..., None] * 0.55)
    c = c * (1 - gmask[..., None] * 0.7) + sage_mix * (gmask[..., None] * 0.7)

    # soft pink bands and cream sweeps across the middle distance
    band = smoothstep(0.06, 0.28, fbm(H, W, base_y=7, base_x=8, octaves=4, seed=seed + 131))
    band *= np.exp(-((YY - 760 - 90 * np.sin(XX / 420 + 0.5)) / 105) ** 2)
    c = c * (1 - band[..., None] * 0.34) + col((247, 158, 183))[None, None, :] * (band[..., None] * 0.34)
    cream_band = smoothstep(0.08, 0.3, fbm(H, W, base_y=6, base_x=7, octaves=4, seed=seed + 171))
    cream_band *= np.exp(-((YY - 705 - 30 * np.sin(XX / 300)) / 62) ** 2)
    c = c * (1 - cream_band[..., None] * 0.35) + col((255, 225, 207))[None, None, :] * (cream_band[..., None] * 0.35)

    # sky-reflection light near the horizon edge
    glow = np.exp(-((YY - r2) / 22.0) ** 2) * 0.28
    c = c + (col((255, 226, 194))[None, None, :] - c) * glow[..., None]

    # pigment pooling along top edge of the meadow
    edge = np.exp(-((YY - r2) / 2.6) ** 2) * (0.5 + 0.5 * n_fine)
    c = c * (1 - edge[..., None] * 0.2) + col((206, 146, 172))[None, None, :] * (edge[..., None] * 0.2)

    rgb[:] = rgb * (1 - mask[..., None]) + c * mask[..., None]
    alpha[:] = np.maximum(alpha, mask)
    return mask, depth, n_big, n_mid, n_fine


# ---------------------------------------------------------------------------
# distant trees and bushes
# ---------------------------------------------------------------------------

def draw_distant_tree(layer, x, base_y, s, rng, blossom=True, hue=0):
    """Small soft tree silhouette on an RGBA float layer, in scene coords."""
    d = ImageDraw.Draw(layer, "RGBA")
    trunk_col = (118, 82, 79, 190) if hue == 0 else (104, 86, 89, 180)
    d.polygon([(x - s * 0.10, base_y), (x - s * 0.04, base_y - s * 1.05),
               (x + s * 0.04, base_y - s * 1.05), (x + s * 0.11, base_y)], fill=trunk_col)
    # branches
    for _ in range(4):
        ang = rng.uniform(-0.9, 0.9)
        ln = s * rng.uniform(0.5, 0.95)
        d.line([(x, base_y - s * rng.uniform(0.55, 0.9)), (x + math.sin(ang) * ln, base_y - s * 0.9 - math.cos(ang) * ln * 0.5)],
               fill=trunk_col, width=max(1, int(s * 0.06)))
    if blossom:
        palettes = [
            [(224, 136, 164), (238, 164, 184), (247, 192, 205), (205, 118, 146)],
            [(214, 144, 166), (230, 170, 187), (244, 198, 206)],
            [(190, 148, 178), (214, 170, 192), (236, 194, 205)],
        ]
        pal = palettes[hue % len(palettes)]
    else:
        pal = [(120, 140, 118), (150, 164, 132), (186, 180, 143), (133, 150, 128)]
    cx, cy = x, base_y - s * 1.25
    # soft mass
    for _ in range(18):
        ox = rng.uniform(-0.55, 0.55) * s
        oy = rng.uniform(-0.55, 0.4) * s
        r = rng.uniform(0.2, 0.4) * s
        c = rng.choice(pal)
        d.ellipse([cx + ox - r, cy + oy - r * 0.85, cx + ox + r, cy + oy + r * 0.85],
                  fill=rgba8(c, rng.uniform(0.20, 0.50)))
    # dabs
    for _ in range(55):
        ox = rng.gauss(0, 0.38) * s
        oy = rng.gauss(-0.05, 0.34) * s
        r = rng.uniform(0.025, 0.085) * s
        c = rng.choice(pal)
        d.ellipse([cx + ox - r, cy + oy - r, cx + ox + r, cy + oy + r],
                  fill=rgba8(c, rng.uniform(0.40, 0.85)))


def draw_distant_trees(layer, rng):
    # around the cottage and along the distant ridge
    specs = [
        (812, 596, 58, False, 1), (862, 583, 42, True, 2), (925, 579, 34, False, 0),
        (1485, 598, 48, True, 0), (1540, 603, 60, False, 0), (1590, 592, 42, True, 1),
        (1670, 605, 55, False, 0), (1740, 598, 46, True, 2), (1810, 609, 60, False, 0),
        (1878, 600, 40, True, 0), (1048, 592, 34, True, 1), (1004, 600, 26, False, 0),
        (1460, 590, 24, False, 0), (480, 580, 30, True, 0), (610, 586, 26, False, 0),
        (1415, 626, 36, True, 0),
    ]
    for (x, y, s, blossom, hue) in specs:
        draw_distant_tree(layer, x, y, s, rng, blossom, hue)
    # low bushes at the foot of hills
    for _ in range(36):
        x = rng.uniform(0, W)
        if 1080 < x < 1480:
            continue
        y = rng.uniform(562, 606)
        s = rng.uniform(10, 24)
        c = rng.choice([(144, 154, 127), (171, 164, 141), (194, 146, 164), (160, 153, 147)])
        d = ImageDraw.Draw(layer, "RGBA")
        for _ in range(5):
            ox, oy = rng.uniform(-s, s), rng.uniform(-s * 0.4, s * 0.3)
            r = rng.uniform(0.4, 0.9) * s
            d.ellipse([x + ox - r, y + oy - r * 0.65, x + ox + r, y + oy + r * 0.65], fill=rgba8(c, rng.uniform(0.18, 0.42)))


# ---------------------------------------------------------------------------
# cottage
# ---------------------------------------------------------------------------

def draw_cottage(rgb, alpha, rng):
    ox, oy, ow, oh = 1080, 398, 420, 300
    S = 3
    im = Image.new("RGBA", (ow * S, oh * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im, "RGBA")

    def P(pts):
        return [((x - ox) * S, (y - oy) * S) for x, y in pts]

    def poly(pts, color, a=1.0):
        d.polygon(P(pts), fill=rgba8(color, a))

    def line(pts, color, width=1.0, a=1.0):
        d.line(P(pts), fill=rgba8(color, a), width=max(1, int(round(width * S))), joint="curve")

    def ell(cx, cy, rx, ry, color, a=1.0):
        d.ellipse([((cx - rx) - ox) * S, ((cy - ry) - oy) * S, ((cx + rx) - ox) * S, ((cy + ry) - oy) * S],
                  fill=rgba8(color, a))

    def rect(x0, y0, x1, y1, color, a=1.0):
        d.rectangle([(x0 - ox) * S, (y0 - oy) * S, (x1 - ox) * S, (y1 - oy) * S], fill=rgba8(color, a))

    # --- soft ground shadow
    poly([(1110, 646), (1462, 646), (1488, 656), (1430, 666), (1160, 664), (1088, 656)], (142, 103, 128), 0.24)

    # --- chimney (behind roof)
    rect(1318, 421, 1346, 492, (196, 122, 124), 0.98)
    rect(1318, 421, 1324, 492, (226, 156, 148), 0.85)
    rect(1318, 421, 1346, 429, (150, 96, 104), 0.96)
    rect(1314, 417, 1350, 424, (133, 88, 98), 0.95)
    for yy_ in range(432, 488, 9):
        line([(1321, yy_), (1344, yy_ + 2)], (150, 96, 102), 1.0, 0.30)

    # --- right annex wall
    poly([(1352, 584), (1456, 588), (1460, 646), (1352, 646)], (238, 211, 192), 0.98)
    poly([(1432, 590), (1456, 588), (1460, 646), (1434, 646)], (211, 170, 162), 0.55)

    # --- main gable wall
    poly([(1146, 646), (1144, 551), (1250, 477), (1358, 544), (1362, 646)], (250, 232, 213), 0.99)
    # wall shading on right side and under eaves
    poly([(1300, 522), (1358, 544), (1362, 646), (1306, 646)], (219, 176, 170), 0.34)
    poly([(1144, 551), (1192, 532), (1184, 552), (1150, 566)], (213, 168, 170), 0.30)
    # warm plaster dabs
    for _ in range(34):
        x_, y_ = rng.uniform(1150, 1352), rng.uniform(520, 640)
        rw, rh = rng.uniform(8, 30), rng.uniform(3, 9)
        cc = rng.choice([(255, 242, 222), (239, 211, 195), (246, 221, 202), (228, 190, 180)])
        ell(x_, y_, rw, rh, cc, rng.uniform(0.08, 0.22))

    # --- annex shed roof
    poly([(1346, 553), (1468, 562), (1462, 594), (1354, 588)], (207, 122, 132), 0.98)
    poly([(1346, 553), (1468, 562), (1464, 571), (1350, 561)], (240, 154, 148), 0.82)
    poly([(1458, 563), (1468, 562), (1462, 594), (1452, 590)], (158, 92, 112), 0.50)
    for k in range(9):
        t = k / 8
        x0 = 1354 + (1460 - 1354) * t
        line([(x0, 560 + 10 * t), (x0 + 7, 589 + 5 * t)], (165, 92, 110), 1.1, 0.28)

    # --- main roof, two planes
    poly([(1096, 554), (1250, 447), (1263, 465), (1132, 564), (1110, 566)], (232, 150, 150), 0.985)
    poly([(1250, 447), (1408, 539), (1386, 558), (1263, 465)], (196, 112, 130), 0.985)
    # sunlit ridge highlight
    line([(1102, 551), (1250, 448), (1404, 537)], (255, 204, 174), 2.3, 0.62)
    line([(1252, 450), (1263, 466)], (255, 222, 195), 1.8, 0.6)
    # roof tile rows (following both planes)
    for t in np.linspace(0.12, 0.95, 8):
        # left plane: interpolate from ridge line toward eave
        for u in np.linspace(0.06, 0.94, 11):
            tt = t + rng.uniform(-0.025, 0.025)
            uu = u + rng.uniform(-0.03, 0.03)
            rx_ = 1099 + (1250 - 1099) * uu
            ry_ = 555 + (447 - 555) * uu
            ex_ = 1138 + (1262 - 1138) * uu
            ey_ = 563 + (466 - 563) * uu
            px = rx_ + (ex_ - rx_) * tt
            py = ry_ + (ey_ - ry_) * tt
            cc = rng.choice([(244, 167, 158), (208, 121, 136), (218, 136, 143), (170, 93, 118)])
            ell(px, py, rng.uniform(3.5, 7.0), rng.uniform(1.5, 3.0), cc, rng.uniform(0.14, 0.36))
        for u in np.linspace(0.05, 0.95, 10):
            tt = t + rng.uniform(-0.025, 0.025)
            uu = u + rng.uniform(-0.03, 0.03)
            rx_ = 1252 + (1405 - 1252) * uu
            ry_ = 449 + (538 - 449) * uu
            ex_ = 1264 + (1385 - 1264) * uu
            ey_ = 465 + (557 - 465) * uu
            px = rx_ + (ex_ - rx_) * tt
            py = ry_ + (ey_ - ry_) * tt
            cc = rng.choice([(226, 139, 144), (183, 102, 125), (206, 121, 136), (148, 84, 113)])
            ell(px, py, rng.uniform(3.0, 6.5), rng.uniform(1.4, 2.8), cc, rng.uniform(0.16, 0.36))
    # eave shadow
    line([(1110, 566), (1132, 564), (1263, 465), (1263, 474), (1134, 572), (1108, 572)], (112, 72, 84), 2.2, 0.42)

    # --- gable trim and attic window
    line([(1144, 551), (1250, 477), (1358, 544)], (126, 83, 79), 2.0, 0.52)
    ell(1254, 515, 12.5, 12.5, (108, 70, 68), 0.92)
    ell(1254, 515, 9.2, 9.2, (255, 219, 150), 0.95)
    ell(1251, 512, 4.5, 4.5, (255, 240, 193), 0.75)
    line([(1245, 515), (1263, 515)], (112, 73, 64), 1.5, 0.80)
    line([(1254, 506), (1254, 524)], (112, 73, 64), 1.5, 0.80)

    # --- windows and door helpers
    def window(x0, y0, x1, y1, glow=True):
        rect(x0 - 4, y0 - 4, x1 + 4, y1 + 4, (112, 72, 64), 0.93)
        if glow:
            rect(x0, y0, x1, y1, (255, 219, 151), 0.96)
            rect(x0 + 2, y0 + 2, x1 - 2, y1 - 2, (255, 234, 180), 0.80)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        rect(mx - 1.6, y0, mx + 1.6, y1, (112, 72, 64), 0.90)
        rect(x0, my - 1.6, x1, my + 1.6, (112, 72, 64), 0.90)
        # sill and warm frame
        rect(x0 - 6, y1 + 4, x1 + 6, y1 + 8, (139, 91, 81), 0.93)
        rect(x0 - 5, y0 - 7, x1 + 5, y0 - 4, (150, 99, 86), 0.70)

    window(1174, 569, 1208, 602)
    window(1296, 566, 1332, 600)
    window(1396, 598, 1418, 624)
    # shutters
    poly([(1158, 568), (1171, 568), (1171, 603), (1158, 604)], (204, 128, 145), 0.80)
    poly([(1211, 568), (1224, 568), (1224, 604), (1211, 603)], (204, 128, 145), 0.80)
    for yy_ in range(573, 603, 5):
        line([(1160, yy_), (1169, yy_)], (160, 93, 116), 1.0, 0.55)
        line([(1213, yy_), (1222, yy_)], (160, 93, 116), 1.0, 0.55)

    # --- arched wooden door
    door_cx, door_w, door_top, door_bot = 1258, 46, 574, 646
    # frame
    d.rectangle([(door_cx - door_w / 2 - 5 - ox) * S, (door_top + 11 - oy) * S,
                 (door_cx + door_w / 2 + 5 - ox) * S, (door_bot - oy) * S], fill=rgba8((110, 70, 64), 0.94))
    d.pieslice([(door_cx - door_w / 2 - 5 - ox) * S, (door_top - 5 - oy) * S,
                (door_cx + door_w / 2 + 5 - ox) * S, (door_top + 28 - oy) * S], 180, 360, fill=rgba8((110, 70, 64), 0.94))
    # door panels
    d.rectangle([(door_cx - door_w / 2 - ox) * S, (door_top + 11 - oy) * S,
                 (door_cx + door_w / 2 - ox) * S, (door_bot - 1 - oy) * S], fill=rgba8((150, 95, 71), 0.98))
    d.pieslice([(door_cx - door_w / 2 - ox) * S, (door_top + 3 - oy) * S,
                (door_cx + door_w / 2 - ox) * S, (door_top + 31 - oy) * S], 180, 360, fill=rgba8((150, 95, 71), 0.98))
    # warm glow in the arched top + small window
    d.pieslice([(door_cx - 14 - ox) * S, (door_top + 9 - oy) * S,
                (door_cx + 14 - ox) * S, (door_top + 34 - oy) * S], 180, 360, fill=rgba8((248, 196, 110), 0.85))
    for xx_ in range(int(door_cx - 18), int(door_cx + 20), 9):
        line([(xx_, door_top + 22), (xx_, door_bot - 3)], (104, 64, 55), 1.3, 0.55)
    ell(door_cx + 13, 611, 2.7, 2.7, (238, 190, 112), 0.95)
    # door step
    poly([(door_cx - 34, 646), (door_cx + 34, 646), (door_cx + 40, 658), (door_cx - 40, 658)], (198, 176, 163), 0.95)
    poly([(door_cx - 34, 646), (door_cx + 34, 646), (door_cx + 36, 650), (door_cx - 36, 650)], (235, 211, 191), 0.75)

    # --- stone foundation
    xs = 1144
    while xs < 1460:
        w_ = rng.uniform(16, 32)
        if 1236 < xs + w_ / 2 < 1288:
            xs += w_ * 0.6
            continue
        cy_ = rng.uniform(642, 647)
        cc = rng.choice([(196, 177, 164), (214, 193, 178), (172, 151, 145), (225, 201, 183), (181, 156, 152)])
        ell(xs + w_ / 2, cy_, w_ / 2, rng.uniform(4.5, 7.0), cc, rng.uniform(0.80, 0.97))
        ell(xs + w_ * 0.4, cy_ - 2.0, w_ * 0.25, 2.0, (246, 227, 208), 0.38)
        line([(xs + 1, cy_ + 3.5), (xs + w_ - 1, cy_ + 3.5)], (134, 104, 106), 1.0, 0.35)
        xs += w_ * 0.92

    # --- climbing rose vine around the door
    vine_pts = [(1170, 644), (1164, 616), (1172, 592), (1168, 570), (1182, 551), (1200, 545)]
    line(vine_pts, (104, 120, 92), 2.2, 0.82)
    for _ in range(30):
        t = rng.random()
        i = min(len(vine_pts) - 2, int(t * (len(vine_pts) - 1)))
        u = t * (len(vine_pts) - 1) - i
        x_ = vine_pts[i][0] * (1 - u) + vine_pts[i + 1][0] * u + rng.uniform(-8, 8)
        y_ = vine_pts[i][1] * (1 - u) + vine_pts[i + 1][1] * u + rng.uniform(-6, 6)
        ell(x_, y_, rng.uniform(2.2, 4.2), rng.uniform(1.4, 2.6), rng.choice([(126, 146, 112), (154, 166, 131), (176, 178, 138)]), rng.uniform(0.55, 0.85))
    for _ in range(26):
        x_ = rng.gauss(1176, 15)
        y_ = rng.uniform(560, 632)
        r_ = rng.uniform(2.0, 4.0)
        cc = rng.choice([(238, 138, 164), (247, 177, 194), (224, 118, 148), (252, 208, 216)])
        ell(x_, y_, r_, r_ * 0.85, cc, rng.uniform(0.62, 0.92))
    # window box flowers
    for (wx0, wx1, wy) in [(1176, 1206, 610), (1298, 1330, 608)]:
        rect(wx0 - 3, wy, wx1 + 3, wy + 6, (136, 88, 76), 0.85)
        for _ in range(14):
            x_ = rng.uniform(wx0 - 4, wx1 + 4)
            y_ = wy - rng.uniform(0, 5)
            ell(x_, y_, rng.uniform(2, 3.6), rng.uniform(2, 3.2), rng.choice([(239, 140, 165), (250, 190, 204), (168, 174, 132), (233, 118, 143)]), rng.uniform(0.65, 0.95))

    # --- winding stone path from door
    path_d = [(1258, 646), (1246, 656), (1228, 665), (1218, 674)]
    for i in range(len(path_d) - 1):
        line([path_d[i], path_d[i + 1]], (233, 208, 190), 8.0 - i * 1.5, 0.7)

    # --- painterly outlines and grain
    line([(1146, 550), (1146, 642)], (110, 75, 74), 1.5, 0.35)
    line([(1358, 544), (1360, 642)], (110, 75, 74), 1.5, 0.38)
    line([(1352, 584), (1352, 642)], (120, 82, 80), 1.4, 0.32)
    line([(1456, 588), (1460, 645)], (120, 82, 80), 1.4, 0.32)

    # downsample
    im = im.resize((ow, oh), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)
    # watercolour texture
    n1 = fbm(oh, ow, base_y=5, base_x=8, octaves=5, seed=811)
    n2 = fbm(oh, ow, base_y=24, base_x=36, octaves=4, seed=822)
    rgbc = arr[..., :3] / 255.0
    rgbc = np.clip(rgbc * (0.94 + 0.10 * n1[..., None] + 0.06 * n2[..., None]), 0, 1)
    arr[..., :3] = rgbc * 255.0
    arr[..., 3] = np.clip(arr[..., 3] * (0.93 + 0.10 * n2 + 0.05 * n1), 0, 255)
    # place on full layer
    full = np.zeros((H, W, 4), dtype=np.float32)
    full[oy:oy + oh, ox:ox + ow] = arr
    # composite onto scene
    scene = composite_rgba(rgb, full, 1.0, "normal")
    rgb[:] = scene
    alpha[:] = np.maximum(alpha, full[..., 3] / 255.0)
    # warm window glows
    glows = [(1191, 586, 40, 34, 0.26), (1314, 584, 44, 36, 0.28), (1254, 515, 24, 24, 0.20),
             (1407, 611, 26, 24, 0.16), (1258, 585, 26, 30, 0.20)]
    for (gx, gy, grx, gry, ga) in glows:
        tmp = rgb.copy()
        paint_radial_rgb(tmp, gx, gy, grx, gry, (255, 222, 150), ga, power=1.8, blend="screen")
        # only on opaque cottage/wall pixels so it doesn't wash the sky
        gm = np.zeros((H, W), dtype=np.float32)
        gm[oy:oy + oh, ox:ox + ow] = (arr[..., 3] / 255.0)
        rgb[:] = rgb + (tmp - rgb) * gm[..., None]


# ---------------------------------------------------------------------------
# tree trunk, limbs and twigs (canopy is painted separately)
# ---------------------------------------------------------------------------

MAIN_LIMBS = [
    ([(238, 925), (226, 862), (236, 790), (252, 724), (268, 660)], [94, 80, 66, 52, 40]),
    ([(300, 925), (294, 860), (286, 792), (292, 720), (292, 666)], [66, 56, 46, 36, 27]),
    ([(255, 706), (204, 652), (152, 595), (100, 535), (58, 470), (30, 400), (18, 335)], [40, 33, 27, 21, 16, 11, 6]),
    ([(250, 682), (252, 600), (238, 520), (214, 440), (192, 360), (176, 275), (160, 200)], [36, 29, 23, 18, 13, 9, 5]),
    ([(282, 668), (320, 590), (350, 510), (380, 430), (405, 350), (430, 270), (455, 195)], [38, 31, 25, 19, 14, 10, 5]),
    ([(286, 690), (360, 652), (445, 606), (530, 560), (610, 512), (690, 462), (755, 420)], [34, 28, 22, 17, 13, 9, 5]),
    ([(300, 632), (390, 552), (470, 478), (545, 408), (610, 342), (670, 285), (720, 235)], [32, 26, 20, 15, 11, 8, 4]),
    ([(240, 760), (195, 720), (148, 676), (104, 632), (74, 586)], [27, 21, 16, 11, 6]),
    ([(300, 760), (356, 724), (410, 680), (462, 632), (514, 580)], [25, 19, 14, 9, 5]),
    ([(276, 720), (250, 660), (225, 600), (195, 545), (165, 475)], [20, 16, 12, 9, 5]),
]


def tapered_polygon(pts, widths):
    left, right = [], []
    n = len(pts)
    for i in range(n):
        i0, i1 = max(0, i - 1), min(n - 1, i + 1)
        tx, ty = pts[i1][0] - pts[i0][0], pts[i1][1] - pts[i0][1]
        L = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / L, tx / L
        w = widths[i] * 0.5
        left.append((pts[i][0] + nx * w, pts[i][1] + ny * w))
        right.append((pts[i][0] - nx * w, pts[i][1] - ny * w))
    return left + right[::-1]


def draw_branch_curve(draw, pts, widths, S, ox, oy, color, alpha=1.0):
    sample = smooth_curve(list(zip([p[0] for p in pts], [p[1] for p in pts],
                                   list(np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(widths)), widths)))),
                          n=max(24, len(pts) * 8))
    layer_pts = [((float(x) - ox) * S, (float(y) - oy) * S) for x, y, _ in sample]
    layer_w = [float(w) for _, _, w in sample]

    def tp(points, ws):
        left, right = [], []
        n = len(points)
        for i in range(n):
            i0, i1 = max(0, i - 1), min(n - 1, i + 1)
            tx, ty = points[i1][0] - points[i0][0], points[i1][1] - points[i0][1]
            L = math.hypot(tx, ty) or 1.0
            nx, ny = -ty / L, tx / L
            w = ws[i] * S * 0.5
            left.append((points[i][0] + nx * w, points[i][1] + ny * w))
            right.append((points[i][0] - nx * w, points[i][1] - ny * w))
        return left + right[::-1]

    poly = tp(layer_pts, layer_w)
    draw.polygon(poly, fill=rgba8(color, alpha))
    for i in range(0, len(layer_pts), 4):
        r = layer_w[i] * S * 0.5
        x, y = layer_pts[i]
        draw.ellipse([x - r, y - r, x + r, y + r], fill=rgba8(color, alpha))
    return sample, layer_pts


def make_twigs(rng, canopy_region=(340, 330, 460, 330)):
    """Return list of twig specs: (points, widths, color, depth) and blossom anchor points."""
    twigs = []
    anchors = []
    # secondary branches from each main limb
    for li, (pts, ws) in enumerate(MAIN_LIMBS[2:8]):
        base = smooth_curve([(p[0], p[1], w) for p, w in zip(pts, np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(ws)), ws))], n=60)
        for k in range(7):
            t = rng.uniform(0.28, 0.98)
            idx = min(len(base) - 1, int(t * (len(base) - 1)))
            x0, y0, w0 = float(base[idx, 0]), float(base[idx, 1]), float(base[idx, 2])
            idx2 = min(len(base) - 1, idx + 2)
            tx, ty = float(base[idx2, 0] - base[idx - 2 if idx >= 2 else 0, 0]), float(base[idx2, 1] - base[idx - 2 if idx >= 2 else 0, 1])
            tang = math.atan2(ty, tx)
            side = rng.choice([-1, 1])
            ang = tang + side * rng.uniform(0.45, 1.05)
            # bias upward to fill the canopy
            ang = ang * 0.7 + (-math.pi / 2) * 0.3
            ln = rng.uniform(75, 175)
            pts_t = [(x0, y0)]
            widths_t = [max(2.5, w0 * rng.uniform(0.34, 0.48))]
            x, y = x0, y0
            for s in range(5):
                ang += rng.uniform(-0.24, 0.24) + (-math.pi / 2 - ang) * 0.10
                step = ln / 5
                x += math.cos(ang) * step
                y += math.sin(ang) * step
                pts_t.append((x, y))
                widths_t.append(max(1.2, widths_t[0] * (1 - (s + 1) / 6.0)))
            twigs.append((pts_t, widths_t, 0))
            anchors.append((x, y))
            anchors.append((pts_t[len(pts_t) // 2][0], pts_t[len(pts_t) // 2][1]))
            # fine twiglets
            for q in range(rng.randint(2, 4)):
                j = rng.randint(2, len(pts_t) - 1)
                ax, ay = pts_t[j]
                a2 = ang + rng.uniform(-0.9, 0.9)
                ln2 = rng.uniform(35, 90)
                p2 = [(ax, ay)]
                w2 = [rng.uniform(1.8, 3.4)]
                x2, y2 = ax, ay
                for s in range(4):
                    a2 += rng.uniform(-0.25, 0.25) + (-math.pi / 2 - a2) * 0.12
                    x2 += math.cos(a2) * ln2 / 4
                    y2 += math.sin(a2) * ln2 / 4
                    p2.append((x2, y2))
                    w2.append(max(0.9, w2[0] * (1 - (s + 1) / 5.2)))
                twigs.append((p2, w2, 1))
                anchors.append((x2, y2))
    # random anchors inside canopy ellipse for loose blossom clusters
    cx, cy, rx, ry = canopy_region
    for _ in range(180):
        a = rng.uniform(0, 2 * math.pi)
        rr = math.sqrt(rng.random())
        x = cx + math.cos(a) * rr * rx
        y = cy + math.sin(a) * rr * ry
        anchors.append((x, y))
    return twigs, anchors


def draw_tree_trunk(rgb, alpha, rng):
    ox, oy, ow, oh = 0, 150, 850, 830
    S = 2
    im = Image.new("RGBA", (ow * S, oh * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im, "RGBA")

    # roots
    root_cols = [(104, 70, 62), (118, 80, 68), (92, 61, 57)]
    roots = [
        ([(236, 905), (200, 930), (150, 946), (105, 952)], [58, 38, 24, 9]),
        ([(250, 910), (268, 938), (300, 950), (340, 956)], [52, 34, 20, 7]),
        ([(296, 908), (338, 930), (384, 942), (416, 952)], [46, 28, 16, 6]),
        ([(225, 916), (180, 940), (136, 955), (90, 962)], [30, 18, 10, 4]),
    ]
    for pts, ws in roots:
        pts = [(float(x), float(y)) for x, y in smooth_curve(np.array([(x, y) for x, y in pts]), n=24)]
        ws2 = list(np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(ws)), ws))
        draw_branch_curve(d, pts, ws2, S, ox, oy, root_cols[len(pts) % 3], 0.96)

    # twigs behind main limbs
    twigs, anchors = make_twigs(rng)
    for pts, ws, depth in twigs:
        cc = rng.choice([(98, 65, 59), (112, 74, 64), (87, 58, 56)])
        draw_branch_curve(d, pts, ws, S, ox, oy, cc, 0.92 if depth == 0 else 0.82)

    # main limbs
    for li, (pts, ws) in enumerate(MAIN_LIMBS):
        base_c = [(112, 74, 64), (103, 68, 62), (120, 80, 68)][li % 3]
        sample, lpts = draw_branch_curve(d, pts, ws, S, ox, oy, base_c, 0.99)
        # bark ridges: lighter strokes on the sunlit (right) side and dark cracks
        n = len(sample)
        for k in range(5):
            shift = rng.uniform(0.05, 0.26)
            offs = rng.uniform(0.10, 0.75)
            pts_l = []
            for i in range(2, n - 2, 3):
                x, y, w = float(sample[i, 0]), float(sample[i, 1]), float(sample[i, 2])
                x2, y2 = float(sample[min(n - 1, i + 1), 0]), float(sample[min(n - 1, i + 1), 1])
                tx, ty = x2 - x, y2 - y
                L = math.hypot(tx, ty) or 1
                nx, ny = -ty / L, tx / L
                pts_l.append(((x + nx * w * shift * 0.5 - ox) * S, (y + ny * w * shift * 0.5 - oy) * S))
            if len(pts_l) > 1:
                col_ = rng.choice([(164, 112, 94), (181, 127, 104), (148, 100, 87)])
                d.line(pts_l, fill=rgba8(col_, 0.36), width=max(1, int(w * S * 0.075)))
        for k in range(4):
            offs = rng.uniform(-0.22, 0.22)
            pts_l = []
            for i in range(3, n - 3, 4):
                x, y, w = float(sample[i, 0]), float(sample[i, 1]), float(sample[i, 2])
                x2, y2 = float(sample[min(n - 1, i + 1), 0]), float(sample[min(n - 1, i + 1), 1])
                tx, ty = x2 - x, y2 - y
                L = math.hypot(tx, ty) or 1
                nx, ny = -ty / L, tx / L
                pts_l.append(((x + nx * w * offs - ox) * S, (y + ny * w * offs - oy) * S))
            if len(pts_l) > 1:
                d.line(pts_l, fill=rgba8((70, 45, 43), 0.38), width=max(1, int(1.6 * S * 0.5)))

    # soft irregular bark knots (subtle, no target-like rings)
    for (kx, ky, kr) in [(250, 787, 12), (279, 846, 8), (235, 878, 6)]:
        d.ellipse([((kx - kr) - ox) * S, ((ky - kr * 1.3) - oy) * S, ((kx + kr * 0.6) - ox) * S, ((ky + kr * 0.9) - oy) * S],
                  fill=rgba8((84, 56, 50), 0.42))
        d.ellipse([((kx - kr * 0.45) - ox) * S, ((ky - kr * 0.7) - oy) * S, ((kx + kr * 0.15) - ox) * S, ((ky - kr * 0.1) - oy) * S],
                  fill=rgba8((150, 102, 86), 0.36))
    # a few tiny pink buds on twigs (kept in the canopy zone, away from the trunk)
    upper_anchor = [a for a in anchors if a[1] < 650 and (a[0] > 70 or a[1] < 560)]
    for _ in range(90):
        ax, ay = rng.choice(upper_anchor)
        ax += rng.uniform(-8, 8)
        ay += rng.uniform(-6, 6)
        rr = rng.uniform(1.5, 3.3)
        cc = rng.choice([(238, 145, 172), (226, 120, 152), (250, 194, 208)])
        d.ellipse([(ax - rr - ox) * S, (ay - rr - oy) * S, (ax + rr - ox) * S, (ay + rr - oy) * S], fill=rgba8(cc, rng.uniform(0.55, 0.9)))

    im = im.resize((ow, oh), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(0.85))
    arr = np.asarray(im, dtype=np.float32)
    gy, gx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    ax = gx + ox
    ay = gy + oy
    n1 = fbm(oh, ow, base_y=9, base_x=5, octaves=4, seed=931)
    n2 = fbm(oh, ow, base_y=42, base_x=18, octaves=3, seed=943)
    n3 = fbm(oh, ow, base_y=22, base_x=11, octaves=4, seed=947)
    n4 = fbm(oh, ow, base_y=64, base_x=48, octaves=3, seed=953)
    a = arr[..., 3] / 255.0
    rgb0 = arr[..., :3] / 255.0
    # uneven pigment load: broad washes + paper granulation
    rgb0 = rgb0 * (0.90 + 0.16 * n1 + 0.07 * n2 + 0.06 * (n3 - 0.5))[..., None]
    # warm reflected sunset light from the open right side, cool rose-violet shadow on the left
    warm = col((190, 122, 98))[None, None, :]
    cool = col((84, 55, 70))[None, None, :]
    w_sun = smoothstep(215, 405, ax) * (0.38 + 0.62 * n3) * smoothstep(650, 760, ay) * a
    w_shade = smoothstep(300, 175, ax) * (0.35 + 0.65 * (1.0 - n3)) * smoothstep(640, 760, ay) * a
    rgb0 = rgb0 * (1 - w_sun[..., None] * 0.30) + warm * (w_sun[..., None] * 0.30)
    rgb0 = rgb0 * (1 - w_shade[..., None] * 0.26) + cool * (w_shade[..., None] * 0.26)
    # blossom-coloured light spilling onto the base of the trunk
    spill = np.exp(-(((ax - 262) / 210) ** 2 + ((ay - 930) / 105) ** 2)) * a
    rgb0 = rgb0 * (1 - spill[..., None] * 0.24) + col((205, 138, 148))[None, None, :] * (spill[..., None] * 0.24)
    # broken watercolour edge: slightly ragged, pigment pooling at the border
    edge_grain = np.clip(0.95 + 0.11 * (n2 - 0.5) + 0.10 * (n4 - 0.5) + 0.08 * (n3 - 0.5), 0.78, 1.0)
    arr[..., :3] = np.clip(rgb0 * 255.0, 0, 255)
    arr[..., 3] = np.clip(arr[..., 3] * edge_grain, 0, 255)
    full = np.zeros((H, W, 4), dtype=np.float32)
    full[oy:oy + oh, ox:ox + ow] = arr
    rgb[:] = composite_rgba(rgb, full, 1.0, "normal")
    alpha[:] = np.maximum(alpha, full[..., 3] / 255.0)
    return twigs, anchors


# ---------------------------------------------------------------------------
# blossoms helper (used by meadow and overlays)
# ---------------------------------------------------------------------------

def draw_blossom(d, x, y, r, rng, palette, alpha=0.9, petals=5, center=True):
    a0 = rng.uniform(0, math.tau)
    pr = r * rng.uniform(0.72, 0.95)
    dist = r * rng.uniform(0.46, 0.62)
    for k in range(petals):
        ang = a0 + k * math.tau / petals + rng.uniform(-0.14, 0.14)
        px = x + math.cos(ang) * dist
        py = y + math.sin(ang) * dist
        c = rng.choice(palette)
        pcol = rgba8(c, alpha * rng.uniform(0.72, 1.0))
        d.ellipse([px - pr, py - pr * rng.uniform(0.72, 0.95), px + pr, py + pr * rng.uniform(0.72, 0.95)], fill=pcol)
    if center:
        cr = max(0.9, r * 0.28)
        ccol = rng.choice([(255, 238, 196), (250, 213, 166), (236, 155, 160), (255, 246, 223)])
        d.ellipse([x - cr, y - cr, x + cr, y + cr], fill=rgba8(ccol, min(1.0, alpha + 0.05)))
        # tiny highlight
        hr = max(0.6, cr * 0.42)
        d.ellipse([x - cr * 0.4 - hr, y - cr * 0.4 - hr, x - cr * 0.4 + hr, y - cr * 0.4 + hr], fill=rgba8((255, 249, 228), alpha * 0.8))


# ---------------------------------------------------------------------------
# meadow flowers and grass
# ---------------------------------------------------------------------------

def draw_meadow_details(rgb, alpha, ground_ridge, path_mask, rng, offset=0.0):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")
    r = ground_ridge(XX[0])
    dens = fbm(H, W, base_y=6, base_x=13, octaves=5, seed=1201) + 0.5
    dens2 = fbm(H, W, base_y=9, base_x=17, octaves=4, seed=1213) + 0.5

    def on_path(x, y, margin=0.0):
        return path_mask[min(H - 1, max(0, int(y))), min(W - 31, max(0, int(x)))] > 0.30 + margin

    def in_cottage(x, y):
        return 1090 < x < 1490 and 430 < y < 668

    # --- grass strokes, denser in sage drifts
    grass_cols = [(112, 131, 104), (139, 147, 106), (157, 163, 125), (168, 151, 118), (127, 142, 113), (186, 174, 128)]
    for _ in range(6500):
        x = rng.uniform(0, W)
        y = rng.uniform(606, 1080)
        if on_path(x, y) or in_cottage(x, y):
            continue
        if dens[min(H - 1, int(y)), min(W - 1, int(x))] < rng.uniform(0.10, 0.52):
            continue
        depth_t = (y - 600) / 480.0
        ln = rng.uniform(5, 12) + 24 * depth_t ** 1.5
        lean = rng.uniform(-0.6, 0.6)
        x2 = x + math.sin(lean) * ln
        y2 = y - math.cos(lean) * ln
        xm = (x + x2) / 2 + rng.uniform(-2.5, 2.5) + 3 * depth_t
        ym = (y + y2) / 2
        cc = rng.choice(grass_cols)
        a = rng.uniform(0.22, 0.56) * (0.72 + 0.34 * depth_t)
        wdt = 1 if y < 780 else rng.choice([1, 1, 2])
        d.line([(x, y), (xm, ym), (x2, y2)], fill=rgba8(cc, a), width=wdt, joint="curve")
    # warm dry grass highlights
    for _ in range(1400):
        x = rng.uniform(0, W)
        y = rng.uniform(640, 1080)
        if on_path(x, y) or in_cottage(x, y):
            continue
        depth_t = (y - 600) / 480.0
        ln = rng.uniform(5, 9) + 16 * depth_t ** 1.4
        cc = rng.choice([(214, 170, 120), (205, 145, 137), (229, 186, 141), (233, 174, 166)])
        d.line([(x, y), (x + rng.uniform(-3, 5), y - ln)], fill=rgba8(cc, rng.uniform(0.16, 0.40)), width=1)

    # --- tiny distant stipple flowers near the horizon
    for _ in range(2600):
        x = rng.uniform(0, W)
        y = rng.uniform(608, 735)
        if on_path(x, y) or in_cottage(x, y):
            continue
        if dens2[min(H - 1, int(y)), min(W - 1, int(x))] < 0.38:
            continue
        rr = rng.uniform(0.7, 2.1) * (0.7 + (y - 600) / 300)
        cc = rng.choice([(250, 210, 219), (247, 171, 191), (255, 232, 215), (238, 145, 171), (246, 197, 177), (250, 228, 194)])
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=rgba8(cc, rng.uniform(0.35, 0.8)))

    # --- layered wildflower dabs across the main meadow
    pink_pal = [(240, 135, 164), (247, 168, 187), (250, 192, 207), (226, 115, 148), (252, 214, 224), (236, 152, 177)]
    cream_pal = [(255, 240, 222), (255, 226, 211), (252, 246, 235), (255, 217, 203)]
    peach_pal = [(248, 181, 158), (243, 157, 142), (252, 203, 176), (235, 143, 137)]
    gold_pal = [(248, 215, 164), (241, 198, 142), (252, 228, 184)]
    lilac_pal = [(202, 171, 213), (224, 192, 222), (238, 181, 206)]
    pal_cycle = [pink_pal] * 8 + [cream_pal] * 3 + [peach_pal] * 2 + [gold_pal] * 1 + [lilac_pal] * 1

    # big sweeps of colour: choose points according to band density
    attempts = 0
    placed = 0
    target = 6400
    while placed < target and attempts < 22000:
        attempts += 1
        x = rng.uniform(0, W)
        y = 612 + (rng.random() ** 0.82) * 470
        if y < r[min(W - 1, int(x))] + 3:
            continue
        if on_path(x, y) or in_cottage(x, y):
            continue
        # drift density
        dn = dens[min(H - 1, int(y)), min(W - 1, int(x))] * 0.62 + dens2[min(H - 1, int(y)), min(W - 1, int(x))] * 0.38
        if dn < rng.uniform(0.24, 0.62):
            continue
        t = (y - 600) / 480.0
        base_size = (1.9 + 6.6 * t ** 1.55) * rng.uniform(0.65, 1.28)
        pal = rng.choice(pal_cycle)
        a = rng.uniform(0.55, 0.96)
        # occasional denser cluster around a focal point
        if rng.random() < 0.16:
            for _ in range(rng.randint(3, 8)):
                ox = rng.gauss(0, base_size * 2.4)
                oy = rng.gauss(0, base_size * 1.6)
                xx_, yy_ = x + ox, y + oy
                if xx_ < 1 or xx_ > W - 1 or yy_ < 1 or yy_ > H - 1:
                    continue
                if on_path(xx_, yy_) or in_cottage(xx_, yy_):
                    continue
                rr = base_size * rng.uniform(0.55, 1.0)
                if rr > 4.2:
                    draw_blossom(d, xx_, yy_, rr, rng, pal, a, petals=rng.choice([5, 5, 5, 6]))
                else:
                    cc = rng.choice(pal)
                    d.ellipse([xx_ - rr, yy_ - rr * 0.85, xx_ + rr, yy_ + rr * 0.85], fill=rgba8(cc, a))
                placed += 1
        else:
            if base_size > 4.6:
                draw_blossom(d, x, y, base_size, rng, pal, a, petals=rng.choice([5, 5, 5, 6]))
            else:
                cc = rng.choice(pal)
                d.ellipse([x - base_size, y - base_size * 0.82, x + base_size, y + base_size * 0.82], fill=rgba8(cc, a))
                if base_size > 3.0 and rng.random() < 0.45:
                    d.ellipse([x - base_size * 0.35, y - base_size * 0.45, x + base_size * 0.25, y + base_size * 0.15],
                              fill=rgba8((255, 240, 214), a * 0.72))
            placed += 1

    # --- soft colour wash dabs underpainting the flower drifts
    under = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    du = ImageDraw.Draw(under, "RGBA")
    for _ in range(520):
        x = rng.uniform(0, W)
        y = 625 + rng.random() ** 0.8 * 455
        if on_path(x, y) or in_cottage(x, y):
            continue
        t = (y - 600) / 480.0
        rw = rng.uniform(25, 85) * (0.5 + t)
        rh = rng.uniform(8, 26) * (0.5 + t)
        cc = rng.choice([(247, 173, 191), (243, 150, 174), (255, 219, 204), (250, 196, 202), (250, 208, 176), (203, 177, 208)])
        du.ellipse([x - rw, y - rh, x + rw, y + rh], fill=rgba8(cc, rng.uniform(0.08, 0.22)))
    under = under.filter(ImageFilter.GaussianBlur(6.0))

    # composite under, then details
    for lay, blur_amt in ((under, 0.0), (layer, 0.0)):
        arr = np.asarray(lay, dtype=np.float32)
        # granulate alpha so the marks feel hand painted rather than vector-flat
        n = fbm(H, W, base_y=34, base_x=68, octaves=3, seed=1301) + 0.5
        arr[..., 3] = np.clip(arr[..., 3] * (0.80 + 0.34 * n), 0, 255)
        rgb[:] = composite_rgba(rgb, arr, 1.0, "normal")

    # --- grass and flowers spilling over the path edges
    edge_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    de = ImageDraw.Draw(edge_layer, "RGBA")
    # reuse path mask to find edge pixels by random probing
    ys, xs = np.where((path_mask > 0.15) & (path_mask < 0.72))
    if len(xs):
        idxs = rng.sample(range(len(xs)), min(900, len(xs)))
        for i in idxs:
            x, y = float(xs[i]), float(ys[i])
            if y < 652 or in_cottage(x, y):
                continue
            t = (y - 600) / 480.0
            ln = (5 + 22 * t ** 1.3) * rng.uniform(0.6, 1.2)
            cc = rng.choice(grass_cols)
            de.line([(x, y), (x + rng.uniform(-4, 6), y - ln)], fill=rgba8(cc, rng.uniform(0.35, 0.76)), width=1 if y < 830 else 2)
            if rng.random() < 0.18:
                rr = rng.uniform(1.6, 2.2 + 4.0 * t)
                pal = rng.choice(pal_cycle)
                draw_blossom(de, x + rng.uniform(-6, 6), y - ln * rng.uniform(0.3, 0.9), rr, rng, pal, rng.uniform(0.70, 0.95))
    arr = np.asarray(edge_layer, dtype=np.float32)
    arr[..., 3] = np.clip(arr[..., 3] * (0.82 + 0.3 * (fbm(H, W, base_y=38, base_x=74, octaves=3, seed=1317) + 0.5)), 0, 255)
    rgb[:] = composite_rgba(rgb, arr, 1.0, "normal")

    return layer


# ---------------------------------------------------------------------------
# orchestrator
# ---------------------------------------------------------------------------

def make_landscape():
    rng = random.Random(20261217)
    sky_im = Image.open(ASSETS / "backgrounds" / "sky_base.png").convert("RGB")
    sky = np.asarray(sky_im, dtype=np.float32) / 255.0
    land = sky.copy()
    alpha = np.zeros((H, W), dtype=np.float32)

    # far lilac mountains
    add_ridge_layer(
        land, alpha, ridge_far,
        (203, 170, 203), (218, 180, 201), (233, 190, 195), seed=301,
        opacity=0.92, soft=2.8, edge=0.20,
        washes=[(1360, 520, 560, 80, (250, 207, 185), 0.45, "big"),
                (400, 500, 500, 90, (182, 155, 203), 0.38, "big"),
                (1750, 480, 420, 80, (229, 165, 188), 0.28, "big")],
        y_bottom=580,
    )
    # middle hills
    add_ridge_layer(
        land, alpha, ridge_mid,
        (196, 155, 185), (211, 160, 176), (231, 180, 178), seed=317,
        opacity=0.95, soft=2.2, edge=0.22,
        washes=[(1220, 560, 420, 60, (248, 197, 173), 0.42, "big"),
                (640, 560, 460, 70, (173, 150, 182), 0.36, "big"),
                (1650, 560, 380, 70, (215, 159, 174), 0.32, "big"),
                (980, 580, 260, 46, (175, 169, 151), 0.26, "mid")],
        y_bottom=630,
    )
    # rolling pink/sage hills
    add_ridge_layer(
        land, alpha, ridge_hill,
        (231, 177, 177), (226, 174, 164), (236, 186, 167), seed=337,
        opacity=0.98, soft=1.8, edge=0.24,
        washes=[(1180, 590, 380, 50, (250, 204, 175), 0.44, "big"),
                (1570, 600, 460, 60, (190, 175, 148), 0.32, "big"),
                (260, 586, 460, 62, (195, 154, 176), 0.36, "big"),
                (800, 600, 320, 42, (244, 178, 174), 0.34, "mid"),
                (1840, 610, 260, 60, (162, 162, 138), 0.28, "mid")],
        y_bottom=660,
    )
    # distant trees and bushes on the hills
    far_layer_im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_distant_trees(far_layer_im, rng)
    far_arr = np.asarray(far_layer_im.filter(ImageFilter.GaussianBlur(0.45)), dtype=np.float32)
    # fade distant tree opacity slightly
    far_arr[..., 3] *= 0.93
    land = composite_rgba(land, far_arr, 1.0, "normal")
    alpha = np.maximum(alpha, far_arr[..., 3] / 255.0)

    # main meadow ground
    paint_ground(land, alpha, ridge_ground, np.zeros((H, W), dtype=np.float32))

    # build and paint the path
    path_pts, path_widths, path_poly, path_mask = build_path()
    paint_path(land, path_mask, path_pts, path_widths)
    path_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_path_details(path_layer, path_mask, path_pts, path_widths, rng)
    parr = np.asarray(path_layer.filter(ImageFilter.GaussianBlur(0.35)), dtype=np.float32)
    pn = fbm(H, W, base_y=34, base_x=68, octaves=3, seed=951) + 0.5
    parr[..., 3] = np.clip(parr[..., 3] * path_mask * (0.82 + 0.3 * pn), 0, 255)
    land = composite_rgba(land, parr, 1.0, "normal")

    # cottage
    draw_cottage(land, alpha, rng)

    # meadow flowers, grass and spill
    draw_meadow_details(land, alpha, ridge_ground, path_mask, rng)

    # tree trunk and twigs sit in front of the meadow
    twigs, anchors = draw_tree_trunk(land, alpha, rng)

    # subtle light rays from sun direction across the meadow
    for (cx, cy, rx, ry, cc, ga) in [(1450, 700, 520, 180, (255, 220, 190), 0.18),
                                     (760, 820, 520, 230, (255, 186, 198), 0.12),
                                     (1600, 920, 440, 220, (255, 178, 192), 0.10)]:
        tmp = land.copy()
        paint_radial_rgb(tmp, cx, cy, rx, ry, cc, ga, power=1.8, blend="screen")
        gm = alpha[..., None]
        land[:] = land + (tmp - land) * gm

    # final paper grain / colour harmony
    n_big = fbm(H, W, base_y=4, base_x=7, octaves=4, seed=1701)
    n_fine = fbm(H, W, base_y=90, base_x=160, octaves=3, seed=1711)
    land = land * (0.985 + 0.03 * n_big[..., None])
    land = land + (n_fine[..., None] * 0.012)
    land = np.clip(land, 0, 1)

    out = np.zeros((H, W, 4), dtype=np.float32)
    out[..., :3] = land * 255.0
    out[..., 3] = np.clip(alpha, 0, 1) * 255.0
    save_rgba(out, ASSETS / "backgrounds" / "landscape_base.png")

    # quick preview over sky for inspection
    prev = composite_rgba(sky, out, 1.0, "normal")
    save_rgb(prev, ASSETS / "backgrounds" / "_preview_landscape.jpg")
    return twigs, anchors


if __name__ == "__main__":
    make_landscape()
    print("landscape done")
