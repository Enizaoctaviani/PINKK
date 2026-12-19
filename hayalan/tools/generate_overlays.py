"""Paints animated overlay layers, particle sprites and paper grain."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_art import (  # noqa: E402
    ASSETS, C, H, ROOT, W, blur, col, composite_rgba, fbm, paint_radial_rgba,
    rgba8, save_rgb, save_rgba, smoothstep, stamp_ellipse_rgba,
)

CANOPY_LOBES = [
    (305, 335, 400, 270),
    (555, 290, 250, 195),
    (625, 450, 200, 165),
    (110, 480, 225, 185),
    (175, 190, 250, 185),
    (400, 185, 225, 165),
    (735, 350, 125, 115),
    (-25, 360, 155, 185),
]


def canopy_val(x, y):
    vals = []
    for cx, cy, rx, ry in CANOPY_LOBES:
        vals.append(1.0 - ((x - cx) / rx) ** 2 - ((y - cy) / ry) ** 2)
    return max(vals)


# ---------------------------------------------------------------------------
# cherry blossom canopy layers
# ---------------------------------------------------------------------------

PALETTES = {
    "back": {
        "petals": [(203, 104, 139), (217, 116, 149), (190, 96, 132), (226, 128, 158), (209, 117, 154),
                   (184, 109, 148), (232, 139, 168), (199, 110, 143)],
        "wash": [(168, 91, 128), (186, 104, 138), (198, 110, 145), (160, 98, 139)],
        "centers": [(248, 203, 170), (236, 146, 158), (250, 220, 189)],
    },
    "mid": {
        "petals": [(235, 118, 157), (241, 136, 168), (247, 165, 187), (228, 109, 149), (244, 176, 194),
                   (239, 128, 163), (251, 182, 199), (230, 123, 160)],
        "wash": [(218, 108, 146), (239, 139, 170), (246, 160, 184), (205, 105, 143)],
        "centers": [(255, 230, 190), (250, 208, 162), (247, 180, 168), (255, 242, 213)],
    },
    "front": {
        "petals": [(248, 152, 180), (251, 176, 196), (253, 197, 211), (245, 135, 168), (255, 215, 225),
                   (250, 186, 201), (252, 203, 211), (250, 164, 185), (253, 223, 219)],
        "wash": [(247, 162, 185), (252, 190, 205), (241, 143, 173)],
        "centers": [(255, 238, 197), (253, 219, 166), (255, 244, 222), (245, 164, 165)],
    },
}

LEAVES = [(127, 146, 114), (154, 165, 130), (177, 178, 138), (111, 133, 108), (194, 185, 148)]


def stamp_blossom(layer, x, y, r, pal, rng, alpha=0.9, grain=None, detailed=False):
    npet = rng.choice([5, 5, 5, 5, 6]) if r > 9 else 5
    a0 = rng.uniform(0, math.tau)
    dist = r * rng.uniform(0.40, 0.50)
    for k in range(npet):
        ang = a0 + k * math.tau / npet + rng.uniform(-0.18, 0.18)
        px = x + math.cos(ang) * dist
        py = y + math.sin(ang) * dist
        pr = r * rng.uniform(0.58, 0.82)
        cc = rng.choice(pal["petals"])
        # gently vary tint per petal
        tint = rng.uniform(-0.045, 0.05)
        cc2 = tuple(int(max(0, min(255, c + tint * 255 * (1.0 if i % 2 == 0 else 0.3)))) for i, c in enumerate(cc))
        stamp_ellipse_rgba(layer, px, py, pr, pr * rng.uniform(0.62, 0.90), cc2,
                           alpha * rng.uniform(0.70, 1.0), angle=ang, soft=0.34, grain=grain)
        if detailed and r > 13 and rng.random() < 0.30:
            stamp_ellipse_rgba(layer, px + math.cos(ang) * pr * 0.22, py + math.sin(ang) * pr * 0.22,
                               pr * 0.42, pr * 0.26, (255, 226, 230), alpha * rng.uniform(0.10, 0.20),
                               angle=ang, soft=0.85, grain=grain)
    cr = max(0.9, r * rng.uniform(0.15, 0.22))
    ccol = rng.choice(pal["centers"])
    stamp_ellipse_rgba(layer, x, y, cr, cr * 0.9, ccol, min(1.0, alpha + 0.03), soft=0.5, grain=grain)
    if r > 11 and rng.random() < 0.55:
        stamp_ellipse_rgba(layer, x - cr * 0.22, y - cr * 0.22, cr * 0.40, cr * 0.35,
                           (255, 246, 220), alpha * 0.65, soft=0.75)


def stamp_leaf(layer, x, y, r, rng, alpha=0.6, grain=None):
    cc = rng.choice(LEAVES)
    stamp_ellipse_rgba(layer, x, y, r * rng.uniform(0.45, 0.7), r * rng.uniform(0.16, 0.28), cc,
                       alpha * rng.uniform(0.55, 1.0), angle=rng.uniform(0, math.tau), soft=0.45, grain=grain)


def make_canopy_layer(name, seed, clusters, per_cluster, size_range, wash_alpha, blossom_alpha,
                      layer_mask=None, leaves=0, detailed=False, open_bias=0.0):
    rng = random.Random(seed)
    X0, Y0, CW, CH = 0, 10, 920, 860
    layer = np.zeros((CH, CW, 4), dtype=np.float32)
    pal = PALETTES[name]
    n_edge = fbm(CH, CW, base_y=6, base_x=7, octaves=5, persistence=0.58, seed=seed + 3) + 0.5
    n_mid = fbm(CH, CW, base_y=13, base_x=15, octaves=4, seed=seed + 11) + 0.5
    n_fine = fbm(CH, CW, base_y=54, base_x=62, octaves=3, seed=seed + 19) + 0.5

    centers = []
    tries = 0
    while len(centers) < clusters and tries < clusters * 120:
        tries += 1
        x = rng.uniform(-55, 880)
        y = rng.uniform(25, 720)
        ix = int(max(0, min(CW - 1, x)))
        iy = int(max(0, min(CH - 1, y - Y0)))
        cv = canopy_val(x, y)
        # ragged, organic silhouette
        cv += (n_edge[iy, ix] - 0.5) * 0.72 + (n_mid[iy, ix] - 0.5) * 0.30
        if layer_mask == "back":
            cv += 0.06
        elif layer_mask == "front":
            cv -= 0.06 + open_bias * (n_fine[iy, ix] - 0.45)
        if cv < 0.04:
            continue
        prob = min(1.0, 0.22 + cv * 0.82)
        if rng.random() > prob:
            continue
        centers.append((x, y, cv))

    # soft watercolor mass first
    for (x, y, cv) in centers:
        rad = rng.uniform(24, 58) * (0.85 + 0.25 * cv)
        rx = rad * rng.uniform(1.0, 1.55)
        ry = rad * rng.uniform(0.65, 1.0)
        wc = rng.choice(pal["wash"])
        paint_radial_rgba(layer, x - X0, y - Y0, rx, ry, wc, rng.uniform(*wash_alpha), power=1.6,
                          noise=n_mid)

    # blossoms
    for (x, y, cv) in centers:
        spread = rng.uniform(20, 46) * (0.8 + 0.35 * cv)
        n = rng.randint(per_cluster[0], per_cluster[1])
        # slightly bigger blossoms toward the outer edge / lower side of the canopy
        edge_boost = max(0.0, 0.55 - cv) * 0.65
        if name == "front":
            edge_boost += 0.25
        for _ in range(n):
            ang = rng.uniform(0, math.tau)
            rr = abs(rng.gauss(0, 0.52))
            bx = x + math.cos(ang) * spread * rr * 1.1
            by = y + math.sin(ang) * spread * rr * 0.82
            if bx < -50 or bx > 900 or by < 15 or by > 748:
                continue
            r = rng.uniform(size_range[0], size_range[1]) * (1.0 + edge_boost)
            r *= rng.uniform(0.82, 1.18)
            stamp_blossom(layer, bx - X0, by - Y0, r, pal, rng, blossom_alpha, grain=n_fine, detailed=detailed)
        # loose petals / buds floating near clusters
        for _ in range(rng.randint(1, 4)):
            ang = rng.uniform(0, math.tau)
            rr = rng.uniform(0.7, 1.8) * spread
            bx = x + math.cos(ang) * rr
            by = y + math.sin(ang) * rr * 0.8
            if not (-40 < bx < 900 and 15 < by < 748):
                continue
            pr = rng.uniform(size_range[0] * 0.55, size_range[0] * 0.9)
            stamp_ellipse_rgba(layer, bx - X0, by - Y0, pr, pr * rng.uniform(0.45, 0.7),
                               rng.choice(pal["petals"]), rng.uniform(0.55, 0.9),
                               angle=rng.uniform(0, math.pi), soft=0.5, grain=n_fine)

    # sage leaves tucked in, mainly in the front layer
    if leaves:
        for _ in range(leaves):
            x = rng.uniform(-20, 860)
            y = rng.uniform(80, 690)
            cv = canopy_val(x, y) + (n_edge[int(max(0, min(CH - 1, y - Y0))), int(max(0, min(CW - 1, x)))] - 0.5) * 0.55
            if cv < 0.16 or rng.random() < 0.25:
                continue
            # small sprays of 2-4 leaves
            n = rng.randint(2, 4)
            a0 = rng.uniform(0, math.tau)
            for k in range(n):
                a = a0 + rng.uniform(-0.6, 0.6)
                rr = rng.uniform(4, 5.5) * rng.uniform(2.0, 3.4)
                stamp_leaf(layer, x + math.cos(a) * rr - X0, y + math.sin(a) * rr * 0.7 - Y0, rr, rng,
                           alpha=0.6, grain=n_fine)

    # subtle watercolor granulation across the layer
    layer[..., 3] = np.clip(layer[..., 3] * (0.93 + 0.14 * n_fine), 0, 1)
    layer[..., :3] = np.clip(layer[..., :3] * (0.96 + 0.09 * n_mid[..., None]), 0, 1)

    out = np.zeros((CH, CW, 4), dtype=np.float32)
    out[..., :3] = layer[..., :3] * 255.0
    out[..., 3] = np.clip(layer[..., 3], 0, 1) * 255.0
    save_rgba(out, ASSETS / "trees" / f"canopy_{name}.png")
    return out, len(centers)


def make_canopy():
    specs = [
        ("back", 3101, 100, (20, 33), (6.0, 11.5), (0.10, 0.20), 0.82, "back", 10, False, 0.0),
        ("mid", 3202, 118, (18, 29), (6.8, 13.0), (0.08, 0.16), 0.88, "mid", 16, False, 0.02),
        ("front", 3303, 88, (12, 22), (8.0, 15.5), (0.05, 0.11), 0.93, "front", 30, True, 0.05),
    ]
    for (name, seed, clusters, per, srange, wash, balpha, mask, leaves, detailed, open_bias) in specs:
        layer, nc = make_canopy_layer(name, seed, clusters, per, srange, wash, balpha,
                                      layer_mask=mask, leaves=leaves, detailed=detailed, open_bias=open_bias)
        print("canopy", name, "clusters", nc, "alpha cover", float(layer[..., 3].mean() / 255.0))



# ---------------------------------------------------------------------------
# foreground flower clusters (overlay layers)
# ---------------------------------------------------------------------------

PINK_FLOWERS = [
    [(240, 128, 158), (247, 160, 181), (250, 186, 201), (228, 112, 144), (252, 207, 218)],
    [(248, 150, 170), (252, 180, 193), (240, 133, 158), (255, 210, 213)],
    [(228, 116, 145), (243, 143, 168), (250, 177, 193), (214, 100, 134)],
]
CORAL_FLOWERS = [
    [(244, 150, 148), (250, 178, 166), (236, 127, 134), (252, 201, 185)],
    [(249, 168, 152), (252, 190, 171), (240, 140, 138), (246, 204, 184)],
]
CREAM_FLOWERS = [
    [(255, 243, 226), (255, 231, 213), (253, 249, 238), (248, 215, 204)],
    [(255, 225, 216), (255, 211, 203), (255, 238, 224)],
]
LEAF_COLS = [(104, 128, 99), (126, 143, 105), (150, 157, 113), (170, 170, 124), (94, 118, 98), (158, 143, 103)]
STEM_COLS = [(100, 123, 96), (117, 134, 102), (135, 145, 106), (145, 125, 102), (90, 113, 95)]


def fg_curve(base, tip, bend, n=26):
    bx, by = base
    tx, ty = tip
    mx, my = (bx + tx) / 2 + bend, (by + ty) / 2
    pts = []
    for i in range(n + 1):
        t = i / n
        x = (1 - t) ** 2 * bx + 2 * (1 - t) * t * mx + t * t * tx
        y = (1 - t) ** 2 * by + 2 * (1 - t) * t * my + t * t * ty
        pts.append((x, y))
    return pts


def stamp_curve(layer, pts, w0, w1, color, alpha, grain, x0, y0, rng, w_power=0.9):
    n = len(pts)
    for i in range(n):
        t = i / max(1, n - 1)
        w = (w0 * (1 - t) ** w_power + w1 * t ** w_power)
        if i < n - 1:
            dx, dy = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
        else:
            dx, dy = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
        ln = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        rx = max(w * 0.55, ln * 0.72)
        ry = max(w * 0.5, 0.6)
        a = alpha * (0.68 + 0.32 * math.sin(math.pi * min(1.0, t * 0.92 + 0.06)))
        stamp_ellipse_rgba(layer, pts[i][0] - x0, pts[i][1] - y0, rx, ry, color, a, angle=ang,
                           soft=0.42, grain=grain)


def stamp_fg_leaf(layer, x, y, length, width, angle, color, alpha, grain, x0, y0, rng):
    cx = x + math.cos(angle) * length * 0.5
    cy = y + math.sin(angle) * length * 0.5
    stamp_ellipse_rgba(layer, cx - x0, cy - y0, length * 0.5, width * 0.5, color, alpha, angle=angle,
                       soft=0.36, grain=grain)
    # vein + highlight
    hc = tuple(min(255, int(c * 1.22 + 12)) for c in color)
    stamp_ellipse_rgba(layer, cx - x0, cy - y0, length * 0.38, width * 0.13, hc, alpha * 0.45,
                       angle=angle, soft=0.7, grain=grain)
    dc = tuple(int(c * 0.76) for c in color)
    stamp_ellipse_rgba(layer, cx - x0, cy - y0, length * 0.40, max(0.7, width * 0.06), dc, alpha * 0.45,
                       angle=angle, soft=0.7, grain=grain)


def draw_cosmos(layer, x, y, r, pal, rng, grain, x0, y0, alpha=0.95):
    n = rng.choice([7, 8, 8])
    a0 = rng.uniform(0, math.tau)
    for k in range(n):
        ang = a0 + k * math.tau / n + rng.uniform(-0.10, 0.10)
        dist = r * rng.uniform(0.42, 0.48)
        px, py = x + math.cos(ang) * dist, y + math.sin(ang) * dist
        prx, pry = r * rng.uniform(0.54, 0.63), r * rng.uniform(0.23, 0.31)
        cc = rng.choice(pal)
        stamp_ellipse_rgba(layer, px - x0, py - y0, prx, pry, cc, alpha * rng.uniform(0.82, 0.97), angle=ang,
                           soft=0.38, grain=grain)
        # darker pigment at the petal base
        dark = tuple(int(c * 0.84) for c in cc)
        stamp_ellipse_rgba(layer, x + math.cos(ang) * dist * 0.72 - x0, y + math.sin(ang) * dist * 0.72 - y0,
                           prx * 0.55, pry * 0.74, dark, alpha * 0.25, angle=ang, soft=0.7, grain=grain)
        # light tip
        lite = (255, 224, 228) if cc[0] > 235 else (255, 210, 210)
        stamp_ellipse_rgba(layer, x + math.cos(ang) * (dist + prx * 0.45) - x0, y + math.sin(ang) * (dist + prx * 0.45) - y0,
                           prx * 0.38, pry * 0.55, lite, alpha * rng.uniform(0.13, 0.28), angle=ang, soft=0.85, grain=grain)
    cr = r * rng.uniform(0.21, 0.27)
    stamp_ellipse_rgba(layer, x - x0, y - y0, cr, cr, (247, 202, 117), alpha, soft=0.4, grain=grain)
    stamp_ellipse_rgba(layer, x - cr * 0.22 - x0, y - cr * 0.22 - y0, cr * 0.55, cr * 0.55, (255, 228, 160), alpha * 0.85, soft=0.6, grain=grain)
    for _ in range(rng.randint(6, 11)):
        aa = rng.uniform(0, math.tau)
        rr = rng.uniform(0.2, 0.95) * cr
        dc = rng.choice([(190, 122, 79), (216, 152, 86), (255, 238, 182)])
        stamp_ellipse_rgba(layer, x + math.cos(aa) * rr - x0, y + math.sin(aa) * rr - y0, 1.1, 1.1, dc, alpha * 0.9, soft=0.55, grain=grain)


def draw_poppy(layer, x, y, r, pal, rng, grain, x0, y0, alpha=0.95):
    a0 = rng.uniform(0, math.tau)
    n = rng.choice([4, 5, 5])
    for layer_i in range(2):
        for k in range(n):
            ang = a0 + k * math.tau / n + rng.uniform(-0.22, 0.22)
            dist = r * (0.30 + 0.08 * layer_i)
            px, py = x + math.cos(ang) * dist, y + math.sin(ang) * dist
            prx, pry = r * rng.uniform(0.56, 0.74) * (1.0 - 0.08 * layer_i), r * rng.uniform(0.45, 0.60)
            cc = rng.choice(pal)
            if layer_i == 1:
                cc = tuple(min(255, int(c * 1.06 + 8)) for c in cc)
            stamp_ellipse_rgba(layer, px - x0, py - y0, prx, pry, cc, alpha * rng.uniform(0.72, 0.93),
                               angle=ang + rng.uniform(-0.3, 0.3), soft=0.42, grain=grain)
            # ruffled light edge
            lite = (255, 218, 210) if cc[0] > 230 else (255, 196, 206)
            stamp_ellipse_rgba(layer, px + math.cos(ang) * prx * 0.35 - x0, py + math.sin(ang) * prx * 0.35 - y0,
                               prx * 0.5, pry * 0.35, lite, alpha * rng.uniform(0.12, 0.24),
                               angle=ang, soft=0.85, grain=grain)
    cr = r * rng.uniform(0.22, 0.29)
    stamp_ellipse_rgba(layer, x - x0, y - y0, cr, cr * 0.9, (136, 82, 84), alpha * 0.92, soft=0.45, grain=grain)
    stamp_ellipse_rgba(layer, x - cr * 0.18 - x0, y - cr * 0.18 - y0, cr * 0.55, cr * 0.5, (92, 69, 70), alpha * 0.88, soft=0.55, grain=grain)
    for _ in range(rng.randint(7, 12)):
        aa = rng.uniform(0, math.tau)
        rr = rng.uniform(0.7, 1.25) * cr
        stamp_ellipse_rgba(layer, x + math.cos(aa) * rr - x0, y + math.sin(aa) * rr - y0, 1.15, 1.15,
                           rng.choice([(248, 214, 150), (255, 235, 190), (215, 155, 104)]), alpha * 0.85, soft=0.55, grain=grain)


def draw_daisy(layer, x, y, r, pal, rng, grain, x0, y0, alpha=0.95):
    n = rng.randint(10, 13)
    a0 = rng.uniform(0, math.tau)
    for k in range(n):
        ang = a0 + k * math.tau / n + rng.uniform(-0.08, 0.08)
        dist = r * rng.uniform(0.42, 0.5)
        px, py = x + math.cos(ang) * dist, y + math.sin(ang) * dist
        cc = rng.choice(pal)
        stamp_ellipse_rgba(layer, px - x0, py - y0, r * rng.uniform(0.42, 0.52), r * rng.uniform(0.12, 0.17),
                           cc, alpha * rng.uniform(0.8, 0.98), angle=ang, soft=0.4, grain=grain)
        stamp_ellipse_rgba(layer, px + math.cos(ang) * r * 0.08 - x0, py + math.sin(ang) * r * 0.08 - y0,
                           r * 0.20, r * 0.06, (232, 188, 174) if cc[0] > 250 else (255, 255, 255), alpha * 0.25,
                           angle=ang, soft=0.8, grain=grain)
    cr = r * rng.uniform(0.25, 0.32)
    stamp_ellipse_rgba(layer, x - x0, y - y0, cr, cr, (243, 195, 106), alpha, soft=0.4, grain=grain)
    stamp_ellipse_rgba(layer, x - cr * 0.24 - x0, y - cr * 0.24 - y0, cr * 0.55, cr * 0.55, (255, 229, 158), alpha * 0.88, soft=0.6, grain=grain)
    for _ in range(6):
        aa = rng.uniform(0, math.tau)
        rr = rng.uniform(0.2, 0.9) * cr
        stamp_ellipse_rgba(layer, x + math.cos(aa) * rr - x0, y + math.sin(aa) * rr - y0, 1.0, 1.0,
                           (196, 140, 82), alpha * 0.8, soft=0.6, grain=grain)


def draw_rose(layer, x, y, r, pal, rng, grain, x0, y0, alpha=0.95):
    for layer_i in range(3):
        n = 5 if layer_i < 2 else 4
        a0 = rng.uniform(0, math.tau) + layer_i * 0.5
        rr = r * (1.0 - 0.20 * layer_i)
        for k in range(n):
            ang = a0 + k * math.tau / n + rng.uniform(-0.23, 0.23)
            dist = rr * (0.28 + 0.10 * layer_i)
            cc = rng.choice(pal)
            cc = tuple(min(255, int(c * (1.0 + 0.06 * layer_i) + 4 * layer_i)) for c in cc)
            stamp_ellipse_rgba(layer, x + math.cos(ang) * dist - x0, y + math.sin(ang) * dist - y0,
                               rr * 0.55, rr * rng.uniform(0.42, 0.55), cc, alpha * rng.uniform(0.75, 0.95),
                               angle=ang + 0.4, soft=0.42, grain=grain)
    stamp_ellipse_rgba(layer, x - x0, y - y0, r * 0.22, r * 0.2, (216, 100, 133), alpha * 0.9, angle=rng.uniform(0, 3), soft=0.5, grain=grain)
    stamp_ellipse_rgba(layer, x - x0, y - y0, r * 0.10, r * 0.09, (166, 75, 107), alpha * 0.8, soft=0.6, grain=grain)


def draw_small_flora(layer, x, y, r, pal, rng, grain, x0, y0, alpha=0.9):
    a0 = rng.uniform(0, math.tau)
    n = 5
    for k in range(n):
        ang = a0 + k * math.tau / n + rng.uniform(-0.18, 0.18)
        cc = rng.choice(pal)
        stamp_ellipse_rgba(layer, x + math.cos(ang) * r * 0.45 - x0, y + math.sin(ang) * r * 0.45 - y0,
                           r * 0.58, r * 0.42, cc, alpha * rng.uniform(0.8, 1.0), angle=ang, soft=0.4, grain=grain)
    stamp_ellipse_rgba(layer, x - x0, y - y0, max(1.0, r * 0.24), max(1.0, r * 0.22),
                       rng.choice([(250, 210, 128), (255, 235, 180), (228, 137, 142)]), alpha, soft=0.5, grain=grain)


def make_foreground(side):
    if side == "left":
        X0, Y0, CW, CH = 0, 650, 790, 430
        seed = 5101
        region = (20, 700)
        height_scale = 1.0
    else:
        X0, Y0, CW, CH = 1180, 690, 740, 390
        seed = 5202
        region = (1210, 1915)
        height_scale = 0.88
    rng = random.Random(seed)
    layer = np.zeros((CH, CW, 4), dtype=np.float32)
    grain = fbm(CH, CW, base_y=44, base_x=80, octaves=3, persistence=0.55, seed=seed + 7) + 0.5
    grain2 = fbm(CH, CW, base_y=13, base_x=24, octaves=4, persistence=0.55, seed=seed + 13) + 0.5

    def X(x):
        return x - X0

    def Y(y):
        return y - Y0

    # ------------------------------------------------------------------
    # 1. tall back grasses and reeds
    # ------------------------------------------------------------------
    for _ in range(64):
        bx = rng.uniform(region[0], region[1])
        # left side taller toward the outer corner
        if side == "left":
            tall = 1.0 - 0.35 * abs((bx - 40) / 700)
        else:
            tall = 1.0 - 0.35 * abs((1920 - bx) / 700)
        height = rng.uniform(130, 345) * height_scale * max(0.55, tall)
        tipx = bx + rng.uniform(-70, 115) * (1 if side == "left" else -1)
        tipy = 1090 - height
        bend = rng.uniform(-35, 50) * (1 if side == "left" else -1)
        pts = fg_curve((bx, 1095), (tipx, tipy), bend, 22)
        cc = rng.choice([(116, 137, 104), (142, 151, 112), (165, 166, 123), (153, 140, 104), (183, 167, 124), (190, 145, 150)])
        stamp_curve(layer, pts, rng.uniform(2.3, 4.2), 0.7, cc, rng.uniform(0.42, 0.72), grain, X0, Y0, rng)
        # occasional feathery seed head
        if rng.random() < 0.30:
            for _ in range(rng.randint(4, 9)):
                t = rng.uniform(0.86, 1.0)
                ix = min(len(pts) - 1, int(t * (len(pts) - 1)))
                px, py = pts[ix]
                stamp_ellipse_rgba(layer, px - X0 + rng.uniform(-5, 5), py - Y0 + rng.uniform(-5, 5),
                                   rng.uniform(2.2, 4.2), rng.uniform(1.3, 2.2),
                                   rng.choice([(244, 204, 184), (238, 176, 183), (232, 190, 162)]),
                                   rng.uniform(0.40, 0.72), angle=rng.uniform(0, math.tau), soft=0.55, grain=grain)

    # ------------------------------------------------------------------
    # 2. flower specs: stems, leaves, flower heads
    # ------------------------------------------------------------------
    flowers = []
    n_flowers = 31 if side == "left" else 28
    for i in range(n_flowers):
        if side == "left":
            fx = rng.uniform(25, 665)
            # keep a natural dome shape: taller in middle-left, lower right
            dome = 1.0 - 0.42 * ((fx - 240) / 460) ** 2
            fy = 1060 - (rng.uniform(100, 265) * height_scale * max(0.5, dome))
        else:
            fx = rng.uniform(1300, 1905)
            dome = 1.0 - 0.45 * ((fx - 1700) / 360) ** 2
            fy = 1060 - (rng.uniform(95, 250) * height_scale * max(0.48, dome))
        # rare kind distribution
        roll = rng.random()
        if roll < 0.34:
            kind, pal, r = "cosmos", rng.choice(PINK_FLOWERS), rng.uniform(24, 39) * height_scale
        elif roll < 0.55:
            kind, pal, r = "poppy", rng.choice(PINK_FLOWERS + CORAL_FLOWERS), rng.uniform(27, 43) * height_scale
        elif roll < 0.73:
            kind, pal, r = "daisy", rng.choice(CREAM_FLOWERS), rng.uniform(16, 27) * height_scale
        elif roll < 0.88:
            kind, pal, r = "rose", rng.choice([PINK_FLOWERS[0], PINK_FLOWERS[2], CORAL_FLOWERS[0]]), rng.uniform(20, 32) * height_scale
        else:
            kind, pal, r = "small", rng.choice(PINK_FLOWERS + CREAM_FLOWERS), rng.uniform(11, 17) * height_scale
        flowers.append({
            "kind": kind, "pal": pal, "r": r, "x": fx, "y": fy,
            "base_x": fx + rng.uniform(-85, 85), "base_y": 1092 + rng.uniform(0, 12),
            "bend": rng.uniform(-55, 55), "phase": rng.uniform(0, math.tau),
        })
    flowers.sort(key=lambda f: f["y"])

    # stems and leaves behind the blossoms
    for f in flowers:
        pts = fg_curve((f["base_x"], f["base_y"]), (f["x"], f["y"] + f["r"] * 0.2), f["bend"], 24)
        cc = rng.choice(STEM_COLS)
        stamp_curve(layer, pts, rng.uniform(3.6, 5.6), 1.8, cc, rng.uniform(0.72, 0.92), grain, X0, Y0, rng)
        # leaves along the stem
        n_leaves = rng.randint(2, 4)
        for _ in range(n_leaves):
            t = rng.uniform(0.25, 0.85)
            idx = min(len(pts) - 2, int(t * (len(pts) - 1)))
            lx, ly = pts[idx]
            side_l = rng.choice([-1, 1])
            ang = math.atan2(pts[idx + 1][1] - pts[idx][1], pts[idx + 1][0] - pts[idx][0]) + side_l * rng.uniform(0.6, 1.1)
            ln = rng.uniform(26, 54) * height_scale * (0.8 + 0.4 * (1 - t))
            stamp_fg_leaf(layer, lx, ly, ln, ln * rng.uniform(0.28, 0.40), ang, rng.choice(LEAF_COLS),
                          rng.uniform(0.62, 0.88), grain, X0, Y0, rng)
        # calyx just below flower head
        stamp_ellipse_rgba(layer, X(f["x"] + rng.uniform(-2, 2)), Y(f["y"] + f["r"] * 0.62),
                           3.0, 5.5, rng.choice(LEAF_COLS), 0.8, angle=rng.uniform(-0.4, 0.4), soft=0.5, grain=grain)

    # blossoms
    for f in flowers:
        x, y, r = f["x"], f["y"], f["r"]
        if f["kind"] == "cosmos":
            draw_cosmos(layer, X(x), Y(y), r, f["pal"], rng, grain, 0, 0)
        elif f["kind"] == "poppy":
            draw_poppy(layer, X(x), Y(y), r, f["pal"], rng, grain, 0, 0)
        elif f["kind"] == "daisy":
            draw_daisy(layer, X(x), Y(y), r, f["pal"], rng, grain, 0, 0)
        elif f["kind"] == "rose":
            draw_rose(layer, X(x), Y(y), r, f["pal"], rng, grain, 0, 0)
        else:
            draw_small_flora(layer, X(x), Y(y), r, f["pal"], rng, grain, 0, 0)

    # ------------------------------------------------------------------
    # 3. small filler blossoms, buds and seed heads around the cluster
    # ------------------------------------------------------------------
    for _ in range(36):
        fx = rng.uniform(region[0], region[1])
        fy = rng.uniform(780 if side == "left" else 815, 1050)
        if fy < 900 and rng.random() < 0.5:
            continue
        r = rng.uniform(6.5, 13.5) * (0.8 + 0.4 * (fy - 760) / 320)
        pal = rng.choice(PINK_FLOWERS + CREAM_FLOWERS + CORAL_FLOWERS)
        draw_small_flora(layer, X(fx), Y(fy), r, pal, rng, grain, 0, 0, alpha=rng.uniform(0.78, 0.96))
        # tiny stem
        pts = fg_curve((fx + rng.uniform(-12, 12), 1092), (fx, fy), rng.uniform(-16, 16), 12)
        stamp_curve(layer, pts, 2.2, 1.0, rng.choice(STEM_COLS), rng.uniform(0.45, 0.74), grain, X0, Y0, rng)

    # ------------------------------------------------------------------
    # 4. a few front grass blades to weave the flowers into the meadow
    # ------------------------------------------------------------------
    for _ in range(30):
        bx = rng.uniform(region[0], region[1])
        height = rng.uniform(55, 165) * height_scale
        tx = bx + rng.uniform(-45, 70) * (1 if side == "left" else -1)
        pts = fg_curve((bx, 1100), (tx, 1100 - height), rng.uniform(-25, 25), 14)
        cc = rng.choice([(104, 127, 99), (128, 142, 103), (156, 154, 112), (166, 142, 108), (117, 133, 107)])
        stamp_curve(layer, pts, rng.uniform(2.3, 3.6), 0.7, cc, rng.uniform(0.48, 0.8), grain, X0, Y0, rng)

    # loose petals resting on grass
    for _ in range(16):
        px = rng.uniform(region[0], region[1])
        py = rng.uniform(980, 1080)
        stamp_ellipse_rgba(layer, X(px), Y(py), rng.uniform(4, 8), rng.uniform(2.5, 4.5),
                           rng.choice(PINK_FLOWERS[0]), rng.uniform(0.55, 0.88),
                           angle=rng.uniform(0, math.tau), soft=0.45, grain=grain)

    # granulate and save
    layer[..., 3] = np.clip(layer[..., 3] * (0.91 + 0.17 * grain) * (0.94 + 0.1 * grain2), 0, 1)
    layer[..., :3] = np.clip(layer[..., :3] * (0.96 + 0.08 * grain2[..., None]), 0, 1)
    out = np.zeros((CH, CW, 4), dtype=np.float32)
    out[..., :3] = layer[..., :3] * 255.0
    out[..., 3] = np.clip(layer[..., 3], 0, 1) * 255.0
    save_rgba(out, ASSETS / "flowers" / f"foreground_{side}.png")
    return out


def make_foregrounds():
    for side in ("left", "right"):
        lay = make_foreground(side)
        print("foreground", side, "alpha cover", float(lay[..., 3].mean() / 255.0))



# ---------------------------------------------------------------------------
# petal sprites
# ---------------------------------------------------------------------------

PETAL_VARIANTS = [
    ((214, 102, 141), (240, 132, 168), (252, 190, 207), (255, 222, 230)),
    ((226, 121, 153), (247, 158, 184), (253, 204, 216), (255, 233, 236)),
    ((238, 142, 170), (250, 178, 197), (254, 216, 224), (255, 240, 240)),
    ((246, 163, 176), (252, 194, 198), (255, 225, 214), (255, 242, 228)),
    ((222, 128, 164), (242, 164, 188), (251, 204, 218), (255, 226, 232)),
    ((196, 98, 135), (226, 122, 154), (247, 170, 189), (253, 210, 218)),
    ((235, 148, 163), (249, 185, 192), (255, 214, 210), (255, 236, 225)),
    ((229, 137, 170), (248, 172, 193), (252, 201, 214), (255, 226, 233)),
]


def make_petal_sprite(idx, size=128):
    rng = np.random.default_rng(7100 + idx)
    base, mid, tip, lite = [col(c) for c in PETAL_VARIANTS[idx]]
    n = size
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = (xx - n / 2) / (n * 0.5)
    v = (yy - n / 2) / (n * 0.5)
    # petal points upward; slightly asymmetric
    vv = v * 0.94 + 0.02
    asym = 0.06 * np.sin(vv * 2.4 + idx * 0.9)
    uu = u - asym * (0.5 + 0.5 * vv)
    # teardrop width profile
    t = np.clip((vv + 0.92) / 1.84, 0, 1)
    s1 = np.maximum(np.sin(np.pi * np.clip(t, 0, 1)), 0.0)
    width = 0.50 * (s1 ** 0.62) * (0.72 + 0.36 * np.sqrt(s1))
    width *= 0.92 + 0.08 * (0.5 + vv)
    # heart-like notch at the tip
    notch = np.clip((vv - 0.60) / 0.34, 0, 1) * 0.34
    uu2 = np.abs(uu) + notch
    d = uu2 / np.maximum(width, 1e-4)
    # organic edge wobble
    n1 = fbm(n, n, base_y=4, base_x=4, octaves=4, seed=7100 + idx * 7) + 0.5
    n2 = fbm(n, n, base_y=14, base_x=14, octaves=3, seed=7200 + idx * 5) + 0.5
    d = d + (n1 - 0.5) * 0.14 + (n2 - 0.5) * 0.05
    body = smoothstep(1.02, 0.75, d) * smoothstep(-0.98, -0.80, vv) * smoothstep(0.98, 0.84, vv)
    # colour gradient from base to tip
    grad = np.clip((vv + 0.9) / 1.8, 0, 1)
    cc = np.zeros((n, n, 3), dtype=np.float32)
    for k in range(3):
        c1 = base[k] + (mid[k] - base[k]) * np.clip(grad / 0.55, 0, 1)
        c2 = mid[k] + (tip[k] - mid[k]) * np.clip((grad - 0.5) / 0.5, 0, 1)
        cc[..., k] = np.where(grad < 0.55, c1, c2)
    # glowing centre and pale tip
    cc = cc * (1 - body[..., None] * 0.20) + lite[None, None, :] * (body[..., None] * 0.20)
    # veins radiating from the base
    vein_alpha = np.zeros((n, n), dtype=np.float32)
    for offset in (-0.22, -0.10, 0.0, 0.11, 0.22):
        line_u = offset * np.clip((vv + 0.86) / 1.7, 0, 1) ** 0.85
        w = 0.018 + 0.008 * n1
        vein_alpha += np.exp(-((uu - line_u) / w) ** 2) * smoothstep(0.95, 0.2, vv) * smoothstep(-0.95, -0.6, vv) * (0.55 + 0.5 * n2)
    vein_alpha = np.clip(vein_alpha * 0.25, 0, 0.5)
    vein_col = base * 0.82
    cc = cc * (1 - vein_alpha[..., None]) + vein_col[None, None, :] * vein_alpha[..., None]
    # pigment variation and pooled edges
    cc *= (0.90 + 0.20 * n1[..., None])
    cc += (n2[..., None] - 0.5) * 0.05
    edge = np.clip(body - blur(body, 2.2), 0, 1) * 0.9
    cc = cc * (1 - edge[..., None] * 0.28) + (base * 0.85)[None, None, :] * (edge[..., None] * 0.28)
    # paper granulation
    gran = 0.90 + 0.18 * n2[..., None]
    alpha = np.clip(body * (0.90 + 0.12 * n1) * (0.93 + 0.10 * n2), 0, 1)
    out = np.zeros((n, n, 4), dtype=np.float32)
    out[..., :3] = np.clip(cc * gran, 0, 1) * 255.0
    out[..., 3] = alpha * 255.0
    save_rgba(out, ASSETS / "particles" / f"petal_{idx + 1:02d}.png")


def make_petals():
    for i in range(8):
        make_petal_sprite(i)
    print("petals done")


# ---------------------------------------------------------------------------
# butterfly sprites
# ---------------------------------------------------------------------------

BUTTERFLY_PALETTES = [
    [(246, 166, 184), (252, 202, 211), (255, 232, 224), (214, 118, 148), (158, 102, 108)],
    [(252, 214, 190), (255, 232, 208), (255, 243, 228), (230, 154, 158), (144, 104, 112)],
    [(244, 176, 196), (229, 160, 201), (252, 220, 230), (192, 122, 173), (120, 94, 118)],
    [(252, 198, 192), (250, 226, 202), (255, 240, 224), (226, 139, 150), (146, 100, 102)],
]


def make_butterfly(idx, w=220, h=180):
    rng = random.Random(8100 + idx)
    pal = BUTTERFLY_PALETTES[idx]
    wing, wing2, lite, deep, bodyc = pal
    SS = 2
    layer = np.zeros((h * SS, w * SS, 4), dtype=np.float32)
    S = SS
    cx, cy = w * 0.5, h * 0.5
    n = fbm(h * SS, w * SS, base_y=12, base_x=15, octaves=4, seed=8100 + idx * 3) + 0.5

    def E(x, y, rx, ry, color, alpha, angle=0.0, soft=0.42):
        stamp_ellipse_rgba(layer, x * S, y * S, rx * S, ry * S, color, alpha, angle=angle, soft=soft, grain=n)

    # antennae (thin, curved)
    for side in (-1, 1):
        for k in range(12):
            t = k / 11
            ax = cx + side * (4 + 24 * t + 6 * t * t)
            ay = cy - 24 - 34 * t + 12 * t * t
            stamp_ellipse_rgba(layer, ax * S, ay * S, 6.0 * S, 1.2 * S, bodyc, 0.72,
                               angle=math.atan2(-34 + 24 * t, side * (24 + 12 * t)) + (0 if side > 0 else math.pi), soft=0.5, grain=n)
        E(cx + side * 29, cy - 58, 2.6, 2.6, deep, 0.86)

    # wings
    for side in (-1, 1):
        sgn = side
        # hindwing (lower)
        hx, hy = cx + sgn * 31, cy + 21
        E(hx, hy, 35, 24, wing2, 0.86, angle=sgn * 0.42)
        E(hx - sgn * 3, hy - 2, 27, 17, lite, 0.55, angle=sgn * 0.42)
        E(hx + sgn * 13, hy + 5, 20, 13, wing, 0.38, angle=sgn * 0.42)
        # small tail
        E(hx + sgn * 27, hy + 15, 11, 4.5, wing, 0.72, angle=sgn * 0.72)
        # forewing (upper, larger)
        fx, fy = cx + sgn * 38, cy - 16
        E(fx, fy, 48, 29, wing, 0.90, angle=-sgn * 0.36)
        E(fx + sgn * 3, fy - 3, 40, 21, wing2, 0.58, angle=-sgn * 0.36)
        E(fx + sgn * 12, fy - 8, 30, 14, lite, 0.72, angle=-sgn * 0.36)
        E(fx + sgn * 25, fy - 13, 16, 8, lite, 0.55, angle=-sgn * 0.36)
        # darker scalloped edge
        E(fx + sgn * 6, fy - 4, 48, 29, deep, 0.10, angle=-sgn * 0.36)
        # wing veins
        for a in (-0.75, -0.38, 0.0, 0.36):
            vx = fx + math.cos(a * sgn) * sgn * 20
            vy = fy + math.sin(a) * 22
            E(fx + sgn * 18, fy + math.sin(a) * 10, 27, 1.3, deep, 0.36, angle=-sgn * 0.36 + a * 0.55)
        # eye spots
        E(fx + sgn * 17, fy - 8, 8.5, 6.2, deep, 0.62, angle=-sgn * 0.36)
        E(fx + sgn * 16, fy - 9, 4.6, 3.4, lite, 0.78, angle=-sgn * 0.36)
        E(fx + sgn * 30, fy + 6, 5.2, 4.0, deep, 0.46, angle=-sgn * 0.36)
        E(fx + sgn * 30, fy + 6, 2.7, 2.0, lite, 0.62, angle=-sgn * 0.36)

    # body: abdomen and thorax
    for k in range(11):
        t = k / 10
        yy_ = cy - 2 + t * 40
        rr = 5.4 - 2.7 * t
        E(cx, yy_, rr, 4.0, bodyc, 0.95, angle=0)
    E(cx, cy - 6, 6.3, 12, bodyc, 0.97)
    E(cx - 1.5, cy - 7, 2.2, 8, lite, 0.34)
    E(cx, cy - 19, 6.2, 6.0, bodyc, 0.97)
    E(cx - 1.8, cy - 20, 2.0, 1.9, (255, 240, 214), 0.72)

    # downsample
    im = Image.fromarray(np.clip(layer * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA")
    im = im.resize((w, h), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)
    # soften with paper grain
    n_small = fbm(h, w, base_y=10, base_x=13, octaves=3, seed=8300 + idx) + 0.5
    arr[..., :3] = np.clip(arr[..., :3] * (0.95 + 0.10 * n_small[..., None]), 0, 255)
    arr[..., 3] = np.clip(arr[..., 3] * (0.93 + 0.10 * n_small), 0, 255)
    save_rgba(arr, ASSETS / "particles" / f"butterfly_{idx + 1:02d}.png")


def make_butterflies():
    for i in range(4):
        make_butterfly(i)
    print("butterflies done")


# ---------------------------------------------------------------------------
# seamless watercolor paper grain tile
# ---------------------------------------------------------------------------

def periodic_noise(n, beta=1.8, seed=1, lowcut=1.0):
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(n, n)).astype(np.float32)
    f = np.fft.fft2(white)
    fy = np.fft.fftfreq(n)[:, None] * n
    fx = np.fft.fftfreq(n)[None, :] * n
    k = np.sqrt(fx * fx + fy * fy)
    filt = np.zeros_like(k)
    m = k >= lowcut
    filt[m] = 1.0 / (k[m] ** (beta / 2.0))
    out = np.real(np.fft.ifft2(f * filt)).astype(np.float32)
    out -= out.mean()
    out /= (out.std() + 1e-6)
    return out


def make_paper():
    n = 512
    rng = np.random.default_rng(9001)
    coarse = periodic_noise(n, beta=2.6, seed=9001, lowcut=2.0)
    mid = periodic_noise(n, beta=1.3, seed=9002, lowcut=4.0)
    fine = periodic_noise(n, beta=0.3, seed=9003, lowcut=30.0)
    # fibers made from thousands of tiny wrapped strokes
    fiber = np.zeros((n, n), dtype=np.float32)
    rng2 = random.Random(9004)
    for _ in range(2600):
        x = rng2.uniform(0, n)
        y = rng2.uniform(0, n)
        ang = rng2.uniform(0, math.pi * 2)
        ln = rng2.uniform(2, 11)
        amp = rng2.uniform(-1, 1)
        for k in range(int(ln)):
            xx = (x + math.cos(ang) * k) % n
            yy = (y + math.sin(ang) * k) % n
            xi, yi = int(xx), int(yy)
            fiber[yi, xi] += amp * 0.22
    fiber_b = np.asarray(Image.fromarray(((fiber * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.6)), dtype=np.float32) / 255.0 - 0.5
    val = 128.0 + coarse * 6.5 + mid * 5.5 + fine * 7.0 + fiber_b * 55.0
    # slightly warm paper tone
    rgb = np.stack([val + 2.5, val + 0.5, val - 2.0], axis=-1)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(ASSETS / "textures" / "paper_grain.png", optimize=True)
    print("paper done")


def paste_plain(dst, src, x, y):
    src = src.astype(np.float32)
    h, w = src.shape[:2]
    out = dst.copy()
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return out
    sub = src[y0 - y:y1 - y, x0 - x:x1 - x]
    reg = out[y0:y1, x0:x1]
    a = sub[..., 3:4] / 255.0
    out[y0:y1, x0:x1] = reg * (1 - a) + (sub[..., :3] / 255.0) * a
    return out


def preview_full(tag="_preview_full"):
    """Quick composite for visual checking (no animation layers beyond stills)."""
    sky = np.asarray(Image.open(ASSETS / "backgrounds" / "sky_base.png").convert("RGB"), dtype=np.float32) / 255.0
    far = np.asarray(Image.open(ASSETS / "clouds" / "cloud_layer_far.png"), dtype=np.float32)
    near = np.asarray(Image.open(ASSETS / "clouds" / "cloud_layer_near.png"), dtype=np.float32)
    # emulate the runtime placement
    canvas = sky.copy()
    canvas = paste_wrap(canvas, far, 60, 18, 2, 0)
    canvas = paste_wrap(canvas, near, -130, 14, 1, 0)
    land = np.asarray(Image.open(ASSETS / "backgrounds" / "landscape_base.png"), dtype=np.float32)
    canvas = composite_rgba(canvas, land, 1.0, "normal")
    for nm in ("back", "mid", "front"):
        p = ASSETS / "trees" / f"canopy_{nm}.png"
        if p.exists():
            lay = np.asarray(Image.open(p), dtype=np.float32)
            canvas = paste_plain(canvas, lay, 0, 10)
    for nm, ox, oy in (("foreground_left", 0, 650), ("foreground_right", 1180, 690)):
        p = ASSETS / "flowers" / f"{nm}.png"
        if p.exists():
            lay = np.asarray(Image.open(p), dtype=np.float32)
            canvas = paste_plain(canvas, lay, ox, oy)
    save_rgb(canvas, ASSETS / "backgrounds" / f"{tag}.jpg")


def paste_wrap(dst, layer_rgba, x, y, times, direction):
    src = layer_rgba.astype(np.float32)
    h, w = src.shape[:2]
    out = dst.copy()
    for k in range(times + 1):
        ox = int(x + k * w * (1 if direction >= 0 else -1))
        if ox >= W or ox + w <= 0:
            continue
        sx0, sx1 = max(0, -ox), min(w, W - ox)
        dx0, dx1 = max(0, ox), min(W, ox + w)
        sy0, sy1 = max(0, -y), min(h, H - y)
        dy0, dy1 = max(0, y), min(H, y + h)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        sub = src[sy0:sy1, sx0:sx1]
        reg = out[dy0:dy1, dx0:dx1]
        # src rgb 0..255, alpha 0..255
        a = sub[..., 3:4] / 255.0
        out[dy0:dy1, dx0:dx1] = reg * (1 - a) + (sub[..., :3] / 255.0) * a
    return out


if __name__ == "__main__":
    what = set(sys.argv[1:]) or {"canopy"}
    if "canopy" in what:
        make_canopy()
    if "foreground" in what:
        make_foregrounds()
    if "petals" in what:
        make_petals()
    if "butterflies" in what:
        make_butterflies()
    if "paper" in what:
        make_paper()
    if "preview" in what:
        preview_full()
    print("overlays done")
