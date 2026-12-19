"""Procedural watercolor asset painter for PINK SERENITY.

All artwork is generated locally with NumPy and Pillow. No external images,
fonts or network access are required.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
W, H = 1920, 1080

C = {
    "powder_pink": (242, 184, 207),
    "sky_rose": (236, 178, 202),
    "sky_lavender": (202, 174, 216),
    "blush": (247, 190, 205),
    "pastel_pink": (252, 219, 228),
    "rose_quartz": (243, 172, 190),
    "cherry": (239, 130, 168),
    "cherry_deep": (215, 108, 144),
    "dusty_rose": (200, 120, 146),
    "mauve_rose": (181, 110, 141),
    "peach": (247, 199, 170),
    "warm_peach": (248, 186, 160),
    "coral": (232, 139, 134),
    "gold": (240, 199, 143),
    "cream": (253, 243, 230),
    "warm_cream": (255, 232, 211),
    "beige": (231, 205, 186),
    "stone": (204, 184, 172),
    "sage": (162, 178, 147),
    "sage_light": (188, 198, 167),
    "sage_deep": (111, 131, 108),
    "olive": (146, 143, 100),
    "brown": (99, 66, 61),
    "brown_dark": (70, 45, 47),
    "brown_light": (142, 94, 84),
}


def col(v):
    if isinstance(v, str):
        v = C[v]
    return np.asarray(v, dtype=np.float32) / 255.0


def rgba8(c, a=1.0):
    r, g, b = (int(max(0, min(255, round(x)))) for x in c[:3])
    return (r, g, b, int(max(0, min(255, round(a * 255)))))


def fbm(h, w, base_y=4, base_x=None, octaves=5, persistence=0.55, lacunarity=2.0, seed=0):
    """Fractal value noise in roughly [-0.5, 0.5]."""
    if base_x is None:
        base_x = base_y * w / max(1, h)
    out = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    total = 0.0
    for i in range(octaves):
        cy = max(2, int(round(base_y * (lacunarity ** i))))
        cx = max(2, int(round(base_x * (lacunarity ** i))))
        rng = np.random.default_rng(seed + 1009 * i)
        grid = rng.random((cy + 1, cx + 1), dtype=np.float32)
        im = Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) - 0.5
        out += arr * amp
        total += amp
        amp *= persistence
    return out / total


def blur(a, radius):
    if radius <= 0:
        return a.copy()
    if a.ndim == 2:
        im = Image.fromarray(np.clip(a * 255.0, 0, 255).astype(np.uint8), "L")
        im = im.filter(ImageFilter.GaussianBlur(radius))
        return np.asarray(im, dtype=np.float32) / 255.0
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    im = im.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(im, dtype=np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def paint_radial_rgb(dst, cx, cy, rx, ry, color, alpha=1.0, power=1.7, noise=None, blend="normal"):
    x0 = max(0, int(cx - rx * 1.35))
    x1 = min(dst.shape[1], int(cx + rx * 1.35) + 1)
    y0 = max(0, int(cy - ry * 1.35))
    y1 = min(dst.shape[0], int(cy + ry * 1.35) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt(((xs - cx) / max(rx, 1)) ** 2 + ((ys - cy) / max(ry, 1)) ** 2)
    m = np.clip(1.0 - d, 0.0, 1.0) ** power
    if noise is not None:
        m *= 0.72 + 0.56 * noise[y0:y1, x0:x1]
    a = (m * alpha)[..., None]
    cc = col(color)
    region = dst[y0:y1, x0:x1]
    if blend == "normal":
        dst[y0:y1, x0:x1] = region * (1.0 - a) + cc * a
    elif blend == "screen":
        dst[y0:y1, x0:x1] = 1.0 - (1.0 - region) * (1.0 - cc * a)
    elif blend == "multiply":
        dst[y0:y1, x0:x1] = region * (1.0 - a + cc * a)
    elif blend == "soft_light":
        dst[y0:y1, x0:x1] = region + (cc - 0.5) * a * 0.5


def paint_radial_rgba(layer, cx, cy, rx, ry, color, alpha=1.0, power=1.7, noise=None):
    x0 = max(0, int(cx - rx * 1.35))
    x1 = min(layer.shape[1], int(cx + rx * 1.35) + 1)
    y0 = max(0, int(cy - ry * 1.35))
    y1 = min(layer.shape[0], int(cy + ry * 1.35) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt(((xs - cx) / max(rx, 1)) ** 2 + ((ys - cy) / max(ry, 1)) ** 2)
    m = np.clip(1.0 - d, 0.0, 1.0) ** power
    if noise is not None:
        m *= 0.72 + 0.56 * noise[y0:y1, x0:x1]
    a = m * alpha
    cc = col(color)
    region = layer[y0:y1, x0:x1]
    da = region[..., 3]
    oa = a + da * (1.0 - a)
    safe = np.maximum(oa, 1e-6)
    for k in range(3):
        region[..., k] = (cc[k] * a + region[..., k] * da * (1.0 - a)) / safe
    region[..., 3] = oa


def stamp_ellipse_rgba(layer, cx, cy, rx, ry, color, alpha=1.0, angle=0.0, soft=0.35, grain=None):
    """Alpha-over a rotated watercolor dab with a soft, slightly organic edge."""
    r = float(max(rx, ry)) + 2.0
    x0 = max(0, int(cx - r))
    x1 = min(layer.shape[1], int(cx + r) + 1)
    y0 = max(0, int(cy - r))
    y1 = min(layer.shape[0], int(cy + r) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xs - cx
    dy = ys - cy
    if angle:
        ca, sa = math.cos(angle), math.sin(angle)
        ux = dx * ca + dy * sa
        uy = -dx * sa + dy * ca
    else:
        ux, uy = dx, dy
    d = (ux / max(rx, 0.2)) ** 2 + (uy / max(ry, 0.2)) ** 2
    m = smoothstep(1.0, max(0.05, 1.0 - soft), d)
    if grain is not None:
        m *= 0.78 + 0.44 * grain[y0:y1, x0:x1]
    a = np.clip(m * alpha, 0.0, 1.0)
    cc = col(color)
    reg = layer[y0:y1, x0:x1]
    da = reg[..., 3]
    oa = a + da * (1.0 - a)
    safe = np.maximum(oa, 1e-6)
    for k in range(3):
        reg[..., k] = (cc[k] * a + reg[..., k] * da * (1.0 - a)) / safe
    reg[..., 3] = oa


def composite_rgba(dst_rgb, layer_rgba, opacity=1.0, blend="normal"):
    """Composite float RGBA layer (0..255 for colour, 0..1 alpha) onto float RGB 0..1."""
    src = layer_rgba
    if src.dtype == np.uint8:
        src = src.astype(np.float32)
    if src.max() > 2.0:
        src_rgb = src[..., :3] / 255.0
        a = src[..., 3:4] / 255.0 * opacity
    else:
        src_rgb = src[..., :3]
        a = src[..., 3:4] * opacity
    if blend == "normal":
        return dst_rgb * (1.0 - a) + src_rgb * a
    if blend == "multiply":
        return dst_rgb * (1.0 - a + src_rgb * a)
    if blend == "screen":
        return 1.0 - (1.0 - dst_rgb) * (1.0 - src_rgb * a)
    if blend == "soft_light":
        return dst_rgb + (src_rgb - 0.5) * a * 0.6
    raise ValueError(blend)


def save_rgb(arr, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
    im.save(path, optimize=True)
    return path


def save_rgba(layer, path):
    """layer is float RGBA: rgb 0..255, alpha 0..1 (as produced by PIL layers)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(np.clip(layer + 0.5, 0, 255).astype(np.uint8), "RGBA")
    im.save(path, optimize=True)
    return path


def pil_to_float(im):
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    return np.asarray(im, dtype=np.float32)


# ---------------------------------------------------------------------------
# SKY
# ---------------------------------------------------------------------------

def make_sky():
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    # gradient stops in canvas-height fractions
    stops = [
        (0.00, (226, 165, 199)),
        (0.16, (236, 177, 205)),
        (0.32, (244, 192, 211)),
        (0.45, (249, 204, 213)),
        (0.54, (252, 218, 203)),
        (0.60, (254, 228, 194)),
        (0.70, (253, 224, 196)),
        (1.00, (253, 224, 196)),
    ]
    sky = np.zeros((H, W, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        m = (yy >= p0) & (yy <= p1)
        t = np.clip((yy - p0) / (p1 - p0), 0, 1)
        cc = col(c0)[None, None, :] * (1 - t[..., None]) + col(c1)[None, None, :] * t[..., None]
        sky += cc * m[..., None]
    n_big = fbm(H, W, base_y=3, base_x=5, octaves=5, seed=101) + 0.5
    n_mid = fbm(H, W, base_y=7, base_x=12, octaves=5, seed=202) + 0.5
    n_fine = fbm(H, W, base_y=22, base_x=38, octaves=4, seed=303) + 0.5

    # big loose watercolor washes
    paint_radial_rgb(sky, 210, 95, 760, 330, (193, 158, 215), 0.42, power=1.5, noise=n_big)
    paint_radial_rgb(sky, 1730, 90, 680, 300, (222, 146, 185), 0.36, power=1.6, noise=n_big)
    paint_radial_rgb(sky, 980, 250, 780, 280, (253, 193, 210), 0.34, power=1.6, noise=n_big)
    paint_radial_rgb(sky, 520, 430, 760, 250, (248, 176, 190), 0.28, power=1.6, noise=n_big)
    paint_radial_rgb(sky, 1620, 420, 650, 260, (204, 171, 218), 0.30, power=1.7, noise=n_big)
    paint_radial_rgb(sky, 1180, 360, 680, 250, (254, 213, 194), 0.34, power=1.5, noise=n_big)

    # sunset glow and subtle sun
    paint_radial_rgb(sky, 1335, 472, 580, 290, (255, 224, 180), 0.52, power=2.0, noise=n_mid, blend="screen")
    paint_radial_rgb(sky, 1335, 468, 290, 160, (255, 236, 198), 0.58, power=2.0, noise=n_mid, blend="screen")
    paint_radial_rgb(sky, 1335, 464, 120, 80, (255, 244, 216), 0.72, power=2.0)
    paint_radial_rgb(sky, 1335, 462, 52, 42, (255, 248, 226), 0.94, power=1.4)
    paint_radial_rgb(sky, 1335, 462, 34, 30, (255, 252, 242), 0.92, power=1.2)

    # high, very soft static wisps to keep the sky painterly
    rng = random.Random(77)
    for _ in range(18):
        cx = rng.uniform(80, W - 80)
        cy = rng.uniform(70, 400)
        rx = rng.uniform(110, 300)
        ry = rng.uniform(14, 42)
        tint = rng.choice([(255, 233, 228), (252, 208, 219), (214, 188, 222), (255, 220, 200)])
        paint_radial_rgb(sky, cx, cy, rx, ry, tint, rng.uniform(0.06, 0.16), power=1.4,
                         noise=n_mid, blend="screen")

    # watercolor pigment variation + paper tooth
    sky *= 0.94 + 0.12 * n_big[..., None]
    sky += (n_mid[..., None] - 0.5) * 0.035
    sky += (n_fine[..., None] - 0.5) * 0.024
    # horizon glow
    glow = np.exp(-((yy - 0.55) / 0.075) ** 2) * (0.45 + 0.55 * np.exp(-((xs - 0.69) / 0.35) ** 2))
    sky = sky + (col((255, 229, 190))[None, None, :] - sky) * (glow * 0.22)[..., None]
    sky = np.clip(sky, 0, 1)
    save_rgb(sky, ASSETS / "backgrounds" / "sky_base.png")
    return sky


# ---------------------------------------------------------------------------
# CLOUDS
# ---------------------------------------------------------------------------

def make_cloud_layer(path, width=2500, height=660, seed=1, scale=1.0, alpha=0.9,
                     darker=False, n_groups=7, y_min=130, y_max=360, fade_x=170):
    """Paint separate billowing watercolor cumulus groups on a transparent strip."""
    rng = random.Random(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    field = np.full((height, width), -9.0, dtype=np.float32)
    group_cy = np.zeros((height, width), dtype=np.float32)
    group_eh = np.ones((height, width), dtype=np.float32)
    group_cx = np.zeros((height, width), dtype=np.float32)
    group_ew = np.ones((height, width), dtype=np.float32)

    margin = 210
    slot = (width - margin * 2) / n_groups
    order = list(range(n_groups))
    rng.shuffle(order)
    for g in order:
        cx = margin + slot * (g + 0.5) + rng.uniform(-slot * 0.16, slot * 0.16)
        cy = rng.uniform(y_min, y_max)
        ew = rng.uniform(0.85, 1.18) * slot * 0.52 * scale
        eh = rng.uniform(62, 92) * scale
        pad_x = int(ew * 2.2)
        pad_y = int(eh * 3.8)
        x0, x1 = max(0, int(cx - pad_x)), min(width, int(cx + pad_x) + 1)
        y0, y1 = max(0, int(cy - pad_y)), min(height, int(cy + pad_y) + 1)
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        nx = (xs - cx) / ew
        ny = (ys - cy) / eh
        local = np.full_like(nx, -9.0)

        def puff(lx, ly, rw, rh, strength=1.0):
            nonlocal local
            f = (1.0 - ((nx - lx) / rw) ** 2 - ((ny - ly) / rh) ** 2) * strength
            local = np.maximum(local, f)

        # flat-ish base slab and a row of large domes
        puff(0.0, 0.36, 0.98, 0.30)
        n_domes = 6
        for k in range(n_domes):
            t = (k + 0.5) / n_domes * 2 - 1
            lx = t * 0.86 + rng.uniform(-0.06, 0.06)
            base_y = 0.08 - 0.12 * (1 - t * t)
            rw = rng.uniform(0.30, 0.42) * (1.0 - 0.18 * abs(t))
            rh = rng.uniform(0.62, 0.88)
            puff(lx, base_y - rh * 0.55, rw, rh)
        # taller cauliflower crowns
        for _ in range(rng.randint(5, 8)):
            lx = rng.uniform(-0.68, 0.68)
            rw = rng.uniform(0.22, 0.36)
            rh = rng.uniform(0.42, 0.64)
            ly = -0.48 - rng.uniform(0.15, 0.55) * (1 - 0.45 * abs(lx) / 0.68)
            puff(lx, ly - rh * 0.35, rw, rh)
        # smaller side puffs
        for side in (-1, 1):
            for _ in range(rng.randint(3, 4)):
                lx = side * rng.uniform(0.80, 1.10)
                rw = rng.uniform(0.20, 0.34)
                rh = rng.uniform(0.34, 0.58)
                ly = rng.uniform(0.0, 0.42) - rh * 0.5
                puff(lx, ly, rw, rh)
        # tender wisps hugging the base
        for _ in range(rng.randint(3, 5)):
            lx = rng.uniform(-0.95, 0.95)
            rw = rng.uniform(0.28, 0.55)
            rh = rng.uniform(0.10, 0.17)
            puff(lx, rng.uniform(0.46, 0.6), rw, rh, 0.65)

        sub = field[y0:y1, x0:x1]
        upd = local > sub
        sub[upd] = local[upd]
        group_cy[y0:y1, x0:x1][upd] = cy
        group_eh[y0:y1, x0:x1][upd] = eh
        group_cx[y0:y1, x0:x1][upd] = cx
        group_ew[y0:y1, x0:x1][upd] = ew

    turb = fbm(height, width, base_y=11, base_x=38, octaves=5, persistence=0.58, seed=seed * 13 + 5)
    turb2 = fbm(height, width, base_y=26, base_x=84, octaves=4, persistence=0.52, seed=seed * 17 + 9)
    fields = field + turb * 0.34 + turb2 * 0.13
    m_shape = smoothstep(0.00, 0.13, fields)
    m_soft = smoothstep(-0.07, 0.22, fields)
    core = smoothstep(0.24, 0.78, fields)
    mb = blur(m_shape, 4.2)
    edge = np.clip((m_shape - mb) * 1.9, 0, 1)
    shift = np.zeros_like(m_shape)
    shift[:-5, :] = m_shape[5:, :]
    lower_edge = blur(np.clip(m_shape - shift, 0, 1), 1.8) * 1.35
    edge *= 0.5 + 0.5 * (turb2 + 0.5)

    alpha_map = np.clip(m_soft * 0.78 + m_shape * 0.22 + core * 0.08, 0, 1)
    fade = smoothstep(0, fade_x, xx) * smoothstep(0, fade_x, width - 1 - xx)
    alpha_map *= fade * smoothstep(0, 45, yy) * smoothstep(0, 70, height - 1 - yy)
    alpha_map *= alpha

    # per-group relative height (0 top, 1 bottom) for volumetric colour
    rel = np.clip((yy - (group_cy - group_eh * 1.30)) / (group_eh * 2.75), 0, 1)
    rel_noisy = np.clip(rel + turb * 0.40 + turb2 * 0.22, 0, 1)

    top = col((255, 241, 230)) if not darker else col((254, 228, 224))
    mid = col((250, 204, 214)) if not darker else col((244, 184, 201))
    low = col((205, 162, 198)) if not darker else col((166, 135, 184))
    rose = col((241, 155, 181))
    warm = col((255, 224, 192))
    cream = col((255, 245, 230))
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    for k in range(3):
        c1 = top[k] + (mid[k] - top[k]) * np.clip(rel_noisy / 0.38, 0, 1)
        c2 = mid[k] + (low[k] - mid[k]) * np.clip((rel_noisy - 0.38) / 0.62, 0, 1)
        rgb[..., k] = np.where(rel_noisy < 0.38, c1, c2)
    # rose watercolor bloom patches inside
    patch = np.clip((fbm(height, width, base_y=6, base_x=20, octaves=4, seed=seed + 400) + 0.22) * 2.0, 0, 1)
    patch *= core * 0.58
    rgb = rgb * (1 - patch[..., None]) + rose[None, None, :] * patch[..., None]
    # warm cream light on the crown
    lightdir = smoothstep(0.52, -0.42, rel_noisy) * smoothstep(0.15, 0.8, core)
    rgb = rgb * (1 - lightdir[..., None] * 0.26) + cream[None, None, :] * (lightdir[..., None] * 0.26)
    # golden peach rim along the upper silhouette
    shift_y = np.zeros_like(m_shape); shift_y[5:, :] = m_shape[:-5, :]
    top_rim = blur(np.clip(m_shape - shift_y, 0, 1), 1.8) * 1.2
    top_rim *= smoothstep(0.30, 0.04, rel_noisy)
    top_rim = np.clip(top_rim, 0, 0.7)
    rgb = rgb * (1 - top_rim[..., None] * 0.42) + warm[None, None, :] * (top_rim[..., None] * 0.42)
    # pooled dusty-rose watercolor edges, a bit stronger along the underside
    e = np.clip(edge * 0.42 + lower_edge * 0.58, 0, 0.9)
    rgb = rgb * (1 - e[..., None] * 0.30) + col((188, 125, 165))[None, None, :] * (e[..., None] * 0.30)
    # dry-brush speckle and paper granulation
    brushy = fbm(height, width, base_y=48, base_x=150, octaves=3, persistence=0.5, seed=seed + 700)
    rgb = np.clip(rgb * (1.0 + brushy[..., None] * 0.16) * (0.94 + 0.12 * turb2[..., None]), 0, 1)

    layer = np.zeros((height, width, 4), dtype=np.float32)
    layer[..., :3] = rgb * 255.0
    layer[..., 3] = np.clip(alpha_map, 0, 1) * 255.0
    save_rgba(layer, path)
    return layer


def make_clouds():
    make_cloud_layer(ASSETS / "clouds" / "cloud_layer_far.png", width=2400, height=560, seed=41,
                     scale=0.60, alpha=0.82, darker=False, n_groups=7, y_min=115, y_max=255)
    make_cloud_layer(ASSETS / "clouds" / "cloud_layer_near.png", width=2700, height=660, seed=57,
                     scale=0.88, alpha=0.91, darker=True, n_groups=5, y_min=165, y_max=320)


def main():
    import sys
    todo = set(sys.argv[1:]) or {"sky", "clouds", "landscape", "canopy", "foreground", "sprites", "paper"}
    if "sky" in todo:
        make_sky()
        print("sky done")
    if "clouds" in todo:
        make_clouds()
        print("clouds done")


if __name__ == "__main__":
    main()
