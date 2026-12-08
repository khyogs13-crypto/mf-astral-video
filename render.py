#!/usr/bin/env python3
"""Astral Age — pilot episode frame renderer.

Renders a 60-second vertical (1080x1920, 15 fps) animated pilot for an
80s New Age space-magic fantasy series, entirely from code: numpy/PIL
procedural art, no borrowed footage, art or music. The hooded traveller
"Lira" (an original character) walks a chrome desert, wakes a glowing
sigil, steps through a nebula portal, meets Nyx the star-moth, and lifts
the Star Key under a ringed planet.

Usage: python3 render.py [out_dir]   (defaults to ./frames)
Frames are deterministic: same seed, same pixels, every run.
"""
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

W, H = 1080, 1920
FPS = 15
DUR = 60
NFRAMES = FPS * DUR
SHOT_LEN = DUR / 8.0

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"

# ---------------------------------------------------------------- helpers

def clamp01(x):
    return max(0.0, min(1.0, x))

def ease_in_out(t):
    return t * t * (3.0 - 2.0 * t)

def ease_out(t):
    return 1.0 - (1.0 - t) * (1.0 - t)

def lerp(a, b, t):
    return a + (b - a) * t

def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def vgrad(w, h, stops):
    """Vertical gradient. stops: list of (pos0..1, (r,g,b))."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float64)
    out = np.zeros((h, w, 3), dtype=np.float64)
    for c in range(3):
        vals = np.array([s[1][c] for s in stops], dtype=np.float64)
        pos = np.array([s[0] for s in stops], dtype=np.float64)
        col = np.interp(ys, pos, vals)
        out[:, :, c] = col[:, None]
    return out

def radial_glow(arr, cx, cy, radius, color, peak=1.0, grid=None):
    """Additive radial glow onto a float HxWx3 array."""
    h, w = arr.shape[0], arr.shape[1]
    if grid is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    else:
        yy, xx = grid
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(radius, 1.0)
    fall = np.clip(1.0 - d, 0.0, 1.0) ** 2.2
    for c in range(3):
        arr[:, :, c] += fall * color[c] * peak
    return arr

def nebula(seed, w, h, colors, blobs=7):
    """Soft cloudy nebula: blurred low-res noise tinted by a palette."""
    rng = np.random.default_rng(seed)
    small = rng.random((h // 16, w // 16, 1))
    img = Image.fromarray((small[:, :, 0] * 255).astype(np.uint8))
    img = img.resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(28))
    n = np.asarray(img, dtype=np.float64) / 255.0
    n = n ** 1.6
    base = np.zeros((h, w, 3), dtype=np.float64)
    # two-colour wash driven by the noise field
    c0 = np.array(hex2rgb(colors[0]), dtype=np.float64)
    c1 = np.array(hex2rgb(colors[1]), dtype=np.float64)
    for c in range(3):
        base[:, :, c] = c0[c] * (1.0 - n) + c1[c] * n
    # bright blobs (one shared coordinate grid for all of them)
    grid = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(blobs):
        bx = rng.uniform(0.05, 0.95) * w
        by = rng.uniform(0.05, 0.85) * h
        br = rng.uniform(0.10, 0.30) * max(w, h)
        col = np.array(hex2rgb(colors[rng.integers(0, len(colors))]),
                       dtype=np.float64)
        radial_glow(base, bx, by, br, col, peak=rng.uniform(0.25, 0.7),
                    grid=grid)
    return np.clip(base, 0, 255).astype(np.uint8)

def make_stars(seed, n, w, h, ymin=0.0, ymax=1.0):
    rng = np.random.default_rng(seed)
    stars = []
    for _ in range(n):
        x = rng.uniform(0, w)
        y = rng.uniform(ymin * h, ymax * h)
        r = rng.uniform(0.6, 2.6)
        b = rng.uniform(0.35, 1.0)
        tint = rng.choice([0, 1, 2])
        stars.append((x, y, r, b, tint))
    return stars

STAR_TINTS = [(255, 255, 255), (180, 225, 255), (255, 210, 235)]

def draw_stars(draw, stars, t, twinkle=True):
    for (x, y, r, b, tint) in stars:
        if twinkle:
            b = b * (0.55 + 0.45 * math.sin(t * 1.7 + x * 0.013 + y * 0.017))
        col = STAR_TINTS[tint]
        v = int(255 * clamp01(b))
        c = (int(col[0] * v / 255), int(col[1] * v / 255), int(col[2] * v / 255))
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c)
        if r > 2.0 and b > 0.8:
            draw.line([x - r * 3, y, x + r * 3, y], fill=c, width=1)
            draw.line([x, y - r * 3, x, y + r * 3], fill=c, width=1)

def glow_draw(base_img, draw_fn, blur=18, gain=1.0):
    """Draw on an overlay, blur it (at half resolution, for speed),
    screen-blend back onto base."""
    ov = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_fn(d)
    small = ov.resize((base_img.size[0] // 2, base_img.size[1] // 2),
                      Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(max(1, blur // 2)))
    ov = small.resize(base_img.size, Image.BILINEAR)
    if gain != 1.0:
        a = ov.split()[3].point(lambda v: int(v * gain))
        ov.putalpha(a)
    base_rgb = base_img.convert("RGB")
    glow_rgb = Image.new("RGB", base_img.size, (0, 0, 0))
    glow_rgb.paste(ImageChops.screen(base_rgb, Image.composite(
        ov.convert("RGB"), Image.new("RGB", base_img.size, (0, 0, 0)), ov.split()[3])), (0, 0))
    return glow_rgb

def screen_paste(base_img, overlay_rgb, mask):
    comp = ImageChops.screen(base_img.convert("RGB"), overlay_rgb)
    return Image.composite(comp, base_img.convert("RGB"), mask)

def chrome_text(base_img, cx, y, text, font_path, size, outline=3):
    """Chrome-gradient text with a dark outline."""
    font = ImageFont.truetype(font_path, size)
    tmp = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = int(cx - tw / 2 - bbox[0])
    d.text((x, y - bbox[1]), text, font=font, fill=255)
    grad = np.zeros((H, W, 3), dtype=np.uint8)
    top = np.array([255, 255, 255], dtype=np.float64)
    mid = np.array([120, 230, 255], dtype=np.float64)
    low = np.array([255, 90, 190], dtype=np.float64)
    ys = np.arange(H, dtype=np.float64)
    mid_y = y + th * 0.45
    for c in range(3):
        col = np.where(ys < mid_y,
                       np.interp(ys, [y, mid_y], [top[c], mid[c]]),
                       np.interp(ys, [mid_y, y + th], [mid[c], low[c]]))
        grad[:, :, c] = np.tile(col[:, None], (1, W)).astype(np.uint8)
    gimg = Image.fromarray(grad)
    out = base_img.convert("RGB")
    # outline
    mask = tmp.filter(ImageFilter.MaxFilter(outline * 2 + 1))
    dark = Image.new("RGB", (W, H), (10, 6, 30))
    out = Image.composite(dark, out, mask)
    out = Image.composite(gimg, out, tmp)
    return out

_VIG = None

def vignette(img, strength=0.35):
    global _VIG
    if _VIG is None:
        h, w = H, W
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx = (xx - w / 2) / (w / 2)
        dy = (yy - h / 2) / (h / 2)
        d = np.sqrt(dx * dx + dy * dy)
        fall = np.clip(1.0 - strength * np.clip(d - 0.55, 0, 1) ** 2, 0, 1)
        g = (fall * 255).astype(np.uint8)
        _VIG = Image.merge("RGB", (Image.fromarray(g),) * 3)
    return ImageChops.multiply(img.convert("RGB"), _VIG)

def scanlines(img, alpha=10):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for y in range(0, H, 4):
        d.line([(0, y), (W, y)], fill=(0, 0, 0, alpha), width=1)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")

# ---------------------------------------------------------------- props

def draw_ringed_planet(draw, cx, cy, r, body, ring_col, tilt=-0.35):
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=body)
    # terminator shading
    draw.ellipse([cx - r * 0.55, cy - r, cx + r, cy + r], fill=tuple(
        max(0, int(v * 0.55)) for v in body))
    # band
    draw.arc([cx - r * 0.9, cy - r * 0.25, cx + r * 0.9, cy + r * 0.25],
             200, 340, fill=tuple(min(255, int(v * 1.4)) for v in body), width=6)
    # ring (behind + front)
    rw, rh = r * 2.1, r * 0.55
    for wdt, col in ((10, ring_col), (4, (255, 240, 210))):
        draw.arc([cx - rw, cy - rh, cx + rw, cy + rh], 180, 360,
                 fill=col, width=wdt)
        draw.arc([cx - rw, cy - rh, cx + rw, cy + rh], 0, 180,
                 fill=col, width=wdt)

def draw_synthwave_sun(draw, cx, cy, r, t):
    """Striped 80s sun, slowly sinking."""
    top = hex2rgb("#ffd166")
    bot = hex2rgb("#ff2e88")
    for i in range(24):
        f = i / 24.0
        y0 = cy - r + 2 * r * f
        y1 = cy - r + 2 * r * (f + 1 / 24.0)
        col = tuple(int(lerp(top[c], bot[c], f)) for c in range(3))
        draw.rectangle([cx - r, y0, cx + r, y1], fill=col)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=None)
    # cut stripes across the lower half
    gap = 6 + 4 * math.sin(t * 0.4)
    y = cy + r * 0.05
    k = 0
    while y < cy + r:
        draw.rectangle([cx - r - 4, y, cx + r + 4, y + gap], fill=(16, 6, 38))
        y += gap + 26 + k * 7
        k += 1
    # mask to circle
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    md.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return mask

def draw_traveller(draw, x, y, s, pose="stand", t=0.0, rim=(80, 230, 255)):
    """Hooded traveller silhouette. (x, y) = ground point under the feet.
    s = height in px. Returns the staff-orb position (or None)."""
    body = (14, 8, 34)
    sway = math.sin(t * 1.1) * 0.02 * s
    # robe: tapered, slightly wavy hem
    hem = y
    shoulder_y = y - s * 0.72
    waist_y = y - s * 0.45
    pts = [
        (x - s * 0.16 + sway, hem),
        (x - s * 0.13, waist_y),
        (x - s * 0.20, shoulder_y),
        (x - s * 0.10, shoulder_y - s * 0.05),
        (x + s * 0.10, shoulder_y - s * 0.05),
        (x + s * 0.20, shoulder_y),
        (x + s * 0.13, waist_y),
        (x + s * 0.16 - sway, hem),
    ]
    draw.polygon(pts, fill=body)
    # hood: pointed cowl
    hy = shoulder_y - s * 0.05
    hood = [
        (x - s * 0.11, hy),
        (x - s * 0.10, hy - s * 0.16),
        (x - s * 0.02, hy - s * 0.24),
        (x + s * 0.05, hy - s * 0.20),
        (x + s * 0.11, hy - s * 0.10),
        (x + s * 0.10, hy),
    ]
    draw.polygon(hood, fill=body)
    draw.ellipse([x - s * 0.085, hy - s * 0.13, x + s * 0.085, hy + s * 0.02],
                 fill=(6, 3, 16))
    # glowing eyes
    ey = hy - s * 0.055
    for dx in (-s * 0.028, s * 0.028):
        draw.ellipse([x + dx - 2.5, ey - 2.5, x + dx + 2.5, ey + 2.5],
                     fill=(140, 240, 255))
    # rim light on the left edge
    draw.line([(x - s * 0.19, shoulder_y), (x - s * 0.13, waist_y),
               (x - s * 0.155, hem)], fill=rim, width=3)
    draw.line([(x - s * 0.10, hy - s * 0.15), (x - s * 0.02, hy - s * 0.235)],
              fill=rim, width=3)
    orb = None
    if pose in ("raise", "reach", "hold"):
        if pose == "raise":
            ax, ay = x + s * 0.24, shoulder_y - s * 0.30
            hx, hy2 = x + s * 0.20, shoulder_y - s * 0.06
        elif pose == "reach":
            ax, ay = x + s * 0.30, shoulder_y - s * 0.02
            hx, hy2 = x + s * 0.19, shoulder_y - s * 0.02
        else:
            ax, ay = x + s * 0.22, shoulder_y - s * 0.34
            hx, hy2 = x + s * 0.18, shoulder_y - s * 0.05
        draw.line([(hx, hy2), (ax, ay)], fill=body, width=int(s * 0.045))
        draw.line([(hx, hy2), (ax, ay)], fill=rim, width=2)
        orb = (ax, ay)
    return orb

def draw_staff_orb_glow(img, orb, t, r=90):
    if orb is None:
        return img
    def _d(d):
        pulse = 1.0 + 0.18 * math.sin(t * 3.0)
        rr = r * pulse
        d.ellipse([orb[0] - rr, orb[1] - rr, orb[0] + rr, orb[1] + rr],
                  fill=(255, 120, 200, 160))
        d.ellipse([orb[0] - rr * 0.45, orb[1] - rr * 0.45,
                   orb[0] + rr * 0.45, orb[1] + rr * 0.45],
                  fill=(255, 230, 245, 255))
    return glow_draw(img, _d, blur=22)

def draw_sigil(draw, cx, cy, r, t, col=(255, 90, 190)):
    rot = t * 0.35
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=4)
    draw.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72],
                 outline=(120, 230, 255), width=3)
    for k in range(12):
        a = rot + k * math.pi / 6
        x0 = cx + math.cos(a) * r * 0.72
        y0 = cy + math.sin(a) * r * 0.72
        x1 = cx + math.cos(a) * r * 0.98
        y1 = cy + math.sin(a) * r * 0.98
        draw.line([(x0, y0), (x1, y1)], fill=col, width=3)
    for k in range(3):
        a = -rot * 1.6 + k * 2 * math.pi / 3
        px = cx + math.cos(a) * r * 0.45
        py = cy + math.sin(a) * r * 0.45
        draw.polygon([(px, py - r * 0.16), (px + r * 0.14, py + r * 0.10),
                      (px - r * 0.14, py + r * 0.10)], outline=(255, 210, 110),
                     width=3)
    draw.ellipse([cx - r * 0.10, cy - r * 0.10, cx + r * 0.10, cy + r * 0.10],
                 fill=(255, 240, 250))

def draw_moth(draw, cx, cy, s, t, flap=1.0):
    """Nyx, the star-moth: glowing wings, tiny body, trailing sparkles."""
    wob = math.sin(t * 2.2) * s * 0.12
    wing = abs(math.sin(t * 3.0 * flap)) * 0.55 + 0.45
    for side in (-1, 1):
        wx = cx + side * s * 0.30 * wing
        wy = cy - s * 0.18 + wob
        draw.ellipse([wx - s * 0.42 * wing, wy - s * 0.40,
                      wx + s * 0.42 * wing, wy + s * 0.28],
                     fill=(255, 150, 220))
        draw.ellipse([wx - s * 0.26 * wing, wy + s * 0.10,
                      wx + s * 0.26 * wing, wy + s * 0.42],
                     fill=(140, 220, 255))
    draw.ellipse([cx - s * 0.09, cy - s * 0.30, cx + s * 0.09, cy + s * 0.34],
                 fill=(30, 10, 60))
    draw.ellipse([cx - s * 0.05, cy - s * 0.16, cx + s * 0.05, cy - s * 0.06],
                 fill=(255, 240, 160))
    for dx in (-s * 0.06, s * 0.06):
        draw.ellipse([cx + dx - 3, cy - s * 0.22 - 3, cx + dx + 3, cy - s * 0.22 + 3],
                     fill=(160, 245, 255))

def draw_crystal_star(draw, cx, cy, r, t, col=(255, 215, 120)):
    pts = []
    for k in range(10):
        ang = -math.pi / 2 + k * math.pi / 5 + math.sin(t * 0.5) * 0.05
        rr = r if k % 2 == 0 else r * 0.42
        pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
    draw.polygon(pts, fill=col)
    draw.polygon(pts, outline=(255, 255, 255), width=3)
    draw.line([(cx, cy - r * 0.5), (cx, cy + r * 0.5)], fill=(255, 255, 255), width=3)

def draw_pyramid(draw, cx, base_y, w, h, t):
    apex = (cx, base_y - h)
    left = (cx - w / 2, base_y)
    right = (cx + w / 2, base_y)
    mid = (cx, base_y)
    draw.polygon([apex, left, mid], fill=(52, 40, 96))
    draw.polygon([apex, mid, right], fill=(150, 160, 205))
    draw.polygon([apex, left, right], outline=(200, 240, 255), width=3)
    # chrome shine streak
    draw.line([apex, (cx + w * 0.18, base_y)], fill=(255, 255, 255), width=4)
    # glowing cap: small triangle fitted to the pyramid's own edges
    f = 0.20
    lx = lerp(apex[0], left[0], f)
    ly = lerp(apex[1], left[1], f)
    rx = lerp(apex[0], right[0], f)
    ry = lerp(apex[1], right[1], f)
    draw.polygon([apex, (lx, ly), (rx, ry)], fill=(255, 120, 200))

# ---------------------------------------------------------------- shots

_BG = {}

def sky_base(seed, colors, w=1400, h=2400):
    key = (seed, tuple(colors))
    if key not in _BG:
        _BG[key] = nebula(seed, w, h, colors)
    return _BG[key]

def camera_crop(bg_img, t, zoom0, zoom1, panx0, panx1, pany0, pany1):
    """Ease a zoom/pan over a larger background image."""
    z = lerp(zoom0, zoom1, ease_in_out(clamp01(t)))
    bw, bh = bg_img.size
    cw, ch = int(W / z), int(H / z)
    cx = lerp(panx0, panx1, ease_in_out(clamp01(t))) * bw
    cy = lerp(pany0, pany1, ease_in_out(clamp01(t))) * bh
    x0 = int(max(0, min(bw - cw, cx - cw / 2)))
    y0 = int(max(0, min(bh - ch, cy - ch / 2)))
    return bg_img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BILINEAR)

def particles(draw, seed, n, t, area, colors, size=(1.5, 4.0), rise=0.0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        x0 = rng.uniform(area[0], area[2])
        y0 = rng.uniform(area[1], area[3])
        sp = rng.uniform(12, 60)
        ph = rng.uniform(0, 6.28)
        r = rng.uniform(size[0], size[1])
        col = colors[rng.integers(0, len(colors))]
        x = x0 + math.sin(t * 0.7 + ph) * 26
        y = y0 - ((t * sp + ph * 40) % (area[3] - area[1])) * rise \
            if rise else y0 + math.cos(t * 0.9 + ph) * 18
        a = 0.45 + 0.55 * math.sin(t * 2.0 + ph * 3.0)
        if a <= 0:
            continue
        c = tuple(int(v * a) for v in col)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c)

def shot1(t, lt):
    """First Light: traveller on a dune ridge under a ringed planet."""
    bg = sky_base(11, ["#160a33", "#4b1a6e", "#ff2e88"], 1400, 2400)
    img = camera_crop(Image.fromarray(bg), lt, 1.0, 1.12, 0.5, 0.5, 0.46, 0.44)
    d = ImageDraw.Draw(img, "RGBA")
    stars = make_stars(101, 260, W, H, 0.0, 0.62)
    draw_stars(d, stars, t)
    def _glow(dd):
        draw_ringed_planet(dd, 800, 330, 190, (196, 130, 205), (255, 180, 220))
    img = glow_draw(img, _glow, blur=26)
    d = ImageDraw.Draw(img, "RGBA")
    draw_ringed_planet(d, 800, 330, 190, (196, 130, 205), (255, 180, 220))
    d.ellipse([200, 210, 260, 270], fill=(235, 225, 255))
    # dune ridge
    ridge = [(0, 1560), (180, 1500), (420, 1540), (640, 1470), (860, 1520),
             (1080, 1480), (1080, 1920), (0, 1920)]
    d.polygon(ridge, fill=(24, 10, 48))
    d.line(ridge[:6], fill=(255, 90, 190), width=3)
    bob = math.sin(t * 1.4) * 4
    orb = draw_traveller(d, 540, 1500 + bob, 430, pose="stand", t=t)
    img = draw_staff_orb_glow(img, orb, t) if orb else img
    particles(ImageDraw.Draw(img, "RGBA"), 201, 40, t, (60, 900, 1020, 1500),
              [(255, 190, 230), (150, 230, 255), (255, 220, 140)])
    return img

def shot2(t, lt):
    """The Chrome Road: grid plain, synthwave sun, chrome pyramid."""
    base = np.zeros((H, W, 3), dtype=np.float64)
    grad = vgrad(W, H, [(0.0, (12, 4, 40)), (0.42, (58, 16, 96)),
                        (0.46, (8, 4, 30)), (1.0, (4, 2, 18))])
    base += grad
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    stars = make_stars(102, 200, W, H, 0.0, 0.40)
    draw_stars(d, stars, t)
    # synthwave sun: drawn on its own layer, masked to a circle
    sun = Image.new("RGB", (W, H), (0, 0, 0))
    sd = ImageDraw.Draw(sun)
    sun_mask = draw_synthwave_sun(sd, 540, 700, 300, t)
    img = Image.composite(sun, img, sun_mask)
    img = glow_draw(img, lambda dd: dd.ellipse(
        [240, 400, 840, 1000], outline=(255, 80, 170), width=6), blur=30)
    d = ImageDraw.Draw(img, "RGBA")
    # mountains
    d.polygon([(0, 880), (240, 700), (430, 880), (700, 660), (900, 880),
               (1080, 760), (1080, 900), (0, 900)], fill=(20, 8, 44))
    # perspective grid floor
    horizon = 880
    d.rectangle([0, horizon, W, H], fill=(10, 4, 28))
    for i in range(-12, 13):
        x0 = 540 + i * 46
        d.line([(x0, horizon), (540 + i * 150, H)], fill=(60, 220, 255), width=2)
    off = (t * 90) % 70
    y = horizon + off
    gap = 34
    while y < H:
        d.line([(0, y), (W, y)], fill=(255, 60, 170), width=2)
        y += gap
        gap = int(gap * 1.35)
    draw_pyramid(d, 540, horizon - 6, 560, 420, t)
    walk = math.sin(t * 5.0) * 8
    orb = draw_traveller(d, 540 + walk * 0.4, 1560 + abs(walk) * 0.4, 380,
                         pose="stand", t=t)
    img = draw_staff_orb_glow(img, orb, t) if orb else img
    return img

def shot3(t, lt):
    """The Sigil: close-up, staff raised, sigil ignites."""
    bg = sky_base(13, ["#1c0b40", "#6e1a5e", "#37e6ff"], 1400, 2400)
    img = camera_crop(Image.fromarray(bg), lt, 1.25, 1.32, 0.5, 0.5, 0.55, 0.52)
    d = ImageDraw.Draw(img, "RGBA")
    stars = make_stars(103, 180, W, H, 0.0, 0.7)
    draw_stars(d, stars, t)
    # sigil ring behind the staff, growing in
    grow = ease_out(clamp01(lt * 1.6))
    cx, cy = 720, 700
    def _sig(dd):
        draw_sigil(dd, cx, cy, int(300 * grow) + 10, t)
    img = glow_draw(img, _sig, blur=20)
    d = ImageDraw.Draw(img, "RGBA")
    draw_sigil(d, cx, cy, int(300 * grow) + 10, t)
    orb = draw_traveller(d, 380, 1780, 700, pose="raise", t=t)
    img = draw_staff_orb_glow(img, orb, t, r=130) if orb else img
    # rising sparks
    particles(ImageDraw.Draw(img, "RGBA"), 203, 60, t, (150, 500, 950, 1750),
              [(255, 190, 230), (150, 230, 255), (255, 220, 140)], rise=1.0)
    return img

def shot4(t, lt):
    """The Portal: a swirling nebula vortex opens."""
    bg = sky_base(14, ["#0d0626", "#3b115f", "#ff2e88"], 1400, 2400)
    img = camera_crop(Image.fromarray(bg), lt, 1.05, 1.18, 0.5, 0.5, 0.5, 0.5)
    d = ImageDraw.Draw(img, "RGBA")
    stars = make_stars(104, 220, W, H, 0.0, 1.0)
    draw_stars(d, stars, t)
    cx, cy = 540, 900
    swirl = ease_in_out(clamp01(lt * 1.4))
    def _vortex(dd):
        for k in range(9):
            rr = 90 + k * 62 * (0.5 + swirl)
            a0 = t * (0.9 - k * 0.06) + k * 0.5
            col = (255, 90, 190) if k % 2 == 0 else (80, 225, 255)
            dd.arc([cx - rr, cy - rr, cx + rr, cy + rr],
                   math.degrees(a0), math.degrees(a0 + 4.4), fill=col, width=14)
        dd.ellipse([cx - 70, cy - 70, cx + 70, cy + 70], fill=(255, 240, 250))
    img = glow_draw(img, _vortex, blur=26)
    d = ImageDraw.Draw(img, "RGBA")
    _vortex(d)
    # traveller at the rim, reaching in
    orb = draw_traveller(d, 300, 1830, 420, pose="reach", t=t)
    img = draw_staff_orb_glow(img, orb, t) if orb else img
    particles(ImageDraw.Draw(img, "RGBA"), 204, 70, t, (80, 300, 1000, 1600),
              [(255, 120, 200), (120, 230, 255), (255, 255, 255)], rise=1.0)
    return img

def shot5(t, lt):
    """The Floating Temple: chrome geometry adrift in cloud light."""
    bg = sky_base(15, ["#120832", "#274b8f", "#ff9ecf"], 1400, 2400)
    img = camera_crop(Image.fromarray(bg), lt, 1.0, 1.08, 0.5, 0.5, 0.5, 0.47)
    d = ImageDraw.Draw(img, "RGBA")
    stars = make_stars(105, 200, W, H, 0.0, 0.5)
    draw_stars(d, stars, t)
    # drifting cloud bands (soft, varied widths)
    for k in range(5):
        yb = 1150 + k * 150 + math.sin(t * 0.5 + k) * 12
        cw = 700 + (k * 137) % 380
        cxb = 540 + ((k * 211) % 300) - 150
        d.ellipse([cxb - cw // 2, yb, cxb + cw // 2, yb + 110],
                  fill=(96, 64, 148, 170))
    # floating platforms
    bob1 = math.sin(t * 0.8) * 10
    bob2 = math.sin(t * 0.8 + 2.0) * 14
    d.polygon([(240, 1330 + bob1), (840, 1330 + bob1), (760, 1420 + bob1),
               (320, 1420 + bob1)], fill=(38, 28, 80))
    d.polygon([(240, 1330 + bob1), (840, 1330 + bob1), (760, 1420 + bob1),
               (320, 1420 + bob1)], outline=(140, 230, 255), width=3)
    d.polygon([(120, 1560 + bob2), (420, 1560 + bob2), (360, 1620 + bob2),
               (180, 1620 + bob2)], fill=(30, 22, 66))
    d.polygon([(700, 1620 - bob2), (1010, 1620 - bob2), (950, 1680 - bob2),
               (760, 1680 - bob2)], fill=(30, 22, 66))
    # temple: columns + pyramid roof
    for cx in (330, 470, 610, 750):
        d.rectangle([cx - 14, 1000 + bob1, cx + 14, 1330 + bob1],
                    fill=(170, 180, 220))
        d.rectangle([cx - 22, 990 + bob1, cx + 22, 1010 + bob1],
                    fill=(220, 230, 255))
    draw_pyramid(d, 540, 1000 + bob1, 640, 300, t)
    orb = draw_traveller(d, 540, 1330 + bob1, 330, pose="stand", t=t)
    img = draw_staff_orb_glow(img, orb, t) if orb else img
    particles(ImageDraw.Draw(img, "RGBA"), 205, 50, t, (60, 200, 1020, 1200),
              [(255, 200, 235), (160, 230, 255), (255, 220, 140)])
    return img

def shot6(t, lt):
    """Nyx: the star-moth circles the traveller."""
    bg = sky_base(16, ["#160a33", "#5e1a7a", "#37e6ff"], 1400, 2400)
    img = camera_crop(Image.fromarray(bg), lt, 1.1, 1.18, 0.5, 0.5, 0.5, 0.48)
    d = ImageDraw.Draw(img, "RGBA")
    stars = make_stars(106, 240, W, H, 0.0, 0.75)
    draw_stars(d, stars, t)
    # orbit path glow
    d.ellipse([250, 590, 830, 1170], outline=(120, 200, 255), width=2)
    mx = 540 + math.cos(t * 1.1) * 290
    my = 880 + math.sin(t * 1.1) * 260
    def _moth(dd):
        draw_moth(dd, mx, my, 190, t)
    img = glow_draw(img, _moth, blur=20)
    d = ImageDraw.Draw(img, "RGBA")
    draw_moth(d, mx, my, 190, t)
    # sparkle trail
    for k in range(1, 7):
        tt = t * 1.1 - k * 0.16
        tx = 540 + math.cos(tt) * 290
        ty = 880 + math.sin(tt) * 260
        r = 7 - k
        if r > 0:
            d.ellipse([tx - r, ty - r, tx + r, ty + r], fill=(255, 220, 150))
    orb = draw_traveller(d, 540, 1700, 520, pose="reach", t=t)
    img = draw_staff_orb_glow(img, orb, t) if orb else img
    return img

def shot7(t, lt):
    """The Star Key: crystal star rises, constellations align."""
    bg = sky_base(17, ["#0d0626", "#4b1a6e", "#ffd166"], 1400, 2400)
    img = camera_crop(Image.fromarray(bg), lt, 1.0, 1.1, 0.5, 0.5, 0.5, 0.5)
    d = ImageDraw.Draw(img, "RGBA")
    stars = make_stars(107, 260, W, H, 0.0, 1.0)
    draw_stars(d, stars, t)
    # constellation lines connecting
    pts = [(180, 420), (420, 300), (700, 380), (900, 260), (860, 560),
           (620, 640), (360, 560)]
    prog = ease_in_out(clamp01(lt * 1.3))
    nseg = int(prog * (len(pts) - 1))
    for k in range(nseg):
        d.line([pts[k], pts[k + 1]], fill=(160, 230, 255), width=3)
    for (px, py) in pts:
        d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(255, 240, 200))
    # the key, rising and brightening
    ky = lerp(1150, 820, ease_out(clamp01(lt)))
    flash = ease_in_out(clamp01((lt - 0.55) / 0.45))
    def _key(dd):
        draw_crystal_star(dd, 540, ky, 150, t)
    img = glow_draw(img, _key, blur=30)
    d = ImageDraw.Draw(img, "RGBA")
    draw_crystal_star(d, 540, ky, 150, t)
    # light beams
    if flash > 0:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for ang in range(0, 360, 30):
            a = math.radians(ang + t * 8)
            x1 = 540 + math.cos(a) * 700
            y1 = ky + math.sin(a) * 700
            od.line([(540, ky), (x1, y1)], fill=(255, 240, 200, int(90 * flash)),
                    width=8)
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        d = ImageDraw.Draw(img, "RGBA")
    orb = draw_traveller(d, 430, 1780, 460, pose="hold", t=t)
    img = draw_staff_orb_glow(img, orb, t) if orb else img
    d = ImageDraw.Draw(img, "RGBA")
    # moth watching
    draw_moth(d, 800, 1450 + math.sin(t * 2.0) * 14, 110, t)
    return img

def shot8(t, lt):
    """Finale: the traveller lifts the star; title appears."""
    bg = sky_base(18, ["#160a33", "#4b1a6e", "#ff2e88"], 1400, 2400)
    img = camera_crop(Image.fromarray(bg), lt, 1.12, 1.0, 0.5, 0.5, 0.44, 0.46)
    d = ImageDraw.Draw(img, "RGBA")
    stars = make_stars(108, 280, W, H, 0.0, 0.6)
    draw_stars(d, stars, t)
    def _glow(dd):
        draw_ringed_planet(dd, 790, 320, 170, (196, 130, 205), (255, 180, 220))
    img = glow_draw(img, _glow, blur=26)
    d = ImageDraw.Draw(img, "RGBA")
    draw_ringed_planet(d, 790, 320, 170, (196, 130, 205), (255, 180, 220))
    d.ellipse([180, 240, 240, 300], fill=(235, 225, 255))
    ridge = [(0, 1580), (200, 1520), (460, 1560), (700, 1490), (900, 1540),
             (1080, 1500), (1080, 1920), (0, 1920)]
    d.polygon(ridge, fill=(24, 10, 48))
    d.line(ridge[:6], fill=(255, 90, 190), width=3)
    # star held aloft
    orb = draw_traveller(d, 540, 1520, 470, pose="hold", t=t)
    if orb is not None:
        def _star(dd):
            draw_crystal_star(dd, orb[0], orb[1] - 60, 95, t)
        img = glow_draw(img, _star, blur=24)
        d = ImageDraw.Draw(img, "RGBA")
        draw_crystal_star(d, orb[0], orb[1] - 60, 95, t)
    draw_moth(d, 830, 1180 + math.sin(t * 2.0) * 12, 120, t)
    # title fades in during the last half of the shot
    a = ease_in_out(clamp01((lt - 0.25) / 0.4))
    if a > 0:
        img = chrome_text(img, W // 2, 330, "ASTRAL AGE", FONT_BOLD, 150)
        f2 = ImageFont.truetype(FONT_SERIF, 44)
        tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        sub = "EPISODE ONE  ·  THE STAR KEY"
        bb = td.textbbox((0, 0), sub, font=f2)
        td.text((W // 2 - (bb[2] - bb[0]) // 2, 520), sub, font=f2,
                fill=(255, 235, 250, int(255 * a)))
        img = Image.alpha_composite(img.convert("RGBA"), tmp).convert("RGB")
    particles(ImageDraw.Draw(img, "RGBA"), 208, 46, t, (60, 900, 1020, 1500),
              [(255, 190, 230), (150, 230, 255), (255, 220, 140)])
    return img

SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]

# ---------------------------------------------------------------- driver

def render_frame(i, out_dir):
    t = i / FPS
    shot = int(t // SHOT_LEN)
    shot = min(shot, 7)
    lt = (t - shot * SHOT_LEN) / SHOT_LEN
    img = SHOTS[shot](t, lt)
    img = vignette(img)
    img = scanlines(img, alpha=8)
    path = os.path.join(out_dir, "frame-%04d.png" % i)
    img.save(path, optimize=True)
    return path

def _worker(args):
    i, out_dir = args
    return render_frame(i, out_dir)

def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "frames"
    os.makedirs(out_dir, exist_ok=True)
    # Pre-warm the nebula cache in the parent: forked workers inherit it
    # copy-on-write instead of each rebuilding all eight skies.
    for seed, colors in ((11, ["#160a33", "#4b1a6e", "#ff2e88"]),
                         (13, ["#1c0b40", "#6e1a5e", "#37e6ff"]),
                         (14, ["#0d0626", "#3b115f", "#ff2e88"]),
                         (15, ["#120832", "#274b8f", "#ff9ecf"]),
                         (16, ["#160a33", "#5e1a7a", "#37e6ff"]),
                         (17, ["#0d0626", "#4b1a6e", "#ffd166"]),
                         (18, ["#160a33", "#4b1a6e", "#ff2e88"])):
        sky_base(seed, colors)
    print("skies ready", flush=True)
    jobs = [(i, out_dir) for i in range(NFRAMES)]
    with Pool(2) as pool:
        for n, _ in enumerate(pool.imap_unordered(_worker, jobs, chunksize=8)):
            if (n + 1) % 100 == 0:
                print("rendered %d/%d" % (n + 1, NFRAMES), flush=True)
    print("done: %d frames in %s" % (NFRAMES, out_dir))

if __name__ == "__main__":
    main()
