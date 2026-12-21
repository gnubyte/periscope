"""Make Periscope's app icons from the logo artwork.

    python3 app/scripts/make-icons.py          # needs Pillow and numpy

Reads app/build/logo-source.png: a white rounded-square tile with a magnifying glass, on a dark background with a
baked-in shadow. The logo is the tile. This script finds the tile's edges and corner radius, cuts it out with a clean
anti-aliased rounded-rectangle mask (the background and the shadow are dropped), and writes:

    app/build/icon.png                     1024 px, macOS icon grid: the tile is 824 px, centred, with a soft shadow
    app/build/icon.icns                    macOS: 16, 32, 128, 256 and 512 px, each also at @2x (up to 1024 px)
    app/build/icon.ico                     Windows: 16 to 256 px, the tile filling the square
    app/renderer/assets/periscope-icon.png 512 px copy of icon.png (the Dock icon when run with npm start)
    app/renderer/assets/periscope-mark.png 512 px tile with no margin (window icon, favicon, header mark)

The tile in the artwork is a little wider than tall (about 651 x 632 px). An app icon is square, so the tile is
scaled to 824 px wide and the plain white bands above and below the magnifying glass are stretched by the
missing few pixels. The glass itself is never stretched.
"""
from __future__ import annotations

import io
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

APP = Path(__file__).resolve().parents[1]
SRC = APP / "build" / "logo-source.png"
CANVAS = 1024
BODY = 824                     # Apple's icon grid: an 824 px body on a 1024 px canvas (100 px margin)
SHADOW = dict(offset=10, blur=10, opacity=0.30)   # a soft drop shadow, like Apple's icon template
EDGE_INSET = 4                 # px of the artwork's own anti-aliased tile edge that are replaced by the background


# ------------------------------------------------------------------------------------------- finding the tile
def _edge(profile: np.ndarray, start: int, step: int, outside: float, inside: float) -> float:
    """Where `profile` (luminance along a line) crosses from the background into the tile, to a fraction of a pixel.
    The first pixel past the midpoint is partly covered; its coverage says where in it the edge is."""
    mid = (outside + inside) / 2
    i = start
    while 0 <= i < len(profile):
        if profile[i] >= mid:
            c = float(np.clip((profile[i] - outside) / (inside - outside), 0, 1))
            return i + (1 - c) if step > 0 else i + c
        i += step
    raise ValueError("no tile edge found")


def find_box(lum: np.ndarray) -> tuple[float, float, float, float]:
    """The tile's left, top, right and bottom edges, averaged over the straight middle of each side."""
    h, w = lum.shape
    cx, cy = w // 2, h // 2
    # rough box first (anything much brighter than the corner background)
    bright = lum > (lum[:40, :40].mean() + 255) / 2
    ys, xs = np.where(bright)
    l0, r0, t0, b0 = xs.min(), xs.max(), ys.min(), ys.max()
    span_y = range(int(t0 + (b0 - t0) * 0.3), int(b0 - (b0 - t0) * 0.3))
    span_x = range(int(l0 + (r0 - l0) * 0.3), int(r0 - (r0 - l0) * 0.3))
    L, R, T, B = [], [], [], []
    for y in span_y:
        row = lum[y]
        L.append(_edge(row, l0 - 25, 1, np.median(row[l0 - 30:l0 - 8]), np.median(row[l0 + 15:l0 + 40])))
        R.append(_edge(row, r0 + 25, -1, np.median(row[r0 + 8:r0 + 30]), np.median(row[r0 - 40:r0 - 15])))
    for x in span_x:
        col = lum[:, x]
        T.append(_edge(col, t0 - 25, 1, np.median(col[t0 - 30:t0 - 8]), np.median(col[t0 + 15:t0 + 40])))
        B.append(_edge(col, b0 + 25, -1, np.median(col[b0 + 8:b0 + 30]), np.median(col[b0 - 40:b0 - 15])))
    return float(np.mean(L)), float(np.mean(T)), float(np.mean(R)), float(np.mean(B))


def _sample(lum: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    return (lum[y0, x0] * (1 - fx) * (1 - fy) + lum[y0, x0 + 1] * fx * (1 - fy)
            + lum[y0 + 1, x0] * (1 - fx) * fy + lum[y0 + 1, x0 + 1] * fx * fy)


def find_radius(lum: np.ndarray, box: tuple[float, float, float, float]) -> list[float]:
    """Each corner's radius: points on the corner's curve (found along rays from inside the corner) fitted with a
    circle by least squares."""
    L, T, R, B = box
    guess = 0.19 * (R - L)
    radii = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        ccx = (L + guess) if sx < 0 else (R - guess)
        ccy = (T + guess) if sy < 0 else (B - guess)
        pts = []
        for a in np.linspace(0.15, np.pi / 2 - 0.15, 60):
            dx, dy = sx * np.cos(a), sy * np.sin(a)
            ts = np.arange(guess * 0.6, guess * 1.6, 0.25)   # start past the middle of the corner (away from the glyph)
            v = _sample(lum, ccx + dx * ts, ccy + dy * ts)
            mid = (np.median(v[:15]) + np.median(v[-30:])) / 2
            i = int(np.argmax(v < mid))
            t = ts[i - 1] + (v[i - 1] - mid) / (v[i - 1] - v[i]) * (ts[i] - ts[i - 1])
            pts.append((ccx + dx * t, ccy + dy * t))
        p = np.array(pts)
        A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
        c, *_ = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)
        radii.append(float(np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2)))
    return radii


# ------------------------------------------------------------------------------------------- drawing
def round_rect_alpha(w: int, h: int, x0: float, y0: float, x1: float, y1: float, r: float) -> np.ndarray:
    """Coverage (0..1) of a rounded rectangle, anti-aliased over one pixel (from the signed distance to its edge)."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 - r, (y1 - y0) / 2 - r
    qx, qy = np.abs(xs - cx) - hx, np.abs(ys - cy) - hy
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    return np.clip(0.5 - d, 0, 1)


def clean_tile(rgb: np.ndarray, box, radius: float) -> np.ndarray:
    """The artwork with everything outside the tile (and the tile's own soft edge) replaced by the tile's background,
    so the new mask, not the old edge, decides the outline. The background is white with a faint top-to-bottom
    gradient: it is measured row by row."""
    h, w, _ = rgb.shape
    L, T, R, B = box
    inside = round_rect_alpha(w, h, L + EDGE_INSET, T + EDGE_INSET, R - EDGE_INSET, B - EDGE_INSET,
                              max(radius - EDGE_INSET, 1)) >= 1
    lum = rgb.mean(2)
    plain = inside & (lum > 240) & (np.ptp(rgb, axis=2) < 12)      # white-ish and grey: background, not the glass
    bg = np.zeros((h, 3))
    rows = [y for y in range(h) if plain[y].sum() >= 20]
    for y in rows:
        bg[y] = np.median(rgb[y][plain[y]], axis=0)
    # rows with too few background pixels (none expected inside the tile) take the nearest measured row
    for y in range(h):
        if not plain[y].sum() >= 20:
            bg[y] = bg[min(rows, key=lambda r: abs(r - y))]
    k = np.ones(9) / 9
    bg = np.stack([np.convolve(np.pad(bg[:, c], 4, mode="edge"), k, mode="valid") for c in range(3)], 1)
    out = np.repeat(bg[:, None, :], w, axis=1)
    out[inside] = rgb[inside]
    return out


def glyph_rows(rgb: np.ndarray, box, radius: float) -> tuple[int, int]:
    """The first and last rows of the tile that hold anything but background (the magnifying glass)."""
    L, T, R, B = box
    h, w, _ = rgb.shape
    inside = round_rect_alpha(w, h, L + 8, T + 8, R - 8, B - 8, radius - 8) >= 1
    lum = rgb.mean(2)
    ref = np.array([np.median(lum[y][inside[y]]) if inside[y].any() else 255 for y in range(h)])
    ink = inside & (np.abs(lum - ref[:, None]) > 6)
    ys = np.where(ink.sum(1) > 2)[0]
    return int(ys.min()), int(ys.max())


def square_body(src: Image.Image, box, radius: float, size: int) -> tuple[Image.Image, float]:
    """The tile, cut out and made square: `size` x `size` RGBA. Returns it and the corner radius used."""
    rgb = np.asarray(src.convert("RGB")).astype(np.float64)
    L, T, R, B = box
    g0, g1 = glyph_rows(rgb, box, radius)
    clean = Image.fromarray(np.clip(clean_tile(rgb, box, radius) + 0.5, 0, 255).astype(np.uint8))
    s = size / (R - L)
    hs = round((B - T) * s)
    scaled = clean.resize((size, hs), Image.LANCZOS, box=(L, T, R, B))
    # stretch the plain bands above and below the glyph (12 px of margin each side) to make up the height
    extra = size - hs
    top = max(int((g0 - 12 - T) * s), 1)
    bot = min(int((g1 + 12 - T) * s), hs - 1)
    add_top = extra // 2
    add_bot = extra - add_top
    parts = [scaled.crop((0, 0, size, top)).resize((size, top + add_top), Image.LANCZOS),
             scaled.crop((0, top, size, bot)),
             scaled.crop((0, bot, size, hs)).resize((size, hs - bot + add_bot), Image.LANCZOS)]
    body = Image.new("RGB", (size, size))
    y = 0
    for p in parts:
        body.paste(p, (0, y))
        y += p.height
    r = radius * s
    alpha = round_rect_alpha(size, size, 0, 0, size, size, r)
    out = body.convert("RGBA")
    out.putalpha(Image.fromarray((alpha * 255 + 0.5).astype(np.uint8)))
    return out, r


def on_canvas(body: Image.Image, canvas: int, shadow: dict | None) -> Image.Image:
    """`body` centred on a transparent `canvas`, over a soft shadow when `shadow` is given."""
    out = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    at = ((canvas - body.width) // 2, (canvas - body.height) // 2)
    if shadow:
        a = Image.new("L", (canvas, canvas), 0)
        a.paste(body.getchannel("A"), (at[0], at[1] + shadow["offset"]))
        a = a.filter(ImageFilter.GaussianBlur(shadow["blur"]))
        a = a.point(lambda v: int(v * shadow["opacity"] + 0.5))
        sh = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
        sh.putalpha(a)
        out = Image.alpha_composite(out, sh)
    layer = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    layer.paste(body, at)
    return Image.alpha_composite(out, layer)


def shrink(im: Image.Image, size: int) -> Image.Image:
    """A smaller copy, resized in premultiplied alpha so transparent edges don't pick up a dark fringe."""
    a = np.asarray(im).astype(np.float64) / 255
    pre = Image.fromarray((np.dstack([a[..., :3] * a[..., 3:4], a[..., 3]]) * 255 + 0.5).astype(np.uint8), "RGBA")
    small = np.asarray(pre.resize((size, size), Image.LANCZOS)).astype(np.float64) / 255
    al = small[..., 3:4]
    rgb = np.where(al > 0, small[..., :3] / np.maximum(al, 1e-6), 0)
    return Image.fromarray((np.clip(np.dstack([rgb, al]), 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")


# ------------------------------------------------------------------------------------------- icon files
# (type, pixel size) in the order iconutil writes a full .iconset: 16, 32, 128, 256, 512 pt, each at 1x and @2x
ICNS_TYPES = [(b"icp4", 16), (b"ic11", 32), (b"icp5", 32), (b"ic12", 64), (b"ic07", 128), (b"ic13", 256),
              (b"ic08", 256), (b"ic14", 512), (b"ic09", 512), (b"ic10", 1024)]


def write_icns(icon: Image.Image, path: Path) -> None:
    pngs = {}
    for _, px in ICNS_TYPES:
        if px not in pngs:
            buf = io.BytesIO()
            (icon if px == icon.width else shrink(icon, px)).save(buf, "PNG", optimize=True)
            pngs[px] = buf.getvalue()
    entries = [(t, pngs[px]) for t, px in ICNS_TYPES]
    toc = b"TOC " + struct.pack(">I", 8 + 8 * len(entries)) + b"".join(
        t + struct.pack(">I", 8 + len(d)) for t, d in entries)
    body = toc + b"".join(t + struct.pack(">I", 8 + len(d)) + d for t, d in entries)
    path.write_bytes(b"icns" + struct.pack(">I", 8 + len(body)) + body)


def main() -> int:
    src = Image.open(SRC)
    lum = np.asarray(src.convert("RGB")).astype(np.float64).mean(2)
    box = find_box(lum)
    radii = find_radius(lum, box)
    radius = float(np.mean(radii))
    L, T, R, B = box
    print(f"tile: left {L:.2f} top {T:.2f} right {R:.2f} bottom {B:.2f} ({R - L:.1f} x {B - T:.1f} px), "
          f"corner radius {radius:.1f} px (corners {', '.join(f'{r:.1f}' for r in radii)})")

    body, r = square_body(src, box, radius, BODY)
    icon = on_canvas(body, CANVAS, SHADOW)
    build = APP / "build"
    icon.save(build / "icon.png", optimize=True)
    write_icns(icon, build / "icon.icns")
    print(f"icon.png: {CANVAS} px, tile {BODY} px with corner radius {r:.1f} px")

    # Windows and the in-app mark: the tile fills the square (a 2 % margin keeps its edge off the border)
    tight_body, _ = square_body(src, box, radius, 1004)
    tight = on_canvas(tight_body, 1024, None)
    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    ico_imgs = [shrink(tight, s) for s in ico_sizes]
    ico_imgs[-1].save(build / "icon.ico", format="ICO", sizes=[(s, s) for s in ico_sizes],
                      append_images=ico_imgs[:-1])
    assets = APP / "renderer" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shrink(icon, 512).save(assets / "periscope-icon.png", optimize=True)
    shrink(tight, 512).save(assets / "periscope-mark.png", optimize=True)

    # read the files back
    icns = Image.open(build / "icon.icns")
    got = sorted(icns.info["sizes"], key=lambda s: (s[0] * s[2], s[2]))
    print("icon.icns sizes (pt, pt, scale):", got)
    print("icon.ico sizes:", sorted(Image.open(build / "icon.ico").info["sizes"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
