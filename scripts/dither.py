#!/usr/bin/env python3
"""Crop, resize and dither a photo for the website (light background).

Needs only Pillow and NumPy (both long-established).

Examples
  python3 scripts/dither.py img/allisonkoh.jpg --all
  python3 scripts/dither.py img/allisonkoh.jpg -m atkinson --crop 0.1 0 0.9 0.8 -w 480
  python3 scripts/dither.py img/allisonkoh.jpg -m bayer8 --ink "#1a1a2e" --paper "#f7f3ea"

--crop takes fractions: left top right bottom (0-1). Default is a centred square.
Output is a 2-colour PNG (ink on paper), saved to img/dithered/ by default.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Error-diffusion kernels: (dx, dy, weight), divided by divisor
DIFFUSION = {
    "floyd-steinberg": (16, [(1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)]),
    "false-floyd-steinberg": (8, [(1, 0, 3), (0, 1, 3), (1, 1, 2)]),
    "jarvis-judice-ninke": (48, [(1, 0, 7), (2, 0, 5), (-2, 1, 3), (-1, 1, 5), (0, 1, 7),
                                 (1, 1, 5), (2, 1, 3), (-2, 2, 1), (-1, 2, 3), (0, 2, 5),
                                 (1, 2, 3), (2, 2, 1)]),
    "stucki": (42, [(1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4),
                    (2, 1, 2), (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1)]),
    "burkes": (32, [(1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4),
                    (2, 1, 2)]),
    "sierra": (32, [(1, 0, 5), (2, 0, 3), (-2, 1, 2), (-1, 1, 4), (0, 1, 5), (1, 1, 4),
                    (2, 1, 2), (-1, 2, 2), (0, 2, 3), (1, 2, 2)]),
    "two-row-sierra": (16, [(1, 0, 4), (2, 0, 3), (-2, 1, 1), (-1, 1, 2), (0, 1, 3),
                            (1, 1, 2), (2, 1, 1)]),
    "sierra-lite": (4, [(1, 0, 2), (-1, 1, 1), (0, 1, 1)]),
    # Atkinson spreads only 6/8 of the error: lighter, higher-contrast, classic Mac look
    "atkinson": (8, [(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)]),
}


def bayer(n):
    m = np.array([[0]])
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size


CLUSTERED_DOT = np.array([[12, 5, 6, 13], [4, 0, 1, 7], [11, 3, 2, 8], [15, 10, 9, 14]])


def threshold_map(img, m, n=2):
    h, w = img.shape
    t = np.tile(m, (h // m.shape[0] + 1, w // m.shape[1] + 1))[:h, :w]
    return np.clip(np.floor(img * (n - 1) + t), 0, n - 1).astype(np.uint8)


def error_diffusion(img, name, n=2, serpentine=True):
    div, kernel = DIFFUSION[name]
    a = img.copy()
    h, w = a.shape
    pad = 2
    buf = np.zeros((h + pad, w + 2 * pad))
    buf[:h, pad:pad + w] = a
    for y in range(h):
        flip = serpentine and y % 2 == 1
        xs = range(w - 1, -1, -1) if flip else range(w)
        row = buf[y]
        for x in xs:
            old = row[x + pad]
            new = min(max(round(old * (n - 1)), 0), n - 1) / (n - 1)
            row[x + pad] = new
            err = (old - new) / div
            if err:
                for dx, dy, wt in kernel:
                    buf[y + dy, x + pad + (-dx if flip else dx)] += err * wt
    return np.rint(buf[:h, pad:pad + w] * (n - 1)).astype(np.uint8)


def dither(img, method, n=2, seed=0):
    """Returns palette indices 0..n-1 (0 = darkest)."""
    if method in DIFFUSION:
        return error_diffusion(img, method, n)
    if method.startswith("bayer"):
        return threshold_map(img, bayer(int(method[5:])), n)
    if method == "clustered-dot":
        return threshold_map(img, (CLUSTERED_DOT + 0.5) / 16, n)
    if method == "random":
        return threshold_map(img, np.random.default_rng(seed).random(img.shape), n)
    if method == "threshold":
        return threshold_map(img, np.full((1, 1), 0.5), n)
    raise ValueError(method)


METHODS = list(DIFFUSION) + ["bayer2", "bayer4", "bayer8", "bayer16",
                             "clustered-dot", "random", "threshold"]


def prepare(path, crop, width, contrast, gamma):
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    W, H = im.size
    if crop:
        l, t, r, b = crop
        im = im.crop((int(l * W), int(t * H), int(r * W), int(b * H)))
    else:
        s = min(W, H)
        im = im.crop(((W - s) // 2, (H - s) // 2, (W + s) // 2, (H + s) // 2))
    im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im = ImageOps.autocontrast(im, cutoff=contrast)
    a = np.asarray(im, dtype=np.float64) / 255.0
    return a ** gamma  # gamma < 1 lightens midtones, suits a light page


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def save(idx, out, colours, scale):
    im = Image.fromarray(idx, "P")
    im.putpalette([c for h in colours for c in hex_rgb(h)])
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, optimize=True)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("-m", "--method", default="atkinson", choices=METHODS)
    p.add_argument("--all", action="store_true", help="render every method for comparison")
    p.add_argument("--crop", type=float, nargs=4, metavar=("L", "T", "R", "B"))
    p.add_argument("-w", "--width", type=int, default=400, help="dither width in px")
    p.add_argument("--scale", type=int, default=1, help="nearest-neighbour upscale for chunky pixels")
    p.add_argument("--contrast", type=float, default=1.0, help="autocontrast cutoff %%")
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--ink", default="#06284A")
    p.add_argument("--paper", default="#E6F8FF", help="match your site background")
    p.add_argument("--dark", action="store_true",
                   help="dark-mode preset: purple background, pink midtones, cyan highlights")
    p.add_argument("--colours", nargs="+", metavar="HEX",
                   help="custom palette, darkest to lightest (2+ colours)")
    p.add_argument("--suffix", default="")
    p.add_argument("-o", "--outdir", default="img/dithered")
    a = p.parse_args()

    img = prepare(a.input, a.crop, a.width, a.contrast, a.gamma)
    if a.colours:
        colours = a.colours
    elif a.dark:
        colours, a.suffix = ["#1a0933", "#ff4fb0", "#32fbe2"], a.suffix or "-dark"
    else:
        colours = [a.ink, a.paper]
    stem = Path(a.input).stem
    for m in (METHODS if a.all else [a.method]):
        save(dither(img, m, len(colours)), Path(a.outdir) / f"{stem}-{m}{a.suffix}.png", colours, a.scale)


if __name__ == "__main__":
    main()
