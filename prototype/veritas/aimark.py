"""Finds Google's visible Gemini mark: a small see-through white star with four points, near the bottom right corner.

Shared copies usually lose the "made with AI" label inside the file, but they keep this mark. Three things must agree:
the shape fits, the outline runs the right way all around, and the brightness fits see-through white (a solid white or
coloured star, as on a button, does not). Google always puts it equally far from both edges, so there the fit may be weaker."""
from __future__ import annotations

import numpy as np
from PIL import Image

WORK = 720                                                   # shorter side it works at
SIZES = (8, 9.5, 11, 13, 15, 18, 21, 25, 30, 35, 42)         # centre to tip, in pixels
PLACE_BONUS = 0.10                                           # the fit counts this much more where Google puts the mark
CLEAR, FAINT = 0.80, 0.70    # in a test on 1,061 genuine photos and 88 screenshots, none reached CLEAR and 15 reached FAINT
SEE_THROUGH = (0.15, 0.75)


def star(r: float, fine: int = 4) -> np.ndarray:
    n = int(r * 1.25) + 1
    g = (np.arange(-n * fine, n * fine + fine) + 0.5 - fine / 2) / fine / r
    x, y = np.meshgrid(g, g)
    k = 2 * n + 1
    return ((np.abs(x) ** 0.58 + np.abs(y) ** 0.58) <= 1).astype(float).reshape(k, fine, k, fine).mean((1, 3))


STARS = {r: star(r) for r in SIZES}


def find_mark(im: Image.Image) -> dict | None:
    """The best candidate: fit (0 to 1), strength (how see-through), in_place, x, y and size as shares of the shorter side."""
    k = WORK / min(im.size)
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    s = min(im.size)
    c = int(s * 0.3)
    a = np.asarray(im.convert("L").crop((im.width - c, im.height - c, im.width, im.height)), float)
    size = next(n for n in (128, 160, 180, 200, 216, 240, 256, 288, 320, 360, 384, 400) if n >= c + len(STARS[SIZES[-1]]))
    F = lambda m: np.fft.rfft2(m, (size, size))
    gy, gx = np.gradient(a)
    e = np.hypot(gx, gy) + 2.0
    A, AA, X, Y = F(a), F(a * a), F(gx / e), F(gy / e)
    best = None
    for r, t in STARS.items():
        n = len(t)
        if not 0.012 * s <= r <= 0.06 * s or n >= c:
            continue
        over = lambda P, m: np.fft.irfft2(P * np.conj(F(m)), (size, size))[:c - n + 1, :c - n + 1]      # slide m over the corner
        mean = over(A, np.ones_like(t)) / t.size
        spread = np.sqrt(np.maximum(over(AA, np.ones_like(t)) - t.size * mean ** 2, t.size * 4.0))
        z = t - t.mean()
        z /= np.sqrt((z ** 2).sum())
        shape = over(A, z) / spread
        ty, tx = np.gradient(t)
        g = np.hypot(tx, ty)
        w = g > 0.25 * g.max()
        g = np.where(w, g, 1)
        outline = (over(X, np.where(w, tx / g, 0)) + over(Y, np.where(w, ty / g, 0))) / w.sum()
        fit = np.sqrt(np.maximum(shape, 0) * np.maximum(outline, 0))
        inside, ring = t > 0.99, t < 0.01
        lit, dark = over(A, inside.astype(float)) / inside.sum(), over(A, ring.astype(float)) / ring.sum()
        strength = (lit - dark) / np.maximum(255 - dark, 1)
        ok = (strength > SEE_THROUGH[0]) & (strength < SEE_THROUGH[1]) & (dark < 225)
        yy, xx = np.mgrid[:c - n + 1, :c - n + 1]
        right, low = c - xx - n / 2, c - yy - n / 2
        place = np.abs(right - low) <= 0.012 * s
        rank = np.where(ok, fit + np.where(place, PLACE_BONUS, 0), 0)
        i = np.unravel_index(rank.argmax(), rank.shape)
        if best is None or rank[i] > best["rank"]:
            best = dict(rank=float(rank[i]), fit=round(float(fit[i]), 3), strength=round(float(strength[i]), 2), in_place=bool(place[i]),
                        x=round(float(right[i]) / s, 3), y=round(float(low[i]) / s, 3), size=round(r / s, 3))
    return best


def has_mark(im: Image.Image, suspicious: bool) -> bool:
    """A faint match only counts when the picture already looks suspicious for another reason."""
    b = find_mark(im)
    return b is not None and b["rank"] >= (FAINT if suspicious else CLEAR)
