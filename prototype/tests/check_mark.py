"""The Gemini star: found when it is there, not invented when it is not. Run: py tests/check_mark.py"""
import os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from veritas.aimark import has_mark, star


def scene(seed, w=1200, h=800, noise=4.0):
    r = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w]
    a = 90 + 50 * np.sin(x / r.uniform(90, 200)) * np.cos(y / r.uniform(90, 200)) + r.normal(0, noise, (h, w))
    return np.repeat(a[..., None], 3, 2)


def put(a, see_through, from_right=0.16, from_low=0.16):
    a, h, w = a.copy(), *a.shape[:2]
    t = star(0.033 * h)
    n, y, x = len(t), round(h - from_low * h), round(w - from_right * h)
    p = a[y - n // 2:y - n // 2 + n, x - n // 2:x - n // 2 + n]
    p += (255 - p) * (t * see_through)[..., None]
    return a


pic = lambda a: Image.fromarray(a.round().clip(0, 255).astype("uint8"))
bad = 0
for name, want, make in (
        ("star where Google puts it", True, lambda i: put(scene(i), 0.3)),
        ("star at half the size", True, lambda i: np.asarray(pic(put(scene(i), 0.3)).resize((600, 400), Image.LANCZOS), float)),
        ("no star", False, scene),
        ("solid white star, like a button", False, lambda i: put(scene(i), 1.0)),
        ("star in the middle of the picture", False, lambda i: put(scene(i), 0.3, 0.7, 0.5))):
    got = sum(has_mark(pic(make(i)), False) for i in range(10))
    ok = got == (10 if want else 0)
    bad += not ok
    print("ok  " if ok else "FAIL", name, f"{got} of 10 found")
sys.exit(bool(bad))
