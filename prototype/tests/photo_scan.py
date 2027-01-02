"""Checks the photo scanner's rules and its written analysis without the model: a stand-in gives the scores.

  py tests/photo_scan.py
"""
import io, json, os, re, sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from veritas import analysis
from veritas.realmedia import RULES, RealDetector

bad = 0
def check(name, ok, more=""):
    global bad
    bad += not ok
    print("ok   " if ok else "FAIL ", name, "" if ok else more)


def detector(whole, spots=None, shared=None, kit=2, ref=True):
    d = RealDetector.__new__(RealDetector)
    d.why, d.rules, d.unsure, d.likely = "", RULES[kit], -1.107, 2.504
    path = os.path.join(HERE, "..", "real_photo_kit_v2", "results", "reference.json")
    d.ref = json.load(open(path, encoding="utf-8")) if ref else None
    d._scores = lambda views, reposted=False: [whole if shared is None else shared] if reposted else [whole] if len(views) == 1 else list(spots or [whole] * 5)
    return d


def raw(plain=False, **save):
    a = np.full((600, 800, 3), 200, np.uint8) if plain else (np.linspace(40, 200, 800)[None, :, None] + np.random.default_rng(1).normal(0, 15, (600, 800, 3))).clip(0, 255).astype(np.uint8)
    if plain:
        a[:150] = np.linspace(0, 120, 800)[None, :, None] + np.random.default_rng(1).normal(20, 8, (150, 800, 3)).clip(0, 60)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG", **save)
    return b.getvalue()


go = lambda d, r=None: d.scan(r or raw(), explain=True)
text = lambda r: " ".join([r["analysis"]["lead"], r["analysis"]["note"]] + [p["text"] for p in r["analysis"]["points"]])

ai, close, unsure, real = go(detector(3.87, [3.1, 4.2, 3.9, 3.6, 3.3])), go(detector(2.7, [2.9, 2.6, 1.0, 3.0, 2.8])), go(detector(0.5)), go(detector(-3.9))
check("levels", [r["level"] for r in (ai, close, unsure, real)] == ["ai", "ai", "unsure", "real"])
check("close-ups that disagree hold it back", go(detector(3.9, [-3, -3, 3.9, -2, 3]))["doubt"])
check("a plain picture needs more", go(detector(2.9), raw(True))["level"] == "unsure" and go(detector(3.9), raw(True))["level"] == "ai")
check("a video frame needs more", detector(2.7).scan(raw(), True)["level"] == "unsure" and detector(3.2).scan(raw(), True)["level"] == "ai")
check("no analysis unless asked", "analysis" not in detector(3.9).scan(raw()) and "analysis" not in detector(3.9).scan(raw(), True))
check("every picture is told something different", len({text(r) for r in (ai, close, unsure, real)}) == 4 and len({r["analysis"]["lead"] for r in (ai, close, unsure, real)}) == 4)
check("two pictures with the same verdict differ too", text(ai) != text(go(detector(3.5, [3.6, 3.1, 3.2, 3.0, 3.9]))))
check("names the right close-up", "strongest in the top right" in ai["analysis"]["lead"] and "top right looks most like AI (4.20)" in text(ai) and "top left looks least like it (3.10)" in text(ai))
check("counts the close-ups", "four of five" in close["analysis"]["lead"] and "top left, top right, bottom left and bottom right" in text(close))
check("says when it is close", "small margin" in close["analysis"]["lead"] and "close to the limit" in close["analysis"]["note"])
check("says when sharing changes the answer", "would change the answer from “Looks AI-made” to “Not sure”" in text(go(detector(3.0, shared=1.0))) and "same answer" in text(ai))
check("real is never called proof", "not proof" in real["analysis"]["note"])
label = go(detector(-3.9), raw(pnginfo=(lambda p: (p.add_text("parameters", "a cat"), p)[1])(__import__("PIL.PngImagePlugin", fromlist=["x"]).PngInfo())))
check("a label in the file decides, and the analysis says the picture did not", label["level"] == "ai" and "would not have settled it" in label["analysis"]["lead"])
check("works without reference scores", "final test" not in text(go(detector(3.9, ref=False))) and not re.search(r"None(?! of the)", text(go(detector(3.9, ref=False)))))
d = detector(0).ref
check("reference scores only fall", all(all(a >= b for a, b in zip(v, v[1:])) for v in d["at_least"].values()) and len({len(v) for v in d["at_least"].values()} | {len(d["score"])}) == 1)
every = [go(detector(w, [w + k for k in (-1, .5, 0, 1, -.4)], w - q), raw(p)) for w in np.arange(-6.5, 6.6, .5) for q in (0, 2) for p in (False, True)]
broken = [m[0] for r in every for m in [re.search(r".{0,40}(nan|None(?! of the)|\{|\}|  |\.\.).{0,20}", text(r))] if m]
check("no broken text at any score", not broken, str(broken[:3]))
check("shares read well", [analysis.part(x) for x in (0, .0004, .002, .4, 1)] == ["almost none", "almost none", "about 2 in 1,000", "40%", "nearly all"])
print("all passed" if not bad else f"{bad} failed")
sys.exit(bool(bad))
