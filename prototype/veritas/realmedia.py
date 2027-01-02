"""Scan a real picture, or frames from a real video, that someone opened on the page. Optional and separate from the agent.

The agent's own detectors only know the simulated feed: on real photos they wrongly flag most of them, so they are never
used here. This uses the model trained with real_photo_kit_v2 (ViT-S/16, 21.8 million parameters), which needs PyTorch.
Files stay in memory: nothing is saved, logged or sent anywhere.
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageStat

from . import analysis
from .aimark import find_mark, has_mark

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.normpath(os.path.join(HERE, "..", "..", "real_photo_kit_v2"))
Image.init()
FORMATS = [f for f in ("JPEG", "PNG", "WEBP", "AVIF", "BMP", "TIFF") if f in Image.OPEN]     # the JPEG reader also opens phone "MPO" files
MAX_PIXELS, MIN_SIDE = 80_000_000, 200
SCREEN = 0.25                    # share of perfectly flat 8 x 8 blocks above which it could be a screenshot or graphic
TEXT, PLAIN = 0.2, 3.0           # for those: most text-like blocks allowed, and the score needed without text
SECTIONS = 0.0                   # score the middle one of five close-up sections must reach before a picture is called AI
# Each version of the model has its own scale, so these belong to the version of the kit that made it. sure: score needed for a
# screenshot-like picture with text. frame: score a video frame needs. ring: how fast the ring empties below and fills above the limit.
RULES = {1: dict(sure=5.0, frame=0.0, ring=(6.0, 6.0)), 2: dict(sure=3.5, frame=3.0, ring=(4.0, 1.0))}
GENERATORS = ("midjourney", "stable diffusion", "dall-e", "dall·e", "dalle", "firefly", "imagen", "comfyui", "automatic1111",
              "novelai", "invokeai", "flux", "ideogram", "leonardo.ai", "gpt-4o", "openai", "recraft", "seedream")
AI_SOURCE = (b"trainedAlgorithmicMedia", b"compositeWithTrainedAlgorithmicMedia")


class CannotScan(ValueError):
    """The message is shown to the person as it is."""


class RealDetector:
    def __init__(self, folder: str | None = None):
        folder = folder or os.path.join(KIT, "results")
        self.weights, notes = os.path.join(folder, "veritas_real.pt"), os.path.join(folder, "results.json")
        self.lock, self.net, self.why = threading.Lock(), None, ""
        if not (os.path.isfile(self.weights) and os.path.isfile(notes)):
            self.why = "The real-photo model is missing. Put veritas_real.pt and results.json in real_photo_kit_v2/results."
            return
        try:
            import torch                                                                   # noqa: F401
        except ImportError:
            self.why = "Scanning real files needs PyTorch. Install it with: py -m pip install torch"
            return
        with open(notes, encoding="utf-8") as fh:
            r = json.load(fh)
        lim = r["limits"][r["chosen"]]
        self.likely, self.unsure = float(lim["1"]), float(lim["5"])       # 1% and 5% of genuine photos score above these
        self.rules, self.ref = RULES[r.get("kit", 1)], None
        known = os.path.join(folder, "reference.json")                     # how known pictures scored; version 1 has none
        if os.path.isfile(known):
            with open(known, encoding="utf-8") as fh:
                self.ref = json.load(fh)

    def _load(self):
        import torch
        if KIT not in sys.path:
            sys.path.append(KIT)
        import kit
        net = kit.make_model()
        # weights_only: a model file can hold numbers, never code
        net.load_state_dict({k: v.float() for k, v in torch.load(self.weights, weights_only=True, map_location="cpu").items()})
        self.kit, self.torch, self.net = kit, torch, net.eval()

    def _scores(self, views, reposted: bool = False) -> list[float]:
        with self.lock:
            if self.net is None:
                self._load()
            with self.torch.inference_mode():
                return [float(x) for x in self.net(self.torch.stack([self.kit.tensor(self.kit.view_test(v, reposted, 0)) for v in views]))]

    def score(self, im: Image.Image) -> float:
        """Higher means more like AI. The picture is prepared exactly as the training and exam pictures were."""
        return self._scores([_shrink(im)])[0]

    def spots(self, im: Image.Image) -> list[float]:
        """The scores of five overlapping close-ups: top left, top right, centre, bottom left, bottom right."""
        im = _shrink(im)
        s = int(min(im.size) * 0.6)
        at = [(int((im.width - s) * x), int((im.height - s) * y)) for x, y in ((0, 0), (1, 0), (0.5, 0.5), (0, 1), (1, 1))]
        return self._scores([im.crop((x, y, x + s, y + s)) for x, y in at])

    def limits(self, frame: bool):
        """Video compression pushes genuine frames up a little, so a frame has to clear a higher bar. Version 2: of pictures
        compressed like a video frame, 0.8% of 1,800 genuine ones and 92% of 1,155 AI ones pass it."""
        return (self.likely, self.rules["frame"]) if frame else (self.unsure, self.likely)

    def share(self, s: float, high: float) -> float:
        """How much of the ring on the page is filled: half at the limit. Not a probability."""
        return min(1.0, max(0.02, 0.5 + 0.5 * math.tanh((s - high) / self.rules["ring"][int(s > high)])))

    def scan(self, raw: bytes, frame: bool = False, explain: bool = False) -> dict:
        """explain: also measure what the verdict does not need, and put everything into words."""
        if self.why:
            raise CannotScan(self.why)
        im, notes, size, form = open_picture(raw)
        if max(ImageStat.Stat(im.resize((64, 64))).stddev) < 3:
            raise CannotScan("This picture is almost one flat colour, so there is nothing to measure.")
        steps, began = [], time.perf_counter()

        def did(check, **k):
            nonlocal began
            steps.append(dict(check=check, ms=round(1000 * (time.perf_counter() - began), 1), **k))
            began = time.perf_counter()

        did("file", ai=any(n["ai"] for n in notes))
        s, (low, high) = self.score(im), self.limits(frame)
        did("whole", score=round(s, 2))
        mark = not frame and has_mark(im, s > low)
        if mark:
            notes.append(dict(text="Google's Gemini star is in the bottom right corner, so Google's AI made or edited it.", ai=True))
        did("mark", found=mark)
        level = "ai" if s > high else "unsure" if s > low else "real"
        # Screenshots are the genuine pictures most often called AI. So a picture with large plain areas is only
        # called AI on stronger evidence: a clear score and little text, or a very high score. Otherwise say "not sure".
        flat = flat_share(im, frame) if level != "real" else None
        graphic = flat is not None and flat > SCREEN and not (s > self.rules["sure"] or s > PLAIN and text_share(im) < TEXT)
        did("graphic", flat=None if flat is None else round(flat, 3), found=graphic)
        # A soft, blurred background makes genuine portraits look AI-made as a whole. Close up, they still look genuine.
        spots = self.spots(im) if explain or level == "ai" and not graphic else None
        close = sorted(spots)[2] if level == "ai" and not graphic else None
        doubt = close is not None and close <= SECTIONS
        did("close", score=None if close is None else round(close, 2), found=doubt)
        if graphic or doubt:
            level = "unsure"
        if any(n["ai"] for n in notes):                # a maker's label or visible mark outweighs a doubtful look
            level = "ai"
        out = dict(score=round(s, 2), level=level, mark=mark, graphic=graphic, doubt=doubt, limits=[round(low, 2), round(high, 2)], share=round(self.share(s, high), 3), width=size[0], height=size[1])
        if explain:
            out["analysis"] = analysis.write(
                score=s, level=level, low=low, high=high, spots=spots, shared=self._scores([_shrink(im)], True)[0], mark=find_mark(im) if mark else None,
                graphic=graphic, doubt=doubt, flat=flat_share(im) if flat is None else flat, text=text_share(im),
                label=any(n["ai"] for n in notes) and not mark, notes=notes, size=size, kind=form, ref=self.ref)
        return out if frame else dict(out, notes=notes, steps=steps)


def _shrink(im):
    k = 1024 / min(im.size)
    return im if k >= 1 else im.resize((round(im.width * k), round(im.height * k)), Image.BICUBIC)


def _blocks(im):
    k = min(1.0, 1024 / min(im.size))
    a = np.asarray(im.convert("L").resize((round(im.width * k), round(im.height * k)), Image.BICUBIC), np.float32)
    h, w = a.shape[0] // 8, a.shape[1] // 8
    return a[:h * 8, :w * 8].reshape(h, 8, w, 8)


def text_share(im) -> float:
    """Share of the busy 8 x 8 blocks that look like text or interface: one even colour with something of strong contrast on
    it. Median 60% in screenshots, 6% in AI pictures with plain backgrounds, 2% in such photos."""
    b = _blocks(im).transpose(0, 2, 1, 3).reshape(-1, 64)
    b = np.round(b[b.std(1) >= 1])
    if not len(b):
        return 1.0
    v = np.sort(b, 1)
    even = np.max([(np.abs(b - v[:, i:i + 1]) <= 1).mean(1) for i in range(0, 64, 4)], axis=0)
    return float(((even > 0.35) & (np.ptp(b, axis=1) > 60)).mean())


def flat_share(im, frame: bool = False) -> float:
    """Share of the picture with no texture at all. Camera noise makes this rare in photos (median 0.5%); in a test,
    the screenshots had a median of 45%. Black bars beside a video do not count."""
    b = _blocks(im)
    flat, black = b.std((1, 3)) < 1, b.mean((1, 3)) < 18
    return float((flat & ~black).sum() / max(1, (~black).sum())) if frame else float(flat.mean())


def open_picture(raw: bytes):
    try:
        im = Image.open(io.BytesIO(raw), formats=FORMATS)
        size, kind = im.size, im.format
        if size[0] * size[1] > MAX_PIXELS:
            raise CannotScan("This picture is too large. Use one under 80 megapixels.")
        if min(size) < MIN_SIDE:
            raise CannotScan(f"This picture is too small to judge ({size[0]} × {size[1]}). Use one at least {MIN_SIDE} pixels on each side.")
        notes = file_notes(im, raw)
        im.draft("RGB", (2048, 2048))
        im = im.convert("RGBA") if "A" in im.getbands() or "transparency" in im.info else im.convert("RGB")
        if im.mode == "RGBA":
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    except CannotScan:
        raise
    except Exception:                                  # Pillow raises many kinds of error on damaged files
        raise CannotScan("This file could not be opened as a picture. Use a JPEG, PNG, WebP or AVIF.") from None
    return im, notes, size, kind


def file_notes(im, raw: bytes) -> list[dict]:
    """What the file says about itself. Anyone can add, change or remove this, so it supports a verdict, never decides one alone."""
    notes, add = [], lambda text, ai=False: notes.append(dict(text=text, ai=ai))
    exif = im.getexif()
    words = f"{exif.get(0x0131) or ''} {im.info.get('Software') or ''}"[:400]          # not the caption: a photo may show a firefly
    if any(k in raw for k in AI_SOURCE):
        add("The file carries the standard label that says it was made with AI.", True)
    if "parameters" in im.info or "workflow" in im.info or "prompt" in im.info:
        add("The file still holds the prompt or settings of an AI picture tool.", True)
    found = next((g for g in GENERATORS if g in words.lower()), None)
    if found:
        add(f"The file names an AI tool: {found}.", True)
    make, model = (str(exif.get(k) or "").strip("\x00 ")[:40] for k in (0x010F, 0x0110))
    if make or model:
        add(f"The file says it was taken with {model if model.lower().startswith(make.lower()) else (make + ' ' + model).strip()}.")
    if b"c2pa" in raw and b"jumb" in raw:
        add("The file has Content Credentials. VERITAS does not check their signature yet.")
    if not notes:
        add("The file says nothing about where it came from. That is normal after sharing on social media.")
    return notes

