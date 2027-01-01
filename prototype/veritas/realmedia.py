"""Scan a real picture, or frames from a real video, that someone opened on the page. Optional and separate from the agent.

The agent's own detectors only know the simulated feed: on real photos they wrongly flag most of them, so they are never
used here. This uses the model trained with real_photo_kit (ViT-S/16, 21.8 million parameters), which needs PyTorch.
Files stay in memory: nothing is saved, logged or sent anywhere.
"""
from __future__ import annotations

import io
import json
import os
import sys
import threading

import numpy as np
from PIL import Image, ImageStat

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.normpath(os.path.join(HERE, "..", "..", "real_photo_kit"))
Image.init()
FORMATS = [f for f in ("JPEG", "PNG", "WEBP", "AVIF", "BMP", "TIFF") if f in Image.OPEN]     # the JPEG reader also opens phone "MPO" files
MAX_PIXELS, MIN_SIDE = 80_000_000, 200
SCREEN = 0.25                    # share of perfectly flat 8 x 8 blocks above which it is probably a screenshot or graphic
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
            self.why = "The real-photo model is missing. Put veritas_real.pt and results.json in real_photo_kit/results."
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

    def _load(self):
        import torch
        if KIT not in sys.path:
            sys.path.append(KIT)
        import kit
        net = kit.make_model()
        # weights_only: a model file can hold numbers, never code
        net.load_state_dict({k: v.float() for k, v in torch.load(self.weights, weights_only=True, map_location="cpu").items()})
        self.kit, self.torch, self.net = kit, torch, net.eval()

    def score(self, im: Image.Image) -> float:
        """Higher means more like AI. The picture is prepared exactly as the training and exam pictures were."""
        with self.lock:
            if self.net is None:
                self._load()
            if min(im.size) > 1024:
                k = 1024 / min(im.size)
                im = im.resize((round(im.width * k), round(im.height * k)), Image.BICUBIC)
            with self.torch.inference_mode():
                return float(self.net(self.kit.tensor(self.kit.view_test(im, False, 0))[None])[0])

    def limits(self, frame: bool):
        """Video compression pushes genuine frames up a little, so a frame has to clear a higher bar: in a test on 70 genuine
        and 50 AI pictures turned into clips, 0 was passed by no genuine clip and by 92 to 100% of the AI ones."""
        return (self.likely, 0.0) if frame else (self.unsure, self.likely)

    def scan(self, raw: bytes, frame: bool = False) -> dict:
        if self.why:
            raise CannotScan(self.why)
        im, notes, size = open_picture(raw)
        if max(ImageStat.Stat(im.resize((64, 64))).stddev) < 3:
            raise CannotScan("This picture is almost one flat colour, so there is nothing to measure.")
        s, (low, high) = self.score(im), self.limits(frame)
        level = "ai" if s > high else "unsure" if s > low else "real"
        # The model learned from photos and calls most screenshots AI. Say "not sure" instead of accusing them.
        graphic = level != "real" and flat_share(im, frame) > SCREEN
        if graphic:
            level = "unsure"
        out = dict(score=round(s, 2), level=level, graphic=graphic, limits=[round(low, 2), round(high, 2)], width=size[0], height=size[1])
        return out if frame else dict(out, notes=notes)


def flat_share(im, frame: bool = False) -> float:
    """Share of the picture with no texture at all. Camera noise makes this rare in photos (median 0.5%); in a test,
    the screenshots had a median of 45%. Black bars beside a video do not count."""
    k = min(1.0, 1024 / min(im.size))
    a = np.asarray(im.convert("L").resize((round(im.width * k), round(im.height * k)), Image.BICUBIC), np.float32)
    h, w = a.shape[0] // 8, a.shape[1] // 8
    b = a[:h * 8, :w * 8].reshape(h, 8, w, 8)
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
    return im, notes, size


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

