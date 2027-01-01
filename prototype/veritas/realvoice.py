"""Scan a real voice recording that someone opened on the page. Optional and separate from the agent.

The agent's own voice detector only knows simulated voices, so it is never used here. This uses AASIST4, a ready-made model
by lab260 (581 million parameters, CC BY-NC 4.0: non-commercial). Nothing was trained by VERITAS.
Recordings stay in memory: nothing is saved, logged or sent anywhere.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import threading

import numpy as np

from .realmedia import CannotScan

SR, WINDOW = 16000, 64600        # the model hears 64,600 samples at a time, about 4 seconds; sections overlap by half
MAX_SECONDS, MIN_SECONDS = 300, 2
SILENT = 1e-3                    # loudness below which nothing useful is left to judge
CUT = -0.8046875                 # the authors' cut-off. HIGHER means more like a real person, the opposite of the picture model
MARGIN = 1.25                    # this close to the cut-off it says "not sure": some compressed AI voices land there
MODEL_CODE = "83673333199fcee25cde8062f6462973745c7454c3d2ee370daa64e671d385c8"     # the model.py that was read and checked
NEEDS = ("torch", "torchaudio", "transformers", "huggingface_hub", "safetensors")


class VoiceDetector:
    def __init__(self, folder: str | None = None):
        self.folder, self.lock, self.net, self.why = folder and os.path.abspath(folder), threading.Lock(), None, ""
        if not folder:
            self.why = "Voice scanning is off. Start VERITAS with --voice-model and the folder that holds AASIST4."
            return
        code = os.path.join(self.folder, "model.py")
        if not all(os.path.isfile(os.path.join(self.folder, f)) for f in ("model.py", "config.json", "model.safetensors")):
            self.why = "The voice model is missing from the folder given with --voice-model."
            return
        with open(code, "rb") as fh:                # it is someone else's code, so only the version that was read may run
            if hashlib.sha256(fh.read()).hexdigest() != MODEL_CODE:
                self.why = "The voice model's code is not the version VERITAS was checked with, so it was not started."
                return
        missing = [m for m in NEEDS if importlib.util.find_spec(m) is None]
        if missing:
            self.why = "Scanning voices needs more packages. Install them with: py -m pip install " + " ".join(missing)

    def _load(self):
        import torch
        spec = importlib.util.spec_from_file_location("aasist4_model", os.path.join(self.folder, "model.py"))
        code = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(code)
        net = code.AASIST4.from_pretrained(self.folder, local_files_only=True).eval()
        if torch.cuda.is_available():
            try:
                net = net.cuda()
            except torch.cuda.OutOfMemoryError:     # slower, but it works
                net = net.cpu()
        self.torch, self.net = torch, net

    def warm(self):
        """Load the model. This takes about a minute, so the demo does it in the background while it starts."""
        with self.lock:
            if self.net is None:
                try:
                    self._load()
                except Exception as e:
                    print(f"The voice model could not be started: {e}")
                    raise CannotScan("The voice model could not be started. The window where VERITAS is running says why.") from None

    def scores(self, parts: list) -> list[float]:
        """One number per section. Higher means more like a real person."""
        self.warm()
        x = [self.torch.from_numpy(p) for p in parts]
        with self.lock:
            try:
                return self.net.score(x, sample_rate=SR, batch_size=8)
            except self.torch.cuda.OutOfMemoryError:        # a small graphics card: use the processor from now on
                self.net = self.net.cpu()
                self.torch.cuda.empty_cache()
                return self.net.score(x, sample_rate=SR, batch_size=8)

    def scan(self, raw: bytes) -> dict:
        """raw: 16 kHz mono sound as 16-bit little-endian samples, which the page makes from any file the browser can open."""
        if self.why:
            raise CannotScan(self.why)
        if len(raw) % 2:
            raise CannotScan("This recording arrived damaged. Try opening it again.")
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        if len(x) > MAX_SECONDS * SR:
            raise CannotScan("This recording is too long. Use one under 5 minutes.")
        if heard(x) < MIN_SECONDS:
            raise CannotScan("There is too little sound to judge. Use at least 2 seconds of someone speaking.")
        spans = [(a, b) for a, b in sections(len(x)) if loudness(x[a:b]) >= SILENT]
        s = self.scores([x[a:b].copy() for a, b in spans])
        cuts = [dict(start=round(a / SR, 2), end=round(b / SR, 2), score=round(v, 2), level=level(v)) for (a, b), v in zip(spans, s)]
        overall = float(np.mean(s))
        out = dict(score=round(overall, 2), level=level(overall), part=False, sections=cuts, seconds=round(len(x) / SR, 1),
                   limits=[round(CUT - MARGIN, 2), round(CUT + MARGIN, 2)])
        # The model is not made for recordings that are only partly fake: point at the odd sections, do not accuse.
        if any(c["level"] == "ai" for c in cuts) and (out["level"] != "ai" or any(c["level"] == "real" for c in cuts)):
            out.update(level="unsure", part=True)
        return out


def level(score: float) -> str:
    return "ai" if score < CUT - MARGIN else "unsure" if score < CUT + MARGIN else "real"


def loudness(x) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def heard(x) -> float:
    """Seconds that are not silent, counted in tenths of a second."""
    n = SR // 10
    b = x[:len(x) // n * n].reshape(-1, n)
    return float((np.sqrt((b ** 2).mean(1)) >= SILENT).sum() / 10) if len(b) else 0.0


def sections(n: int) -> list[tuple[int, int]]:
    """Overlapping stretches that cover the whole recording, the same ones the model's authors use."""
    if n <= WINDOW:
        return [(0, n)]
    return [(s, s + WINDOW) for s in sorted({*range(0, n - WINDOW + 1, WINDOW // 2), n - WINDOW})]
