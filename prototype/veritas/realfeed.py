"""A live feed of real files: genuine and AI-made photos and videos from a folder, each put into a made-up post.

The posts, accounts and times are invented. Nothing is fetched from the internet. Every file is judged when its post
appears, by the real-photo model only (realmedia.py): the agent's own detectors know the simulated feed, not real media.
The folder holds credits.json, a list of {file, truth, kind, title, author, licence, page}. `truth` is never given to the
detector or used for the caption; the page shows it afterwards, next to the verdict, so mistakes are visible.

  py real_feed_prepare.py FOLDER      once: cuts still frames from the videos (needs ffmpeg)
  py run_demo.py --real-feed FOLDER   adds the button "Run real photos and videos" to the page
"""
from __future__ import annotations

import io
import json
import os
import random
import threading
import time

from PIL import Image

from .realmedia import FORMATS, CannotScan

CAPTIONS = ("Took this earlier today", "Look what I came across this morning", "Nobody is going to believe me", "Saw this on the way home",
            "No filter, this is exactly how it looked", "Sharing this before it disappears", "My favourite shot of the week", "Is anyone else seeing this?",
            "Caught this at just the right moment", "This is why I always carry a camera", "Still can't get over this one", "From my trip last weekend",
            "A friend sent me this, had to share", "You have to see this", "Right place, right time")
NAMES = ("lake", "north", "paper", "amber", "river", "cedar", "orbit", "mango", "pixel", "harbour", "violet", "stone")
TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".webm": "video/webm", ".mp4": "video/mp4", ".ogv": "video/ogg"}


class RealFeed(threading.Thread):
    def __init__(self, folder, detector, seed: int, gap: float = 2.5, on_change=None, n: int = 40):
        super().__init__(daemon=True)
        self.folder, self.detector, self.gap, self.changed = os.path.abspath(folder), detector, gap, on_change or (lambda: None)
        with open(os.path.join(folder, "credits.json"), encoding="utf-8") as fh:
            files = [f for f in json.load(fh) if not f.get("skip")]          # "skip" holds the reason a person left a file out
        r = random.Random(seed)
        r.shuffle(files)
        groups = {}                                                          # a fair mix, drawn by chance: one in five is a video, half are genuine
        for f in files:
            groups.setdefault((f["kind"], f["truth"]), []).append(f)
        files = [f for (kind, _), g in groups.items() for f in g[:round(n * (0.1 if kind == "video" else 0.4))]]
        r.shuffle(files)
        self.posts, self.order, self.now, self.total, self.stop_flag, self.waiting = {}, [], 0, 0, False, []
        t = 8 * 60
        for i, f in enumerate(files):
            if os.path.basename(f["file"]) != f["file"] or not os.path.isfile(os.path.join(self.folder, f["file"])):
                continue
            t += r.randint(2, 14)
            self.waiting.append(dict(id=f"rm{seed}-{i:04d}", ts=t, credit=f, media=f["kind"], text=r.choice(CAPTIONS), platform=r.choice(("chirp", "relay", "clipstream")),
                                     who=f"{r.choice(NAMES)}_{r.randint(10, 9999)}", age=r.randint(3, 2600), reach=int(10 ** r.uniform(1.5, 4.2))))
        self.total = len(self.waiting)

    def path(self, name):
        return os.path.join(self.folder, name)

    def frames(self, p):
        d = self.path(p["credit"]["file"] + ".frames")
        f = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".jpg")] if os.path.isdir(d) else []
        return [f[int((i + 0.5) * len(f) / 8)] for i in range(8)] if len(f) > 8 else f       # eight moments keep it quick

    def run(self):
        for p in self.waiting:
            if self.stop_flag:
                return
            began = time.time()
            p.update(self.judge(p))
            self.now = p["ts"]
            self.posts[p["id"]] = p
            self.order.append(p["id"])
            self.changed()
            time.sleep(max(0.0, self.gap - (time.time() - began)))

    def judge(self, p) -> dict:
        t, moments = time.time(), []
        try:
            if p["media"] == "image":
                with open(self.path(p["credit"]["file"]), "rb") as fh:
                    d = self.detector.scan(fh.read())
                says = any(n["ai"] for n in d["notes"])
                level, near = ("ai" if says else d["level"]), (d["score"] - d["limits"][1]) / 6
                share = 1.0 if says else min(1.0, max(0.02, 0.5 + 0.5 * near / (1 + abs(near))))
                out = dict(level=level, share=share, says=says, mark=d["mark"], score=d["score"], limit=d["limits"][1], graphic=d["graphic"], doubt=d["doubt"], steps=d["steps"], notes=[n["text"] for n in d["notes"]])
            else:
                for f in self.frames(p):
                    with open(f, "rb") as fh:
                        try:
                            moments.append(self.detector.scan(fh.read(), True)["level"])
                        except CannotScan:
                            moments.append("none")
                ok = [m for m in moments if m != "none"]
                if not ok:
                    raise CannotScan("No moment of this video could be judged.")
                ai, odd = ok.count("ai"), sum(m != "real" for m in ok)       # the same rule as when someone opens their own video
                level = "ai" if ai >= 2 and ai >= len(ok) / 2 else "part" if ai >= 2 else "unsure" if ai or odd >= len(ok) / 2 else "real"
                out = dict(level=level, share=max(0.02, ai / len(ok)), ai=ai, judged=len(ok), notes=[])
        except CannotScan as e:
            out = dict(level="none", share=0.0, notes=[str(e)])
        out.update(ms=round(1000 * (time.time() - t)), moments=moments)
        lane = {"ai": "flag", "part": "flag", "unsure": "review", "real": "clear", "none": "watch"}[out["level"]]
        verdict = {"ai": "AI_MADE", "part": "PART_AI", "unsure": "UNCERTAIN", "real": "NO_AI", "none": "NOT_CHECKED"}[out["level"]]
        return dict(result=out, lane=lane, verdict=verdict)

    def short(self, p, reviewed):
        return dict(id=p["id"], media=p["media"], verdict=p["verdict"], lane=p["lane"], text=p["text"], ts=p["ts"], platform=p["platform"], group=p["id"], fact=None,
                    priority=p["result"]["share"] * (1 + p["reach"] / 1e5), reach=p["reach"], who=p["who"], age=p["age"], reviewed=reviewed,
                    ms=p["result"]["ms"], truth="fake" if p["credit"]["truth"] == "ai" else "real")

    def full(self, p, reviewed):
        return dict(self.short(p, reviewed), real=True, result=p["result"], credit={k: p["credit"].get(k, "") for k in ("truth", "title", "author", "licence", "page")})

    def media(self, pid, kind):
        """(path or bytes, type) of one file, or None. `kind` is file, thumb.png or a frame number."""
        p = self.posts.get(pid)
        if not p:
            return None
        name = self.path(p["credit"]["file"])
        if kind == "file":
            return name, TYPES.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
        frames = self.frames(p) if p["media"] == "video" else [name]
        if kind != "thumb.png":
            return (frames[int(kind)], "image/jpeg") if p["media"] == "video" and int(kind) < len(frames) else None
        if not frames:
            return None
        if "thumb" not in p:
            with open(frames[len(frames) // 2], "rb") as fh:
                im = Image.open(io.BytesIO(fh.read()), formats=FORMATS).convert("RGB")
            s = min(im.size)
            x, y = (im.width - s) // 2, (im.height - s) // 2
            buf = io.BytesIO()
            im.crop((x, y, x + s, y + s)).resize((160, 160), Image.LANCZOS).save(buf, "PNG")
            p["thumb"] = buf.getvalue()
        return p["thumb"], "image/png"

    def tally(self):
        """How the verdicts compare with what the source says each file is."""
        t = dict(ai_caught=0, ai_missed=0, ai_unsure=0, real_ok=0, real_wrong=0, real_unsure=0)
        for p in list(self.posts.values()):
            ai, lv = p["credit"]["truth"] == "ai", p["result"]["level"]
            t[("ai_" if ai else "real_") + ("unsure" if lv in ("unsure", "none") else ("caught" if ai else "wrong") if lv in ("ai", "part") else ("missed" if ai else "ok"))] += 1
        return t
