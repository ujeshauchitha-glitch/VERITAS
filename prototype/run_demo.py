"""Live demo: the agent watches a FRESH simulated multi-platform feed and fills a
triage dashboard at http://localhost:8765 .

  py -3.15 run_demo.py [--seed 77] [--n 250] [--speed 25] [--llm]

Requires models/fusion.json (created by evaluate.py).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import secrets
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw

from veritas.agent import Agent, Watcher
from veritas.feedsim import FPS, SR, VERIFIED_FACTS, generate_feed
from veritas.fusion import Fusion
from veritas.realfeed import RealFeed
from veritas.realmedia import CannotScan, RealDetector
from veritas.realvoice import MAX_SECONDS, VoiceDetector
from veritas.realvoice import SR as VOICE_SR
from veritas.security import audit_key, load_verified_model

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = dict(cases={}, order=[], watcher=None, feedback=[], agent=None, reviewed={}, rev=0, scanner=None, voice=None, real=None,
             start=None, phase="ready", feed=0, items=[], has_real=False)          # phase: ready, running, preparing
TOKEN = secrets.token_urlsafe(24)          # per-run token: only the page we served can post reviewer decisions
ID_RE = re.compile(r"^[a-z]{2}\d+-\d{4}$")
MAX_SCAN = 40 * 2**20                       # largest picture a person can open on the page
MAX_VOICE = MAX_SECONDS * VOICE_SR * 2      # longest recording, as 16-bit samples
RUN_ID = secrets.token_hex(6)               # lets an open page notice that the demo was restarted
REAL_RE = re.compile(r"^/media/(rm\d+-\d{4})\.(file|thumb\.png|\d{1,2})$")
MEDIA_RE = re.compile(r"^/media/([a-z]{2}\d+-\d{4})\.(png|thumb\.png|frames\.png|sound\.png|wav)$")
STATIC = {"/static/still.webp": "image/webp", "/static/newsfeed.js": "text/javascript; charset=utf-8", "/static/newsfeed.css": "text/css; charset=utf-8",
          "/static/feed/VERITAS-feed.json": "application/json; charset=utf-8"}
NEWS_RE = re.compile(r"/static/feed/images/vt-[0-9a-f]{10}\.(jpg|png)")          # the news feed's pictures
DECISIONS = {"confirm_fake", "mark_authentic"}
SEC_HEADERS = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
               "Cross-Origin-Resource-Policy": "same-origin",
               "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
                                          "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"}


# ------------------------------------------------------------------ media rendering
def _cmap(v):
    stops = np.array([[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]], float)
    x = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    t = (x - i)[..., None]
    return (stops[i] * (1 - t) + stops[i + 1] * t).astype(np.uint8)


def spectrogram_png(audio, w=520, h=150, scale=True):
    x = audio.astype(np.float64)
    L, H = 512, 128
    n = 1 + (len(x) - L) // H
    S = np.abs(np.fft.rfft(np.stack([x[i * H:i * H + L] * np.hanning(L) for i in range(n)]), axis=1)).T
    S = 20 * np.log10(S + 1e-7)
    S = np.clip((S - (S.max() - 90)) / 90, 0, 1)[::-1]
    img = Image.fromarray(_cmap(S)).resize((w, h))
    d = ImageDraw.Draw(img)
    for khz in (2, 4, 6) if scale else ():
        y = int(h - h * khz * 1000 / (SR / 2))
        d.line([(0, y), (8, y)], fill="white")
        d.text((10, y - 6), f"{khz}k", fill="white")
    return img


def render_media(case):
    it = case.item
    if it.media_kind == "image":
        return Image.fromarray((np.clip(it.image, 0, 1) * 255).astype(np.uint8)).resize((300, 300), Image.NEAREST)
    if it.media_kind == "audio":
        return spectrogram_png(it.audio)
    if it.media_kind == "video":
        fr = it.frames
        idx = np.linspace(0, len(fr) - 1, 6).astype(int)
        ghosts = set()
        for e in case.explanation["evidence"]:
            if "blended" in e["text"]:
                ghosts = {int(s.split(" ")[0]) for s in e["where"].replace("frames ", "").split(", ") if s[:1].isdigit()}
        idx = sorted(set(idx) | set(list(ghosts)[:2]))[:7]
        tile = 96
        canvas = Image.new("RGB", (tile * len(idx), tile + 18 + 150), "white")
        d = ImageDraw.Draw(canvas)
        for j, k in enumerate(idx):
            canvas.paste(Image.fromarray(fr[k]).resize((tile, tile), Image.NEAREST), (j * tile, 0))
            col = "red" if k in ghosts else "black"
            d.text((j * tile + 4, tile + 3), f"f{k} {k / FPS:.2f}s", fill=col)
        canvas.paste(spectrogram_png(it.audio, tile * len(idx), 150), (0, tile + 18))
        return canvas
    return None


def _pixels(image):
    return Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))


def media_file(case, kind):
    """One playable or viewable file for the page, as (bytes, type). None when the post has no such media."""
    it, img = case.item, None
    if kind == "wav":
        if it.audio is None:
            return None
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(it.audio, -1, 1) * 32767).astype("<i2").tobytes())
        return buf.getvalue(), "audio/wav"
    if kind == "png":
        img = render_media(case)
    elif kind == "sound.png" and it.audio is not None:
        img = spectrogram_png(it.audio, 800, 240, scale=False)
    elif kind == "frames.png" and it.frames is not None:         # every frame, ten to a row
        n, h, w = it.frames.shape[:3]
        img = Image.new("RGB", (10 * w, -(-n // 10) * h))
        for k in range(n):
            img.paste(Image.fromarray(it.frames[k]), (k % 10 * w, k // 10 * h))
    elif kind == "thumb.png":
        if it.image is not None:
            img = _pixels(it.image)
        elif it.frames is not None:                              # the middle of the suspicious part, if there is one
            found = case.decision.get("found", {}).get("video")
            k = int((found[0][0] + found[0][1]) / 2 * FPS) if found else len(it.frames) // 2
            img = Image.fromarray(it.frames[min(k, len(it.frames) - 1)])
        elif it.audio is not None:
            img = spectrogram_png(it.audio, 160, 160, scale=False)
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), "image/png"


# ------------------------------------------------------------------ API
def case_summary(c):
    it = c.item
    return dict(id=it.id, platform=it.platform, ts=round(it.ts), text=it.text[:160], media=it.media_kind,
                account=it.account.handle, verdict=c.verdict, p=round(c.p_fake, 3), proof=bool(c.verdict == "FAKE" and c.decision.get("hard")), priority=c.priority,
                lane=c.lane, group=c.campaign_key, headline=c.explanation["headline"],
                confidence=c.explanation["confidence"], reach=int(it.reach))


def state_json():
    w = STATE["watcher"]
    cases = [STATE["cases"][i] for i in STATE["order"]]
    groups = {}
    for c in cases:
        if c.lane in ("flag", "review"):
            g = groups.setdefault((c.lane, c.campaign_key), [])
            g.append(c)
    cards = []
    for (lane, key), cs in groups.items():
        cs = sorted(cs, key=lambda c: -c.priority)
        top = case_summary(cs[0])
        top.update(n_posts=len(cs), n_accounts=len({c.item.account.id for c in cs}),
                   platforms=sorted({c.item.platform for c in cs}),
                   priority=round(max(c.priority for c in cs) * (1 + 0.1 * (len(cs) - 1)), 4))
        cards.append(top)
    flags = sorted([c for c in cards if c["lane"] == "flag"], key=lambda c: -c["priority"])
    review = sorted([c for c in cards if c["lane"] == "review"], key=lambda c: -c["priority"])
    counts = {}
    for c in cases:
        counts[c.verdict] = counts.get(c.verdict, 0) + 1
    labels = [case_summary(c) for c in cases if c.lane == "label"][-40:][::-1]
    watching = sum(c.lane == "watch" for c in cases)
    ag = STATE["agent"]
    return dict(sim_now=round(w.sim_now if w else 0), total=w.total if w else 0, seen=w.seen if w else {},
                processed=len(cases), counts=counts, flags=flags[:40], review=review[:25], watching=watching, labels=labels,
                ticker=[case_summary(c) for c in cases[-25:]][::-1], feedback=len(STATE["feedback"]),
                drift=ag.drift.status() if ag else {})


def fact_of(c):
    """Which official fact the post contradicts ("F6"), if any. The page uses it to find the landmark in the city."""
    return next((e["where"][5:] for e in c.explanation["evidence"] if e["supports_fake"] and e["where"].startswith("fact F")), None)


def spent(c):
    """Milliseconds from seeing the post to the verdict."""
    return next((t["ms"] for t in c.trace if t["tool"] == "calibrated_fusion"), 0)


def posts_json():
    """Every post so far, newest last, in the short form the light table needs."""
    if f := STATE["real"]:
        rev = STATE["rev"]
        return dict(run=RUN_ID, mode="real", has_real=True, feed=STATE["feed"], phase=STATE["phase"], rev=rev, now=f.now, total=f.total, posts=[f.short(f.posts[i], STATE["reviewed"].get(i)) for i in list(f.order)],
                    facts={}, drift={}, tally=f.tally())
    w, ag, rev = STATE["watcher"], STATE["agent"], STATE["rev"]
    done = bool(w and STATE["phase"] == "running" and len(STATE["order"]) >= w.total)      # the answer key stays closed until every post is judged
    posts = []
    for c in [STATE["cases"][i] for i in list(STATE["order"])]:
        it = c.item
        posts.append(dict(id=it.id, media=it.media_kind, verdict=c.verdict, lane=c.lane, text=it.text[:140], ts=round(it.ts),
                          platform=it.platform, group=c.campaign_key, priority=c.priority, fact=fact_of(c),
                          reach=int(it.reach), who=it.account.handle, age=it.account.age_days,
                          push={k: round(v, 2) for k, v in c.decision["group_contrib"].items()}, ms=spent(c),
                          truth=it.truth["label"] if done else None, reviewed=STATE["reviewed"].get(it.id)))
    return dict(run=RUN_ID, mode="sim", has_real=STATE["has_real"], feed=STATE["feed"], phase=STATE["phase"], rev=rev, now=round(w.sim_now if w else 0), total=len(STATE["items"]), posts=posts,
                facts={f["id"]: f["text"] for f in VERIFIED_FACTS}, drift=ag.drift.status() if ag else {})


def case_json(cid):
    if f := STATE["real"]:
        return f.full(f.posts[cid], STATE["reviewed"].get(cid)) if cid in f.posts else None
    c = STATE["cases"].get(cid)
    if not c:
        return None
    d = case_summary(c)
    it = c.item
    d.update(full_text=it.text, explanation=c.explanation, trace=c.trace,
             decision=dict(p_fake=c.decision["p_fake"], prediction_set=c.decision["prediction_set"],
                           qhat=c.decision["qhat"], rule=c.decision["rule"], agreeing=c.decision["agreeing_types"],
                           novelty_p=c.decision.get("novelty_p", 1.0), stress=c.decision.get("stress"),
                           found=c.decision.get("found", {}), says=c.decision.get("message"),
                           group_contrib={k: round(v, 2) for k, v in c.decision["group_contrib"].items()}),
             seconds=len(it.audio) / SR if it.audio is not None else len(it.frames) / FPS if it.frames is not None else 0,
             account=dict(handle=it.account.handle, age_days=it.account.age_days, followers=it.account.followers,
                          verified=it.account.verified),
             reviewed=STATE["reviewed"].get(cid),
             siblings=[s.item.id for s in list(STATE["cases"].values()) if s.campaign_key == c.campaign_key][:20])
    return d


class Server(ThreadingHTTPServer):
    request_queue_size = 512        # the default of 5 turns connections away when the page loads many pictures at once


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, default=str).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        for k, v in SEC_HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _host_ok(self):
        """Defeat DNS-rebinding: only answer requests addressed to this machine by name or loopback IP."""
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {"error": "bad host"})
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "veritas", "static", "dashboard.html"), encoding="utf-8") as fh:
                return self._send(200, fh.read().replace("__TOKEN__", TOKEN), "text/html; charset=utf-8")
        m = NEWS_RE.fullmatch(path)
        if path in STATIC or m:
            try:
                with open(os.path.join(HERE, "veritas", path[1:]), "rb") as fh:
                    return self._send(200, fh.read(), STATIC.get(path) or ("image/png" if m[1] == "png" else "image/jpeg"))
            except FileNotFoundError:
                return self._send(404, {"error": "not found"})
        if path == "/api/scan":
            s, v = STATE["scanner"], STATE["voice"]
            return self._send(200, {"ready": not s.why, "why": s.why, "voice": {"ready": not v.why, "why": v.why}})
        if path == "/api/posts":
            return self._send(200, posts_json())
        if path == "/api/state":
            return self._send(200, state_json())
        if path.startswith("/api/case/"):
            cid = path.rsplit("/", 1)[1]
            d = case_json(cid) if ID_RE.match(cid) else None
            return self._send(200 if d else 404, d or {"error": "not found"})
        m = REAL_RE.match(path) if STATE["real"] else None
        if m:
            out = STATE["real"].media(m[1], m[2])
            return self._file(*out) if out else self._send(404, {"error": "no media"})
        m = MEDIA_RE.match(path)
        if m:
            c = STATE["cases"].get(m[1])
            out = media_file(c, m[2]) if c else None
            return self._send(200, *out) if out else self._send(404, {"error": "no media"})
        self._send(404, {"error": "not found"})

    def _file(self, data, ctype):
        """A file from the real-media folder. Answers byte ranges, which browsers need to jump around in a video."""
        if isinstance(data, str):
            with open(data, "rb") as fh:
                data = fh.read()
        n, m = len(data), re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        a, b = (int(m[1]), min(int(m[2] or n - 1), n - 1)) if m else (0, n - 1)
        if a > b:
            return self._send(416, {"error": "bad range"})
        self.send_response(206 if m else 200)
        for k, v in {"Content-Type": ctype, "Content-Length": b - a + 1, "Accept-Ranges": "bytes", "Cache-Control": "no-store", **SEC_HEADERS}.items():
            self.send_header(k, str(v))
        if m:
            self.send_header("Content-Range", f"bytes {a}-{b}/{n}")
        self.end_headers()
        try:
            self.wfile.write(data[a:b + 1])
        except ConnectionError:                      # the browser stopped loading the video
            pass

    def _scan(self, kind):
        """Judge one picture or recording the person opened on the page. It is read into memory, measured and forgotten."""
        voice = kind == "audio"
        if not secrets.compare_digest(self.headers.get("X-Veritas-Token", ""), TOKEN):
            return self._send(403, {"error": "VERITAS was restarted. Reload the page and try again."})
        if self.headers.get("Content-Type", "") != "application/octet-stream":
            return self._send(415, {"error": "Send the file as raw bytes."})
        n = self.headers.get("Content-Length", "")
        if not n.isdecimal() or int(n) == 0:
            return self._send(400, {"error": "This file is empty."})
        if int(n) > (MAX_VOICE if voice else MAX_SCAN):
            return self._send(413, {"error": "This recording is too long. Use one under 5 minutes." if voice else
                                    "This picture is too big. Use one under 40 MB."})
        try:
            raw = self.rfile.read(int(n))
            return self._send(200, STATE["voice"].scan(raw) if voice else STATE["scanner"].scan(raw, kind == "frame", kind == "scan"))
        except CannotScan as e:
            return self._send(422, {"error": str(e)})

    def do_POST(self):
        """Reviewer decisions. Guarded against cross-site requests (token + host check + JSON only), oversized
        bodies and unknown ids. Decisions are logged, never applied to the model automatically: re-calibration
        needs two agreeing reviewers and a signed model release."""
        if not self._host_ok():
            return self._send(403, {"error": "bad host"})
        path = urlparse(self.path).path
        if path in ("/api/scan", "/api/scan/frame", "/api/scan/audio"):
            return self._scan(path.rsplit("/", 1)[1])
        if path in ("/api/start", "/api/start/real"):
            if not secrets.compare_digest(self.headers.get("X-Veritas-Token", ""), TOKEN):
                return self._send(403, {"error": "VERITAS was restarted. Reload the page and try again."})
            STATE["start"](path.endswith("real"))
            return self._send(200, {"phase": STATE["phase"]})
        if path != "/api/feedback":
            return self._send(404, {"error": "not found"})
        if not secrets.compare_digest(self.headers.get("X-Veritas-Token", ""), TOKEN):
            return self._send(403, {"error": "missing or wrong token"})
        if "application/json" not in self.headers.get("Content-Type", ""):
            return self._send(415, {"error": "json only"})
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if not 0 < n <= 512:
            return self._send(413, {"error": "bad length"})
        try:
            d = json.loads(self.rfile.read(n))
        except ValueError:
            return self._send(400, {"error": "bad json"})
        cid, dec = d.get("id"), d.get("decision")
        cases = {i: p["verdict"] for i, p in list(STATE["real"].posts.items())} if STATE["real"] else {i: c.verdict for i, c in list(STATE["cases"].items())}
        if not (isinstance(cid, str) and ID_RE.match(cid) and cid in cases and dec in DECISIONS):
            return self._send(400, {"error": "unknown case or decision"})
        rec = dict(id=cid, decision=dec, model_verdict=cases[cid], at=time.time())
        STATE["feedback"].append(rec)
        STATE["reviewed"][cid] = dec
        STATE["rev"] += 1
        with open(os.path.join(HERE, "results", "reviewer_feedback.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return self._send(200, {"ok": True})


START = threading.Lock()


def warm_voice():
    try:
        STATE["voice"].warm()
        print("The voice model is ready.")
    except CannotScan:
        pass                                    # already explained in this window, and the page will say so too


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="feed seed (default: random, i.e. a fresh feed)")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--speed", type=float, default=25.0, help="simulated seconds per real second")
    ap.add_argument("--autostart", action="store_true", help="start the feed at once instead of waiting for the Run button")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--llm", action="store_true", help="let Claude rephrase explanations (citations validated)")
    ap.add_argument("--real-model", help="folder with veritas_real.pt and results.json, for scanning your own files")
    ap.add_argument("--real-feed", help="folder of real and AI-made media with credits.json: adds a second Run button for them")
    ap.add_argument("--gap", type=float, default=2.5, help="seconds between posts in the real-media feed")
    ap.add_argument("--voice-model", help="folder with the AASIST4 voice model, for scanning your own recordings")
    a = ap.parse_args()
    STATE["scanner"], STATE["voice"] = RealDetector(a.real_model), VoiceDetector(a.voice_model)
    print("Scanning your own files: " + (STATE["scanner"].why or "ready"))
    print("Scanning your own recordings: " + (STATE["voice"].why or "ready in about a minute"))
    if a.real_feed:
        STATE["has_real"] = not STATE["scanner"].why and os.path.isfile(os.path.join(a.real_feed, "credits.json"))
        print("Real photos and videos: " + ("ready" if STATE["has_real"] else "not available, check the folder and the real-photo model"))
    mpath = os.path.join(HERE, "models", "fusion.json")
    if not os.path.exists(mpath):
        sys.exit("models/fusion.json missing: run `py -3.15 evaluate.py` first.")
    try:
        fusion = Fusion.from_json(load_verified_model(mpath))
    except ValueError as e:
        sys.exit(f"Refusing to start: {e}. Re-run evaluate.py to produce a signed model.")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    def prepare(seed):
        """A new feed and a new agent that has never seen it. Nothing is judged until the feed is started."""
        print(f"Generating fresh simulated feed (seed {seed}, {a.n} posts, includes unseen fake types)...", flush=True)
        items, index = generate_feed(seed, a.n, "test")
        log_path = os.path.join(HERE, "results", f"audit_log_{seed}.jsonl")
        open(log_path, "w").close()              # one hash chain per run
        agent = Agent(fusion, index, audit_path=log_path, llm=a.llm, audit_key=audit_key())
        STATE.update(agent=agent, items=items, watcher=None, cases={}, order=[], reviewed={}, feed=STATE["feed"] + 1, rev=STATE["rev"] + 1, phase="ready")

    def on_case(c):
        new = c.item.id not in STATE["cases"]        # a re-scored watched post replaces its earlier case
        STATE["cases"][c.item.id] = c
        if new:
            STATE["order"].append(c.item.id)
        STATE["rev"] += 1

    def watch():
        STATE["watcher"] = w = Watcher(STATE["agent"], STATE["items"], speed=a.speed, on_case=on_case)
        w.start()
        STATE["phase"] = "running"

    def again():
        prepare(random.randint(1000, 9999))
        watch()

    def start(real=False):
        """The two Run buttons. Starting one feed stops the other. Running the simulated feed a second time makes a new one."""
        with START:
            w, f = STATE["watcher"], STATE["real"]
            if STATE["phase"] == "preparing" or real and not STATE["has_real"]:
                return
            if real:
                if f and f.is_alive():
                    return
                if w:
                    w.stop_flag = True
                new = RealFeed(a.real_feed, STATE["scanner"], random.randint(1000, 9999), a.gap, changed)
                STATE.update(real=new, feed=STATE["feed"] + 1, rev=STATE["rev"] + 1, phase="running", reviewed={})
                return new.start()
            if f:
                f.stop_flag = True
            elif w and w.is_alive():
                return
            STATE.update(real=None, feed=STATE["feed"] + 1, rev=STATE["rev"] + 1, reviewed={})
            if w is None:
                return watch()
            w.stop_flag = True
            STATE.update(phase="preparing", cases={}, order=[], watcher=None)
            threading.Thread(target=again, daemon=True).start()

    def changed():
        STATE["rev"] += 1

    STATE["start"] = start
    prepare(a.seed if a.seed is not None else random.randint(1000, 9999))
    srv = Server(("127.0.0.1", a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if not STATE["voice"].why:
        threading.Thread(target=warm_voice, daemon=True).start()
    print(f"Dashboard: http://localhost:{a.port}   Press Run simulated feed to begin.   (Ctrl+C to stop)", flush=True)
    if a.autostart:
        start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        for t in (STATE["watcher"], STATE["real"]):
            if t:
                t.stop_flag = True
        srv.shutdown()


if __name__ == "__main__":
    main()
