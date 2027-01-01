"""Checks voice scanning without the 2.3 GB model: a stand-in gives the scores, so this tests everything around it.

  py tests/voice_scan.py
"""
import http.client
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_demo
from veritas.realmedia import CannotScan
from veritas.realvoice import CUT, SR, WINDOW, VoiceDetector, level, sections

bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("ok    " if ok else "FAIL  ") + name)


def sound(seconds, loud=0.1):
    return (np.sin(np.arange(int(seconds * SR)) * 0.05) * loud * 32767).astype("<i2").tobytes()


def detector(score):
    """A detector whose model is replaced by score(section number)."""
    d = VoiceDetector(None)
    d.why, d.scores = "", lambda parts: [float(score(i)) for i in range(len(parts))]
    return d


def refused(raw, d=None):
    try:
        (d or detector(lambda i: 3)).scan(raw)
    except CannotScan as e:
        return str(e)


# the verdict
check("a high score is a real person", detector(lambda i: 3).scan(sound(10))["level"] == "real")
check("a low score is AI", detector(lambda i: -7).scan(sound(10))["level"] == "ai")
check("close to the cut-off is not sure, on both sides", level(CUT - 1) == level(CUT + 1) == "unsure")
r = detector(lambda i: -7 if i == 2 else 3).scan(sound(60))
check("one odd section gives 'not sure' and is pointed at", r["level"] == "unsure" and r["part"] and [s["level"] for s in r["sections"]].count("ai") == 1)
r = detector(lambda i: 3 if i < 2 else -7).scan(sound(40))
check("mostly AI with some real sections is also 'not sure'", r["score"] < CUT - 2 and r["level"] == "unsure" and r["part"])
check("sections say where they are", r["sections"][2]["start"] == round(WINDOW / SR, 2) and r["sections"][0]["start"] == 0)

# the sections
for n in (1, WINDOW, WINDOW + 1, 5 * WINDOW + 777, 300 * SR):
    s = sections(n)
    gaps = all(b[0] <= a[1] for a, b in zip(s, s[1:]))
    check(f"{n} samples are covered from start to end", s[0][0] == 0 and s[-1][1] == n and gaps and all(b - a <= WINDOW for a, b in s))
quiet = detector(lambda i: 3).scan(sound(6) + sound(20, 0) + sound(6))
check("silent sections are skipped", len(quiet["sections"]) < len(sections(32 * SR)))

# what cannot be judged
check("silence", "too little sound" in (refused(sound(10, 0)) or ""))
check("one second", "too little sound" in (refused(sound(1)) or ""))
check("one second of sound in ten of silence", "too little sound" in (refused(sound(1) + sound(10, 0)) or ""))
check("over five minutes", "too long" in (refused(sound(301)) or ""))
check("half a sample", "damaged" in (refused(sound(5) + b"x") or ""))
check("switched off without --voice-model", "--voice-model" in VoiceDetector(None).why)
check("a folder without the model is explained", "missing" in VoiceDetector(os.path.dirname(os.path.abspath(__file__))).why)

broken = VoiceDetector(None)
broken.why, broken._load = "", lambda: 1 / 0
check("a model that will not start is explained, not a crash", "could not be started" in (refused(sound(5), broken) or ""))

# the server's guards
run_demo.STATE["scanner"], run_demo.STATE["voice"] = VoiceDetector(None), detector(lambda i: -7)
srv = ThreadingHTTPServer(("127.0.0.1", 0), run_demo.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]


def post(body=b"", **change):
    head = {"Host": f"localhost:{port}", "X-Veritas-Token": run_demo.TOKEN, "Content-Type": "application/octet-stream", "Content-Length": str(len(body))}
    head.update({k.replace("_", "-"): v for k, v in change.items()})
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.putrequest("POST", "/api/scan/audio", skip_host=True)
    for k, v in head.items():
        c.putheader(k, v)
    c.endheaders()
    if not change:                 # a refused request is answered before its body is read, so do not send one
        c.send(body)
    return c.getresponse().status


check("a good request is answered", post(sound(5)) == 200)
check("wrong token: 403", post(sound(5), X_Veritas_Token="wrong") == 403)
check("wrong host: 403", post(sound(5), Host="evil.example") == 403)
check("wrong kind of content: 415", post(sound(5), Content_Type="text/plain") == 415)
check("empty: 400", post(b"") == 400)
check("too large: 413", post(b"", Content_Length=str(run_demo.MAX_VOICE + 1)) == 413)
check("silence: 422", post(sound(5, 0)) == 422)
check("the page is told that voice is ready", b'"voice": {"ready": true' in urllib.request.urlopen(f"http://localhost:{port}/api/scan").read())
srv.shutdown()

print("all passed" if not bad else f"{bad} failed")
sys.exit(bool(bad))
