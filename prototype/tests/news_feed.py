"""Checks the front page's news feed: the supplied data, its pictures, what the server hands out, and the queue.

  py tests/news_feed.py

The rules and the queue are JavaScript, so that part needs Node. It is skipped, and says so, if Node is not installed.
"""
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import Counter
from http.server import ThreadingHTTPServer

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import run_demo

STATIC = os.path.join(os.path.dirname(HERE), "veritas", "static")
FEED = os.path.join(STATIC, "feed")
bad = 0


def check(name, ok):
    global bad
    bad += not ok
    print(("ok    " if ok else "FAIL  ") + name)


def read(name):
    with open(os.path.join(STATIC, name), encoding="utf-8") as fh:
        return fh.read()


# the data
data = json.loads(read(os.path.join("feed", "VERITAS-feed.json")))
stories, reserves = data["stories"], data["reserves"]
by = Counter((s["origin"], s["publisher"]) for s in stories)
check("150 stories with 150 different ids", len(stories) == len({s["id"] for s in stories}) == 150)
check("39 New York Times, 39 BBC, 38 CNN, 34 fictional", by == {("publisher_linked", "The New York Times"): 39, ("publisher_linked", "BBC"): 39, ("publisher_linked", "CNN"): 38, ("ai_demo", None): 34})
check("no reserve is also a story", not {s["id"] for s in reserves} & {s["id"] for s in stories} and len(reserves) == 34)
check("fictional stories have no publisher, link or date", all(not (s["publisher"] or s["sourceUrl"] or s["listingUrl"] or s["sourceDate"]) for s in stories if s["origin"] == "ai_demo"))
check("every picture is credited", all(s["image"][k] for s in stories + reserves for k in ("title", "author", "sourcePage", "license", "licenseUrl", "alt")))


def opens(s):
    try:
        with Image.open(os.path.join(FEED, s["image"]["path"])) as im:
            im.load()
        return True
    except OSError:
        return False


check("every picture is here and opens", all(opens(s) for s in stories + reserves))

# the page
page, script = read("dashboard.html"), read("newsfeed.js")
check("the old section is gone", not re.search(r"See it think|>Next post<|Every post, and why|id=\"(bench|table|results)\"", page))
check("the page never lists the reserves", "reserves" not in page and not re.search(r"\.reserves|\[.reserves", script))
check("nothing is fetched from another site", not re.search(r"(?:src|href)=\"https?:|fetch\(.https?:|remoteUrl", page + script + read("newsfeed.css")))
check("no demo label or file name is sent to a detector", "/api/" not in script)

# the server
srv = ThreadingHTTPServer(("127.0.0.1", 0), run_demo.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]


def get(path, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.putrequest("GET", path, skip_host=True)
    c.putheader("Host", host or f"localhost:{port}")
    c.endheaders()
    r = c.getresponse()
    return r.status, r.getheader("Content-Type", ""), r.read()


with open(os.path.join(FEED, "VERITAS-feed.json"), "rb") as fh:
    check("the stories are served as they are", get("/static/feed/VERITAS-feed.json")[2] == fh.read())
answers = {s["image"]["path"]: get("/static/feed/" + s["image"]["path"]) for s in stories}
check("all 150 pictures are served with the right type", all(r[0] == 200 and r[1] == ("image/png" if p.endswith("png") else "image/jpeg") and len(r[2]) > 500 for p, r in answers.items()))
check("the script and the styles are served", get("/static/newsfeed.js")[0] == get("/static/newsfeed.css")[0] == 200 and "javascript" in get("/static/newsfeed.js")[1])
check("a missing picture: 404", get("/static/feed/images/vt-0000000000.png")[0] == 404)
for p in ("/static/feed/images/../VERITAS-feed.json", "/static/feed/images/..%2f..%2fdashboard.html", "/static/feed/images/vt-131f198268.png%00", "/static/feed/images/vt-131f198268.png/../../../../run_demo.py", "/static/feed/", "/static/feed/images/", "/static/feed/Image-credits.md"):
    check(f"{p}: 404", get(p)[0] == 404)
check("wrong host: 403", get("/static/feed/VERITAS-feed.json", "evil.example")[0] == 403)
srv.shutdown()

# the rules and the queue
node = shutil.which("node")
if node:
    r = subprocess.run([node, os.path.join(HERE, "news_feed.js")], capture_output=True, text=True, encoding="utf-8", timeout=60)
    print(r.stdout.rstrip() + r.stderr)
    bad += r.returncode != 0
else:
    print("SKIPPED  the rules and the queue: Node is not installed")

print("all passed" if not bad else f"{bad} failed")
sys.exit(bool(bad))
