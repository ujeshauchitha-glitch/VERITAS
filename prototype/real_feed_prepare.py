"""Cut up to 16 evenly spaced still frames from every video in a real-media folder, for run_demo.py --real-feed. Needs ffmpeg.

  py real_feed_prepare.py FOLDER [path to ffmpeg]
"""
import json
import math
import os
import re
import subprocess
import sys

folder, ff = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ffmpeg"
with open(os.path.join(folder, "credits.json"), encoding="utf-8") as fh:
    files = [f["file"] for f in json.load(fh) if f["kind"] == "video"]
for f in files:
    src, out = os.path.join(folder, f), os.path.join(folder, f + ".frames")
    if os.path.isdir(out) and os.listdir(out):
        continue
    os.makedirs(out, exist_ok=True)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", subprocess.run([ff, "-i", src], capture_output=True, text=True, errors="replace").stderr)
    if not m:
        print("skipped, no duration:", f)
        continue
    d = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
    n = max(4, min(16, math.ceil(d * 2)))
    for i in range(n):
        at = d * (i + 0.5) / n
        subprocess.run([ff, "-v", "error", "-y", "-ss", f"{at:.2f}", "-i", src, "-frames:v", "1", "-q:v", "2",
                        "-vf", "scale='if(gt(iw,ih),-2,min(1024,iw))':'if(gt(iw,ih),min(1024,ih),-2)'", os.path.join(out, f"{i:02d}_{at:.2f}.jpg")])
    print(f, n, "frames")
