"""VERITAS training kit, version 2.

    python kit.py check       is this computer ready?
    python kit.py get         streams about 117 GB, keeps about 25 GB; can be stopped and restarted
    python kit.py look        makes sample sheets, and checks that file details do not give the answer away
    python kit.py train       trains on the graphics card; can be stopped and restarted
    python kit.py test        final exam, writes send_back/
    python kit.py all         everything above, in order

Optional: put pictures you are sure about in own_pictures/real and own_pictures/ai. They are only used in the final exam.
Pictures stay in the "data" folder beside this file (or --data D:/somewhere). Nothing is uploaded."""
import argparse, collections, hashlib, io, json, math, os, random, re, shutil, struct, sys, tarfile, time, urllib.error, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = "https://huggingface.co/"
# Generators that are never trained on, under any spelling. EXAM is looked at once, at the end; TUNE picks between versions.
EXAM = ("midjourney7", "seedream5", "seedreamv5", "flux3", "reve", "halfmoon", "museimage", "klingimage", "maiimage", "minimaxh3",
        "lumauni", "sora2", "veo3", "wanvideo25", "recraftv4")
TUNE = ("hidreamo1", "ernieimage", "fibo")
GOOGLE, OPENAI = ("nanobanana", "gemini"), ("gptimage",)
PEOPLE = re.compile(r"\b(man|men|woman|women|person|people|girl|boy|child|children|face|portrait|crowd|couple|player|bride|soldier|he|she|his|her)\b", re.I)
# How often each kind of real photo is shown. Professional and news photos lead, because version 1 never saw any.
REAL_SHARE = dict(pexels=.20, laion=.20, COCO=.14, openimages=.13, reddit=.08, VISION=.08, ffhq=.06, screenshots=.05, LandscapesHQ=.03, video=.05)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIDE, SHORT = 384, 440
TOTAL = 117                                                    # GB in the full set


def share(text) -> float:
    """A fixed number from 0 to 1 for a name, so every run splits the pictures the same way."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 2 ** 32


def family(maker):
    """"Seedream 5.0 Pro" and "seedream-v5.0" must count as the same generator, or the exam would leak into training."""
    return re.sub(r"[^a-z0-9]", "", maker.lower())


def sources():
    with open(os.path.join(HERE, "sources.json")) as fh:
        return json.load(fh)


# ------------------------------------------------------------------------------------------------ check

def check(D, gb):
    ok = True
    print("Python", sys.version.split()[0])
    try:
        import numpy, PIL, pyarrow, torch
        print("PyTorch", torch.__version__)
        if torch.cuda.is_available():
            g = torch.cuda.get_device_properties(0)
            print(f"Graphics card: {g.name}, {g.total_memory / 2 ** 30:.0f} GB")
        else:
            ok = False
            print("PROBLEM: PyTorch cannot see an NVIDIA graphics card. Training on the processor would take far too long.")
    except ImportError as e:
        ok = False
        print("PROBLEM: missing package:", e.name, "- see step 2 of the guide")
    os.makedirs(D, exist_ok=True)
    kept = sum(e.stat().st_size for r, _, f in os.walk(D) for e in os.scandir(r) if e.is_file())
    need, free = max(5, gb * 0.3 - kept / 1e9) + 12, shutil.disk_usage(D).free / 1e9
    print(f"Disk: {free:.0f} GB free at {os.path.abspath(D)}, about {need:.0f} GB needed")
    if free < need:
        ok = False
        print("PROBLEM: not enough space. Choose another drive with --data, or a smaller set with --gb 60")
    print("READY" if ok else "NOT READY")
    return ok


# ------------------------------------------------------------------------------------------------- get

def fetch(url, path, size, sha=None):
    """Continues a partial file, then checks its size and fingerprint."""
    if os.path.exists(path) and os.path.getsize(path) == size:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part, tries = path + ".part", 0
    while True:
        at = os.path.getsize(part) if os.path.exists(part) else 0
        if at > size:
            os.remove(part)
            at = 0
        if at < size:
            try:
                q = urllib.request.Request(url, headers={"Range": f"bytes={at}-"} if at else {})
                with urllib.request.urlopen(q, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as fh:
                    while b := r.read(1 << 20):
                        fh.write(b)
                if os.path.getsize(part) > at:
                    tries = 0
            except (OSError, urllib.error.URLError) as e:
                tries += 1
                if tries > 8:
                    raise SystemExit(f"Could not download {url}\n{e}\nRun the same command again to continue.")
                time.sleep(min(60, 3 * 2 ** tries))
            continue
        if sha:
            h = hashlib.sha256()
            with open(part, "rb") as fh:
                while b := fh.read(1 << 22):
                    h.update(b)
            if h.hexdigest() != sha:
                os.remove(part)
                tries += 1
                if tries > 3:
                    raise SystemExit(f"{url} keeps arriving damaged. Please tell the VERITAS team.")
                continue
        os.replace(part, path)
        return


class Remote(io.RawIOBase):
    """Reads only the needed parts of a file on the server."""

    def __init__(self, url, size):
        self.url, self.size, self.at = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, n, how=0):
        self.at = n + (0, self.at, self.size)[how]
        return self.at

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.at + n)
        out, tries = bytearray(), 0
        while self.at < end:
            try:
                q = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{end - 1}"})
                with urllib.request.urlopen(q, timeout=60) as r:
                    if r.status != 206 and end - self.at < self.size:
                        raise OSError("the server ignored the requested part")
                    while d := r.read(1 << 20):
                        out += d
                        self.at += len(d)
                        tries = 0
            except (OSError, urllib.error.URLError) as e:
                tries += 1
                if tries > 7:
                    raise OSError(f"{self.url}: {e}") from None
                time.sleep(min(120, 3 * 2 ** tries))
        return bytes(out)


def blocks(gb):
    """The pieces to fetch: spread evenly over every source, always the same ones, so a smaller set is a part of a larger one."""
    S, out = sources()["sources"], []
    for s in S:
        want = s["gb"] if s["name"].startswith("exam") else s["gb"] * gb / TOTAL
        F = sorted(s["files"], key=lambda f: share(f[0]))
        got, k = 0, 0
        while got < want * 1000 and k < 100:
            for f in F:
                if got >= want * 1000:
                    break
                size = f[1] / 1e6
                whole = s["name"] in ("everyday", "screens_web")
                if (whole and k) or (k and k * s["block_mb"] * 1.3 > size):
                    continue
                mb = size if whole else min(size, s["block_mb"])
                out.append(dict(source=s["name"], repo=s["repo"], rev=s["rev"], file=f[0], size=f[1], sha=f[2] if len(f) > 2 else None, k=k, mb=mb,
                                id=hashlib.sha256(f"{s['name']} {f[0]} {k}".encode()).hexdigest()[:14]))
                got += mb
            k += 1
    return sorted(out, key=lambda b: b["id"])


def split_ai(maker, prompt):
    m = family(maker)
    if m.startswith(EXAM):
        return "exam"
    if m.startswith(TUNE):
        return "tune"
    return "exam_known" if prompt and share(prompt) < 0.08 else "train"


def split_real(source, name):
    x = share("device " + name.split("_")[0] if source == "VISION" else name)        # whole phones are held out, not photos
    return "exam" if x < 0.1 else "tune" if x < 0.2 else "train"


def keep(raw, path, seed):
    """Same treatment for AI and genuine pictures, so that the file type or size cannot give the answer away."""
    from PIL import Image
    r = random.Random(seed)
    im = Image.open(io.BytesIO(raw))
    if im.width * im.height > 120_000_000:
        return None
    im = im.convert("RGB")
    if min(im.size) < 256 or max(im.size) > 4 * min(im.size):
        return None
    limit = r.randint(440, 1024)
    # Genuine photos are often huge. Only shrinking them would make "was shrunk a lot" look like "genuine", so half are cut first.
    if min(im.size) > 1.5 * limit and r.random() < 0.5:
        k = r.uniform(limit, min(im.size)) / min(im.size)
        w, h = round(im.width * k), round(im.height * k)
        x, y = r.randint(0, im.width - w), r.randint(0, im.height - h)
        im = im.crop((x, y, x + w, y + h))
    if min(im.size) > limit:
        k = limit / min(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), r.choice((Image.BICUBIC, Image.LANCZOS, Image.BILINEAR)))
    n = [min(s, 1024) for s in im.size]
    x, y = (r.randint(0, a - b) for a, b in zip(im.size, n))
    im.crop((x, y, x + n[0], y + n[1])).save(path, "JPEG", quality=r.randint(85, 98), subsampling=r.choice((0, 2)))
    return n


def rows_of(b, D):
    """Yields (picture bytes, label, maker or photo source, name or prompt, split, shows people)."""
    url, s = f"{HUB}datasets/{b['repo']}/resolve/{b['rev']}/{urllib.request.quote(b['file'])}", b["source"]
    if s == "screens_web":
        yield Remote(url, b["size"]).read(), 0, "screenshots", b["file"], split_real("screenshots", b["file"]), False
        return
    if s in ("ffhq", "screens_apps"):
        at = Remote(url, b["size"])
        end, seen = (b["k"] + 1) * b["mb"] * 1e6, 0
        raw = io.BytesIO(at.read(int(min(end, b["size"]))))                         # k is 0 unless a very large set was asked for
        src = "ffhq" if s == "ffhq" else "screenshots"
        with tarfile.open(fileobj=raw, mode="r|", ignore_zeros=True) as t:
            try:
                for m in t:
                    if not m.isfile() or not m.name.lower().endswith((".webp", ".jpg", ".jpeg", ".png")):
                        continue
                    seen += 1
                    if src == "ffhq" or seen % 6 == 0:                              # neighbouring video screenshots look alike
                        d = t.extractfile(m).read()
                        if len(d) == m.size:
                            group = m.name if src == "ffhq" else m.name.split("/")[0]       # keep one video on one side of the split
                            yield d, 0, src, m.name, split_real(src, group), src == "ffhq"
            except (tarfile.ReadError, EOFError):
                pass                                                                # the piece ends in the middle of a picture
        return
    import pyarrow.parquet as pq
    if s == "everyday":                                                             # one big block per file, so it goes through the disk
        tmp = os.path.join(D, "tmp", b["id"])
        fetch(url, tmp, b["size"], b["sha"])
        with pq.ParquetFile(tmp) as t:
            for g in t.iter_batches(16, columns=["image_name", "image_data", "model_name", "label"]):
                for x in g.to_pylist():
                    m, n = x["model_name"], x["image_name"]
                    if str(x["label"]) == "0" and m in ("COCO", "VISION", "LandscapesHQ"):
                        yield x["image_data"], 0, m, n, split_real(m, n), None
        os.remove(tmp)
        return
    t = pq.ParquetFile(Remote(url, b["size"]))
    n = t.metadata.num_row_groups
    if b["k"] >= n:
        return
    g = (int(share(b["file"]) * n) + b["k"]) % n
    have = set(t.schema_arrow.names)
    want = [c for c in ("image", "image1", "image2", "model1", "model2", "prompt", "label", "model", "row_id", "id", "width", "height", "objects",
                        "nsfw_score", "type") if c in have]
    if s == "exam_news":
        want = ["raw_image", "label", "sample_id"]
    if s == "openimages":
        want = ["image"]
    if s == "openfake_reddit" and t.read_row_group(g, columns=["label"]).column(0).to_pylist().count("real") < 20:
        return                                                                      # nearly all AI, so not worth the download
    for i, x in enumerate(t.read_row_group(g, columns=want).to_pylist()):
        if s == "rapidata":
            for j in "12":
                p = x["prompt"] or ""
                yield x["image" + j]["bytes"], 1, x["model" + j], p, split_ai(x["model" + j], p), bool(PEOPLE.search(p))
        elif s == "nano_banana":
            yield x["image"]["bytes"], 1, "nano-banana", str(x["id"]), split_ai("nano-banana", str(x["id"])), None
        elif s == "exam_news":
            yield x["raw_image"]["bytes"], int(x["label"] == "aigc"), "news and social media", x["sample_id"], "news", None
        elif s == "openimages":
            name = f"{b['file']} {g} {i}"
            yield x["image"]["bytes"], 0, "openimages", name, split_real(s, name), None
        else:
            if (x.get("nsfw_score") or 0) > 0.3:
                continue
            if s == "openfake_reddit":                         # its AI pictures do not name their generator, which could be an exam one
                if x["label"] == "real":
                    src = "video" if x["type"] == "video_frame" else "reddit"
                    yield x["image"]["bytes"], 0, src, x["row_id"], split_real(src, x["row_id"]), None
                continue
            p, ai = x.get("prompt") or "", x["label"] == "fake"
            m, who = x["model"] or "unknown", bool(PEOPLE.search(p)) if p else None
            if s.startswith("exam"):
                f = family(m)                                  # generators we did train on are reported apart from the unseen ones
                where = "wild" if s == "exam_reddit" else "exam" if not ai or f.startswith(EXAM) else "tune" if f.startswith(TUNE) else "exam_known"
                yield x["image"]["bytes"], int(ai), m if ai else "test " + m, p, where, who
            elif ai:
                yield x["image"]["bytes"], 1, m, p, split_ai(m, p), who
            else:
                yield x["image"]["bytes"], 0, m, x["row_id"], split_real(m, x["row_id"]), who


def get_one(a):
    D, b = a
    note = os.path.join(D, "pictures", b["id"] + ".json")
    if os.path.exists(note):
        return b["mb"], 0, None
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 400_000_000
    folder = os.path.join(D, "pictures", b["id"])
    os.makedirs(folder, exist_ok=True)
    rows, seen = [], set()
    try:
        for raw, label, source, name, split, people in rows_of(b, D):
            h = hashlib.sha256(raw).hexdigest()
            if h in seen or split == "skip":
                continue
            seen.add(h)
            p = os.path.join(folder, h[:20] + ".jpg")
            try:
                size = keep(raw, p, h)
            except Exception:                                  # one broken picture must not stop the run
                size = None
            if size:
                rows.append(dict(id=h, label=label, source=source, split=split, people=people, size=size, bytes=os.path.getsize(p),
                                 origin=b["source"], path=os.path.relpath(p, D).replace("\\", "/")))
    except Exception as e:
        return 0, 0, f"{b['source']} {b['file']}: {type(e).__name__} {str(e)[:200]}"
    with open(note + ".part", "w") as fh:
        json.dump(rows, fh)
    os.replace(note + ".part", note)
    return b["mb"], len(rows), None


def get(D, gb, workers):
    m = sources()["model"]
    fetch(f"{HUB}{m['repo']}/resolve/{m['rev']}/{m['file']}", os.path.join(D, "start.safetensors"), m["size"], m["sha256"])
    os.makedirs(os.path.join(D, "tmp"), exist_ok=True)
    B = blocks(gb)
    todo = [b for b in B if not os.path.exists(os.path.join(D, "pictures", b["id"] + ".json"))]
    total, left = sum(b["mb"] for b in B), sum(b["mb"] for b in todo)
    print(f"{len(B)} pieces, {total / 1000:.0f} GB in all, {left / 1000:.0f} GB still to fetch", flush=True)
    done, kept, bad, t0 = 0, 0, [], time.time()
    with ProcessPoolExecutor(workers) as ex:
        for n, j in enumerate(as_completed([ex.submit(get_one, (D, b)) for b in todo]), 1):
            mb, k, why = j.result()
            done, kept = done + mb, kept + k
            if why:
                bad.append(why)
                print("will need another try:", why, flush=True)
            if n % 10 == 0 or n == len(todo):
                mins = (time.time() - t0) / 60
                print(f"piece {n} of {len(todo)}, {done / 1000:.1f} GB, {kept} pictures kept, about {mins / max(done, 1) * (left - done):.0f} min left", flush=True)
    L = pictures(D)
    print(f"\n{len(L)} different pictures")
    for k in sorted({x["split"] for x in L}):
        ai = [x for x in L if x["split"] == k and x["label"]]
        re_ = [x for x in L if x["split"] == k and not x["label"]]
        print(f"  {k:11s} AI {len(ai):6d} from {len({family(x['source']) for x in ai}):3d} generators (Google {sum(family(x['source']).startswith(GOOGLE) for x in ai)})"
              f"   real {len(re_):6d}: " + ", ".join(f"{a} {n}" for a, n in collections.Counter(x["source"] for x in re_).most_common()))
    leak = {family(x["source"]) for x in L if x["split"] == "train" and x["label"] and family(x["source"]).startswith(EXAM + TUNE)}
    assert not leak, leak
    if bad:
        raise SystemExit(f"{len(bad)} pieces failed. Run the same command again to fetch them.")


def pictures(D):
    """Every picture once. If the same file turns up in two places, the exam copy wins, so nothing in the exam was trained on."""
    rank = dict(exam=0, wild=0, news=0, exam_known=1, tune=2, train=3)
    best, folder = {}, os.path.join(D, "pictures")
    for n in sorted(os.listdir(folder)):
        if n.endswith(".json"):
            with open(os.path.join(folder, n)) as fh:
                for x in json.load(fh):
                    if x["id"] not in best or rank[x["split"]] < rank[best[x["id"]]["split"]]:
                        best[x["id"]] = x
    return [best[k] for k in sorted(best)]


def look(D):
    """Two honest checks before spending hours: can a person see that the sheets are right, and is there a shortcut?"""
    import numpy as np
    from PIL import Image
    L = [x for x in pictures(D) if x["split"] == "train"]
    r = random.Random(1)
    for y, name in ((0, "real"), (1, "ai")):
        W = Image.new("RGB", (8 * 200, 6 * 200))
        for i, x in enumerate(r.sample([x for x in L if x["label"] == y], min(48, sum(x["label"] == y for x in L)))):
            with Image.open(os.path.join(D, x["path"])) as im:
                im.thumbnail((200, 200))
                W.paste(im, (i % 8 * 200, i // 8 * 200))
        W.save(os.path.join(D, f"sheet_{name}.jpg"))
    y = np.array([x["label"] for x in L])
    w, h, b = (np.array(v, float) for v in zip(*((*x["size"], x["bytes"]) for x in L)))
    for name, v in (("picture size", np.minimum(w, h)), ("shape", np.maximum(w, h) / np.minimum(w, h)), ("file size per pixel", b / w / h)):
        a = auc(v[y == 1], v[y == 0])
        a = max(a, 1 - a)
        print(f"Telling AI from real by {name} alone: {a:.2f} (0.5 = useless, which is what we want)" + ("   WARNING: tell the VERITAS team" if a > 0.8 and name != "shape" else ""))
    print("Shape may score high, because most AI pictures are square. Training only ever shows square cut-outs, so the model cannot use it.")
    print("Look at sheet_real.jpg and sheet_ai.jpg in", D)


# ------------------------------------------------------------------------------------------------ model

def make_model():
    import torch
    from torch import nn
    import torch.nn.functional as fn

    class Attention(nn.Module):
        def __init__(self, d, heads):
            super().__init__()
            self.heads, self.qkv, self.proj = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)

        def forward(self, x):
            b, n, d = x.shape
            q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            return self.proj(fn.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))

    class Mlp(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

        def forward(self, x):
            return self.fc2(fn.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self, d, heads):
            super().__init__()
            self.norm1, self.attn = nn.LayerNorm(d, eps=1e-6), Attention(d, heads)
            self.norm2, self.mlp = nn.LayerNorm(d, eps=1e-6), Mlp(d)

        def forward(self, x):
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class Detector(nn.Module):
        """ViT-S/16 at 384 px, the layout of OwensLab/commfor-model-384 (MIT licence, Park & Owens, CVPR 2025)."""

        def __init__(self, d=384, depth=12, heads=6):
            super().__init__()
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
            self.pos_embed = nn.Parameter(torch.zeros(1, (SIDE // 16) ** 2 + 1, d))
            self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, d, 16, 16)})
            self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
            self.norm, self.head = nn.LayerNorm(d, eps=1e-6), nn.Linear(d, 1)

        def forward(self, x):
            x = self.patch_embed["proj"](x).flatten(2).transpose(1, 2)
            x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
            for b in self.blocks:
                x = b(x)
            return self.head(self.norm(x)[:, 0])[:, 0]

    return Detector()


def read_weights(path):
    """A .safetensors file: a length, a JSON header, then plain numbers. No code is run."""
    import numpy as np, torch
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        head = json.loads(fh.read(n))
        body = fh.read()
    out = {}
    for k, v in head.items():
        if k != "__metadata__":
            a, b = v["data_offsets"]
            out[k.removeprefix("vit.")] = torch.from_numpy(np.frombuffer(body[a:b], "<f4").reshape(v["shape"]).copy())
    return out


def start_weights(D):
    return read_weights(os.path.join(D, "start.safetensors"))


# --------------------------------------------------------------------------------------------- pictures

def tensor(im):
    import numpy as np, torch
    a = (np.asarray(im, np.float32) / 255 - np.float32(MEAN)) / np.float32(STD)
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def short_side(im, n):
    from PIL import Image
    k = n / min(im.size)
    return im.resize((max(n, round(im.width * k)), max(n, round(im.height * k))), Image.BILINEAR)


def saved_again(im, quality, kind="JPEG"):
    from PIL import Image
    b = io.BytesIO()
    im.save(b, kind, quality=quality)
    b.seek(0)
    return Image.open(b).convert("RGB")


def view_train(im, r):
    from PIL import Image, ImageFilter
    if r.random() < 0.35:                                      # a close-up, so that blurred backgrounds do not decide everything
        k = r.uniform(max(0.4, min(1, 260 / min(im.size))), 1)
        w, h = int(im.width * k), int(im.height * k)
        x, y = r.randint(0, im.width - w), r.randint(0, im.height - h)
        im = im.crop((x, y, x + w, y + h))
    for _ in range(r.choice((0, 1, 1, 2))):                    # like a picture that was shared once or twice: smaller, saved again
        if r.random() < 0.7:
            k = max(r.uniform(0.45, 1), min(1, 200 / min(im.size)))
            im = im.resize((round(im.width * k), round(im.height * k)), r.choice((Image.BILINEAR, Image.BICUBIC, Image.LANCZOS)))
        im = saved_again(im, r.randint(45, 95), "WEBP" if r.random() < 0.15 else "JPEG")
    if r.random() < 0.1:
        im = im.filter(ImageFilter.GaussianBlur(r.uniform(0.2, 1.2)))
    if r.random() < 0.1:
        im = im.filter(ImageFilter.UnsharpMask(r.uniform(0.5, 2), r.randint(40, 150), 2))         # phones and editors sharpen
    im = short_side(im, r.randint(SIDE, 560) if r.random() < 0.5 else SHORT)
    x, y = r.randint(0, im.width - SIDE), r.randint(0, im.height - SIDE)
    im = im.crop((x, y, x + SIDE, y + SIDE))
    return im.transpose(Image.FLIP_LEFT_RIGHT) if r.random() < 0.5 else im


def view_test(im, reposted, seed):
    from PIL import Image
    if reposted:
        r = random.Random(seed)
        k = r.uniform(0.5, 0.9)
        im = saved_again(im.resize((max(200, round(im.width * k)), max(200, round(im.height * k))), Image.BICUBIC), r.randint(60, 85))
    im = short_side(im, SHORT)
    x, y = (im.width - SIDE) // 2, (im.height - SIDE) // 2
    return im.crop((x, y, x + SIDE, y + SIDE))


class TrainSet:
    """Half AI, half genuine. Item n is always the same picture. Later, 3 in 10 come from the pictures it got most wrong."""

    def __init__(self, D, L, n, hard=()):
        self.D, self.n, self.hard = D, n, [[], []]
        g = [collections.defaultdict(list), collections.defaultdict(list)]
        for x in L:
            g[x["label"]][family(x["source"]) if x["label"] else x["source"]].append(x["path"])
        hard = set(hard)
        for x in L:
            if x["id"] in hard:
                self.hard[x["label"]].append(x["path"])
        self.names, self.g, self.w = [sorted(g[0]), sorted(g[1])], g, []
        boost = lambda k: 3 if k.startswith(GOOGLE) else 2 if k.startswith(OPENAI) else 1
        self.w.append([REAL_SHARE.get(k, 0.02) for k in self.names[0]])
        self.w.append([boost(k) * min(len(g[1][k]), 2000) ** 0.5 for k in self.names[1]])

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import torch
        from PIL import Image
        r = random.Random(f"train {i}")
        y = i % 2
        if self.hard[y] and r.random() < 0.3:
            p = r.choice(self.hard[y])
        else:
            p = r.choice(self.g[y][r.choices(self.names[y], self.w[y])[0]])
        with Image.open(os.path.join(self.D, p)) as im:
            return tensor(view_train(im.convert("RGB"), r)), torch.tensor(float(y))


class TestSet:
    def __init__(self, D, L, reposted):
        self.D, self.L, self.reposted = D, L, reposted

    def __len__(self):
        return len(self.L)

    def __getitem__(self, i):
        from PIL import Image
        x = self.L[i]
        with Image.open(os.path.join(self.D, x["path"])) as im:
            return tensor(view_test(im.convert("RGB"), self.reposted, x["id"]))


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def score(model, D, L, reposted, workers, batch=32):
    import numpy as np, torch
    dev = device()
    model.eval().to(dev)
    out = []
    with torch.inference_mode(), torch.autocast(dev, torch.float16 if dev == "cuda" else torch.bfloat16, enabled=dev == "cuda"):
        for x in torch.utils.data.DataLoader(TestSet(D, L, reposted), batch, num_workers=workers):
            out.append(model(x.to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def auc(ai, real):
    import numpy as np
    s = np.sort(real)
    return float(((np.searchsorted(s, ai, "left") + np.searchsorted(s, ai, "right")) / 2 / len(s)).mean())


def some(L, per_source):
    """At most this many of each source, always the same ones."""
    g = collections.defaultdict(list)
    for x in sorted(L, key=lambda x: x["id"]):
        g[x["label"], x["source"]].append(x)
    return [x for v in g.values() for x in v[:per_source]]


# ------------------------------------------------------------------------------------------------ train

def find_hard(model, D, L, workers):
    """The fifth of each side that it judges worst, found half way through."""
    import numpy as np
    L = some([x for x in L if x["split"] == "train"], 2500)
    s = score(model, D, L, False, workers)
    y = np.array([x["label"] for x in L])
    wrong, out = np.where(y == 1, -s, s), []
    for v in (0, 1):
        at = np.where(y == v)[0]
        out += [L[i]["id"] for i in at[np.argsort(-wrong[at])][:len(at) // 5]]
    return out


def train(D, steps, batch, workers):
    import numpy as np, torch
    import torch.nn.functional as fn
    dev = device()
    L = pictures(D)
    model = make_model()
    model.load_state_dict(start_weights(D))
    tune = some([x for x in L if x["split"] == "tune"], 200)
    y = np.array([x["label"] for x in tune])
    save, hardfile = os.path.join(D, "training.pt"), os.path.join(D, "hard.json")

    def measure(when):
        s = score(model, D, tune, True, workers)
        print(f"{when}, on reposted pictures from generators it never trains on: separation {auc(s[y == 1], s[y == 0]):.4f} (0.5 = guessing, 1 = perfect)", flush=True)

    at, c = 0, None
    if os.path.exists(save):
        c = torch.load(save, map_location=dev, weights_only=True)
        if (c["steps"], c["batch"]) != (steps, batch):
            c = None
    if c is None:
        measure("Before training")
    model.to(dev).train()
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([dict(params=body, top=2e-5), dict(params=head, top=1e-4)], lr=1e-5, weight_decay=0.05)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    slow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}             # a running average, steadier than the last step
    if c:
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        slow, at = c["slow"], c["at"]
        print("Continuing from step", at, flush=True)
    learn, half = [x for x in L if x["split"] == "train"], steps // 2
    t0, begin, run = time.time(), at, []
    while at < steps:
        hard, stop = [], half if at < half else steps
        if at >= half:
            tag = f"{steps} {batch}"
            old = json.load(open(hardfile)) if os.path.exists(hardfile) else {}
            if old.get("run") != tag or at == half:
                print("Half way: looking for the pictures it gets most wrong", flush=True)
                old = dict(run=tag, ids=find_hard(model, D, L, workers))
                with open(hardfile, "w") as fh:
                    json.dump(old, fh)
                model.train()
            hard = old["ids"]
        data = torch.utils.data.Subset(TrainSet(D, learn, steps * batch, hard), range(at * batch, stop * batch))
        for x, t in torch.utils.data.DataLoader(data, batch, num_workers=workers, pin_memory=dev == "cuda"):
            k = min(1, (at + 1) / (0.05 * steps + 1)) * 0.5 * (1 + math.cos(math.pi * at / steps))
            for g in opt.param_groups:
                g["lr"] = g["top"] * k
            with torch.autocast(dev, torch.float16, enabled=dev == "cuda"):
                z = model(x.to(dev, non_blocking=True))
            loss = fn.binary_cross_entropy_with_logits(z.float(), t.to(dev) * 0.96 + 0.02)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            d = min(0.999, (at + 1) / (at + 10))
            with torch.no_grad():
                for n, v in model.state_dict().items():
                    slow[n].mul_(d).add_(v.float(), alpha=1 - d)
            run.append(loss.item())
            at += 1
            if at % 50 == 0 or at == steps:
                print(f"step {at} of {steps}, error {np.mean(run[-50:]):.3f}, about "
                      f"{(time.time() - t0) / (at - begin) * (steps - at) / 60:.0f} min left", flush=True)
            if at % 500 == 0 or at in (half, steps):
                torch.save(dict(model=model.state_dict(), slow=slow, opt=opt.state_dict(), scaler=scaler.state_dict(), at=at, steps=steps, batch=batch), save + ".part")
                os.replace(save + ".part", save)
            if at % 4000 == 0 and at < steps:
                measure(f"Step {at}")
                model.train()
    measure("After training")


# ------------------------------------------------------------------------------------------------- test

def own_pictures(D):
    """Your own pictures: the closest thing to what a judge will upload."""
    out = []
    for y, name in ((0, "real"), (1, "ai")):
        folder = os.path.join(HERE, "own_pictures", name)
        for n in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
            if n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                p = os.path.join(folder, n)
                out.append(dict(id="own " + n, label=y, source="own pictures", split="own", people=None, path=p))
    return out


def test(D, workers):
    """TUNE pictures choose the version and set the limits; the exam pictures only judge."""
    import numpy as np, torch
    L = pictures(D)
    old = start_weights(D)
    c = torch.load(os.path.join(D, "training.pt"), map_location="cpu", weights_only=True)
    if c["at"] < c["steps"]:
        raise SystemExit("Training is not finished. Run: python kit.py train")
    versions = {"before": old, "after": c["model"], "steady": c["slow"], "average": {k: (old[k] + c["slow"][k]) / 2 for k in old}}
    tune = some([x for x in L if x["split"] == "tune"], 1000)
    exam = some([x for x in L if x["split"] in ("exam", "exam_known", "wild", "news")], 1000) + own_pictures(D)
    trained = {family(x["source"]) for x in L if x["split"] == "train" and x["label"]}
    for x in exam:                                             # a generator that never turned up in training belongs with the unseen ones
        f = family(x["source"])
        if x["split"] == "exam_known" and not any(f.startswith(t) or t.startswith(f) for t in trained):
            x["split"] = "exam"
    ty, ey = (np.array([x["label"] for x in q]) for q in (tune, exam))
    model, report, limits, merit, raw = make_model(), {}, {}, {}, {}
    for v, w in versions.items():
        model.load_state_dict(w)
        s = [score(model, D, tune, r, workers) for r in (False, True)]
        real = np.concatenate([q[ty == 0] for q in s])
        kinds = np.array([x["source"] for x in tune if not x["label"]] * 2)
        limits[v] = {str(p): float(np.quantile(real, 1 - p / 100)) for p in (1, 2, 5)}
        # The limit at which even the kind of real photo it finds hardest is wrongly flagged at most 2% of the time.
        limits[v]["worst kind 2"] = max(float(np.quantile(real[kinds == k], 0.98)) for k in set(kinds) if (kinds == k).sum() >= 100) if any((kinds == k).sum() >= 100 for k in set(kinds)) else limits[v]["2"]
        merit[v] = float(np.mean([(q[ty == 1] > limits[v]["1"]).mean() for q in s]))           # AI caught when 1% of real photos are flagged
        report[v], raw[v] = {}, {}
        for r, name in ((False, "direct"), (True, "reposted")):
            e = score(model, D, exam, r, workers)
            raw[v][name] = [round(float(q), 3) for q in e]
            res = {"separation": round(auc(e[ey == 1], e[ey == 0]), 4)}
            for p, lim in limits[v].items():
                g = collections.defaultdict(list)
                for x, hit in zip(exam, e > lim):
                    kind = {"exam": "never-seen AI", "exam_known": "known AI", "wild": "Reddit AI", "news": "news AI", "own": "own AI"}[x["split"]] if x["label"] else "real"
                    g[f"ALL {kind}"].append(hit)
                    g[f"{kind}: {x['source']}"].append(hit)
                    if x["people"]:
                        g[f"PEOPLE {kind}"].append(hit)
                    if x["label"] and family(x["source"]).startswith(GOOGLE):
                        g["GOOGLE AI"].append(hit)
                res[f"flagged at limit {p}"] = {k: f"{np.mean(h):.1%} of {len(h)}" for k, h in sorted(g.items())}
            report[v][name] = res
        print(v, "done", flush=True)
    best = max((v for v in versions if v != "before"), key=merit.get)
    out = os.path.join(HERE, "send_back")
    os.makedirs(out, exist_ok=True)
    torch.save({k: t.half().cpu() for k, t in versions[best].items()}, os.path.join(out, "veritas_real.pt"))
    counts = {" / ".join(k): n for k, n in sorted(collections.Counter((x["split"], "AI" if x["label"] else "real", x["source"]) for x in L).items())}
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(dict(kit=2, chosen=best, chosen_on=merit, limits=limits, steps=c["steps"], batch=c["batch"], pictures=counts, exam=report), fh, indent=1)
    with open(os.path.join(out, "scores.json"), "w") as fh:
        json.dump(dict(pictures=[[x["id"][:16] if x["split"] != "own" else x["id"], x["label"], x["source"], x["split"], x["people"]] for x in exam], scores=raw[best], before=raw["before"]), fh)
    a, b = report[best], report["before"]
    print(f"\nChosen version: {best}. Share of pictures called AI, with the limit that flags about 1% of real photos:")
    print(f"  {'':44s}{'direct':>18s}{'reposted':>18s}{'direct, untrained':>20s}")
    for k, v in a["direct"]["flagged at limit 1"].items():
        print(f"  {k[:43]:44s}{v:>18s}{a['reposted']['flagged at limit 1'][k]:>18s}{b['direct']['flagged at limit 1'][k]:>20s}")
    print("\nPlease send back the folder", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "get", "look", "train", "test", "all"])
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="folder for the pictures")
    ap.add_argument("--gb", type=float, default=TOTAL, help="how much to stream; 60 and 200 also work")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16, help="use 8 if the graphics card runs out of memory")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    a = ap.parse_args()
    if a.what in ("check", "all") and not check(a.data, a.gb) and a.what == "all":
        raise SystemExit(1)
    if a.what in ("get", "all"):
        get(a.data, a.gb, a.workers)
    if a.what in ("look", "all"):
        look(a.data)
    if a.what in ("train", "all"):
        train(a.data, a.steps, a.batch, a.workers)
    if a.what in ("test", "all"):
        test(a.data, a.workers)


if __name__ == "__main__":
    main()
