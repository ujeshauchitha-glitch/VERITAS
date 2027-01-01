# Real-photo detector: results

A detector for AI-generated pictures, trained on real photos and real AI pictures with the kit in [the folder above](../).
The "Scan a file" button on the VERITAS page uses it. These results are separate from the main VERITAS results, which come
from a simulated feed.

| File | What it is |
|---|---|
| `veritas_real.pt` | The trained detector (44 MB) |
| `results.json` | Every score from the final exam |
| [TRAINING_DATA.md](TRAINING_DATA.md) | What it was trained on, by source |
| [training_pictures.csv](training_pictures.csv) | The full list of training pictures. The pictures themselves are not included. |

## Results

The final exam was run once, on 6,862 pictures that were never used in training. The limit was set beforehand, on other
pictures, so that about 2% of real photos are flagged by mistake. "Reposted" means shrunk and saved again, as happens when
a picture is shared.

| | Pictures | Direct | Reposted |
|---|---|---|---|
| AI pictures from generators it never trained on, caught | 2,228 | **97.2%** | **93.1%** |
| AI pictures from generators it trained on, caught | 1,760 | 99.3% | 96.6% |
| Real photos wrongly flagged | 2,874 | 2.2% | 2.0% |

### Before and after training

| Version | Unseen generators caught | Reposted | Real photos wrongly flagged | Separation | Separation, reposted |
|---|---|---|---|---|---|
| Before training | 41.8% | 30.3% | 0.7% | 0.928 | 0.860 |
| Newly trained | 99.0% | 97.2% | 2.9% | 0.997 | 0.996 |
| **Average of both (chosen)** | 97.2% | 93.1% | 2.2% | 0.998 | 0.993 |

Separation is the area under the ROC curve: 0.5 is guessing, 1 is perfect. The version was chosen on separate pictures,
not on the exam.

The starting detector also flagged fewer real photos at this limit. When it may make about as many mistakes
(2.2%), it catches 56.3% of unseen generators. The fair comparison is therefore
**56% before and 97% after**.

### Generators it never trained on

| Generator | Pictures | Caught | Reposted |
|---|---|---|---|
| Flux 2 Pro | 150 | 90.0% | 80.7% |
| GPT-4o | 656 | 99.4% | 97.6% |
| Ideogram 4 | 1,000 | 95.9% | 90.6% |
| Recraft v3 | 210 | 99.0% | 96.7% |
| Seedream 3 | 212 | 99.5% | 96.2% |

### Generators it trained on (different pictures)

| Generator | Pictures | Caught | Reposted |
|---|---|---|---|
| Aurora (xAI) | 107 | 100.0% | 100.0% |
| DALL-E 3 | 80 | 100.0% | 98.8% |
| Flux 1 Pro | 107 | 98.1% | 98.1% |
| Flux 1.1 Pro | 99 | 97.0% | 93.9% |
| FLUX.1 Krea dev | 119 | 98.3% | 98.3% |
| Frames (Runway) | 88 | 95.5% | 87.5% |
| Halfmoon (Reve) | 35 | 97.1% | 94.3% |
| HiDream I1 Full | 65 | 98.5% | 98.5% |
| Ideogram | 65 | 100.0% | 92.3% |
| Imagen 3 | 90 | 100.0% | 98.9% |
| Imagen 4 Ultra | 28 | 100.0% | 96.4% |
| Imagen 4 Ultra, experimental | 44 | 100.0% | 97.7% |
| Janus 7B | 110 | 100.0% | 95.5% |
| Krea 2 Turbo | 325 | 100.0% | 96.9% |
| Lumina | 59 | 100.0% | 100.0% |
| Midjourney 5.2 | 81 | 100.0% | 92.6% |
| Qwen-Image Lightning | 108 | 100.0% | 97.2% |
| Recraft v2 | 71 | 100.0% | 95.8% |
| Stable Diffusion 3 | 79 | 100.0% | 100.0% |

### Real photos

| Source | Pictures | Wrongly flagged | Reposted |
|---|---|---|---|
| COCO (everyday photos) | 1,000 | 2.7% | 1.7% |
| LandscapesHQ (landscapes) | 1,000 | 1.1% | 1.5% |
| VISION (phone photos) | 874 | 2.7% | 3.0% |

## Use it

Set up the kit as in steps 1 and 2 of [START_HERE.md](../START_HERE.md), then run this from the `real_photo_kit` folder:

```python
import torch
from PIL import Image
import kit

model = kit.make_model()
model.load_state_dict(torch.load("results/veritas_real.pt", map_location="cpu", weights_only=True))
model.eval()

picture = Image.open("photo.jpg").convert("RGB")
if min(picture.size) > 1024:                       # very large pictures were shrunk in training too
    k = 1024 / min(picture.size)
    picture = picture.resize((round(picture.width * k), round(picture.height * k)), Image.BICUBIC)
with torch.inference_mode():
    score = model(kit.tensor(kit.view_test(picture, False, ""))[None]).item()
print(score, "flagged as AI" if score > -3.835 else "not flagged")
```

A higher score means more likely AI-made. -3.835 is the 2% limit; `results.json` also has limits for 1% and 5%.
It runs without a graphics card.

### In VERITAS

The page scanner ([realmedia.py](../../prototype/veritas/realmedia.py)) loads `veritas_real.pt` and `results.json` from this folder,
so keep their names. It uses two of the limits instead of the 2% one:

| Score | The scanner says | In the exam |
|---|---|---|
| Above the 1% limit (-2.934) | AI | 95.6% of unseen generators, 1.1% of real photos |
| Between the 5% and 1% limits | Not sure | 3.0% of unseen generators, 4.4% of real photos |
| Below the 5% limit (-4.625) | Real | 1.5% of unseen generators, 94.4% of real photos |

It also marks most screenshots as "not sure", and uses stricter limits for frames from videos.

## How it was trained

| | |
|---|---|
| Starting point | [commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384) (MIT licence; Park and Owens, CVPR 2025) |
| Type | Vision transformer (ViT-S/16), 21.8 million parameters, 384 x 384 pixel crop |
| Training | 6,000 steps of 16 pictures, half AI and half real |
| Final version | Average of the starting and newly trained detectors |
| Hardware | NVIDIA RTX 5060 Laptop (8 GB); about 2.5 GB of card memory used |
| Time | 12 minutes of training, 7 minutes for the exam |
| Software | Python 3.12, PyTorch 2.11.0 (CUDA 12.8), pyarrow 21.0.0 |

`kit.py` was not changed. Differences from the guide:

- PyTorch's `cu128` build instead of `cu126`, which does not support RTX 50-series cards.
- `pyarrow` 21.0.0, because Windows Smart App Control blocked version 27.
- `--workers 3`. A first run was lost to a power cut before the exam, so training was restarted from zero.

## Limits

- **Real photos of people were not tested.** The kit removes photos labelled as containing people. Do not rely on it for portraits.
- The exam's real photos are different pictures from the same three collections as the training ones. Mistakes on other
  kinds of photos could be higher.
- Some groups are small (Imagen 4 Ultra has 28 pictures, Flux 2 Pro 150), so their percentages are rough.
- It judges single pictures. It does not check movement or sound in videos.
- The VERITAS team's own tests found it weak on older generators such as ADM (see the
  [prototype README](../../prototype/README.md#scan-your-own-pictures-and-videos-optional)).
- A flag is a reason to look closer, not proof.

## Licence note

Some training data is licensed for non-commercial use only (see [TRAINING_DATA.md](TRAINING_DATA.md#licences)), so treat the
detector as non-commercial too.
