# VERITAS training kit, version 2

Version 1 never saw professional photos, screenshots or Gemini pictures, and it removed photos of people where it could. So it called real dogs and faces AI, and was unsure about Gemini. This kit fixes the training data.

You stream about **117 GB**, train on your graphics card, and send back one small folder. Pictures are shrunk as they arrive, so only about **25 GB** stays on disk. Nothing from your computer is uploaded.

## What you need
- Windows or Linux with an **NVIDIA graphics card, 6 GB or more**
- **Python 3.10 to 3.14**
- **50 GB free** on one drive, and an internet plan that allows 117 GB
- A charger, and sleep mode switched off while it runs

## Before you start: the most useful thing you can add
Put pictures **you are certain about** in these two folders. Aim for 50 or more in each.
- `own_pictures/real`: photos from your own phones, including people who said yes, and WhatsApp copies
- `own_pictures/ai`: pictures you made with Gemini, ChatGPT and others, including WhatsApp copies and screenshots of them

They are never trained on. They show how VERITAS will do when a judge uploads something.

## Steps (Windows)
Unzip this folder, open PowerShell inside it, and run these one at a time. On Linux, use `.venv/bin/python` in place of `.venv\Scripts\python`.

**1. Make a separate Python space**
```powershell
python -m venv .venv
```

**2. Install the tools (about 3 GB).** Skip this if you reuse the Python space from version 1.
```powershell
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```
```powershell
.venv\Scripts\python -m pip install numpy pillow pyarrow
```

**3. Check the computer.** It should end with `READY`.
```powershell
.venv\Scripts\python kit.py check
```

**4. Get the pictures.** It shows the time left. Stop it whenever you like and run it again to continue.
```powershell
.venv\Scripts\python kit.py get
```

**5. Check the pictures.** Open `data/sheet_real.jpg` and `data/sheet_ai.jpg` and see whether they look right. If you see a WARNING, send it to us before training.
```powershell
.venv\Scripts\python kit.py look
```

**6. Train.** It shows the time left and saves every 500 steps.
```powershell
.venv\Scripts\python kit.py train
```

**7. The final exam**
```powershell
.venv\Scripts\python kit.py test
```

**8. Send back the folder `send_back`** (about 45 MB).

## If something goes wrong
| Problem | What to do |
|---|---|
| It stopped, or says "pieces failed" | Run the same command again. It continues. |
| "out of memory" | Add `--batch 8 --steps 40000` to the `train` command |
| Slow internet or a data limit | Add `--gb 60` to the `check` and `get` commands. The result will be somewhat weaker. |
| Not enough space | Add `--data D:/veritas-data` (any drive) to **every** `kit.py` command |
| Anything else | Send us the last 20 lines |

## Please keep in mind
- **Run the final exam once**, and don't tune anything to improve it. That is what makes the result believable.
- **Don't re-share the pictures or put them on GitHub.** Much of the data is for non-commercial use only, and some of it shows real people.
- Most sources are filtered by their authors, but these are internet pictures, so a few may be unpleasant.
- When we confirm we have your results, delete the `data` folder.

## What is in the set
| Source | What it teaches | Streamed | Licence |
|---|---|---|---|
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) training part | Professional photos (Pexels), news and web photos, and AI pictures from dozens of generators | 46 GB | CC BY-NC 4.0 |
| [Rapidata benchmark](https://huggingface.co/datasets/Rapidata/text-to-image-human-feedback-benchmark) | 61 recent generators: the Nano Banana family (Gemini), GPT Image, Grok, FLUX 2 and more | 35 GB | CC BY 4.0 |
| [CommunityForensics-Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small) | Everyday photos (COCO, now with people), phone photos, landscapes | 11 GB | CC BY-NC-SA 4.0 |
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) Reddit part, real pictures only | Hobby photos and frames of real videos | 8 GB | CC BY-NC 4.0, and the posters' own rights |
| [Open Images](https://huggingface.co/datasets/finedet/openimages) | Everyday photos, many with people | 2.5 GB | CC BY 4.0 |
| [bitmind/nano-banana](https://huggingface.co/datasets/bitmind/nano-banana) | More Gemini pictures | 2 GB | MIT |
| [FFHQ](https://huggingface.co/datasets/gaunernst/ffhq-1024-wds) | Close-up faces | 1.5 GB | CC BY-NC-SA 4.0 |
| [Website](https://huggingface.co/datasets/silatus/1k_Website_Screenshots_and_Metadata) and [app](https://huggingface.co/datasets/joker-112/WildGUI_Screenshots) screenshots | That a screenshot is not an AI picture | 2 GB | CC BY-NC-SA 4.0, CC BY-NC 4.0 |
| [commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384) | The starting detector (Park and Owens, CVPR 2025) | 0.1 GB | MIT |

## The exam: never trained on
| Exam | Question it answers |
|---|---|
| Generators kept out of training (Midjourney 7, Seedream 5, FLUX 3, Veo 3, Sora 2 and others) | Does it catch AI it has never met? |
| New pictures from known generators, with Google's reported apart | Does it catch Gemini? |
| [OpenFake's Reddit exam](https://huggingface.co/datasets/ComplexDataLab/OpenFake), 3 GB | Does it work on what people really post? |
| [WildAIGC-Bench](https://huggingface.co/datasets/yuzj1997yzj/WildAIGC-Bench), 1 GB, human-checked news and social media pictures | Does it work on real misinformation? |
| Real photos by kind, and pictures with people | Whom does it wrongly accuse? |
| `own_pictures` | What will happen in front of the judges? |

Every exam is also run on "reposted" copies, shrunk and saved again like a shared picture.
