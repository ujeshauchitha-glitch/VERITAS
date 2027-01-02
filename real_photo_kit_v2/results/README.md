# Real-photo detector, version 2: results

Trained with the kit in [the folder above](../). "Check a file" on the VERITAS page uses it. These results are separate from
the main VERITAS results, which come from a simulated feed. Version 1 is in [real_photo_kit](../../real_photo_kit/results/README.md).

| File | What it is |
|---|---|
| `veritas_real.pt` | The trained detector (44 MB) |
| `results.json` | The exam results at every limit, and the number of pictures from each source |
| `reference.json` | How genuine and AI pictures scored in the exam, so the page can compare a new score with them |

## Results

The final exam was run once, on pictures never used in training. The limit was set beforehand, on other pictures, so that
about 1% of genuine ones are flagged by mistake. "Reposted" means shrunk and saved again, as when a picture is shared.

| | Pictures | Direct | Reposted |
|---|---|---|---|
| **Genuine pictures wrongly flagged** | 8,713 | **1.5%** | 1.5% |
| Genuine pictures with people, wrongly flagged | 1,613 | 2.0% | 2.6% |
| AI pictures from generators it never trained on, caught | 6,916 | **90.2%** | 88.4% |
| AI pictures from generators it trained on, caught | 3,538 | 85.1% | 81.7% |
| Google's generators (Gemini family), caught | 243 | 93.0% | 89.7% |
| AI pictures posted on Reddit, caught | 1,000 | 60.0% | 58.3% |
| AI pictures from news and social media, caught | 597 | 37.7% | 32.8% |

Separation (area under the ROC curve; 0.5 is guessing, 1 is perfect): 0.974 direct, 0.968 reposted.

### Against version 1, on the same pictures

Each at its own 1% limit, pictures as they are. Version 1 was scored after the exam, only for this comparison.

| | Version 1 | Version 2 |
|---|---|---|
| Genuine pictures wrongly flagged | 27.7% | **1.5%** |
| Genuine pictures with people, wrongly flagged | 54.4% | **2.0%** |
| Genuine screenshots wrongly flagged | 57.9% | **6.4%** |
| Never-seen generators, caught | 94.1% | 90.2% |
| Reddit AI, caught | 82.0% | 60.0% |
| News AI, caught | 71.0% | 37.7% |
| Separation | 0.900 | **0.974** |

Version 1 catches more only because it flags far too much. Limited to the same 1.5% of genuine pictures, it catches 20.9% of
never-seen generators and 12.4% of news AI.

## In VERITAS

[realmedia.py](../../prototype/veritas/realmedia.py) loads these files from this folder, so keep their names.

| Score | The scanner says | Genuine | Never-seen AI | Reddit AI | News AI |
|---|---|---|---|---|---|
| Above 2.504 (1% limit) | AI | 1.5% | 90.2% | 60.0% | 37.7% |
| Between | Not sure | 4.1% | 5.5% | 15.1% | 20.3% |
| Below -1.107 (5% limit) | No sign of AI | 94.4% | 4.3% | 24.9% | 42.0% |

The scanner then turns some "AI" answers into "not sure": when close-ups disagree, or when a picture looks like a screenshot and
the score is not high enough. Frames from videos need 3.0. These rules were set on the tuning pictures, not on the exam.

## How it was trained

| | |
|---|---|
| Starting point | [commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384) (MIT licence; Park and Owens, CVPR 2025) |
| Type | Vision transformer (ViT-S/16), 21.8 million parameters, 384 x 384 pixel crop |
| Pictures | 126,632 for training: 94,160 genuine from 10 sources, 32,472 AI. 116 GB was streamed. Sources and licences are in [START_HERE.md](../START_HERE.md) |
| Training | 20,000 steps of 16 pictures, half AI and half genuine |
| Hardware and time | NVIDIA RTX 5060 Laptop (8 GB); 49 minutes of training, 18 minutes for the exam |

`kit.py` was not changed.

**One warning came up.** The kit's picture check could partly tell AI from genuine by picture size alone (0.81; its warning starts
above 0.80). Training went ahead. Afterwards, on tuning pictures, shrinking the same pictures from over 700 pixels to 300 moved
the middle score by less than 0.1, so the detector does not seem to use size.

## Limits

- It misses many AI pictures that people really post, above all from the news. "No sign of AI" is not proof.
- Weak on some generators, such as Midjourney 7 (67.1% caught) and Z-Image Turbo (69.7%).
- Genuine screenshots are flagged more often than photos. Many of the AI training pictures are posters, logos and charts and few
  of the genuine ones are, so genuine posters and logos may be flagged too. That was not measured.
- No pictures of our own were in the exam, and it was not tested on whole videos.
- A flag is a reason to look closer, not proof.
- Much of the training data is for non-commercial use only, so treat the detector as non-commercial too.
