# Training data

`veritas_real.pt` was trained on **28,475 different pictures (3.9 GB after preparation)**: 10,781 AI-made and 17,694
real photos. These numbers cover this training only, not the earlier training of the
[starting detector](https://huggingface.co/OwensLab/commfor-model-384) by its authors.

**The pictures are not in this repository.** [training_pictures.csv](training_pictures.csv) lists every one, and
[the kit can fetch them again](#get-the-same-pictures).

## From download to training

| Stage | Pictures | Size |
|---|---|---|
| Downloaded | | 31.3 GB |
| After preparation | 60,931 | 7.6 GB |
| Set aside for training | 40,605 | 5.1 GB |
| **Used in training** | **28,475** | **3.9 GB** |

- **Preparation** removes exact duplicates and real photos labelled as containing people, shrinks large pictures, and saves AI and
  real pictures in the same way, so that the file type cannot give the answer away.
- **Training** picks pictures at random, every source equally often. 12,130 of the pictures set aside never came up.
- **Never trained on:** 2,948 pictures used to choose the version and set the limits, and 6,862 used in the final exam.

Pictures were shown 96,000 times in total, each time with a random crop, and often flipped, shrunk, blurred or saved again.

## AI-made pictures

| Generator | Name in the data | Pictures | Size | Times shown |
|---|---|---|---|---|
| Aurora (xAI) | `aurora-20-1-25` | 617 | 93 MB | 2,566 |
| DALL-E 3 | `dalle-3` | 590 | 112 MB | 2,443 |
| Flux 1 Pro | `flux-1-pro` | 630 | 92 MB | 2,547 |
| Flux 1.1 Pro | `flux-1.1-pro` | 613 | 99 MB | 2,462 |
| FLUX.1 Krea dev | `black-forest-labs/FLUX.1-Krea-dev` | 832 | 162 MB | 2,576 |
| Frames (Runway) | `frames-23-1-25` | 535 | 102 MB | 2,527 |
| Halfmoon (Reve) | `halfmoon-4-4-25` | 312 | 52 MB | 2,584 |
| HiDream I1 Full | `hidream-I1-full` | 313 | 44 MB | 2,594 |
| Ideogram | `ideogram` | 416 | 91 MB | 2,533 |
| Imagen 3 | `imagen-3` | 587 | 75 MB | 2,432 |
| Imagen 4 Ultra | `imagen-4-ultra-24-7-25` | 144 | 35 MB | 2,552 |
| Imagen 4 Ultra, experimental | `imagen-4.0-ultra-generate-exp-05-20` | 214 | 33 MB | 2,492 |
| Janus 7B | `janus-7b` | 671 | 26 MB | 2,464 |
| Krea 2 Turbo | `krea/Krea-2-Turbo` | 1,612 | 266 MB | 2,570 |
| Lumina | `lumina-17-2-25` | 359 | 59 MB | 2,456 |
| Midjourney 5.2 | `midjourney-5.2` | 560 | 97 MB | 2,539 |
| Qwen-Image Lightning | `lightx2v/Qwen-Image-Lightning` | 831 | 125 MB | 2,497 |
| Recraft v2 | `recraft-v2` | 409 | 78 MB | 2,621 |
| Stable Diffusion 3 | `stable-diffusion-3` | 536 | 88 MB | 2,545 |

## Real photos

| Source | Name in the data | Pictures | Size | Times shown |
|---|---|---|---|---|
| COCO (everyday photos) | `COCO` | 11,492 | 1,061 MB | 15,973 |
| LandscapesHQ (landscapes) | `LandscapesHQ` | 3,801 | 534 MB | 15,956 |
| VISION (phone photos) | `VISION` | 2,401 | 547 MB | 16,071 |

## By dataset

Each Rapidata set compares pictures from many generators, so its name does not say what was used from it. Pictures from the
five exam generators (GPT-4o, Flux 2 Pro, Seedream 3, Recraft v3 and Ideogram 4) and from Hunyuan Image 2.1 were left out of
training, including in the sets named after them.

| Dataset | Pictures | Size |
|---|---|---|
| [ComplexDataLab/OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) | 3,275 | 553 MB |
| [OwensLab/CommunityForensics-Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small) | 17,694 | 2,143 MB |
| [Rapidata/Flux-2-pro_t2i_human_preference](https://huggingface.co/datasets/Rapidata/Flux-2-pro_t2i_human_preference) | 853 | 150 MB |
| [Rapidata/Hidream_t2i_human_preference](https://huggingface.co/datasets/Rapidata/Hidream_t2i_human_preference) | 1,741 | 281 MB |
| [Rapidata/HunyuanImage-2.1_t2i_human_preference](https://huggingface.co/datasets/Rapidata/HunyuanImage-2.1_t2i_human_preference) | 113 | 17 MB |
| [Rapidata/Ideogram-V2_t2i_human_preference](https://huggingface.co/datasets/Rapidata/Ideogram-V2_t2i_human_preference) | 117 | 15 MB |
| [Rapidata/Imagen4_t2i_human_preference](https://huggingface.co/datasets/Rapidata/Imagen4_t2i_human_preference) | 609 | 83 MB |
| [Rapidata/OpenAI-4o_t2i_human_preference](https://huggingface.co/datasets/Rapidata/OpenAI-4o_t2i_human_preference) | 1,793 | 293 MB |
| [Rapidata/OpenGVLab_Lumina_t2i_human_preference](https://huggingface.co/datasets/Rapidata/OpenGVLab_Lumina_t2i_human_preference) | 700 | 94 MB |
| [Rapidata/Recraft-V2_t2i_human_preference](https://huggingface.co/datasets/Rapidata/Recraft-V2_t2i_human_preference) | 442 | 68 MB |
| [Rapidata/Recraft-v3-24-7-25_t2i_human_preference](https://huggingface.co/datasets/Rapidata/Recraft-v3-24-7-25_t2i_human_preference) | 236 | 39 MB |
| [Rapidata/Reve-AI-Halfmoon_t2i_human_preference](https://huggingface.co/datasets/Rapidata/Reve-AI-Halfmoon_t2i_human_preference) | 628 | 92 MB |
| [Rapidata/Runway_Frames_t2i_human_preferences](https://huggingface.co/datasets/Rapidata/Runway_Frames_t2i_human_preferences) | 47 | 8 MB |
| [Rapidata/xAI_Aurora_t2i_human_preferences](https://huggingface.co/datasets/Rapidata/xAI_Aurora_t2i_human_preferences) | 227 | 38 MB |

## The list: training_pictures.csv

One row for each picture, 28,475 in total.

| Column | Meaning |
|---|---|
| `sha256` | Fingerprint of the original picture, as stored in the dataset file |
| `label` | `AI` or `real` |
| `source` | The generator, or the photo collection |
| `dataset` | The Hugging Face dataset it came from |
| `dataset_file` | The file in that dataset. The exact version is in [files.json](../files.json). |
| `times_used` | How often it was shown during training |

## Get the same pictures

In `real_photo_kit`, after steps 1 and 2 of [START_HERE.md](../START_HERE.md):

```
python kit.py download
python kit.py prepare
```

This needs about 50 GB of free space. The downloads are fixed versions with checked fingerprints, and the split does not
change between runs. Please do not re-share the pictures.

## Licences

As listed in the kit's guide. Check each source before using the data for anything else.

| Source | Licence |
|---|---|
| Rapidata sets | CDLA-Permissive 2.0 |
| OpenFake | CC BY-NC 4.0 |
| CommunityForensics-Small | CC BY-NC-SA 4.0 |
| COCO labels | CC BY 4.0 |
