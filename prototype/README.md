# VERITAS: prototype

VERITAS is a prototype agent for Problem Statement 01 (Agentic AI Tools) of the CyberPeace Foundation ISR Innovation Hackathon. It watches a simulated multi-platform feed and flags deepfakes and disinformation without waiting for anyone to report them. For each post it runs a chain of forensic tools and returns a verdict a non-expert can follow, with the evidence behind it.

Everything here is synthetic: a fictional city, fictional accounts, procedurally generated photos, voice notes and videos. Nothing is scraped and there is no personal data. It needs only Python 3 with `numpy` and `Pillow`. There is no GPU requirement and no internet access.

## Run it

```powershell
py -3.14 evaluate.py      # builds train/calibration/test feeds, trains + calibrates, writes results/
py -3.14 run_demo.py      # open http://localhost:8765 and press Run simulated feed (--autostart skips the button)
py -3.14 verify_audit.py results/audit_log_<seed>.jsonl   # proves the decision log was not edited
py -3.14 tests/run_scenarios.py   # 1,300 scenario tests with exact expected outcomes
py -3.14 tests/check_search.py    # the fast searches give the same answers as comparing with everything
py -3.14 tests/news_feed.py       # the front page's news feed: its data, pictures, routes and queue (the queue part needs Node)
py -3.14 tests/photo_scan.py      # the photo scanner's rules and its written analysis, with stand-in scores
py -3.14 tests/check_mark.py      # finds Gemini's star when it is there, and only then
py -3.14 tests/edge_cases.py      # 39 families of hard cases (debunks, partial fakes, new generators, odd files)
```

The first `evaluate.py` run builds the training bank: about an hour on six cores. It is saved in parts, so it can be stopped and resumed. Media and bank are kept in `cache/` (about 2 GB; set `VERITAS_CACHE` to use another folder). Later runs reuse it and take about two minutes. The saved media are remade automatically if the simulator code changes.

`evaluate.py` signs `models/fusion.json`; `run_demo.py` refuses to start if the model was changed afterwards. In deployment, set `VERITAS_MODEL_KEY` and `VERITAS_AUDIT_KEY` from a secret store; locally they are generated into `models/.model_key` and `results/.audit_key` (do not share these files).

`run_demo.py --llm` lets Claude rephrase the explanations. This is optional and needs `pip install anthropic` and credentials. The agent then checks that every sentence cites evidence that exists, and falls back to the template if one doesn't. The LLM never decides the verdict.

## Scan your own pictures and videos (optional)

Press **Check a file** on the page, or drop or paste a file. Everything stays on your computer: nothing is saved or sent anywhere.

This uses a separate model trained on real photos (`../real_photo_kit_v2`), because the agent's own detectors only know the simulated feed. It needs PyTorch (`py -m pip install torch`) and the two files `veritas_real.pt` and `results.json` in `real_photo_kit_v2/results`, or another folder given with `--real-model`. Without them the rest of VERITAS works as before. The model was trained partly on non-commercial data, so treat it as non-commercial.

- **A different analysis each time:** under every result, `veritas/analysis.py` puts that file's own measurements into words: its score against pictures with known answers, five close-ups, whether a re-saved copy gets the same answer, plain areas, and what the file holds. It never describes what the picture shows, because the model cannot tell.
- **Accuracy:** in its [final exam](../real_photo_kit_v2/results/README.md), the model alone wrongly called 1.5% of 8,713 genuine pictures AI-made, and 2.0% of those with people. It caught 90.2% of AI pictures from generators it never trained on, but only 60.0% of those from Reddit and 37.7% of those from the news. The scanner adds cautious rules on top (close-ups must agree, screenshots need stronger evidence), so its own numbers differ a little.
- **Gemini's star:** it looks for the see-through star Google puts in the bottom right corner (`veritas/aimark.py`), because shared copies lose the label inside the file. A label or a star makes the verdict "Made with AI". Stars added by us to 30 shared AI pictures raised the number called AI from 16 to 21 with version 1 of the model (not repeated with version 2); faint stars on busy backgrounds are often missed. A clear match never appeared on 1,061 genuine photos and 88 screenshots, which were also used to set the limits. Only one real Gemini picture was tested. Google also stars real photos edited with Gemini, and anyone can paste a star.
- **Videos:** up to 16 moments are judged as pictures. Movement and sound are not checked. The limit was set on still pictures compressed like video. This version has not been tested on whole videos yet.
- **Version 1** is still in `../real_photo_kit`. To use it, start with `--real-model ../real_photo_kit/results`. The next two results are from version 1 and were not repeated with version 2.
- **Version 1, pictures:** on 108 openly licensed files from Wikimedia Commons, it flagged 41 of 48 AI pictures and said "Not sure" about the other 7. It flagged none of 60 genuine photos, but said "Not sure" about 25. This is a small check, not an accuracy figure: some of the AI pictures had been used while adjusting the scanner's rules, and 13 unsuitable files (screenshots, logos, pictures that may show real people) were left out by hand.
- **Version 1, videos:** of 11 AI videos it flagged 6, was unsure about 1 and missed 4. None of 8 genuine videos was flagged.
- **Voices:** optional, with one more download. See below.

### Voice recordings

This uses [AASIST4](https://huggingface.co/lab260/AASIST4) by lab260, a ready-made model with 581 million parameters. VERITAS did not train it. Its licence is CC BY-NC 4.0, so it is for non-commercial use only. Without it, the page says it cannot judge voices yet and everything else works as before.

1. Install the packages: `py -m pip install torch torchaudio transformers huggingface_hub safetensors`
2. Download the model (2.3 GB) to a folder **outside** this repository: `hf download lab260/AASIST4 --revision 6384969251dd481728f815aff38bc26b76b4a545 --local-dir C:\path\to\aasist4`
3. Start VERITAS with it: `py run_demo.py --voice-model C:\path\to\aasist4`

Your browser opens the recording (MP3, M4A, WAV, OGG or a WhatsApp voice note, up to 5 minutes). It is judged in overlapping 4-second sections, and pressing a bar plays from there. The model's folder contains code, so VERITAS only runs the exact version that was read and checked. `py tests/voice_scan.py` tests everything around the model without downloading it.

**First results.** 57 recordings: 23 AI clips from four free tools (Kokoro, MeloTTS, Supertonic, VibeVoice; 22 in English, 1 in Hindi), 7 original ElevenLabs files, 7 ElevenLabs clips recorded again with a phone, and 20 recordings of 5 real people.

| Sound quality | Four free tools, 23 clips: looks AI / not sure / missed | ElevenLabs, 7 original files | Real people called AI |
|---|---|---|---|
| As recorded | 23 / 0 / 0 | 1 / 5 / 1 | 0 of 20 |
| Phone call | 22 / 1 / 0 | 0 / 3 / 4 | 0 of 20 |
| Squeezed like a voice note | 20 / 3 / 0 | 0 / 6 / 1 | 0 of 20 |

- **This is a small test.** With 20 real recordings, the true rate of false alarms could be anywhere from 0 to 16%, and they come from only 5 people. The "Not sure" range was chosen on the free-tool clips and the first 5 real recordings. The ElevenLabs clips and the other 15 real recordings came later.
- **ElevenLabs voices often get past it.** With the model's own cut-off and no "Not sure" range, it catches 5 of the 7 original files, and none of them at phone-call quality.
- **It missed all 7 ElevenLabs clips that were recorded again with a phone,** probably from a speaker. They are not in the table. The model's authors say it is not made for that.
- **Not tested:** OpenAI and other paid voices. The model's authors report 9 to 14% errors on such voices in one English test. Tamil and other Indian languages were not tested, apart from the one Hindi clip.
- **Do not rely on it for** singing, music, a voice played through a speaker, or a recording where only part is fake. If only some sections look like AI, the page says "Not sure" and points to them.

## How it works

| Stage | File | What it does |
|---|---|---|
| Test bed | `veritas/feedsim.py` | Three platforms (Chirp social feed, Relay messaging, Clipstream video) with planted fakes: GAN/upsampler images, a held-out diffusion-like generator, splices, recycled fakes, out-of-context photos, cloned voices, lip-sync and face-swap videos, coordinated campaigns and false claims. Some generator vendors embed keyed invisible watermarks; newsroom cameras have enrolled sensor fingerprints; some fakes are falsely credited to newsrooms; some text is obfuscated (look-alike letters, zero-width characters, leetspeak). Hard negatives: night-mode denoised photos, heavily recompressed reposts, phone-codec audio, cross-fade edits, low-quality video, forwarded newsroom photos, fact-check posts that quote rumours, caption-disclosed AI art, sock-puppets posting ordinary content. |
| Watcher | `veritas/agent.py` (`Watcher`, `Platform`) | Polls every platform on a simulated clock. Nobody submits anything. |
| Order of checks | `veritas/agent.py`, `veritas/tools.py` | **1. Facts:** provenance (C2PA-style signature, EXIF, AI metadata tags), known-fake and archive search, account and claim context, keyed watermarks (including a scale search for rescaled copies), visible logos, newsroom camera fingerprint (PRNU). A hard fact ends the check. **2. Full forensics** for everything else. There is no quick clearing pass, because it could skip a one-second edit. A check that fails never clears a post. |
| Picture detector | `veritas/imagemodel.py`, `veritas/fakebank.py`, `veritas/bank.py` | A small neural net on camera-noise physics and neighbouring-pixel statistics, for the whole picture and per region, in plain NumPy. Trained on 134,400 simulated pictures from thousands of randomised made-up generators. The test generator G3 and four more (H1 to H4) are never in the bank. |
| Voice and video detectors | `veritas/sections.py` | Score overlapping stretches (0.8 s and up) and report where the suspicious part is and how much of the file it covers. The share is shown, never used to decide. Each stretch length has its own scale, because short genuine stretches vary more. |
| Message reader | `veritas/message.py` | Works out what the post says about its media (real, debunk, showcase, disclosed, fiction) and whether it makes an alarming claim. Rules, not a language model. |
| Hash search | `veritas/localhash.py`, `veritas/fastsearch.py` | Compared with XOR + bit count only. Every enrolled fake is hashed at 285 crop windows, plain and mirrored, so a cropped or mirrored re-upload needs one hash and one search. Large databases are searched through tables of 16-bit hash pieces instead of a full scan, with exactly the same matches. Shortlisted windows are aligned and compared tile by tile in colour, so a genuine photo is not mistaken for a doctored copy of itself. Cloned voices and fake clips have audio fingerprints. `HadamardCodes` (compressed thumbnails) is available but not used by the agent. |
| Decision | `veritas/fusion.py` | A logistic regression per modality, plus class-wise (Mondrian) conformal calibration: authentic posts keep their label 97% of the time, fakes 90%, otherwise the agent abstains to a human. A one-class reality model (authentic media only) stops unfamiliar physics from being cleared as authentic. Provenance and watermark rules apply first (conflicts go to a human), and a FAKE verdict needs two or more independent evidence types to agree. The media alone can reach LIKELY_FAKE when its score is beyond an estimated 99.95% of genuine files, or when two separate media checks agree. Disclosed, debunking and fictional media is labelled (`DISCLOSED_AI`, `DEBUNK`, `ALTERED`) unless it backs a false or seriously harmful claim. Alarming claims no source confirms become `UNVERIFIED`. |
| Watch lane | `veritas/agent.py` | Uncertain posts with low risk (topic harm × reach) are watched, not sent to a person. When copies appear they are re-scored with the new coordination evidence, and they escalate to a human as soon as their risk crosses the threshold. |
| Safeguards | `veritas/agent.py` | Stress test (artefact evidence must survive a harmless re-save before it can accuse), drift alarm (binomial test on live review and novelty rates), input guard (size and validity limits). |
| Explanation | `veritas/explain.py` | Every sentence cites an evidence ID with a locator (frame, timestamp, region, case ID, manifest). Measurements are compared against authentic reference ranges. |
| Triage | `veritas/agent.py` | Priority = p(fake) × harm of the topic × reach × coordination boost. Near-duplicate posts collapse into one card. |
| Dashboard | `run_demo.py`, `veritas/static/` | **Replay news stories** replays 150 supplied news records (next row). **Run simulated feed**, the big button, starts the agent on a feed of made-up posts it has never seen: each post opens with its checks, findings and evidence. When that feed ends, the simulator's answer key opens and marks every result; the page and the agent cannot see it before that. **Check your own file** takes your own photo or video and stays on this computer; voice recordings cannot be judged there yet. |
| News feed | `veritas/static/newsfeed.js`, `newsfeed.css`, `feed/` | A labelled replay, not AI detection. It checks each record only: its fields, whether the link belongs to the named publisher, and the picture's file and credit. 116 stories link to BBC, CNN or The New York Times ("Source linked") and 34 were written by AI for the demo ("AI-generated demo"). The labels come from the supplied data, so never count them as accuracy results. The stories appear in a new random order each time the page loads. All 150 headlines were written or paraphrased by AI. The pictures are illustrative, from Wikimedia Commons; their authors and licences are in `feed/Image-credits.md` |
| Real-media feed | `veritas/realfeed.py`, `real_feed_prepare.py` | Optional. `run_demo.py --real-feed FOLDER` adds the button **Run real photos and videos**: a chance mix of 40 genuine and AI-made files from the folder, each inside a made-up post and judged live by the real-photo model. Every measurement is shown. The detector never sees the answer; the page shows it afterwards, mistakes included. The folder needs `credits.json` (file, kind, truth, title, author, licence, page; `skip` leaves a file out). Media is not in this repository. |
| Scenario tests | `tests/run_scenarios.py` | 1,300 generated cases with exact expected outcomes: cropped, mirrored and re-encoded re-uploads, doctored-copy traps, trusted-account attacks, the obvious AI signals (watermarks, logos, metadata, Content Credentials, known-fake reposts, chatbot leftovers) and the classic false-alarm traps. |
| Audit and integrity | `veritas/security.py`, `verify_audit.py` | Hash-chained, HMAC-signed decision log; HMAC-signed model file. |

## Limits (stated openly)

- The detectors are hand-built forensic measurements tuned to the simulated test bed. On real media, replace or extend them with learned detectors (see the abstract's roadmap). The architecture, calibration, abstention and explanation layers stay the same.
- Pixel and voice cues weaken as generators improve. Abstention and the independent-agreement rule limit the damage, but they do not remove it.
- The claim check only knows the facts in its verified-source store. Captions are read by rules: on 34 new captions written after the rules, 25 were understood (74%).
- Image watermarks survive recompression, crops and most rescaling (51 of 64 crop-and-rescale reposts were still detected). No watermark never means "real".
- A genuine photo can still match a doctored copy of itself when the edit is very faint. A video that matches a known fake clip goes to a human, because its genuine original would match too.
- All 12 fakes missed in the final test were pictures (9 faint splices, 3 from the unseen generator). None was cleared. With a trusted account, harmless text and no direct proof, 13 of 679 fake pictures would be cleared (`trusted_account_attack`).
- A one-second edit inside a genuine video from a trusted account is usually watched, not flagged.
- The unseen generators are still simulated, and G3's recipe was known to us when the training bank was designed.
- All numbers come from our own simulated test bed.
