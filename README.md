# Frozen Self-Supervised Features Transfer to Unseen Urdu TTS Under Cross-Generator Testing

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-ee4c2c.svg)](https://pytorch.org/)

Code, splits and synthesis prompts for the paper

> **Frozen Self-Supervised Features Transfer to Unseen Urdu TTS Under Cross-Generator Testing**
> Monum Hashmi and Daniyal Adeeb, Department of Artificial Intelligence, University of Management and Technology, Lahore, Pakistan

Public anti-spoofing data for Urdu is scarce. The main Urdu-specific deepfake corpus (Munir et al., 2024) contains only Tacotron and VITS fakes, and detectors are usually tested on the generators they were trained on. We ask: **does a detector trained on this benchmark still work on selected, currently available TTS services?**

We build a speaker-disjoint protocol that mitigates known dataset shortcuts and add **1,952 fakes from four unseen synthesis configurations** from three providers (two Microsoft neural voices, Google TTS, Meta MMS-TTS). Every result is checked with codec, voice and out-of-domain controls.

## Key findings

- **AASIST-L with its released ASVspoof weights does not transfer:** 65.3% EER on the unseen TTS. LFCC-LCNN reaches 52.7% and frozen Whisper features 16.4%.
- **Frozen XLS-R features transfer best.** A small head on frozen XLS-R 300M reaches **2.94% EER** on unseen TTS configurations (95% cluster-bootstrap interval over test utterances: 2.30–3.75%, conditional on the four test speakers; seed std 1.51). It beats every baseline (paired two-sided cluster bootstrap, Holm-adjusted p = 0.026).
- **Across five speaker partitions** (the paper split plus four folds): XLS-R 2.29 ± 1.45% unseen EER (range 0.19–3.97%), Whisper 16.87 ± 4.76%.
- **The result holds under the controls:**
  - 4.09% when both classes pass through an identical MP3 pipeline
  - 3.69% on two extra voices from the same provider
  - 4.24% on fakes of 142 new FLEURS sentences, and 4.33% when genuine and fake speech use the same sentences
- **An additional provider is harder:** on Indic Parler-TTS (six voices) XLS-R reaches 7.99% EER (per voice 1.3–12.1%).
- **Out-of-domain false alarms vary widely:** at the development-set threshold, XLS-R rejects 13.7% of FLEURS dev speech on the paper split, but 0.6–5.0% on the other partitions and 2.9% on a gender-balanced FLEURS sample. Thresholds need checking on new data.
- **Prompt overlap does not explain the result:** trained on half of the prompts and tested on the other half, XLS-R reaches 4.62% unseen EER, against 6.95% for a size-matched model that has seen the test prompts.
- **Codec history:** when the genuine recordings also get the Microsoft MP3 history before the all-MP3 round trip, XLS-R reaches 3.80%.
- **4–8 kHz band:** the unseen fakes differ from the recordings in 4–8 kHz energy, also after the MP3 controls. With every clip band-limited to 4 kHz and the head retrained, XLS-R reaches 5.29 ± 0.70% (Whisper 22.4%): the band helps, but is not the main source of the advantage.
- **Threshold transfer is the weak point:** at the development threshold, 32% of Speaker_07's genuine speech is rejected (other test speakers 0.2–1.2%), and the normalised DCF rises from 0.077 (best threshold) to 0.167 (development threshold) on unseen TTS.
- **The training generator matters:** XLS-R trained on VITS alone reaches 4.5% EER on unseen TTS; trained on Tacotron alone, 22.6%.
- **Layer 5 alone** (the top-weighted layer in two of three seeds) is better than the learned weighting on unseen TTS (0.02%), new text and Parler, but weaker on VITS and poorly calibrated (at the dev threshold 2.5–12.5% of Parler fakes pass, depending on the seed). It was tried after the main results, so it is reported as an ablation. The learned weighting is a reasonable default, not a proven necessity.

## Main results

EER (%), mean ± std over 3 seeds. Lower is better. *Unseen* uses the original recordings only as the bona fide class.

| Detector | Seen (Tacotron, VITS) | Unseen TTS | 95% interval | All-MP3 unseen | Extra voices |
|---|---|---|---|---|---|
| AASIST-L (ASVspoof weights, no Urdu training) | 40.80 | 65.25 | 63.6–66.8 | 65.32 | 70.31 |
| AASIST-L (trained on Urdu) | 20.59 ± 3.36 | 37.20 ± 2.84 | 35.8–39.0 | 36.92 | 50.43 |
| LFCC-LCNN | 13.31 ± 2.20 | 52.65 ± 3.58 | 51.3–54.1 | 28.51 | 54.96 |
| Whisper-small (frozen) + MLP | 8.68 ± 0.70 | 16.40 ± 1.22 | 15.3–17.7 | 16.90 | 7.87 |
| **XLS-R 300M (frozen) + MLP** | **5.36 ± 0.85** | **2.94 ± 1.51** | **2.3–3.8** | **4.09** | **3.69** |

### Further tests (round 3 and 4 of internal review)

EER (%), mean over 3 seeds; Parler and the mixed FLEURS sample use the paper split.

| Test | XLS-R | Whisper | LFCC-LCNN | AASIST-L |
|---|---|---|---|---|
| Five speaker partitions (unseen, mean ± std) | 2.29 ± 1.45 | 16.87 ± 4.76 | – | – |
| New text (142 FLEURS sentences, 4 configurations) | 4.24 | 17.76 | 45.85 | 39.97 |
| Text-matched (FLEURS dev speech vs. fakes of the same sentences) | 4.33 | 20.42 | 48.18 | 57.07 |
| Indic Parler-TTS, 6 voices, 360 fakes | 7.99 | 35.59 | 13.43 | 58.35 |
| All 510 prompts (incl. the 22 regenerated ones) | 2.92 | – | – | – |

At the development-set EER threshold, XLS-R false alarms on FLEURS: 13.7% (paper split, dev, all female), 0.6–5.0% (other four partitions), 2.9% on 300 male + 300 female FLEURS train clips (female 3.7%, male 2.1%). Details: `results/round3_*.csv`, `results/round4_*.csv`, `results/review3_*`.

### Out-of-domain control (FLEURS)

FA = genuine speech rejected; Miss = unseen fakes accepted. Both are taken at the EER threshold of the development set, set per seed. EER<sub>OOD</sub> uses FLEURS as the only bona fide class.

| Detector | FA seen real | FA FLEURS | Miss unseen fakes | EER<sub>OOD</sub> pooled | EER<sub>OOD</sub> macro |
|---|---|---|---|---|---|
| AASIST-L (ASVspoof) | 13.39 | 2.25 | 89.86 | 45.03 | 42.08 |
| AASIST-L | 1.75 | 15.48 | 89.60 | 48.44 | 44.63 |
| LFCC-LCNN | 3.00 | 0.25 | 80.50 | 45.21 | 39.20 |
| Whisper + MLP | 2.88 | 3.62 | 36.39 | 16.01 | 12.71 |
| **XLS-R + MLP** | 8.51 | 13.73 | **0.53** | **4.29** | **3.52** |

### XLS-R ablations

| Variant | Seen | Unseen | FA FLEURS | EER<sub>OOD</sub> pooled |
|---|---|---|---|---|
| Learned layer weights (default) | 5.36 | 2.94 | 13.73 | 4.29 |
| Uniform layer average | 7.24 | 6.41 | 14.11 | 6.97 |
| Layer 5 only | 3.42 | 0.02 | 3.37 | 5.16 |
| No repeat padding | 5.38 | 3.08 | 14.11 | 4.10 |
| Trained on VITS only | 8.76 | 4.52 | 20.85 | 5.42 |
| Trained on Tacotron only | 29.93 | 22.57 | 3.87 | 21.59 |
| + MP3/noise augmentation | 8.20 | 7.49 | 18.60 | 9.58 |

All numbers are in [`results/`](results/): per-generator and per-seed EERs, augmentation runs, clustered CIs, paired tests, per-speaker results, dev-threshold rates, the prompt audit and the inference benchmark.

## Protocol

| Part | Details |
|---|---|
| Speaker-disjoint split | 11 train / 2 dev / 4 test speakers (4,397 / 799 / 1,598 utterances). Dev: Speaker_05, 13. Test: Speaker_03, 07, 11, 15. Fixed before any training. |
| Shortcut mitigation | Resample to 16 kHz, trim silence (top_db = 30), RMS-normalise, 4 s window (tiled if shorter; random crop in training for the waveform models only) |
| Unseen configurations | `ur-PK-UzmaNeural`, `ur-PK-AsadNeural` (Microsoft Edge TTS), gTTS (`ur`), `facebook/mms-tts-urd-script_arabic`; 488 prompts each |
| Voice control | `ur-IN-GulNeural`, `ur-IN-SalmanNeural` (same provider); 976 extra fakes |
| Codec control | Every test clip of both classes through the same MP3 round trip (24 kHz, 48 kbps, the Microsoft output format) |
| Out-of-domain control | 267 genuine Urdu utterances from FLEURS (`ur_pk`, dev; all female speakers); a gender-balanced sample of 600 FLEURS train clips |
| New text | 142 FLEURS dev sentences (highest similarity to any corpus sentence ≤ 0.50), same four configurations |
| Additional provider | `ai4bharat/indic-parler-tts`, six voices set by text description, 60 prompts |
| Speaker partitions | The paper split plus four further speaker-disjoint folds (4 test speakers each) |
| Statistics | 3 seeds; cluster bootstrap (recording + its MP3 copy + fakes from its transcript), 2,000 draws; interval of the mean over seeds; paired two-sided tests with Holm correction over 26 comparisons; operating point fixed on the dev set |

## Setup

Tested on Windows 11, Python 3.11.9, RTX 5060 Laptop GPU (8 GB), PyTorch 2.11.0 + CUDA 12.8, Transformers 5.22.1 and FFmpeg 9.0.2. Everything except AASIST-L training also runs on a CPU.

```bash
git clone https://github.com/monum-hashmi/urdu-deepfake-detection.git
cd urdu-deepfake-detection
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1    Linux/macOS: source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128   # or /whl/cpu
pip install -r requirements.txt
```

`ffmpeg` must be on your PATH (Windows: `winget install Gyan.FFmpeg`).

## Data

Datasets are **not** included. Download them into `data/`:

```bash
# Urdu deepfake corpus (Munir et al., 2024), CC BY-NC 4.0
hf download CSALT/deepfake_detection_dataset_urdu --repo-type dataset --local-dir data/urdu_deepfake

# FLEURS Urdu dev split (out-of-domain control), CC BY 4.0
hf download google/fleurs data/ur_pk/audio/dev.tar.gz data/ur_pk/dev.tsv --repo-type dataset --local-dir data/fleurs_raw
mkdir -p data/fleurs_ur && tar -xzf data/fleurs_raw/data/ur_pk/audio/dev.tar.gz -C data/fleurs_ur
```

The generated TTS audio is not redistributed. The Microsoft Services Agreement and the Google Terms of Service restrict using their AI output to develop, train or improve AI technology; we used this audio only as test data (never for training, model selection or thresholds). `edge-tts` and `gTTS` are unofficial clients of the Microsoft Edge Read Aloud and Google Translate text-to-speech services; we have no explicit permission for this use, so check the providers' current terms before regenerating it, at your own responsibility. Rebuild it from the prompts in `meta/texts.csv` with `generate.py`. This needs internet access but no API keys or accounts. The online services may change, so regenerated audio may not be byte-identical to ours (generated 30 October – 10 November 2026 with edge-tts 7.3.1 and gTTS 2.5.4; dates and SHA-256 hashes in `results/round3_audio_manifest.csv`).

## Reproducing the paper

The split files in `meta/` are included. Steps 1–3 are only needed to rebuild everything from scratch.

| Step | Command |
|---|---|
| 1. Index the corpus | `python make_manifest.py` |
| 2. Transcribe prompts (Whisper-small) | `python transcribe.py` |
| 3. Generate unseen TTS and MP3 control | `python generate.py` |
| 4. Speaker-disjoint splits | `python make_splits.py` |
| 5. FLEURS control split | `python make_ood.py` |
| 6. Preprocess (shortcut mitigation + MP3 copies) | `python prep.py` |
| 7. Cache frozen features | `python extract_ssl.py` and `python extract_whisper.py` |
| 8. XLS-R / Whisper classifiers | `python train_ssl.py --seed 0 [--aug] [--tag whisper]` |
| 9. LFCC-LCNN | `python train_lcnn.py --seed 0 [--aug]` |
| 10. AASIST-L | `git clone https://github.com/clovaai/aasist.git`, then `python train_aasist.py --mode pretrained` and `python train_aasist.py --mode train --seed 0 --bs 8 [--aug]` |
| 11. Summaries and statistics | `python summarize.py`, `python score_ood.py`, `python bootstrap.py` (clustered bootstrap, same as `review_analysis.py`) |

Run every training command with `--seed 0`, `1` and `2`.

### Controls, ablations and analyses

| Experiment | Command |
|---|---|
| Extra voices | `python generate.py --gens edge_in_gul edge_in_salman --out data/new_extra --manifest meta/manifest_extra.csv` |
| All-MP3 and extra-voice splits | `python make_extra_splits.py`, `python prep.py`, `python extract_ssl.py --clean-only` |
| Score existing models on them | `python score_extra.py` |
| Leave-one-generator-out | `python train_ssl.py --seed 0 --train_gen vits` (or `tacotron`) |
| Uniform / single-layer pooling | `python train_ssl.py --seed 0 --pool uniform` / `--pool layer --layer 5` |
| No repeat padding | `python extract_ssl.py --pad none --tag xlsrnopad --clean-only`, then `python train_ssl.py --seed 0 --tag xlsrnopad` |
| Operating point fixed on the dev set | `python score_dev.py` |
| Clustered CIs, paired tests, per-speaker, prompt and padding audits | `python review_analysis.py` and `python review2_analysis.py` |
| Inference speed and memory | `python bench_infer.py` |
| Codec of each TTS service | `python probe_codecs.py` |
| Figures | `python plot_figs.py .` |

### Review round 3 and 4

| Experiment | Command |
|---|---|
| New-text fakes, 22 lost prompts | `python round3.py gen`, `python round3.py splits`, then `prep.py`, `extract_ssl.py --clean-only`, `extract_whisper.py --clean-only` |
| Score them | `python round3.py score` |
| Text-matched test | `python textmatched.py` |
| Operating points (EER, 1% rejection, 1% acceptance) | `python round3.py oppoints` |
| Four further speaker partitions | `python round3.py partitions` |
| Audio hashes and generation dates | `python round3.py manifest` |
| Mean-over-seeds intervals, per-speaker rates, AASIST orientation, padding interval | `python review3_analysis.py` |
| Indic Parler-TTS (separate venv, see the script header) | `python parler_gen.py`, then `python round4.py parler` |
| Gender-balanced FLEURS sample | `python round4.py fleurs` |
| Score both | `prep.py`, `extract_ssl.py --clean-only`, `extract_whisper.py --clean-only`, then `python round4.py score` |

The manual prompt check is in `results/manual_prompt_check.csv`.

### Review round 5

| Experiment | Command |
|---|---|
| Short/long clips, FLEURS false-alarm intervals, two-sided paired tests, per-speaker dev-threshold rates, Parler interval, DCF, layer-5 audit, prompt-text clusters (CPU) | `python review5_analysis.py` |
| Transcript quality from cross-speaker agreement (CPU) | `python transcript_consistency.py` |
| Prompt-disjoint training vs a size-matched control | `python round5.py prompts` |
| Codec-history condition | `python round5.py codec`, then `prep.py`, `extract_ssl.py --clean-only`, `extract_whisper.py --clean-only`, `python round5.py score` |
| Nuisance features after preprocessing | `python round5.py nuisance`, then `python round5_nuisance_codec.py` |
| Band-limit to 4 kHz, test only | `python round5_lowpass.py make`, features as above, `python round5_lowpass.py score` |
| Band-limit to 4 kHz, train, dev and test | `python round5_lp_matched.py make`, features as above, `python round5_lp_matched.py train` |

Outputs: `results/review5_*` and `results/round5_*`.

XLS-R feature extraction for 14,326 clips takes 4.4 minutes on the RTX 5060 Laptop GPU (fp16, batch 8). One classifier run takes about 12 seconds. Inference takes 12.2 ms per 4 s clip (batch 1, fp16, 0.66 GB peak memory). `check_files.py` removes half-written files after an interrupted run.

## Repository layout

```
common.py              preprocessing, EER, split loading
generate.py            modern-TTS synthesis + MP3 control
make_*.py              manifests and splits
prep.py                shortcut mitigation, augmentation copies
extract_ssl.py         frozen XLS-R features
extract_whisper.py     frozen Whisper encoder features
train_ssl.py           layer-weighted MLP (XLS-R / Whisper)
train_lcnn.py          LFCC-LCNN baseline
train_aasist.py        AASIST-L (pretrained / trained)
score_ood.py           FLEURS out-of-domain control
score_extra.py         all-MP3 and extra-voice evaluation
score_dev.py           false-alarm and miss rates at the dev-set threshold
review_analysis.py     clustered bootstrap, paired tests, audits
review2_analysis.py    per-seed results, error counts, prompt clusters, per-speaker rates
review3_analysis.py    mean-over-seeds intervals, per-speaker rates, AASIST orientation
round3.py              new text, lost prompts, operating points, speaker partitions, audio manifest
textmatched.py         text-matched out-of-domain test
round4.py              Parler and gender-balanced FLEURS splits and scoring
parler_gen.py          Indic Parler-TTS synthesis (own venv)
review5_analysis.py    round-5 analyses from the released score files
transcript_consistency.py  transcript quality from cross-speaker agreement
round5.py              prompt-disjoint, codec-history and nuisance controls
round5_lowpass.py      4 kHz band-limit, test clips only
round5_lp_matched.py   4 kHz band-limit, train, dev and test
bench_infer.py         inference speed and memory
plot_figs.py           paper figures
meta/                  splits (with speaker IDs) and prompts
results/               all result tables
```

## Licences and credits

- **Code:** MIT (see `LICENSE`).
- **Urdu deepfake corpus:** CC BY-NC 4.0, from [CSALT-LUMS](https://huggingface.co/datasets/CSALT/deepfake_detection_dataset_urdu) (Munir et al., 2024). Non-commercial research use only.
- **FLEURS:** CC BY 4.0, Google.
- **AASIST:** official implementation from [clovaai/aasist](https://github.com/clovaai/aasist) (MIT), cloned separately.
- **Models** (downloaded from Hugging Face under their own licences): `facebook/wav2vec2-xls-r-300m` (Apache-2.0), `openai/whisper-small` (Apache-2.0), `facebook/mms-tts-urd-script_arabic` (CC BY-NC 4.0) and `ai4bharat/indic-parler-tts` (Apache-2.0).
- **Not released:** corpus audio, generated TTS audio, features and checkpoints.
- `meta/texts.csv` contains automatic transcripts of corpus utterances and inherits the corpus licence.

Claude (Anthropic) was used to help write and debug the code in this repository and to suggest analyses. All experiments were run and checked by the authors.

## Citation

```bibtex
@misc{hashmi2026urdudeepfake,
  author = {Hashmi, Monum and Adeeb, Daniyal},
  title  = {Frozen Self-Supervised Features Transfer to Unseen {U}rdu {TTS} Under Cross-Generator Testing},
  year   = {2026},
  note   = {Preprint}
}
```

## Contact

Monum Hashmi, monumhashmi1@gmail.com
