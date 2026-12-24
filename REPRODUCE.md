# Reproducing the paper

Every table and figure of the paper maps to a script and a result file in this repository. Audio, features and
checkpoints are not released (licences); the scripts regenerate them from the public sources.

## Inputs and fixed choices

| What | Where |
|---|---|
| Speaker split of the main partition (train / dev / test) | `meta/split_train.csv`, `meta/split_dev.csv`, `meta/split_eval_seen.csv` |
| All five speaker partitions (Table I, Fig. 2) | `meta/partitions.csv` (built by `round3.py partitions`, seed 2026) |
| The 510 sampled prompts, which 488 are retained, source speaker and role | `meta/unseen_prompts.csv` (Whisper transcripts: `meta/texts.csv`) |
| Unseen test set (MMS-TTS, SeamlessM4T v2 vs. 799 recordings) | `meta/split_eval_unseen.csv` |
| New-text, all-510, Parler, FLEURS, all-MP3, band-limit sets | `meta/split_eval_newtext.csv`, `split_eval_fix510.csv`, `split_eval_parler.csv`, `split_eval_ood.csv`, `split_eval_ood2.csv`, `split_eval_allmp3.csv`, `split_eval_lp4k.csv`, `split_lp*.csv` |
| External test (IndicSynth vs. Kathbath / vs. corpus) | `meta/split_eval_indicsynth.csv`, `meta/split_eval_indicsynth_corpus.csv`; sampled clips with speaker IDs: `meta/indicsynth_urdu_sample.csv`, `meta/kathbath_urdu_sample.csv` |

## Generation settings

| Generator | Script | Settings |
|---|---|---|
| MMS-TTS | `generate.py` (`gen_mms`) | `facebook/mms-tts-urd-script_arabic`, 16 kHz |
| SeamlessM4T v2 | `round6_open.py seamless` | `facebook/seamless-m4t-v2-large`, `tgt_lang=urd`, `speaker_id=0`, fp16, seed per prompt, resampled to 16 kHz with FFmpeg |
| Indic Parler-TTS | `parler_gen.py` | `ai4bharat/indic-parler-tts`, six voice descriptions in the script |
| IndicSynth sample | `round6_open.py external` | revision `c0a10386b723717aff682f757bd67f72983f269f`, whole shards in fixed random order (seed 0), at most 20 clips per target voice, 400 XTTS-v2 + 600 FreeVC24 |
| Kathbath sample | `round6_open.py external` | `ai4bharat/Kathbath`, config `urdu`, split `valid`, 20 clips per speaker |
| All-MP3, band-limit | `make_extra_splits.py`, `round5_lowpass.py make`, `round5_lp_matched.py make` | settings in the scripts |

Model revisions (Hugging Face commit of each downloaded model) are listed in `meta/model_revisions.csv`.

## Training and scoring

| Step | Script |
|---|---|
| Preprocessing (16 kHz, trim, RMS, 4 s) | `prep.py`, `common.py` |
| Features | `extract_ssl.py` (XLS-R), `extract_whisper.py` |
| Detectors | `train_ssl.py`, `train_lcnn.py`, `train_aasist.py` (seeds 0-2) |
| Scores of every checkpoint on every test set | `results/scores_*.csv`, `results/round*_scores_*.csv` |
| Dev-set thresholds | `score_dev.py`, `results/review2_dev_threshold.csv` |
| Cluster bootstrap and paired tests | `bootstrap.py`, `review_analysis.py`, `review3_analysis.py`, `review5_analysis.py` |

## Tables and figures

| Paper | Result file | Script |
|---|---|---|
| Table I, Fig. 2 (partitions) | `results/round3_partitions.csv` | `round3.py partitions` |
| Table II (paired tests) | `results/review5_paired_two_sided.csv` | `review5_analysis.py` |
| Table III (main EER, intervals) | `results/summary.csv`, `results/review_clustered_ci_summary.csv`, `results/extra_summary.csv` | `summarize.py`, `review_analysis.py`, `score_extra.py` |
| Table IV, Fig. 3 (per generator) | `results/summary.csv`, `results/review_clustered_ci_summary.csv`, `results/round6_external.csv` | as above, `make_figs.py` |
| Table V (external test) | `results/round6_external.csv` | `round6_score.py` |
| Table VI (out of domain) | `results/round3_operating_points.csv`, `results/ood_summary.csv` | `round3.py oppoints`, `score_ood.py` |
| Table VII (ablations) | same as Tables III and VI | |
| Fig. 4 (DET) | `results/scores_*_s*.csv`, `results/round6_scores_eval_indicsynth_*.csv` | `make_figs.py` |
| Fig. 5 (layer weights) | `results/layers_*.csv` | `plot_layers.py` |
| New text, text-matched, Parler | `results/round3_summary_newtext_fix510.csv`, `results/round3_textmatched.csv`, `results/round4_controls.csv`, `results/review5_parler.csv` | `round3.py score`, `textmatched.py`, `round4.py score` |
| Prompt-disjoint, nuisance, band-limit | `results/round5_prompt_disjoint.csv`, `results/round5_nuisance.csv`, `results/round5_lowpass.csv`, `results/round5_lp_matched.csv` | `round5.py`, `round5_lowpass.py`, `round5_lp_matched.py` |
| FLEURS intervals, DCF, per speaker, layer 5 | `results/review5_*.csv` | `review5_analysis.py` |

The whole round of rescoring and analysis runs with `run_round6.ps1`.
