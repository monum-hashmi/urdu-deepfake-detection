"""Review round 6: drop the Microsoft (edge-tts) and Google (gTTS) audio, add openly licensed sources.

  * SeamlessM4T v2 (facebook/seamless-m4t-v2-large, CC BY-NC 4.0), Urdu text-to-speech, as a new unseen
    configuration next to MMS-TTS; the same prompts as before.
  * IndicSynth (ACL 2025, CC BY-NC 4.0), Urdu subset: XTTS-v2 (TTS, cloned voices) and FreeVC24 (voice
    conversion) fakes, made from Kathbath/IndicSUPERB speakers. Bona fide side: Kathbath Urdu (CC0). An
    external corpus that we did not build.

Main .venv. IndicSynth needs no login; Kathbath is gated: accept its terms on Hugging Face, then set
$env:HF_TOKEN = "<a read token>" in the same window.

  python round6_open.py mms          synthesise data/{new,new_fix,newtext}/mms/... with MMS-TTS (fresh setup)
  python round6_open.py seamless     synthesise data/{new,new_fix,newtext}/seamless/...           (GPU, ~1 h)
  python round6_open.py external     sample IndicSynth Urdu + Kathbath Urdu into data/indicsynth, data/kathbath
  python round6_open.py splits       rewrite the eval split files without edge_*/gtts, with seamless;
                                     old files are kept in meta/_with_unofficial/; adds eval_indicsynth*
  python rescore_open.py             (after prep/extract) re-score all checkpoints on the new seen/unseen sets
Safe to stop and re-run: finished clips are skipped.
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf

DROP = ("edge_uzma", "edge_asad", "gtts", "edge_in_gul", "edge_in_salman")
SEAMLESS = "facebook/seamless-m4t-v2-large"
N_EXTERNAL = 600          # clips per IndicSynth generator
N_XTTS = 400              # the Urdu XTTS clips use only 20 target voices: 20 voices x PER_SPEAKER
N_KATHBATH = 800          # bona fide Kathbath clips
PER_SPEAKER = 20          # cap per source speaker, so a few speakers do not dominate


def _prompts():
    t = pd.read_csv(os.path.join("meta", "texts.csv"), encoding="utf-8-sig")
    t["part"] = t.src_path.str.extract(r"Part (\d)")[0]
    dup = (t.speaker + "|" + t.utt.astype(str)).duplicated(keep="first")
    rows = [("new", f"{r.speaker}_{r.utt}", r.text) for r in t[~dup].itertuples()]
    rows += [("new_fix", f"{r.speaker}_P{r.part}_{r.utt}", r.text) for r in t[dup].itertuples()]
    p = pd.read_csv(os.path.join("results", "round3_newtext_prompts.csv"), encoding="utf-8-sig")
    rows += [("newtext", n, x) for n, x in zip(p.name, p.text)]
    return rows


def cmd_seamless():
    import torch
    from transformers import AutoProcessor, SeamlessM4Tv2ForTextToSpeech
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(SEAMLESS)
    dt = torch.float16 if dev == "cuda" else torch.float32
    try:
        model = SeamlessM4Tv2ForTextToSpeech.from_pretrained(SEAMLESS, dtype=dt)
    except TypeError:                                   # older transformers
        model = SeamlessM4Tv2ForTextToSpeech.from_pretrained(SEAMLESS, torch_dtype=dt)
    model = model.to(dev).eval()
    sr = model.config.sampling_rate
    rows, fails = [], []
    items = _prompts()
    for i, (s, stem, text) in enumerate(items):
        dst = os.path.join("data", s, "seamless", f"{stem}.wav")
        rows.append(dict(set=s, path=dst, chars=len(str(text))))
        if os.path.exists(dst):
            continue
        try:
            inp = proc(text=str(text), src_lang="urd", return_tensors="pt").to(dev)
            torch.manual_seed(2000 + i)
            with torch.no_grad():
                wav = model.generate(**inp, tgt_lang="urd", speaker_id=0)[0]
            wav = wav.float().cpu().numpy().squeeze()
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            fd, tmp = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            sf.write(tmp, wav, sr)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-ac", "1", "-ar", "16000", dst],
                           check=True)
            os.remove(tmp)
        except Exception as e:
            fails.append(dict(path=dst, error=str(e)[:200]))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(items)}  failures so far: {len(fails)}")
    pd.DataFrame(rows).to_csv(os.path.join("results", "round6_seamless_manifest.csv"), index=False)
    pd.DataFrame(fails).to_csv(os.path.join("results", "round6_seamless_failures.csv"), index=False)
    print(f"SeamlessM4T v2: {len(items) - len(fails)} of {len(items)} clips, {len(fails)} failures "
          f"(re-run to retry). Sampling rate {sr} Hz -> 16 kHz.")


def cmd_mms():
    """MMS-TTS for every prompt (the same function and seeds as generate.py: seed = prompt index)."""
    from generate import TMP, gen_mms
    os.makedirs(TMP, exist_ok=True)
    items, fails = _prompts(), 0
    offsets = {"new": 0, "new_fix": 100000, "newtext": 100000}
    seen = {"new": 0, "new_fix": 0, "newtext": 0}
    for s, stem, text in items:
        idx = offsets[s] + seen[s]
        seen[s] += 1
        dst = os.path.join("data", s, "mms", f"{stem}.wav")
        if os.path.exists(dst):
            continue
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            gen_mms(str(text), dst, idx)
        except Exception as e:
            fails += 1
            print("fail:", dst, str(e)[:120])
    print(f"MMS-TTS: {len(items) - fails} of {len(items)} clips")


def _to_wav16k(blob, dst):
    """Write raw audio bytes (any container ffmpeg reads, e.g. m4a, flac, wav) as 16 kHz mono wav."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    fd, tmp = tempfile.mkstemp()
    os.close(fd)
    open(tmp, "wb").write(blob)
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-ac", "1", "-ar", "16000", dst],
                       check=True)
    finally:
        os.remove(tmp)


def _audio_bytes(ex, col):
    a = ex[col]
    if isinstance(a, dict):
        if a.get("bytes"):
            return a["bytes"]
        if a.get("path") and os.path.exists(a["path"]):
            return open(a["path"], "rb").read()
    raise ValueError(f"no audio bytes in column {col}")


def _sample_stream(ds, audio_col, key_fn, group_fn, groups, n_per_group, out_dir, tag, meta_cols):
    """Stream a shuffled dataset and keep up to n_per_group clips for each expected group (generator),
    at most PER_SPEAKER per speaker; write 16 kHz wavs and return their metadata."""
    count, per_spk, rows = {g: 0 for g in groups}, {}, []
    for ex in ds:
        quota = n_per_group if isinstance(n_per_group, dict) else {g: n_per_group for g in groups}
        if all(count[g] >= quota[g] for g in groups):
            break
        g = group_fn(ex)
        if g not in count or count[g] >= quota[g]:
            continue
        spk = key_fn(ex)
        if per_spk.get((g, spk), 0) >= PER_SPEAKER:
            continue
        name = hashlib.md5(f"{g}|{spk}|{count[g]}".encode()).hexdigest()[:12]
        dst = os.path.join(out_dir, g, f"{spk}_{name}.wav")
        try:
            if not os.path.exists(dst):
                _to_wav16k(_audio_bytes(ex, audio_col), dst)
        except Exception as e:
            print("skip:", str(e)[:120])
            continue
        count[g] += 1
        per_spk[(g, spk)] = per_spk.get((g, spk), 0) + 1
        rows.append(dict(path=dst, group=g, speaker=str(spk), **{c: ex.get(c) for c in meta_cols}))
        if sum(count.values()) % 200 == 0:
            print(tag, count)
    print(tag, "final:", count)
    return rows


def cmd_external():
    from datasets import Audio, load_dataset
    # ---- IndicSynth Urdu: whole parquet shards, one at a time, in a fixed random order. Each shard is
    # downloaded completely (resumable, retried, kept in the HF cache), so a dropped connection costs at
    # most one shard and a re-run reuses every shard already on disk.
    import time
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    repo, rev, n_shards = "vdivyasharma/IndicSynth", "c0a10386b723717aff682f757bd67f72983f269f", 48
    order = np.random.RandomState(0).permutation(n_shards)

    def fetch(i):
        name = f"Urdu/train-{i:05d}-of-{n_shards:05d}.parquet"
        for attempt in range(1, 31):
            try:
                return hf_hub_download(repo, name, repo_type="dataset", revision=rev)
            except Exception as e:
                wait = min(60, 5 * attempt)
                print(f"  shard {i}: download failed ({str(e)[:80]}); retry {attempt}/30 in {wait}s")
                time.sleep(wait)
        raise SystemExit(f"shard {i} could not be downloaded; check the internet and run again")

    def rows():
        for k, i in enumerate(order):
            path = fetch(int(i))
            tab = pq.read_table(path).to_pylist()
            print(f"  shard {k + 1}/{n_shards} (file {i}): {len(tab)} rows")
            for j in np.random.RandomState(1000 + int(i)).permutation(len(tab)):
                yield tab[j]

    it = rows()
    first = next(it)
    acol = next(c for c, v in first.items() if isinstance(v, dict) and "bytes" in v)
    cols = [c for c in first if c != acol]
    print("IndicSynth columns:", cols, "| audio column:", acol)
    gen_col = next(c for c in cols if "model" in c.lower())
    # the target speaker is the voice being imitated; the source speaker is empty for XTTS rows
    spk_col = next((c for c in cols if "target" in c.lower() and "speaker" in c.lower()),
                   next((c for c in cols if "speaker" in c.lower() or "spk" in c.lower()), cols[0]))
    print("speaker column:", spk_col)

    def gen_of(ex):
        v = str(ex[gen_col]).lower()
        return "xtts" if "xtts" in v else "freevc" if "freevc" in v else None

    def chained():
        yield first
        yield from it
    rows_out = _sample_stream(chained(), acol, lambda ex: str(ex[spk_col]).replace("/", "_"), gen_of,
                              ["xtts", "freevc"], {"xtts": N_XTTS, "freevc": N_EXTERNAL}, os.path.join("data", "indicsynth"), "indicsynth", cols)
    pd.DataFrame(rows_out).to_csv(os.path.join("meta", "indicsynth_urdu_sample.csv"), index=False,
                                  encoding="utf-8-sig")
    print("IndicSynth sample:", pd.DataFrame(rows_out).group.value_counts().to_dict(),
          "| speakers:", pd.DataFrame(rows_out).groupby("group").speaker.nunique().to_dict())

    # ---- Kathbath Urdu (bona fide, CC0, gated); the valid split has 20 Urdu speakers, so 20 each gives 400
    if os.path.exists(os.path.join("meta", "kathbath_urdu_sample.csv")):
        print("Kathbath sample already exists, skipped")
        return
    kb = load_dataset("ai4bharat/Kathbath", "urdu", split="valid", streaming=True)
    kb = kb.cast_column("audio_filepath", Audio(decode=False)).shuffle(seed=0, buffer_size=4000)
    rows = _sample_stream(kb, "audio_filepath", lambda ex: str(ex["fname"]).split("-")[1], lambda ex: "real",
                          ["real"], N_KATHBATH, os.path.join("data", "kathbath"), "kathbath",
                          ["fname", "text", "duration"])
    pd.DataFrame(rows).to_csv(os.path.join("meta", "kathbath_urdu_sample.csv"), index=False, encoding="utf-8-sig")
    print("Kathbath sample:", len(rows), "clips,", pd.DataFrame(rows).speaker.nunique(), "speakers")


def _swap(df, cond):
    """Drop edge-tts/gTTS rows; add the SeamlessM4T copy of every MMS row (same prompt, same file stem)."""
    keep = df[~df.generator.isin(DROP)].copy()
    mms = keep[keep.generator == "mms"].copy()
    mms["path"] = [p.replace("\\mms\\", "\\seamless\\").replace("/mms/", "/seamless/") for p in mms.path]
    mms["generator"] = "seamless"
    out = pd.concat([keep, mms], ignore_index=True)
    missing = [p for p in mms.path if not os.path.exists(p)]
    if missing:
        print(f"  WARNING {cond}: {len(missing)} SeamlessM4T files missing, e.g. {missing[0]}")
    return out


def cmd_splits():
    bak = os.path.join("meta", "_with_unofficial")
    os.makedirs(bak, exist_ok=True)
    for f in ["split_eval_unseen.csv", "split_eval_newtext.csv", "split_eval_fix510.csv", "split_eval_ood.csv",
              "manifest_extra.csv", "split_eval_voices.csv", "split_eval_codechist.csv", "split_eval_allmp3.csv",
              "split_eval_lp4k.csv", "split_lpood.csv", "split_eval_ood2.csv"]:
        src = os.path.join("meta", f)
        if os.path.exists(src) and not os.path.exists(os.path.join(bak, f)):
            shutil.copy(src, os.path.join(bak, f))
    for f in ["split_eval_unseen.csv", "split_eval_newtext.csv", "split_eval_fix510.csv", "split_eval_ood.csv"]:
        df = pd.read_csv(os.path.join(bak, f))
        out = _swap(df, f)
        out.to_csv(os.path.join("meta", f), index=False)
        print(f, out.groupby(["generator"]).size().to_dict())
    # splits that only existed for the Microsoft/Google audio, or that are rebuilt from the new files
    for f in ["manifest_extra.csv", "split_eval_voices.csv", "split_eval_codechist.csv", "split_eval_allmp3.csv",
              "split_eval_lp4k.csv", "split_lpood.csv", "split_eval_ood2.csv"]:
        p = os.path.join("meta", f)
        if os.path.exists(p):
            os.remove(p)
    # external test sets
    real = pd.read_csv(os.path.join("meta", "split_eval_unseen.csv"))
    real = real[real.generator == "real"]
    isy = pd.read_csv(os.path.join("meta", "indicsynth_urdu_sample.csv"), encoding="utf-8-sig")
    kb = pd.read_csv(os.path.join("meta", "kathbath_urdu_sample.csv"), encoding="utf-8-sig")
    fakes = pd.DataFrame(dict(path=isy.path, label="spoof", generator="indicsynth_" + isy.group,
                              speaker="isy_" + isy.speaker.astype(str), split="test", condition="indicsynth"))
    kreal = pd.DataFrame(dict(path=kb.path, label="bonafide", generator="real_kathbath",
                              speaker="kb_" + kb.speaker.astype(str), split="test", condition="indicsynth"))
    pd.concat([kreal, fakes]).to_csv(os.path.join("meta", "split_eval_indicsynth.csv"), index=False)
    pd.concat([real.assign(condition="indicsynth_corpus"), fakes.assign(condition="indicsynth_corpus")]) \
        .to_csv(os.path.join("meta", "split_eval_indicsynth_corpus.csv"), index=False)
    print("eval_indicsynth:", len(kreal), "Kathbath bona fide,", fakes.generator.value_counts().to_dict())
    print("Old split files are in meta/_with_unofficial/. Next: make_extra_splits.py, round4.py fleurs, "
          "round5_lowpass.py make, round5_lp_matched.py make, then prep/extract.")


if __name__ == "__main__":
    cmds = dict(mms=cmd_mms, seamless=cmd_seamless, external=cmd_external, splits=cmd_splits)
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    os.makedirs("results", exist_ok=True)
    cmds[sys.argv[1]]()
