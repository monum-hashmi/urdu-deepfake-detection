"""Band-limit control (review round 5, note 6): the unseen fakes differ from the recordings in 4-8 kHz energy,
also after the MP3 controls. Remove that band from EVERY clip (resample to 8 kHz and back to 16 kHz) and re-score.

  python round5_lowpass.py make    -> data/lp4k/..., meta/split_eval_lp4k.csv
  python prep.py ; python extract_ssl.py --clean-only ; python extract_whisper.py --clean-only
  python round5_lowpass.py score   -> results/round5_lowpass.csv
"""
import glob
import hashlib
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd


def _lp(args):
    src, dst = args
    if os.path.exists(dst):
        return "skip"
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        mid = dst + ".8k.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "8000", mid], check=True)
        part = dst + ".part.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mid, "-ac", "1", "-ar", "16000", part], check=True)
        os.replace(part, dst)
        os.remove(mid)
        return "ok"
    except Exception as e:
        return f"fail: {src} | {str(e)[:120]}"


def cmd_make():
    u = pd.read_csv(os.path.join("meta", "split_eval_unseen.csv"))
    u = u[u.generator != "real_mp3"]
    jobs, rows = [], []
    for r in u.itertuples():
        h = hashlib.md5(r.path.encode("utf-8")).hexdigest()[:12]
        dst = os.path.join("data", "lp4k", r.generator, f"{r.speaker}_{h}.wav")
        jobs.append((r.path, dst))
        rows.append(dict(path=dst, label=r.label, generator=r.generator, speaker=r.speaker, split="test",
                         condition="lp4k", src_path=r.path))
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(_lp, jobs, chunksize=8)
    fails = [x for x in res if x.startswith("fail")]
    print(f"band-limited copies: {len(res) - len(fails)} done, {len(fails)} failed", *fails[:5], sep="\n")
    pd.DataFrame(rows).to_csv(os.path.join("meta", "split_eval_lp4k.csv"), index=False)
    print("meta/split_eval_lp4k.csv:", len(rows), "rows")


def cmd_score():
    import torch
    from common import eer, read_split
    from round3 import _thr_at
    from round5 import _nuisance_feats
    from score_extra import score_df
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = read_split("dev")
    df0 = read_split("eval_lp4k")
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        F = pd.DataFrame(pool.map(_nuisance_feats, list(df0.path), chunksize=16))
    for c in ["hf4", "hf6", "centroid"]:
        e = eer(F[c].values, df0.y)
        print(f"nuisance check after band-limiting: {c} EER {min(e, 100 - e):.2f}")
    rows = []
    for ckpt in sorted(glob.glob(os.path.join("checkpoints", "*.pt"))):
        run = os.path.splitext(os.path.basename(ckpt))[0]
        if "_tr" in run or "_uniform" in run or "nopad" in run:
            continue
        sd = score_df(run, ckpt, dev, device)
        if sd is None:
            continue
        t = _thr_at(np.asarray(sd), dev.y.values, "eer")
        df = df0.copy()
        df["score"] = score_df(run, ckpt, df, device)
        df.to_csv(os.path.join("results", f"round5_scores_eval_lp4k_{run}.csv"), index=False)
        real, fake = df[df.y == 1], df[df.y == 0]
        r = dict(run=run, eer=eer(df.score, df.y), fa=(real.score < t).mean() * 100, miss=(fake.score >= t).mean() * 100)
        for g, s in fake.groupby("generator"):
            r[f"eer_{g}"] = eer(pd.concat([real, s]).score, pd.concat([real, s]).y)
        rows.append(r)
        print("scored", run)
    out = pd.DataFrame(rows)
    out.round(2).to_csv(os.path.join("results", "round5_lowpass.csv"), index=False)
    out["setting"] = out.run.str.replace(r"_s\d+$", "", regex=True)
    print("\n=== unseen set band-limited to 4 kHz: mean over seeds (FA / miss at the dev threshold) ===")
    print(out.drop(columns=["run"]).groupby("setting").mean().round(2).to_string())


if __name__ == "__main__":
    cmds = dict(make=cmd_make, score=cmd_score)
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]]()
