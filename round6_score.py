"""Review round 6: score every checkpoint on the external IndicSynth test sets (no retraining).

  eval_indicsynth          Kathbath Urdu bona fide vs IndicSynth Urdu fakes (XTTS-v2, FreeVC24): one external
                           corpus on both sides, so recording domain is matched within the test
  eval_indicsynth_corpus   our 799 test-speaker recordings vs the same IndicSynth fakes

Run after round6_open.py external/splits, prep.py and feature extraction:
      python round6_score.py   -> results/round6_external.csv, results/round6_scores_<set>_<run>.csv
"""
import glob
import os

import numpy as np
import pandas as pd
import torch

from common import eer, read_split
from round3 import _thr_at
from score_extra import score_df

SETS = ["eval_indicsynth", "eval_indicsynth_corpus"]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = read_split("dev")
    rows = []
    for ckpt in sorted(glob.glob(os.path.join("checkpoints", "*.pt"))):
        run = os.path.splitext(os.path.basename(ckpt))[0]
        if "_tr" in run or "_uniform" in run or "nopad" in run:
            continue
        sd = score_df(run, ckpt, dev, device)
        if sd is None:
            continue
        t = _thr_at(np.asarray(sd), dev.y.values, "eer")
        for n in SETS:
            df = read_split(n)
            df["score"] = score_df(run, ckpt, df, device)
            df.to_csv(os.path.join("results", f"round6_scores_{n}_{run}.csv"), index=False)
            real, fake = df[df.y == 1], df[df.y == 0]
            r = dict(run=run, set=n, eer=eer(df.score, df.y), fa=(real.score < t).mean() * 100,
                     miss=(fake.score >= t).mean() * 100, n_real=len(real), n_fake=len(fake))
            for g, s in fake.groupby("generator"):
                sub = pd.concat([real, s])
                r[f"eer_{g}"] = eer(sub.score, sub.y)
                r[f"miss_{g}"] = (s.score >= t).mean() * 100
            rows.append(r)
        print("scored", run)
    out = pd.DataFrame(rows)
    out.round(2).to_csv(os.path.join("results", "round6_external.csv"), index=False)
    out["setting"] = out.run.str.replace(r"_s\d+$", "", regex=True)
    for n in SETS:
        print(f"\n=== {n}: mean over seeds ===")
        print(out[out.set == n].drop(columns=["run", "set"]).groupby("setting").mean().round(2).to_string())


if __name__ == "__main__":
    main()
