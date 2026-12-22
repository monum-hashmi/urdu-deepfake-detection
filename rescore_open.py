"""Re-score the EXISTING checkpoints on the main seen/unseen sets after round6_open.py rewrote them
(edge-tts/gTTS removed, SeamlessM4T added). No model is retrained. Clips that were already scored must get
the same score again; the script checks that and stops if they do not.

      python rescore_open.py        -> results/scores_<run>.csv and results/eer_<run>.csv (overwritten;
                                       the previous files are kept in results/_with_unofficial/)
"""
import glob
import os
import shutil

import numpy as np
import pandas as pd
import torch

from common import read_split, save_results
from score_extra import score_df


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bak = os.path.join("results", "_with_unofficial")
    os.makedirs(bak, exist_ok=True)
    new = pd.concat([read_split("eval_seen"), read_split("eval_unseen")], ignore_index=True)
    rows = []
    files = [f for f in sorted(glob.glob(os.path.join("results", "scores_*.csv")))
             if not os.path.basename(f).startswith(("scores_ood_", "scores_extra_"))]
    for f in files:
        run = os.path.basename(f)[len("scores_"):-4]
        ckpt = os.path.join("checkpoints", f"{run}.pt")
        if not os.path.exists(ckpt):
            print("no checkpoint, skipped:", run)
            continue
        for g in glob.glob(os.path.join("results", f"*_{run}.csv")) + [f]:
            if not os.path.exists(os.path.join(bak, os.path.basename(g))):
                shutil.copy(g, bak)
        old = pd.read_csv(os.path.join(bak, os.path.basename(f)))
        df = new.copy()
        df["y"] = (df.label == "bonafide").astype(int)
        df["score"] = score_df(run, ckpt, df, device)
        m = df.merge(old[["path", "score"]], on="path", suffixes=("", "_old"))
        d = np.abs(m.score - m.score_old) if len(m) else pd.Series([0.0])
        diff, mean_diff = float(d.max()), float(d.mean())
        corr = float(np.corrcoef(m.score, m.score_old)[0, 1]) if len(m) > 1 else 1.0
        # GPU kernels are not bit-exact across sessions (raw-waveform AASIST most of all); a real change
        # (wrong checkpoint, changed features) moves scores by orders of magnitude more than this.
        if diff > 0.02 or corr < 0.9999:
            raise SystemExit(f"{run}: scores of already-scored clips moved (max {diff:.4g}, r={corr:.6f}); "
                             "check checkpoints/features.")
        save_results(df[old.columns.tolist()] if set(old.columns) <= set(df.columns) else df, run)
        rows.append(dict(run=run, n=len(df), n_checked=len(m), max_diff=diff, mean_diff=mean_diff, r=corr))
        print(f"{run}: {len(df)} clips scored; {len(m)} previously scored clips match "
              f"(max diff {diff:.1e}, mean {mean_diff:.1e}, r={corr:.6f})")
    pd.DataFrame(rows).to_csv(os.path.join("results", "round6_rescore_check.csv"), index=False)


if __name__ == "__main__":
    main()
