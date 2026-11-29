"""Matched band-limit control (review round 5, note 6). round5_lowpass.py band-limits only the TEST clips, so the
rise in EER mixes two effects: losing the 4-8 kHz cue, and the train/test mismatch of band-limited input.
Here train, dev and every test clip are band-limited to 4 kHz and the XLS-R / Whisper heads are retrained.

  python round5_lp_matched.py make   -> data/lp4k/..., meta/split_lptrain.csv, split_lpdev.csv, split_lpseen.csv,
                                        split_lpood.csv   (eval_lp4k from round5_lowpass.py is the unseen set)
  python prep.py ; python extract_ssl.py --clean-only ; python extract_whisper.py --clean-only
  python round5_lp_matched.py train  -> results/round5_lp_matched.csv
"""
import hashlib
import os
import sys
from multiprocessing import Pool

import pandas as pd

from round5_lowpass import _lp


def cmd_make():
    jobs = []
    for src, name in [("train", "lptrain"), ("dev", "lpdev"), ("eval_seen", "lpseen"), ("eval_ood", "lpood")]:
        d = pd.read_csv(os.path.join("meta", f"split_{src}.csv"))
        rows = []
        for r in d.itertuples():
            h = hashlib.md5(r.path.encode("utf-8")).hexdigest()[:12]
            dst = os.path.join("data", "lp4k", f"{name}_{r.generator}", f"{r.speaker}_{h}.wav")
            jobs.append((r.path, dst))
            row = r._asdict()
            row.pop("Index")
            row.update(path=dst, src_path=r.path)
            rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join("meta", f"split_{name}.csv"), index=False)
        print(f"meta/split_{name}.csv: {len(rows)} rows")
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(_lp, jobs, chunksize=8)
    fails = [x for x in res if x.startswith("fail")]
    print(f"band-limited copies: {len(res) - len(fails)} done, {len(fails)} failed", *fails[:5], sep="\n")


def cmd_train():
    import torch
    from common import read_split
    from round3 import _train_eval
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, dv = read_split("lptrain"), read_split("lpdev")
    tests = {"seen": read_split("lpseen"), "unseen": read_split("eval_lp4k"), "fleurs": read_split("lpood")}
    rows = []
    for tag in ["xlsr", "whisper"]:
        for seed in range(3):
            r = _train_eval(tag, "learned", 0, seed, tr, dv, tests, device)
            rows.append(dict(model=tag, seed=seed, **r))
            print(tag, seed, {k: round(v, 2) for k, v in r.items()})
    df = pd.DataFrame(rows)
    df.round(3).to_csv(os.path.join("results", "round5_lp_matched.csv"), index=False)
    print("\n=== band-limited train, dev and test (4 kHz): mean (std) over seeds ===")
    print(df.drop(columns="seed").groupby("model").agg(["mean", "std"]).round(2).T.to_string())


if __name__ == "__main__":
    cmds = dict(make=cmd_make, train=cmd_train)
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]]()
