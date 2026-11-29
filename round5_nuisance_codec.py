"""Do the nuisance cues that separate the unseen set survive the codec controls?  [review round 5, note 6]
Same features as `round5.py nuisance`, computed on the all-MP3 and codec-history versions of the unseen set.
Run after `python round5.py nuisance`:  python round5_nuisance_codec.py  -> results/round5_nuisance_codec.csv
"""
import os
from multiprocessing import Pool

import pandas as pd

from round5 import _nuisance_feats


def main():
    from common import eer, read_split
    u = read_split("eval_unseen")
    a = read_split("eval_allmp3")
    sets = {"unseen (original)": u[u.generator != "real_mp3"].reset_index(drop=True),
            "unseen all-MP3": a[a.condition == "allmp3_unseen_generators"].reset_index(drop=True),
            "unseen codec-history": read_split("eval_codechist")}
    rows = []
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for name, d in sets.items():
            F = pd.DataFrame(pool.map(_nuisance_feats, list(d.path), chunksize=16))
            for c in F.columns:
                e = eer(F[c].values, d.y)
                rows.append(dict(test=name, feature=c, eer=min(e, 100 - e)))
            print("done:", name)
    out = pd.DataFrame(rows).round(2).pivot(index="feature", columns="test", values="eer")
    out.to_csv(os.path.join("results", "round5_nuisance_codec.csv"))
    print(out.to_string())


if __name__ == "__main__":
    main()
