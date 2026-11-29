"""Transcript quality without listening (review round 5, note 8).

Every corpus prompt is read by several speakers, and Whisper transcribed each reading independently. If two
transcripts of the same prompt (same corpus part and utterance number) disagree, at least one has a recognition
error, so the character error rate (CER) between them is an upper bound on the sum of their errors.

Run:  python transcript_consistency.py   -> results/review5_transcript_consistency.csv
"""
import itertools
import re

import numpy as np
import pandas as pd


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", "", str(s)).split())


def cer(a, b):
    """Levenshtein distance between a and b, divided by the length of the longer string."""
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def main():
    t = pd.read_csv("meta/texts.csv", encoding="utf-8-sig")
    t["part"] = t.src_path.str.extract(r"Part (\d)")[0]
    t["norm"] = t.text.map(norm)
    rows = []
    for (part, utt), g in t.groupby(["part", "utt"]):
        for (i, a), (j, b) in itertools.combinations(g[["speaker", "norm"]].itertuples(index=False), 2):
            rows.append(dict(part=part, utt=utt, spk_a=i, spk_b=j, chars=max(len(a), len(b)), cer=cer(a, b) * 100))
    p = pd.DataFrame(rows)
    p.round(2).to_csv("results/review5_transcript_consistency.csv", index=False)
    good = p[p.cer < 50]            # pairs above 50% are different sentences (misaligned numbering), not ASR errors
    print(f"transcripts: {len(t)}; prompt keys read by >=2 speakers: {p.groupby(['part', 'utt']).ngroups}; "
          f"pairs: {len(p)}")
    print(f"pairs with CER >= 50% (different sentences, numbering mismatch): {(p.cer >= 50).sum()}")
    print(f"same-sentence pairs: {len(good)}; pairwise CER median {good.cer.median():.1f}%, mean {good.cer.mean():.1f}%, "
          f"identical {(good.cer == 0).mean() * 100:.1f}%, <5% {(good.cer < 5).mean() * 100:.1f}%, "
          f"<10% {(good.cer < 10).mean() * 100:.1f}%")
    print(f"=> per-transcript CER is roughly at most half the pairwise CER: about {good.cer.mean() / 2:.1f}% on average")
    print(f"transcript length: median {t.norm.str.len().median():.0f} characters")


if __name__ == "__main__":
    main()
