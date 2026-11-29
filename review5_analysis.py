"""Review round 5 analyses from the released score files (CPU only, no retraining).

  A. Short vs long clips: EER when bona fide and fakes are both shorter / both longer than the 4 s window  [7]
  B. False alarms on FLEURS (dev and the gender-balanced train sample) with 95% intervals                 [14]
  C. Two-sided paired cluster bootstrap: signed EER difference, 95% interval, exact Holm-adjusted p      [19]
  D. Per test speaker false alarms at the DEVELOPMENT-set threshold, with counts                         [22]
  E. Indic Parler-TTS: 95% interval of the mean EER, false alarms and misses at the dev threshold        [25]
  F. Detection cost (min and actual DCF at the dev threshold) on unseen TTS, Parler and FLEURS           [26]
  G. Layer 5: per-seed EER, error counts and dev-threshold rates on every test set                       [27]
  H. Clusters defined by transcript text instead of (speaker, utterance number)                          [30]
  I. How many sampled prompts are affected by the part / number problems                                  [9, 30]

The development-set EER threshold of each run is recovered from the released dev-threshold false-alarm
rate on seen bona fide speech (results/review2_dev_threshold.csv): at a fixed threshold only the ORDER of
scores inside a set matters, so the k lowest-scoring recordings are the rejected ones.

Run:  python review5_analysis.py   -> results/review5_*.csv and results/review5_report.txt
"""
import difflib
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

N = 2000
TEST = ["Speaker_03", "Speaker_07", "Speaker_11", "Speaker_15"]
WINDOW = 4.0


def eer_thr(s, y):
    fpr, tpr, thr = roc_curve(y, s, pos_label=1)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2 * 100, thr[i]


def eer(s, y):
    return eer_thr(np.asarray(s), np.asarray(y))[0]


def runs(setting):
    return sorted(glob.glob(f"results/scores_{setting}_s[0-9].csv"))


def norm(p):
    return str(p).replace("\\", "/")


def key_speaker_utt(df):
    out = []
    for p, spk in zip(df.path, df.speaker):
        n = norm(p)
        stem = os.path.splitext(os.path.basename(n))[0]
        if "/urdu_deepfake/" in n:
            out.append(f"{spk}|{stem}")
        else:
            s, u = stem.rsplit("_", 1)
            out.append(f"{s}|{u}")
    return np.array(out)


def boot_groups(keys):
    return list(pd.Series(range(len(keys))).groupby(keys).indices.values())


def draw(groups, rng):
    return np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])


def unseen(df):
    return df[(df.condition == "unseen_generators") & (df.generator != "real_mp3")].reset_index(drop=True)


def seen(df):
    return df[df.condition == "seen_generators"].reset_index(drop=True)


def dev_thresholds():
    """Threshold t per run with  #(seen bona fide score < t) = k  (the released dev-threshold FA)."""
    d = pd.read_csv("results/review2_dev_threshold.csv").set_index("run")
    th = {}
    for run in d.index:
        f = f"results/scores_{run}.csv"
        if not os.path.exists(f):
            continue
        real = np.sort(seen(pd.read_csv(f)).query("y == 1").score.values)
        k = int(round(d.loc[run, "fa_seen_real"] / 100 * len(real)))
        lo = real[k - 1] if k > 0 else -np.inf
        hi = real[k] if k < len(real) else np.inf
        th[run] = (lo, hi)
    return th


def rejected(scores, t):
    lo, hi = t
    # any threshold in (lo, hi] gives the same decisions on the seen set; on other sets we use the midpoint
    # and report how many clips fall inside the ambiguous range
    mid = (lo + hi) / 2 if np.isfinite(lo) and np.isfinite(hi) else (hi if np.isfinite(hi) else lo)
    return scores < mid, int(((scores > lo) & (scores <= hi)).sum())


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def main():
    rng = np.random.default_rng(0)
    rep = []
    TH = dev_thresholds()

    # ---------------------------------------------------------------- A. short vs long
    dur = {}
    m = pd.read_csv("meta/manifest_original.csv")
    dur.update({norm(p): d for p, d in zip(m.path, m.dur)})
    a = pd.read_csv("results/round3_audio_manifest.csv")
    dur.update({norm(p): d for p, d in zip(a.path, a.seconds)})
    rows = []
    for st in ["ssl-xlsr_noaug", "ssl-xlsrnopad_noaug", "ssl-xlsr_noaug_layer5", "ssl-whisper_noaug", "lcnn_noaug",
               "aasistL_noaug", "aasistL-pretrained"]:
        for f in runs(st):
            d = unseen(pd.read_csv(f))
            d["dur"] = [dur.get(norm(p), np.nan) for p in d.path]
            for name, sel in [("short (<4 s)", d.dur < WINDOW), ("long (>=4 s)", d.dur >= WINDOW)]:
                s = d[sel]
                rows.append(dict(setting=st, length=name, eer=eer(s.score, s.y), n_real=int((s.y == 1).sum()),
                                 n_fake=int((s.y == 0).sum())))
    A = pd.DataFrame(rows).groupby(["setting", "length"]).mean().round(2)
    A.to_csv("results/review5_short_long.csv")
    rep.append("=== A. Unseen EER by raw clip duration (both classes restricted to the same length range; "
               "mean over seeds). Duration before silence trimming. ===\n" + A.to_string())

    # ---------------------------------------------------------------- B. FLEURS false alarms with intervals
    rows = []
    for st in ["ssl-xlsr_noaug", "ssl-whisper_noaug", "ssl-xlsr_noaug_layer5", "lcnn_noaug", "aasistL_noaug"]:
        for tag, pat in [("FLEURS dev (267, female)", f"results/scores_ood_{st}_s[0-9].csv"),
                         ("FLEURS train sample (600, balanced)", f"results/round4_scores_eval_ood2_{st}_s[0-9].csv")]:
            per = []
            for f in sorted(glob.glob(pat)):
                run = re.search(r"(%s_s\d)" % re.escape(st), f).group(1)
                d = pd.read_csv(f)
                real = d[d.y == 1].score.values
                rej, amb = rejected(real, TH[run])
                per.append((rej.sum(), len(real), amb))
            if not per:
                continue
            k = np.mean([p[0] for p in per])
            n = per[0][1]
            # interval for the mean over seeds: bootstrap over clips (no speaker IDs in FLEURS)
            R = []
            for f in sorted(glob.glob(pat)):
                run = re.search(r"(%s_s\d)" % re.escape(st), f).group(1)
                d = pd.read_csv(f)
                R.append(rejected(d[d.y == 1].score.values, TH[run])[0])
            R = np.array(R, dtype=float)
            bs = [R[:, rng.integers(0, n, n)].mean() * 100 for _ in range(N)]
            rows.append(dict(setting=st, set=tag, fa=k / n * 100, rejected_per_seed=" / ".join(str(p[0]) for p in per),
                             n=n, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5),
                             ambiguous_clips=max(p[2] for p in per)))
    B = pd.DataFrame(rows).round(2)
    B.to_csv("results/review5_fleurs_fa_ci.csv", index=False)
    rep.append("\n=== B. False alarms at the dev threshold on FLEURS, 95% interval over clips (mean over seeds) ===\n"
               + B.to_string(index=False))

    # ---------------------------------------------------------------- C. two-sided paired tests
    others = ["aasistL-pretrained", "aasistL_noaug", "aasistL_aug", "lcnn_noaug", "lcnn_aug", "ssl-whisper_noaug",
              "ssl-whisper_aug", "ssl-xlsr_aug", "ssl-xlsr_noaug_uniform", "ssl-xlsr_noaug_layer5",
              "ssl-xlsrnopad_noaug", "ssl-xlsr_noaug_trvits", "ssl-xlsr_noaug_trtacotron"]
    ref = [pd.read_csv(f) for f in runs("ssl-xlsr_noaug")]
    rows = []
    for tname, sel in [("seen", seen), ("unseen", unseen)]:
        R = [sel(d) for d in ref]
        base = R[0]
        idx = {p: i for i, p in enumerate(base.path)}
        y = base.y.values
        g = boot_groups(key_speaker_utt(base))
        Sr = [d.score.values for d in R]
        draws = [draw(g, rng) for _ in range(N)]
        ref_b = np.array([np.mean([eer(s[i], y[i]) for s in Sr]) for i in draws])
        ref_p = np.mean([eer(s, y) for s in Sr])
        for o in others:
            O = [sel(pd.read_csv(f)) for f in runs(o)]
            So = []
            for d in O:
                order = np.array([idx[p] for p in d.path])
                s = np.empty(len(base))
                s[order] = d.score.values
                So.append(s)
            ob = np.array([np.mean([eer(s[i], y[i]) for s in So]) for i in draws])
            diff = ob - ref_b                                   # positive: XLS-R has LOWER EER
            point = np.mean([eer(s, y) for s in So]) - ref_p
            p2 = min(1.0, 2 * min(((diff <= 0).sum() + 1) / (N + 1), ((diff >= 0).sum() + 1) / (N + 1)))
            rows.append(dict(test=tname, other=o, eer_other=point + ref_p, eer_xlsr=ref_p, diff=point,
                             ci_low=np.percentile(diff, 2.5), ci_high=np.percentile(diff, 97.5), p_two_sided=p2))
    C = pd.DataFrame(rows)
    order = np.argsort(C.p_two_sided.values)
    m_ = len(C)
    adj = np.empty(m_)
    running = 0
    for r, i in enumerate(order):
        running = max(running, min(1, (m_ - r) * C.p_two_sided.values[i]))
        adj[i] = running
    C["p_holm"] = adj
    C = C.round(4)
    C.to_csv("results/review5_paired_two_sided.csv", index=False)
    rep.append("\n=== C. Paired two-sided cluster bootstrap (diff = EER(other) - EER(XLS-R), mean over seeds; "
               "Holm over all 26) ===\n" + C.to_string(index=False))

    # ---------------------------------------------------------------- D. per speaker at the dev threshold
    rows = []
    for st in ["ssl-xlsr_noaug", "ssl-whisper_noaug", "ssl-xlsr_noaug_layer5"]:
        for f in runs(st):
            run = os.path.basename(f)[7:-4]
            d = seen(pd.read_csv(f))
            for spk in TEST:
                r = d[(d.y == 1) & (d.speaker == spk)]
                rej, _ = rejected(r.score.values, TH[run])
                fk = d[(d.y == 0) & (d.speaker == spk)]
                acc = ~rejected(fk.score.values, TH[run])[0]
                rows.append(dict(setting=st, seed=run[-1], speaker=spk, bona_rejected=int(rej.sum()), n_bona=len(r),
                                 seen_fakes_accepted=int(acc.sum()), n_seen_fakes=len(fk)))
    D = pd.DataFrame(rows)
    Dm = D.groupby(["setting", "speaker"]).agg(bona_rejected=("bona_rejected", "mean"), n_bona=("n_bona", "first"),
                                               per_seed=("bona_rejected", lambda x: "/".join(map(str, x))),
                                               fakes_accepted=("seen_fakes_accepted", "mean"),
                                               n_fakes=("n_seen_fakes", "first"))
    Dm["fa_pct"] = Dm.bona_rejected / Dm.n_bona * 100
    Dm["miss_pct"] = Dm.fakes_accepted / Dm.n_fakes * 100
    Dm = Dm.round(2)
    Dm.to_csv("results/review5_per_speaker_dev_threshold.csv")
    rep.append("\n=== D. Per test speaker at the DEV threshold (bona fide rejected / accepted seen fakes; counts are "
               "means over seeds, per_seed lists each seed) ===\n" + Dm.to_string())

    # ---------------------------------------------------------------- E. Parler
    rows = []
    for st in ["ssl-xlsr_noaug", "ssl-xlsr_noaug_layer5", "ssl-whisper_noaug", "lcnn_noaug", "aasistL_noaug"]:
        fs = sorted(glob.glob(f"results/round4_scores_eval_parler_{st}_s[0-9].csv"))
        if not fs:
            continue
        D_ = [pd.read_csv(f) for f in fs]
        y = D_[0].y.values
        g = boot_groups(key_speaker_utt(D_[0]))
        S = [d.score.values for d in D_]
        pt = np.mean([eer(s, y) for s in S])
        bs = [np.mean([eer(s[i], y[i]) for s in S]) for i in (draw(g, rng) for _ in range(N))]
        fa, miss = [], []
        for f, d in zip(fs, D_):
            run = re.search(r"(%s_s\d)" % re.escape(st), f).group(1)
            fa.append(rejected(d[d.y == 1].score.values, TH[run])[0].mean() * 100)
            miss.append((~rejected(d[d.y == 0].score.values, TH[run])[0]).mean() * 100)
        rows.append(dict(setting=st, eer=pt, ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5),
                         fa=np.mean(fa), miss=np.mean(miss), miss_per_seed="/".join(f"{x:.1f}" for x in miss),
                         n_fake=int((y == 0).sum()), n_clusters=len(g)))
    E = pd.DataFrame(rows).round(2)
    E.to_csv("results/review5_parler.csv", index=False)
    rep.append("\n=== E. Indic Parler-TTS (360 fakes vs 799 recordings): 95% cluster interval of the mean EER, "
               "dev-threshold FA / miss ===\n" + E.to_string(index=False))

    # ---------------------------------------------------------------- F. detection cost
    # ASVspoof 5 style: P_miss = bona fide rejected, P_fa = spoof accepted, C_miss=1, C_fa=10, pi_spoof=0.05,
    # normalised by the cost of the best trivial system.
    C_MISS, C_FA, PI = 1.0, 10.0, 0.05
    norm_ = min(C_MISS * (1 - PI), C_FA * PI)

    def dcf(pm, pf):
        return (C_MISS * (1 - PI) * pm + C_FA * PI * pf) / norm_

    def min_dcf(s, y):
        fpr, tpr, _ = roc_curve(y, s, pos_label=1)    # fpr: spoof accepted, 1-tpr: bona fide rejected
        return np.min(dcf(1 - tpr, fpr))

    rows = []
    for st in ["ssl-xlsr_noaug", "ssl-xlsr_noaug_layer5", "ssl-whisper_noaug", "lcnn_noaug", "aasistL_noaug",
               "aasistL-pretrained"]:
        for f in runs(st):
            run = os.path.basename(f)[7:-4]
            sets = {"unseen": unseen(pd.read_csv(f))}
            pf = f"results/round4_scores_eval_parler_{run}.csv"
            if os.path.exists(pf):
                sets["parler"] = pd.read_csv(pf)
            of = f"results/scores_ood_{run}.csv"
            if os.path.exists(of):
                o = pd.read_csv(of)
                fl = o[o.y == 1]
                sets["fleurs_vs_unseen"] = pd.concat([fl, sets["unseen"][sets["unseen"].y == 0]])
            for name, d in sets.items():
                s, y = d.score.values, d.y.values
                rb = rejected(s[y == 1], TH[run])[0].mean()
                fa = (~rejected(s[y == 0], TH[run])[0]).mean()
                rows.append(dict(setting=st, set=name, min_dcf=min_dcf(s, y), act_dcf=dcf(rb, fa)))
    F = pd.DataFrame(rows).groupby(["setting", "set"]).mean().round(3)
    F.to_csv("results/review5_dcf.csv")
    rep.append("\n=== F. Normalised DCF (C_miss=1, C_fa=10, pi_spoof=0.05): minimum over thresholds and actual at "
               "the dev threshold (mean over seeds) ===\n" + F.to_string())

    # ---------------------------------------------------------------- G. layer 5 audit
    rows = []
    for f in runs("ssl-xlsr_noaug_layer5") + runs("ssl-xlsr_noaug"):
        run = os.path.basename(f)[7:-4]
        d = pd.read_csv(f)
        row = dict(run=run)
        for name, s in [("seen", seen(d)), ("unseen", unseen(d))]:
            e, t = eer_thr(s.score.values, s.y.values)
            row[f"eer_{name}"] = e
            row[f"{name}_fakes_accepted_at_dev_thr"] = int((~rejected(s[s.y == 0].score.values, TH[run])[0]).sum())
            row[f"{name}_n_fakes"] = int((s.y == 0).sum())
        row["bona_rejected_at_dev_thr"] = int(rejected(seen(d).query("y == 1").score.values, TH[run])[0].sum())
        for tag, pat in [("parler", "round4_scores_eval_parler"), ("newtext", "round3_scores")]:
            pf = f"results/{pat}_{run}.csv"
            if os.path.exists(pf):
                p = pd.read_csv(pf)
                if tag == "newtext":
                    p = p[p.condition == "newtext"]
                row[f"eer_{tag}"] = eer(p.score, p.y)
                row[f"{tag}_fakes_accepted"] = int((~rejected(p[p.y == 0].score.values, TH[run])[0]).sum())
        rows.append(row)
    G = pd.DataFrame(rows).round(3)
    G.to_csv("results/review5_layer5_audit.csv", index=False)
    rep.append("\n=== G. Layer 5 vs learned weights, per seed (counts at the dev threshold) ===\n"
               + G.T.to_string())

    # ---------------------------------------------------------------- H/I. transcript-based clusters
    t = pd.read_csv("meta/texts.csv", encoding="utf-8-sig")
    t["part"] = t.src_path.str.extract(r"Part (\d)")[0]
    t["norm"] = t.text.fillna("").str.replace(r"[^\w\s]", "", regex=True).str.split().str.join(" ")
    # group transcripts whose text is near-identical (difflib >= 0.8) into one prompt cluster
    texts = t.norm.tolist()
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if difflib.SequenceMatcher(None, texts[i], texts[j]).ratio() >= 0.8:
                parent[find(i)] = find(j)
    t["text_cluster"] = [find(i) for i in range(len(texts))]
    t["num_key"] = t.part + "|" + t.utt.astype(str)
    mism = t.groupby("text_cluster").num_key.nunique()
    mism_n = t.groupby("num_key").text_cluster.nunique()
    rep.append(f"\n=== I. Prompt keys among the 510 sampled transcripts ===\n"
               f"text clusters: {t.text_cluster.nunique()}; (part, number) keys: {t.num_key.nunique()}\n"
               f"text clusters spanning more than one (part, number) key: {(mism > 1).sum()} "
               f"(covering {t[t.text_cluster.isin(mism[mism > 1].index)].shape[0]} transcripts)\n"
               f"(part, number) keys holding more than one text: {(mism_n > 1).sum()}\n"
               f"same (speaker, number) in both parts (filename collision): "
               f"{t.duplicated(['speaker', 'utt'], keep=False).sum()} transcripts, 22 of them dropped")
    tc = {(s, str(u)): c for s, u, c in zip(t.speaker, t.utt, t.text_cluster)}
    first = t[~t.duplicated(["speaker", "utt"], keep="first")]
    tc_first = {(s, str(u)): c for s, u, c in zip(first.speaker, first.utt, first.text_cluster)}

    key2text = t.groupby("num_key").text_cluster.agg(lambda x: x.mode().iloc[0]).to_dict()

    def key_text(df):
        out = []
        for p, spk in zip(df.path, df.speaker):
            n = norm(p)
            stem = os.path.splitext(os.path.basename(n))[0]
            if "/urdu_deepfake/" in n:
                part = re.search(r"Part (\d)", n).group(1)
                hit = t[(t.speaker == spk) & (t.utt.astype(str) == stem) & (t.part == part)]
                if len(hit):                                     # transcribed: its own text
                    out.append(f"T{hit.text_cluster.iloc[0]}")
                elif f"{part}|{stem}" in key2text:               # same part and number elsewhere: that text
                    out.append(f"T{key2text[f'{part}|{stem}']}")
                else:
                    out.append(f"R{spk}|{part}|{stem}")
            else:
                s, u = stem.rsplit("_", 1)
                out.append(f"T{tc_first[(s, u)]}")
        return np.array(out)
    rows = []
    for st in ["ssl-xlsr_noaug", "ssl-whisper_noaug"]:
        D_ = [unseen(pd.read_csv(f)) for f in runs(st)]
        y = D_[0].y.values
        S = [d.score.values for d in D_]
        for kname, keys in [("speaker|number", key_speaker_utt(D_[0])), ("transcript text", key_text(D_[0]))]:
            g = boot_groups(keys)
            bs = [np.mean([eer(s[i], y[i]) for s in S]) for i in (draw(g, rng) for _ in range(N))]
            rows.append(dict(setting=st, clusters=kname, n_clusters=len(g), eer=np.mean([eer(s, y) for s in S]),
                             ci_low=np.percentile(bs, 2.5), ci_high=np.percentile(bs, 97.5)))
    H = pd.DataFrame(rows).round(2)
    H.to_csv("results/review5_text_clusters.csv", index=False)
    rep.append("\n=== H. Unseen-set interval with prompt-text clusters (all clips of one transcript text, across "
               "speakers, are one cluster; untranscribed recordings join the text of the same part and number) ===\n"
               + H.to_string(index=False))

    open("results/review5_report.txt", "w", encoding="utf-8").write("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
