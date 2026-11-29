"""Review round 5 experiments on the GPU machine (main .venv).

  python round5.py prompts      prompt-disjoint test: train on half of the corpus prompts, test on the other half,
                                against a size-matched control that has seen every prompt                    [note 4]
  python round5.py codec        codec-history stress test: give the bona fide test recordings the same MP3
                                history as the Microsoft output (24 kHz, 48 kbps), then the all-MP3 round trip,
                                and pair them with the all-MP3 unseen fakes -> meta/split_eval_codechist.csv  [13]
  python prep.py ; python extract_ssl.py --clean-only ; python extract_whisper.py --clean-only
  python round5.py score        score every checkpoint on eval_codechist (EER, dev-threshold FA / miss)
  python round5.py nuisance     how much class information is left in simple nuisance features after the
                                whole preprocessing pipeline (duration, padding, silence, level, bandwidth)    [6]

Outputs: results/round5_*.csv
"""
import glob
import hashlib
import os
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

from round3 import TEST, _thr_at, _train_eval

PROMPT_SEED = 2026


def _num(path):
    return int(os.path.splitext(os.path.basename(str(path).replace("\\", "/")))[0].rsplit("_", 1)[-1])


def _strat_sample(df, n, seed):
    """Random subset of n rows with the same class/generator mix as df."""
    frac = n / len(df)
    parts = [g.sample(int(round(len(g) * frac)), random_state=seed) for _, g in df.groupby("generator")]
    return pd.concat(parts).reset_index(drop=True)


def cmd_prompts():
    import torch
    from common import read_split
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_full, dv_full = read_split("train"), read_split("dev")
    seen = read_split("eval_seen")
    uns = read_split("eval_unseen")
    uns = uns[uns.generator != "real_mp3"].reset_index(drop=True)
    ood = read_split("eval_ood")
    for d in (tr_full, dv_full, seen, uns):
        d["num"] = [_num(p) for p in d.path]
    nums = np.array(sorted(set(tr_full.num) | set(dv_full.num) | set(seen.num)))
    perm = np.random.default_rng(PROMPT_SEED).permutation(nums)
    halves = {"A": set(perm[: len(perm) // 2]), "B": set(perm[len(perm) // 2:])}
    print(f"{len(nums)} utterance numbers -> halves of {len(halves['A'])} and {len(halves['B'])}")
    rows = []
    for train_h, test_h in [("A", "B"), ("B", "A")]:
        H, T = halves[train_h], halves[test_h]
        tr_dis = tr_full[tr_full.num.isin(H)].reset_index(drop=True)
        dv_dis = dv_full[dv_full.num.isin(H)].reset_index(drop=True)
        tests = {"seen": seen[seen.num.isin(T)].reset_index(drop=True),
                 "unseen": uns[uns.num.isin(T)].reset_index(drop=True),
                 "fleurs": ood}
        conds = {"prompt_disjoint": (tr_dis, dv_dis),
                 "size_matched": (_strat_sample(tr_full, len(tr_dis), 0), _strat_sample(dv_full, len(dv_dis), 0)),
                 "full_training": (tr_full, dv_full)}
        n_test = {k: (int((v.y == 1).sum()), int((v.y == 0).sum())) for k, v in tests.items() if k != "fleurs"}
        print(f"train on {train_h}, test on {test_h}: test (real, fake) {n_test}")
        for cond, (tr, dv) in conds.items():
            seen_frac = tr.num.isin(T).mean() * 100
            for tag in ["xlsr", "whisper"]:
                for seed in range(3):
                    r = _train_eval(tag, "learned", 0, seed, tr, dv, tests, device)
                    rows.append(dict(direction=f"{train_h}->{test_h}", condition=cond, model=tag, seed=seed,
                                     n_train=len(tr), n_dev=len(dv), train_with_test_prompts_pct=seen_frac,
                                     n_seen_real=n_test["seen"][0], n_seen_fake=n_test["seen"][1],
                                     n_unseen_real=n_test["unseen"][0], n_unseen_fake=n_test["unseen"][1], **r))
                    print(train_h, cond, tag, seed, {k: round(v, 2) for k, v in r.items()})
    df = pd.DataFrame(rows)
    df.round(3).to_csv(os.path.join("results", "round5_prompt_disjoint.csv"), index=False)
    cols = ["eer_seen", "eer_unseen", "fa_seen", "miss_unseen", "fa_fleurs", "eer_ood"]
    print("\n=== mean over seeds and both directions ===")
    print(df.groupby(["model", "condition"])[cols + ["n_train", "train_with_test_prompts_pct"]].mean().round(2)
          .to_string())


def _mp3(src, dst):
    fd, tmp = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "24000", "-b:a", "48k",
                        tmp], check=True)
        part = dst + ".part.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-ac", "1", "-ar", "16000", part],
                       check=True)
        os.replace(part, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _double_mp3(args):
    src, mid, dst = args
    if os.path.exists(dst):
        return "skip"
    try:
        _mp3(src, mid)          # 1st: the Microsoft output format (24 kHz, 48 kbps MP3)
        _mp3(mid, dst)          # 2nd: the identical all-MP3 round trip every clip received
        return "ok"
    except Exception as e:
        return f"fail: {src} | {str(e)[:120]}"


def cmd_codec():
    uns = pd.read_csv(os.path.join("meta", "split_eval_unseen.csv"))
    real = uns[uns.generator == "real"]
    jobs, rows = [], []
    for r in real.itertuples():
        h = hashlib.md5(r.path.encode("utf-8")).hexdigest()[:12]
        mid = os.path.join("data", "codechist", "first_pass", f"{r.speaker}_{h}.wav")
        dst = os.path.join("data", "codechist", "real", f"{r.speaker}_{h}.wav")
        jobs.append((r.path, mid, dst))
        rows.append(dict(path=dst, label="bonafide", generator="real", speaker=r.speaker, split="test",
                         condition="codechist", src_path=r.path))
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = pool.map(_double_mp3, jobs, chunksize=8)
    fails = [x for x in res if x.startswith("fail")]
    print(f"bona fide double-MP3 copies: {len(res) - len(fails)} done, {len(fails)} failed", *fails[:5], sep="\n")
    allmp3 = pd.read_csv(os.path.join("meta", "split_eval_allmp3.csv"))
    fakes = allmp3[(allmp3.condition == "allmp3_unseen_generators") & (allmp3.label == "spoof")]
    out = pd.concat([pd.DataFrame(rows), fakes.assign(condition="codechist")])
    out.to_csv(os.path.join("meta", "split_eval_codechist.csv"), index=False)
    print("meta/split_eval_codechist.csv:", (out.label == "bonafide").sum(), "bona fide,",
          (out.label == "spoof").sum(), "fakes")


def cmd_score():
    import torch
    from common import eer, read_split
    from score_extra import score_df
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = read_split("dev")
    sets = ["eval_codechist", "eval_allmp3"]
    rows = []
    for ckpt in sorted(glob.glob(os.path.join("checkpoints", "*.pt"))):
        run = os.path.splitext(os.path.basename(ckpt))[0]
        if "_tr" in run or "_uniform" in run or "nopad" in run:
            continue
        sd = score_df(run, ckpt, dev, device)
        if sd is None:
            continue
        t = _thr_at(np.asarray(sd), dev.y.values, "eer")
        for n in sets:
            df = read_split(n)
            if n == "eval_allmp3":
                df = df[df.condition == "allmp3_unseen_generators"].reset_index(drop=True)
            df["score"] = score_df(run, ckpt, df, device)
            df.to_csv(os.path.join("results", f"round5_scores_{n}_{run}.csv"), index=False)
            real, fake = df[df.y == 1], df[df.y == 0]
            r = dict(run=run, set=n, eer=eer(df.score, df.y), fa=(real.score < t).mean() * 100,
                     miss=(fake.score >= t).mean() * 100)
            for g, s in fake.groupby("generator"):
                r[f"eer_{g}"] = eer(pd.concat([real, s]).score, pd.concat([real, s]).y)
            rows.append(r)
        print("scored", run)
    out = pd.DataFrame(rows)
    out.round(2).to_csv(os.path.join("results", "round5_codechist.csv"), index=False)
    out["setting"] = out.run.str.replace(r"_s\d+$", "", regex=True)
    print("\n=== mean over seeds: codec-history (real MP3'd twice) vs all-MP3 (real MP3'd once) ===")
    print(out.drop(columns=["run"]).groupby(["setting", "set"]).mean().round(2).to_string())


def _nuisance_feats(path):
    from common import SR, fix_len, load_prep
    w = load_prep(path)
    n = len(w)
    x = fix_len(w)                                     # the exact 4 s model input (centre crop / repeat pad)
    fr = x[: len(x) // 400 * 400].reshape(-1, 400)     # 25 ms frames
    e = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
    sil = e < e.max() - 40
    lead = int(np.argmax(~sil)) if (~sil).any() else len(sil)
    trail = int(np.argmax(~sil[::-1])) if (~sil).any() else len(sil)
    spec = np.abs(np.fft.rfft(fr * np.hanning(400), axis=1)) ** 2
    f = np.fft.rfftfreq(400, 1 / SR)
    tot = spec.sum(1) + 1e-12
    cum = np.cumsum(spec, 1) / tot[:, None]
    return dict(trimmed_s=n / SR, padded=float(n < len(x)), silence_frac=sil.mean(), lead_sil=lead, trail_sil=trail,
                window_rms=float(np.sqrt((x ** 2).mean())), peak=float(np.abs(x).max()),
                clipped_frac=float((np.abs(x) >= 0.999).mean()),
                hf4=float((spec[:, f >= 4000].sum(1) / tot).mean()), hf6=float((spec[:, f >= 6000].sum(1) / tot).mean()),
                centroid=float(((spec * f).sum(1) / tot).mean()),
                rolloff95=float(f[np.argmax(cum >= 0.95, axis=1)].mean()),
                flatness=float(np.exp(np.log(spec + 1e-12).mean(1)).mean() / (spec.mean(1).mean() + 1e-12)))


def cmd_nuisance():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from common import eer, read_split
    sets = {"train": read_split("train"), "seen": read_split("eval_seen")}
    u = read_split("eval_unseen")
    sets["unseen"] = u[u.generator != "real_mp3"].reset_index(drop=True)
    F = {}
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for k, d in sets.items():
            F[k] = pd.DataFrame(pool.map(_nuisance_feats, list(d.path), chunksize=16))
            print("features:", k, len(F[k]))
    cols = list(F["train"].columns)
    ytr = sets["train"].y.values
    w = np.where(ytr == 1, (ytr == 0).sum() / (ytr == 1).sum(), 1.0)
    models = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "boosted_trees": HistGradientBoostingClassifier(random_state=0)}
    rows = []
    for name, m in models.items():
        m.fit(F["train"][cols], ytr, **({"logisticregression__sample_weight": w} if name == "logistic"
                                        else {"sample_weight": w}))
        for k in ["seen", "unseen"]:
            s = m.predict_proba(F[k][cols])[:, 1]
            rows.append(dict(classifier=name, feature="all", test=k, eer=eer(s, sets[k].y)))
    for c in cols:                                     # each feature alone, either direction
        for k in ["seen", "unseen"]:
            e = eer(F[k][c].values, sets[k].y)
            rows.append(dict(classifier="single feature", feature=c, test=k, eer=min(e, 100 - e)))
    out = pd.DataFrame(rows).round(2)
    out.to_csv(os.path.join("results", "round5_nuisance.csv"), index=False)
    for k in sets:
        F[k].assign(y=sets[k].y.values, generator=sets[k].generator.values).groupby(["generator"]).mean().round(4)\
            .to_csv(os.path.join("results", f"round5_nuisance_means_{k}.csv"))
    print(out.to_string(index=False))


if __name__ == "__main__":
    cmds = dict(prompts=cmd_prompts, codec=cmd_codec, score=cmd_score, nuisance=cmd_nuisance)
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    os.makedirs("results", exist_ok=True)
    cmds[sys.argv[1]]()
