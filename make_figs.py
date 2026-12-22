"""Figures for the journal version (round 6). Reads only results/ and writes results/figs/*.pdf (+ .png).

    python make_figs.py

  fig_protocol.pdf   train / unseen / external test protocol (boxes and arrows)
  fig_det.pdf        DET curves, unseen TTS (left) and IndicSynth vs Kathbath (right); for each detector the
                     seed whose EER is the median of its three seeds (one seed for AASIST-L with ASVspoof weights)
  fig_pergen.pdf     EER per generator and detector, mean over seeds
  fig_partitions.pdf unseen EER over the five speaker partitions (XLS-R vs Whisper)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import norm

R = "results"
OUT = os.path.join(R, "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

DET = [("ssl-xlsr_noaug", "XLS-R + MLP", "#1b6ca8", "-"),
       ("ssl-whisper_noaug", "Whisper + MLP", "#d1495b", "--"),
       ("lcnn_noaug", "LFCC-LCNN", "#2e933c", "-."),
       ("aasistL_noaug", "AASIST-L", "#8f5bb3", ":"),
       ("aasistL-pretrained", "AASIST-L (ASVspoof)", "#7a7a7a", (0, (1, 1)))]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name + ".pdf"))


def det_points(y, s):
    """Miss and false-alarm rates over all thresholds; y=1 bona fide, higher score = more bona fide."""
    order = np.argsort(s)
    y = np.asarray(y)[order]
    n_b, n_s = y.sum(), (1 - y).sum()
    frr = np.concatenate([[0], np.cumsum(y) / n_b])            # bona fide rejected (false alarm)
    far = np.concatenate([[1], 1 - np.cumsum(1 - y) / n_s])    # spoof accepted (miss)
    return far, frr


def eer(y, s):
    far, frr = det_points(y, s)
    i = np.argmin(np.abs(far - frr))
    return 100 * (far[i] + frr[i]) / 2


def det_axes(ax, title):
    ticks = [0.001, 0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
    t = norm.ppf(ticks)
    for f in (ax.set_xticks, ax.set_yticks):
        f(t)
    lab = [f"{100 * v:g}" for v in ticks]
    ax.set_xticklabels(lab)
    ax.set_yticklabels(lab)
    lim = norm.ppf([0.0008, 0.9])
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.plot(lim, lim, color="0.85", lw=0.5, zorder=0)
    ax.grid(color="0.92", lw=0.4)
    ax.set_xlabel("False alarm rate (%)")
    ax.set_title(title, fontsize=8)


def fig_det():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    panels = [("Unseen TTS (MMS-TTS, SeamlessM4T v2)", "scores_{}_s{}.csv", "unseen"),
              ("IndicSynth vs. Kathbath (FreeVC24, XTTS-v2)", "round6_scores_eval_indicsynth_{}_s{}.csv", "ext")]
    for ax, (title, pat, kind) in zip(axes, panels):
        for setting, name, col, ls in DET:
            runs = []
            for seed in (0, 1, 2):
                p = os.path.join(R, pat.format(setting, seed))
                if not os.path.exists(p):
                    continue
                d = pd.read_csv(p)
                if kind == "unseen":
                    d = d[(d.condition == "unseen_generators") & (d.generator != "real_mp3")]
                runs.append((eer(d.y.values, d.score.values), d))
            if not runs:
                print("missing", setting)
                continue
            runs.sort(key=lambda t: t[0])
            e, d = runs[len(runs) // 2]
            far, frr = det_points(d.y.values, d.score.values)
            eps = 1e-4
            ax.plot(norm.ppf(np.clip(frr, eps, 1 - eps)), norm.ppf(np.clip(far, eps, 1 - eps)),
                    color=col, ls=ls, lw=1.1, label=f"{name} ({e:.1f})")
        det_axes(ax, title)
        ax.legend(loc="upper right", fontsize=6, frameon=True, framealpha=0.9, edgecolor="none",
                  title="EER (%), median seed", title_fontsize=6)
    axes[0].set_ylabel("Miss rate (%)")
    save(fig, "fig_det")


def fig_pergen():
    s = pd.read_csv(os.path.join(R, "summary.csv"))
    s = s[(s.bonafide_ref == "all_real") & (s.generator != "ALL")]
    c = pd.read_csv(os.path.join(R, "review_clustered_ci_summary.csv"))
    x = pd.read_csv(os.path.join(R, "round6_external.csv"))
    x = x[x.set == "eval_indicsynth"].copy()
    x["setting"] = x.run.str.replace(r"_s\d$", "", regex=True)
    gens = [("Tacotron", "seen"), ("VITS", "seen"), ("MMS-TTS", "unseen"), ("SeamlessM4T", "unseen"),
            ("FreeVC24", "ext"), ("XTTS-v2", "ext")]
    vals = {}
    for setting, name, *_ in DET:
        row = []
        for g, kind in gens:
            if kind == "seen":
                v = s[(s.setting == setting) & (s.condition == "seen_generators") & (s.generator == g.lower())]["mean"]
            elif kind == "unseen":
                key = "unseen_clean:" + ("mms" if g == "MMS-TTS" else "seamless")
                v = c[(c.setting == setting) & (c.test == key)].eer_mean
            else:
                col = "eer_indicsynth_freevc" if g == "FreeVC24" else "eer_indicsynth_xtts"
                v = x[x.setting == setting][col]
            row.append(float(v.mean()) if len(v) else np.nan)
        vals[name] = row
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    w = 0.16
    xs = np.arange(len(gens))
    for k, (setting, name, col, _) in enumerate(DET):
        ax.bar(xs + (k - 2) * w, vals[name], w, color=col, label=name, edgecolor="white", lw=0.3)
    ax.set_xticks(xs)
    ax.set_xticklabels([g for g, _ in gens])
    ax.axhline(50, color="0.6", lw=0.5, ls="--")
    for xpos, lab in [(0.5, "seen (training generators)"), (2.5, "unseen TTS"), (4.5, "external (IndicSynth)")]:
        ax.text(xpos, 83, lab, ha="center", fontsize=7, color="0.35")
    for xpos in (1.5, 3.5):
        ax.axvline(xpos, color="0.8", lw=0.5)
    ax.set_ylim(0, 88)
    ax.set_ylabel("EER (%)")
    ax.legend(ncol=5, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_pergen")


def fig_partitions():
    p = pd.read_csv(os.path.join(R, "round3_partitions.csv"))
    p = p[p.model.isin(["xlsr_learned", "whisper_learned"])]
    order = ["paper", "fold1", "fold2", "fold3", "fold4"]
    labels = ["main", "fold 1", "fold 2", "fold 3", "fold 4"]
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for model, name, col, off in [("xlsr_learned", "XLS-R + MLP", "#1b6ca8", -0.12),
                                  ("whisper_learned", "Whisper + MLP", "#d1495b", 0.12)]:
        for i, f in enumerate(order):
            v = p[(p.model == model) & (p.fold == f)].eer_unseen.values
            vv = np.maximum(v, 0.05)  # 0.00 is drawn at the floor of the log axis
            ax.scatter(np.full(len(v), i + off), vv, s=9, color=col, alpha=0.55, lw=0)
            ax.scatter(i + off, max(v.mean(), 0.05), s=28, color=col, marker="_", lw=1.6,
                       label=name if i == 0 else None)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Unseen EER (%)")
    ax.set_yscale("log")
    ax.set_ylim(0.04, 50)
    ax.set_yticks([0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 40])
    ax.set_yticklabels(["0.05", "0.1", "0.5", "1", "2", "5", "10", "20", "40"])
    ax.minorticks_off()
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_partitions")


def fig_protocol():
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, 44)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    fc=fc, ec="0.35", lw=0.6))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.5, weight="bold")
        ax.text(x + w / 2, y + h - 5.6, "\n".join(lines), ha="center", va="top", fontsize=6.3, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.7, color="0.3"))

    box(0.5, 8, 22, 26, "Urdu corpus", ["17 speakers;", "bona fide, Tacotron, VITS", "", "speaker-disjoint split:",
                                         "train 11 / dev 2 / test 4"], "#eef3f8")
    box(26.5, 8, 21, 26, "Preprocessing", ["resample to 16 kHz", "trim silence", "RMS normalisation", "4 s window",
                                            "", "reduces rate, silence,", "level and length cues"], "#f4f4f4")
    box(51.5, 8, 20, 26, "Detectors", ["frozen XLS-R + MLP", "frozen Whisper + MLP", "LFCC-LCNN", "AASIST-L", "",
                                       "threshold set on the", "dev speakers only"], "#f4f4f4")
    box(76, 29, 23.5, 12, "Seen test", ["test speakers:", "bona fide, Tacotron, VITS"], "#eef3f8")
    box(76, 14.5, 23.5, 12, "Unseen TTS test", ["MMS-TTS, SeamlessM4T v2", "vs. test-speaker recordings"], "#fdf0e6")
    box(76, 0, 23.5, 12, "External test", ["IndicSynth: FreeVC24,", "XTTS-v2 vs. Kathbath"], "#fbe9ec")
    arrow(23.1, 21, 26.1, 21)
    arrow(48.1, 21, 51.1, 21)
    for y in (35, 20.5, 6):
        arrow(72.1, 21, 75.6, y)
    ax.text(36, 3.2, "controls: new text, text-matched, all-MP3, prompt-disjoint, band-limit,\n"
            "FLEURS and Kathbath genuine speech, Indic Parler-TTS, five speaker partitions",
            ha="center", va="center", fontsize=6.2, color="0.3")
    save(fig, "fig_protocol")


if __name__ == "__main__":
    fig_protocol()
    fig_det()
    fig_pergen()
    fig_partitions()
