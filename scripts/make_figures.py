"""Render every figure in figures/ from the aggregate tables in results/.

usage: python make_figures.py      (fig_progress.py draws the leaderboard chart)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
R, E, F = ROOT / "results", ROOT / "results" / "eda", ROOT / "figures"
ps.apply()
S = ps.SERIES


def hbar_labels(ax, bars, fmt, pad=0.01, inside=False):
    xmax = ax.get_xlim()[1]
    for b in bars:
        w = b.get_width()
        ax.text(w + xmax * pad, b.get_y() + b.get_height() / 2, fmt(w), va="center", fontsize=9, color=ps.INK)


# ---------------------------------------------------------------- EDA ----
def eda_hours():
    d = pd.read_csv(E / "hours_by_source.csv").iloc[::-1]
    col = [S[2] if s.startswith("Test") else (S[1] if "validation" in s else S[0]) for s in d.source]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.barh(d.source, d.hours, color=col, height=0.62)
    ax.set_xlim(0, d.hours.max() * 1.32)
    for b, (_, r) in zip(bars, d.iterrows()):
        spk = (f", {int(r.speakers)} speaker code" + ("s" if r.speakers > 1 else "")) if r.speakers == r.speakers else ""
        ax.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, f"{r.hours:.1f} h  ({int(r.clips):,} clips{spk})",
                va="center", fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Hours of audio")
    ax.set_title("~346 h of labelled audio, but only 106 h is checked by a linguist")
    ps.subtitle(ax, "Blue = training, orange = the organisers' unseen-voice validation set, green = test (no labels)")
    ps.save(fig, F / "eda_hours.png")


def eda_durations():
    d = pd.read_csv(E / "duration_hist.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    order = [("Reliable", S[0], "-"), ("Uncertain", S[1], "-"), ("Religious", S[2], "-"),
             ("Test general", ps.INK, (0, (4, 2))), ("Test religious", S[6], (0, (4, 2)))]
    for g, c, ls in order:
        x = d[d.group == g]
        ax.plot(x.bin_left_s + 0.25, x.share * 100, color=c, ls=ls, lw=2, label=g)
    for v in (5, 15):
        ax.axvline(v, color=ps.AXIS, lw=1)
    ax.text(15.2, ax.get_ylim()[1] * 0.92, "test clips are cut\nbetween 5 s and 15 s", fontsize=9, color=ps.INK2)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Clip length (seconds; clips over 30 s folded into the last bin)")
    ax.set_ylabel("% of clips per 0.5 s bin")
    ax.set_title("Uncertain clips run long; test is cut to 5–15 s")
    ps.subtitle(ax, "Median length: reliable 7.0 s, uncertain 10.2 s, religious 8.7 s, test general 7.4 s, test religious 9.2 s")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.8))
    ps.save(fig, F / "eda_durations.png")


def eda_speakers():
    d = pd.read_csv(E / "speaker_lorenz.csv")
    fig, ax = plt.subplots(figsize=(6.6, 5))
    for (src, c) in [("Reliable", S[0]), ("Uncertain", S[1])]:
        x = d[d.source == src]
        ax.plot(x.speaker_share * 100, x.hours_share * 100, color=c, label=f"{src} ({x.n_speakers.iloc[0]} speaker codes)")
    ax.plot([0, 100], [0, 100], color=ps.AXIS, lw=1, ls=(0, (4, 3)))
    ax.text(55, 47, "equal hours per speaker", rotation=37, color=ps.INK2, fontsize=9)
    x = d[d.source == "Reliable"]
    y10 = np.interp(0.10, x.speaker_share, x.hours_share)
    ax.annotate(f"top 10 % of reliable speakers\n= {y10*100:.0f} % of reliable hours", xy=(10, y10 * 100), xytext=(26, 58),
                fontsize=9, arrowprops=dict(arrowstyle="-", color=ps.AXIS))
    ax.set_xlabel("% of speakers (most-recorded first)")
    ax.set_ylabel("% of hours")
    ax.set_xlim(0, 100); ax.set_ylim(0, 101)
    ax.set_title("A few voices hold most of the hours")
    ps.subtitle(ax, "Cumulative share of audio by speaker (Lorenz curve)")
    ax.legend(loc="lower right")
    ps.save(fig, F / "eda_speakers.png")


def eda_tones():
    d = pd.read_csv(E / "tone_marks.csv")
    p = d.pivot(index="source", columns="tone", values="share").fillna(0)
    cats = [("unmarked", "#c2c2c2"), ("high (acute)", S[0]), ("rising (caron)", S[1]), ("low (grave)", S[2])]
    order = ["Reliable", "Religious", "Uncertain p1", "Uncertain p2", "Uncertain p3"][::-1]
    p = p.loc[order]
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    left = np.zeros(len(p))
    for cat, c in cats:
        v = p[cat].values * 100
        ax.barh(p.index, v, left=left, color=c, height=0.6, edgecolor="white", linewidth=2, label=cat)
        for i, (l, w) in enumerate(zip(left, v)):
            if w > 4:
                ax.text(l + w / 2, i, f"{w:.0f} %", ha="center", va="center", fontsize=9,
                        color=ps.INK if cat == "unmarked" else "white")
        left += v
    ax.set_xlim(0, 100)
    ax.grid(False)
    ax.set_xlabel("% of syllables (after the organisers' syllabifier)")
    ax.set_title("Half of all syllables carry no tone mark; low tone is almost never written")
    ps.subtitle(ax, "Tone mark on each syllable, by source. 'Unmarked vs high' is where most tone errors happen.")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ps.save(fig, F / "eda_tones.png")


def eda_coverage():
    d = pd.read_csv(E / "coverage.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for (u, c) in [("tonal syllable", S[0]), ("word", S[1])]:
        x = d[d.unit == u]
        ax.plot(x["rank"], x.token_share * 100, color=c, label=f"{u}s ({x.vocab.iloc[0]:,} distinct)")
        r99 = x["rank"][x.token_share >= 0.99].min()
        ax.scatter([r99], [99], color=c, s=40, zorder=3, edgecolor="white")
        ax.annotate(f"{r99:,} {u}s cover 99 %", xy=(r99, 99), xytext=((25, 92) if u != 'word' else (2500, 72)), ha="right" if u != "word" else "left",
                    fontsize=9, arrowprops=dict(arrowstyle="-", color=ps.AXIS))
    ax.set_xscale("log")
    ax.set_xlabel("Vocabulary size (most frequent first, log scale)")
    ax.set_ylabel("% of running tokens covered")
    ax.set_ylim(0, 102)
    ax.set_title("The syllable inventory is small and closed; words are not")
    ps.subtitle(ax, "Training transcripts. Why the LM works on characters/syllables, not words.")
    ax.legend(loc="lower right")
    ps.save(fig, F / "eda_coverage.png")


def eda_rate():
    d = pd.read_csv(E / "rate_nsyl_quantiles.csv")
    order = ["Reliable", "Uncertain p1", "Uncertain p2", "Uncertain p3", "Religious"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.3})
    for ax, m, lab, title in [(axes[0], "rate", "Syllables per second", "Speaking rate"),
                              (axes[1], "nsyl", "Syllables per clip", "Clip size")]:
        x = d[d.measure == m].set_index("set").loc[order]
        for i, (s, r) in enumerate(x.iterrows()):
            ax.plot([r.q05, r.q95], [i, i], color=S[0], lw=1.2)
            ax.barh(i, r.q75 - r.q25, left=r.q25, height=0.5, color=ps.BLUE_RAMP[1], edgecolor=S[0], lw=1.2)
            ax.plot([r.q50, r.q50], [i - 0.25, i + 0.25], color=ps.BLUE_RAMP[6], lw=2.5)
            ax.text(r.q95 * 1.02, i, f"median {r.q50:.1f}", fontsize=8.5, color=ps.INK2, va="center")
        ax.set_yticks(range(len(order)), order)
        ax.invert_yaxis()
        ax.set_xlim(right=ax.get_xlim()[1] * 1.12)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(lab)
        ax.set_title(title)
    ps.subtitle(axes[0], "Box = middle 50 %, whiskers = 5th–95th percentile")
    ps.save(fig, F / "eda_rate.png")


def eda_label_noise():
    d = pd.read_csv(E / "label_agreement_hist.csv")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for (s, c) in [("Uncertain p1", S[0]), ("Uncertain p2", S[1]), ("Uncertain p3", S[2])]:
        x = d[d.set == s]
        ax.step(x.bin_left, x.share * 100, where="post", color=c, label=s)
    ax.axvline(0.5, color=ps.BAD, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.52, ax.get_ylim()[1] * 0.85, "dropped above 0.5:\n3,099 clips (4.9 %, 8.0 h)\nwhose text does not\nmatch the audio",
            fontsize=9, color=ps.INK)
    ax.set_xlabel("Letter error of a strong model's transcript against the label (per clip)")
    ax.set_ylabel("% of clips")
    ax.set_title("Most uncertain clips are fine; a tail does not match its audio at all")
    ps.subtitle(ax, "Label check on the 198 h 'uncertain' tier, by recording protocol")
    ax.legend()
    ps.save(fig, F / "eda_label_noise.png")


def eda_fingerprint():
    d = pd.read_csv(E / "grid20_by_group.csv")
    names = {"reliable": "Reliable", "unc_p1": "Uncertain p1", "unc_p2": "Uncertain p2", "unc_p3": "Uncertain p3",
             "val_general": "Validation general", "test_gen": "Test general", "religious (train books)": "Religious (train books)",
             "val_religious": "Religious JDG (validation)", "test_rel": "Test religious"}
    d["name"] = d.family.map(names)
    d = d.set_index("name").loc[list(names.values())[::-1]].reset_index()
    col = [S[2] if "Test" in n else S[0] for n in d.name]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    bars = ax.barh(d.name, d.share_whole_20ms * 100, color=col, height=0.6)
    ax.set_xlim(0, 115)
    hbar_labels(ax, bars, lambda w: f"{w:.1f} %")
    ax.axvline(5, color=ps.INK2, lw=1, ls=(0, (4, 3)))
    ax.text(6, len(d) - 0.45, "chance = 5 %", fontsize=9, color=ps.INK2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of clips whose length is a whole number of 20 ms frames")
    ax.set_title("Two cutting tools left a fingerprint in clip lengths")
    ps.subtitle(ax, "General speech was cut on a 20 ms grid; Bible audio at millisecond precision. Test matches train by domain.")
    ps.save(fig, F / "eda_fingerprint.png")


# ------------------------------------------------------------- errors ----
ERR = [("seg_sub", "letter substitution", S[0]), ("insertion", "insertion", S[1]), ("deletion", "deletion", S[2]),
       ("tone_added", "tone mark added", S[3]), ("tone_dropped", "tone mark dropped", S[4]),
       ("tone_wrong", "wrong tone mark", S[6])]


def err_types():
    d = json.load(open(R / "errors" / "loss_budget_run39_search.json"))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    rows = [("General speech\n(7 unseen voices)", d["by_domain"]["val_general"]),
            ("Religious\n(unseen book)", d["by_domain"]["val_religious"])][::-1]
    for i, (name, r) in enumerate(rows):
        left = 0
        for k, lab, c in ERR:
            ax.barh(i, r[k], left=left, color=c, height=0.55, edgecolor="white", linewidth=2, label=lab if i == 0 else None)
            if r[k] > 0.004:
                ax.text(left + r[k] / 2, i, f"{r[k]:.3f}", ha="center", va="center", fontsize=8.5,
                        color=ps.INK if c in (S[3], S[4]) else "white")
            left += r[k]
        ax.text(left + 0.001, i, f"{left:.3f}  ({r['share_of_loss']*100:.0f} % of the loss)", va="center", fontsize=9)
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_xlim(0, 0.105)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Contribution to the score (additive points; total 0.0992)")
    ax.set_title("Where the points go: unseen voices, and letters more than tones")
    ps.subtitle(ax, "Final student (run 39) + LM on our search split. Tone errors are mostly a mark present vs absent.")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8.8)
    ps.save(fig, F / "err_types.png")


def err_voices():
    d = pd.read_csv(R / "errors" / "loss_by_voice_run39_search.csv")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(d))
    bottom = np.zeros(len(d))
    for k, lab, c in ERR:
        ax.bar(x, d[k], bottom=bottom, color=c, width=0.62, edgecolor="white", linewidth=1.5, label=lab)
        bottom += d[k].values
    for i, r in d.iterrows():
        ax.text(i, bottom[i] + 0.0006, f"{r.share_of_loss*100:.0f} %", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{s}\n{int(u)} clips" for s, u in zip(d.speaker, d.utts)])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Points of the general-speech score")
    ax.set_title("Three of seven unseen voices carry 83 % of the general-speech loss")
    ps.subtitle(ax, "Search split, final student + LM. Label = share of general loss. Tone error is flat across voices; letter error is not.")
    ax.legend(ncol=3, loc="upper right", fontsize=8.8)
    ps.save(fig, F / "err_voices.png")


def err_rate():
    d = pd.read_csv(R / "errors" / "rate_buckets_nov27_model.csv")
    d = d[(d.split == "val_general")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d.ins_per_syl, width=0.38, color=S[1], label="insertions per syllable")
    ax.bar(x + 0.2, d.del_per_syl, width=0.38, color=S[2], label="deletions per syllable")
    ax.set_xticks(x, [f"{r}\n({n} clips)" for r, n in zip(d.rate, d.n)])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Speaking rate (syllables per second)")
    ax.set_ylabel("Errors per reference syllable")
    ax.set_title("Slow speech gets words invented; fast speech gets words swallowed")
    ps.subtitle(ax, "Unseen general voices, 27 Nov model. Within one voice, the fastest third has 3.8x the deletions of the slowest.")
    ax.legend()
    ps.save(fig, F / "err_rate.png")


def err_tone_confusion():
    d = pd.read_csv(R / "errors" / "tone_confusion_run39_val_general.csv", index_col=0)
    d = d.drop(index="falling", columns="falling")
    rown = d.div(d.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(6.4, 5))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff"] + ps.BLUE_RAMP)
    ax.imshow(np.sqrt(rown.values), cmap=cmap, vmin=0, vmax=10)
    for i in range(len(d)):
        for j in range(len(d)):
            v = rown.values[i, j]
            ax.text(j, i, f"{v:.1f} %\n{int(d.values[i, j]):,}", ha="center", va="center", fontsize=9,
                    color="white" if v > 50 else ps.INK)
    ax.set_xticks(range(4), d.columns); ax.set_yticks(range(4), d.index)
    ax.set_xlabel("Model output"); ax.set_ylabel("Reference")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Tone confusions: present vs absent, not high vs low")
    ps.subtitle(ax, "Aligned syllables with the right letters, unseen voices. Row %.")
    ps.save(fig, F / "err_tone_confusion.png")


def err_nbest():
    d = pd.read_csv(R / "errors" / "nbest_oracle_nov27_model.csv")
    order = ["greedy", "lm_top1", "oracle_2best", "oracle_4best", "oracle_8best", "oracle_16best", "oracle_32best"]
    labels = ["greedy\nCTC", "LM\ntop-1", "best of\n2", "4", "8", "16", "32"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for split, c, name in [("val_general", S[0], "general (unseen voices)"), ("val_religious", S[2], "religious (unseen book)")]:
        x = d[d.split == split].set_index("decode").loc[order]
        ax.plot(range(len(order)), x.lb, color=c, marker="o", ms=7, mec="white", mew=1.5, label=name)
        ax.text(len(order) - 0.9, x.lb.iloc[-1], f"{x.lb.iloc[-1]:.3f}", va="center", fontsize=9, color=ps.INK)
        ax.text(1, x.lb.iloc[1] + 0.006, f"{x.lb.iloc[1]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(order)), labels)
    ax.set_xlim(-0.3, len(order) - 0.3)
    ax.set_ylim(0, 0.17)
    ax.set_ylabel("Score (lower is better)")
    ax.set_title("The right answer is often in the beam, but rarely ranked first")
    ps.subtitle(ax, "27 Nov model. Oracle = pick the best of the first N beams. The gap from LM top-1 to best-of-8 is what rescoring can win.")
    ax.legend(loc="upper right")
    ps.save(fig, F / "err_nbest.png")


# -------------------------------------------------------- techniques ----
def techniques():
    d = pd.read_csv(R / "techniques.csv")
    d = d[d.delta.abs() < 0.02].copy()  # the first two (LM, data) are an order of magnitude larger; quoted in text
    d = d.sort_values("delta")
    fig, ax = plt.subplots(figsize=(10.5, 7))
    col = [ps.GOOD if v < 0 else ps.BAD for v in d.delta]
    y = np.arange(len(d))
    ax.barh(y, d.delta * 1000, color=col, height=0.62)
    for i, (_, r) in enumerate(d.iterrows()):
        v = r.delta * 1000
        ax.text(v + (0.12 if v > 0 else -0.12), i, f"{r.delta:+.4f}  ({r.measured_on})", va="center",
                ha="left" if v > 0 else "right", fontsize=8.5, color=ps.INK2)
    ax.set_yticks(y, d.technique, fontsize=9)
    ax.axvline(0, color=ps.INK2, lw=1)
    ax.set_xlim(-7.5, 10.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Score change × 1000 (new − old; negative = better)")
    ax.set_title("What moved the score, and what didn't")
    ps.subtitle(ax, "Green = kept, red = dropped. Not shown: the char LM (−0.071) and using all labelled data (−0.058).")
    ps.save(fig, F / "techniques.png")


# ----------------------------------------------------------- compute ----
def gpu():
    st = pd.read_csv(R / "gpu_step_time.csv")
    co = pd.read_csv(R / "gpu_cost.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.55})
    y = np.arange(len(st))[::-1]
    bars = a1.barh(y, st.sec_per_step, color=[ps.BLUE_RAMP[2]] * 3 + [S[0]], height=0.6)
    a1.set_yticks(y, st.config, fontsize=9)
    a1.set_xlim(0, 2.1)
    hbar_labels(a1, bars, lambda w: f"{w:.2f} s")
    a1.grid(axis="y", visible=False)
    a1.set_xlabel("Seconds per training step (H100, w2v-BERT 2.0, 16 clips)")
    a1.set_title("bf16 + TF32 made training 5.7x faster")
    ps.subtitle(a1, "Same model, same card; only precision and memory settings change")
    bars = a2.bar(co.gpu, co.usd_per_1k_steps, color=[S[0], ps.BLUE_RAMP[2], ps.BLUE_RAMP[2]], width=0.55)
    for b, s in zip(bars, co.sec_per_step):
        a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"${b.get_height():.2f}\n{s:.2f} s/step",
                ha="center", fontsize=9)
    a2.set_ylim(0, 0.48)
    a2.grid(axis="x", visible=False)
    a2.set_ylabel("$ per 1,000 steps")
    a2.set_title("Same price per step; H100 is fastest")
    ps.subtitle(a2, "Pick the card by cost per step, not by % utilisation")
    ps.save(fig, F / "gpu_efficiency.png")


def cpu():
    q = pd.read_csv(R / "cpu_quantisation.csv")
    f = pd.read_csv(R / "frugality_checks.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"wspace": 0.7})
    for i, r in q.iterrows():
        mid = (r.acoustic_rtf_low + r.acoustic_rtf_high) / 2
        c = S[0] if "s8" in r.variant else (ps.NEUTRAL if "fp32" in r.variant else S[1])
        a1.errorbar(r.size_mb, mid, yerr=[[mid - r.acoustic_rtf_low], [r.acoustic_rtf_high - mid]], fmt="o", ms=9,
                    color=c, mec="white", mew=1.5, capsize=0, lw=2)
        extra = "" if pd.isna(r.score_delta_vs_u8) else f"\nscore {r.score_delta_vs_u8:+.4f} vs u8"
        a1.annotate(r.variant + extra, xy=(r.size_mb, mid), xytext=(-8, 4) if "fp32" in r.variant else (8, 4),
                    ha="right" if "fp32" in r.variant else "left", textcoords="offset points", fontsize=8.5,
                    bbox=dict(fc="white", ec="none", pad=1.5))
    a1.axvline(1000, color=ps.BAD, lw=1, ls=(0, (4, 3)))
    a1.text(1010, 0.42, "1,000 MB limit\n(whole system)", fontsize=8.5, color=ps.INK2)
    a1.set_xscale("log")
    a1.set_xticks([300, 500, 1000, 2500], ["300", "500", "1,000", "2,500"])
    a1.minorticks_off()
    a1.set_xlim(250, 6000)
    a1.set_ylim(0.4, 1.0)
    a1.set_xlabel("Acoustic model size on disk (MB, log scale)")
    a1.set_ylabel("Real-time factor, 1 AVX2 core")
    a1.set_title("int8 s8 won; 4-bit saves disk, not time")
    ps.subtitle(a1, "Acoustic model only (w2v-BERT 2.0, 600M params)")

    y = np.arange(len(f))[::-1]
    col = [ps.GOOD if r == "pass" else ps.BAD for r in f.result]
    a2.barh(y, f.rtf, color=col, height=0.6)
    for yi, (_, r) in zip(y, f.iterrows()):
        a2.text(0.03, yi, f"RTF {r.rtf:.3f} · {r.size_mb:.0f} MB · {r.peak_ram_gb:.2f} GB", va="center", fontsize=8.5,
                color="white")
    a2.axvline(1.0, color=ps.BAD, lw=1.2, ls=(0, (4, 3)))
    a2.text(1.02, y.max() + 0.45, "RTF limit 1.0", fontsize=8.5, color=ps.BAD, va="center")
    a2.set_ylim(-0.6, y.max() + 0.8)
    a2.set_yticks(y, f.system, fontsize=8.8)
    a2.set_xlim(0, 1.3)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("Real-time factor, whole system incl. loading")
    a2.set_title("Every shipped system had to pass this gate")
    ps.subtitle(a2, "Limits: RTF ≤ 1.0 on one core, ≤ 1,000 MB, ≤ 2 GB RAM, no network")
    ps.save(fig, F / "cpu_frugality.png")


def spend():
    d = pd.read_csv(R / "compute_runs.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    col = [S[2] if p == "Kaggle" else S[0] for p in d.platform]
    bars = ax.barh(d.run, d.usd, color=col, height=0.6)
    for b, (_, r) in zip(bars, d.iterrows()):
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"${r.usd:g}  ·  {r.what}", va="center", fontsize=8.5)
    ax.set_xlim(0, 115)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("US dollars")
    ax.set_title("The biggest GPU bills: one full run ≈ $16–23 on an H100")
    ps.subtitle(ax, "Logged Modal spend 22 Nov – 9 Dec ≈ $515 (likely up to ~$650). Green = free Kaggle T4s.")
    ps.save(fig, F / "compute_spend.png")


if __name__ == "__main__":
    for fn in [eda_hours, eda_durations, eda_speakers, eda_tones, eda_coverage, eda_rate, eda_label_noise, eda_fingerprint,
               err_types, err_voices, err_rate, err_tone_confusion, err_nbest, techniques, gpu, cpu, spend]:
        fn()
        print("ok", fn.__name__)
