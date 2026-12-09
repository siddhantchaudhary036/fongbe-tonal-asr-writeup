"""Research-level figures: attribution, measurement validity, training curves,
the CPU frontier, error headroom and the experiment log.

Reads only the aggregate tables in ../results and writes PNGs to ../figures.
Run from this folder:  python make_research_figures.py
"""
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

import plotstyle as ps

ps.apply()
ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN, VIOLET, RED = ps.SERIES


def attribution():
    """Champion lineage: each step's gain on a log scale."""
    df = pd.read_csv(RES / "champion_lineage.csv").dropna(subset=["change"]).reset_index(drop=True)
    gain = -df["change"].to_numpy()
    total = gain.sum()
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(df))[::-1]
    colors = [BLUE if g >= 0.01 else ps.BLUE_RAMP[2] for g in gain]
    ax.barh(y, gain, color=colors, height=0.62)
    for yi, g, s in zip(y, gain, df["public_score"]):
        ax.text(g * 1.12, yi, f"−{g:.4f}  ({g / total:.1%})", va="center", fontsize=9.5, color=ps.INK)
        ax.text(1.03, yi, f"{s:.4f}", va="center", ha="left", fontsize=9.5, color=ps.INK2,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y, [f"{st}  {w}" for st, w in zip(df["step"], df["what"])])
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 0.4)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Public-score gain of the step (log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Where the 0.140 went: every step of the best system, in order")
    ps.subtitle(ax, f"0.2109 → 0.0711 on the public board. The first two steps are {gain[:2].sum() / total:.0%} "
                    f"of the total; the other eight, {gain[2:].sum() / total:.0%}. Right column: public score after the step.")
    ax.text(1.03, len(df) - 0.45, "score", ha="left", va="bottom", fontsize=9, color=ps.INK2,
            transform=ax.get_yaxis_transform())
    ps.save(fig, FIG / "attribution.png")


def measurement():
    """Seed noise and how well cheap estimates predicted the real change."""
    seeds = pd.read_csv(RES / "reseed_noise.csv")
    est = pd.read_csv(RES / "estimate_vs_actual.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.35]})

    x = np.arange(len(seeds))
    a.scatter(x, seeds["search_score"], s=90, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
    for xi, s, lab in zip(x, seeds["search_score"], seeds["seed"]):
        a.text(xi, s + 0.0007, f"{s:.4f}", ha="center", fontsize=9.5)
    a.set_xticks(x, ["original seed", "seed 2027", "seed 2028"])
    a.set_xlim(-0.6, 2.6)
    a.set_ylim(0.190, 0.2045)
    a.set_ylabel("Search score (lower is better)")
    a.annotate("", xy=(1, 0.2002), xytext=(0, 0.1943),
               arrowprops=dict(arrowstyle="<->", color=RED, lw=1.4, shrinkA=8, shrinkB=8))
    a.text(1.5, 0.1972, "seed 2027 vs original: +0.0059\npaired-bootstrap CI\n[+0.0013, +0.0098]\n'significant'", ha="center",
           fontsize=9, color=RED)
    a.set_title("A) The same recipe, three seeds")
    ps.subtitle(a, "Nothing changed but the seed, yet a clip-level bootstrap called it real")
    a.grid(axis="x", visible=False)

    m = {"pilot_to_full": (ORANGE, "10 % / 50 % pilot → full-data run"),
         "slice_to_public": (BLUE, "validation slices → public board")}
    lim = (0.1, 13)
    b.fill_between(lim, [lim[0] / 2, lim[1] / 2], [lim[0] * 2, lim[1] * 2], color=ps.GRID, alpha=0.6, lw=0,
                   label="within 2× of the estimate")
    b.plot(lim, lim, color=ps.NEUTRAL, lw=1, ls="--")
    offsets = {"bundle of five pilot wins (model A)": (-8, -10), "50 fps encoder": (-10, 8),
               "0.2 s leading silence pad": (8, -2), "noisy student (run 39)": (-8, 8),
               "omniASR rescorer": (8, -3), "split letter/tone picker": (-10, 6),
               "16 candidates": (8, -4), "second pass": (8, -6), "model soup (full system)": (8, 6)}
    for k, (c, lab) in m.items():
        s = est[est["kind"] == k]
        b.scatter(-s["estimate"] * 1000, -s["actual"] * 1000, s=70, color=c, edgecolor="white", linewidth=1.5,
                  zorder=3, label=lab)
        for _, r in s.iterrows():
            dx, dy = offsets.get(r["change"], (6, 0))
            b.annotate(r["change"], (-r["estimate"] * 1000, -r["actual"] * 1000), textcoords="offset points",
                       xytext=(dx, dy), fontsize=8.5, color=ps.INK2, ha="left" if dx > 0 else "right")
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlim(*lim); b.set_ylim(*lim)
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for ax in (b.xaxis, b.yaxis):
        ax.set_major_formatter(fmt); ax.set_minor_formatter(NullFormatter())
    b.set_xlabel("Estimated gain × 1000 (cheap measurement)")
    b.set_ylabel("Measured gain × 1000 (what we ship on)")
    b.set_title("B) Did the cheap estimate predict the real gain?")
    ps.subtitle(b, "Slices got the sign right 6/6 (size off by up to 3.6×); pilots overstated by up to 40×")
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=4)
    ps.save(fig, FIG / "measurement.png")


def training_curves():
    df = pd.read_csv(RES / "training_curves.csv")
    ev = df[df["kind"] == "eval"]
    runs = [("run37_no_teacher", ORANGE, "run 37: annotator labels"),
            ("run39_noisy_student", BLUE, "run 39: + ensemble-teacher labels")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for r, c, lab in runs:
        s = ev[ev["run"] == r]
        a.plot(s["step"] / 1000, s["cer_tonal"] * 100, color=c, label=lab, marker="o", ms=4)
    a.set_xlabel("Training step (thousands)")
    a.set_ylabel("Held-out character error, tones included (%)")
    a.set_ylim(3.5, 10.5)
    a.set_title("A) Held-out error during training")
    ps.subtitle(a, "300 held-out clips scored every 2k steps; run 39 = run 37's recipe + teacher labels and input noise")
    a.legend(loc="upper right")

    last = ev.sort_values("step").groupby("run").tail(1).set_index("run")
    names = ["run 37", "run 39"]
    letters = [last.loc[r, "cer_toneless"] * 100 for r, _, _ in runs]
    tones = [(last.loc[r, "cer_tonal"] - last.loc[r, "cer_toneless"]) * 100 for r, _, _ in runs]
    x = np.arange(2)
    b.bar(x, letters, width=0.55, color=ps.BLUE_RAMP[4], label="letters (error with tones removed)")
    b.bar(x, tones, bottom=letters, width=0.55, color=ps.BLUE_RAMP[1], label="added by tone marks",
          edgecolor="white", linewidth=2)
    for xi, l, t in zip(x, letters, tones):
        b.text(xi, l / 2, f"{l:.2f}", ha="center", va="center", color="white", fontsize=10)
        b.text(xi, l + t + 0.12, f"{l + t:.2f} %", ha="center", fontsize=10)
        b.text(xi + 0.31, l + t / 2, f"+{t:.2f}", va="center", fontsize=9, color=ps.INK2)
    b.set_xticks(x, names)
    b.set_ylim(0, 6.2)
    b.set_ylabel("Held-out character error at the last checkpoint (%)")
    b.set_title("B) Both parts fell")
    ps.subtitle(b, f"letters −{(letters[0] - letters[1]) / letters[0]:.0%}, tone part −{(tones[0] - tones[1]) / tones[0]:.0%}")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    b.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=4)
    ps.save(fig, FIG / "training_curves.png")


def cpu_frontier():
    df = pd.read_csv(RES / "cpu_frontier.csv")
    ok = df["result"].eq("pass")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})

    z = df[df["public_score"] < 0.09]
    zok = z["result"].eq("pass")
    a.axvspan(1.0, 1.25, color="#fbe3e3", lw=0)
    a.axvline(1.0, color=RED, lw=1.2)
    a.scatter(z.loc[zok, "rtf"], z.loc[zok, "public_score"], s=85, color=BLUE, edgecolor="white", lw=1.5, zorder=3,
              label="passed the official check")
    a.scatter(z.loc[~zok, "rtf"], z.loc[~zok, "public_score"], s=85, marker="D", color=ORANGE, edgecolor="white",
              lw=1.5, zorder=3, label="failed a limit")
    lab = {"#3": ("#3 int8 + LM, all labelled data", (10, 0)), "#5": ("#5 + Whisper-small rescorer", (-10, 0)),
           "#15": ("#15 noisy student + Whisper", (10, 4)), "#17": ("#17 split letter/tone picker", (10, -6)),
           "#20": ("#20 + second pass, cut 0.2 (shipped)", (-10, -16)),
           "#19": ("#19 second pass, cut 0.8", (12, -16))}
    for _, r in z.iterrows():
        t, (dx, dy) = lab[r["submission"]]
        a.annotate(t, (r["rtf"], r["public_score"]), textcoords="offset points", xytext=(dx, dy), fontsize=9,
                   color=ps.INK2, ha="left" if dx > 0 else "right", va="center")
    a.set_xlim(0.55, 1.25)
    a.set_ylim(0.069, 0.0845)
    a.text(1.01, 0.0838, "over the RTF limit", color=RED, fontsize=9, va="top")
    a.set_xlabel("Real-time factor on one CPU thread (model loading included)")
    a.set_ylabel("Public score (lower is better)")
    a.set_title("A) Accuracy against speed")
    ps.subtitle(a, "Official one-core measurements. The better second pass (#19) cost 0.20 RTF and broke the limit")
    a.legend(loc="lower left")

    b.axvspan(1000, 2600, color="#fbe3e3", lw=0)
    b.axvline(1000, color=RED, lw=1.2)
    b.scatter(df.loc[ok, "size_mb"], df.loc[ok, "public_score"], s=85, color=BLUE, edgecolor="white", lw=1.5,
              zorder=3)
    b.scatter(df.loc[~ok, "size_mb"], df.loc[~ok, "public_score"], s=85, marker="D", color=ORANGE,
              edgecolor="white", lw=1.5, zorder=3)
    b.annotate("#1 fp32 starter recipe\n2,423 MB", (2423, 0.2109), textcoords="offset points", xytext=(-10, -18),
               ha="right", fontsize=9, color=ps.INK2)
    b.annotate("#2 first int8 + LM\n669 MB", (668.8, 0.140), textcoords="offset points", xytext=(10, 0),
               va="center", fontsize=9, color=ps.INK2)
    b.annotate("final systems\n849–901 MB", (845, 0.0735), xytext=(760, 0.095), fontsize=9, color=ps.INK2,
               ha="center",
               arrowprops=dict(arrowstyle="-", color=ps.NEUTRAL, lw=0.8))
    b.text(1030, 0.235, "over the size limit", color=RED, fontsize=9, va="top")
    b.set_yscale("log")
    b.set_ylim(0.066, 0.25)
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    b.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:.2f}" if round(v, 2) in (0.07, 0.15, 0.2) else ""))
    b.set_xlim(500, 2600)
    b.set_xlabel("Size on disk, MB (weights + LM + rescorer)")
    b.set_ylabel("Public score (log scale)")
    b.set_title("B) Accuracy against size")
    ps.subtitle(b, "Real int8 cut the model 3.6x; the rescorer fit in the 1 GB that was left")
    fig.tight_layout(w_pad=4)
    ps.save(fig, FIG / "cpu_frontier.png")


def headroom():
    lb = json.load(open(RES / "errors" / "loss_budget_run39_search.json"))
    base = lb["search_lb_sqrtw"]
    w = lb["what_if_removed"]
    rows = [("tone marks added where none belong", w["tone_added"]["lb"]),
            ("tone marks dropped", w["tone_dropped"]["lb"]),
            ("deleted syllables", w["deletions"]["lb"]),
            ("inserted syllables", w["insertions"]["lb"]),
            ("substituted letters", w["seg_sub"]["lb"]),
            ("every tone error", w["all_tone_errors"]["lb"]),
            ("every letter error (sub + del + ins)", w["all_segmental(sub+del+ins)"]["lb"])]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    y = np.arange(len(rows))[::-1]
    ax.axvspan(0.025, 0.045, color=ps.GRID, lw=0)
    ax.text(0.035, len(rows) - 0.35, "estimated\nlabel-noise floor", ha="center", va="bottom", fontsize=9,
            color=ps.INK2)
    for yi, (name, v) in zip(y, rows):
        ax.plot([v, base], [yi, yi], color=ps.BLUE_RAMP[1], lw=3, solid_capstyle="round", zorder=2)
        ax.scatter([v], [yi], s=70, color=BLUE, zorder=3, edgecolor="white", lw=1.5)
        ax.text(v - 0.0015, yi, f"{v:.3f}  (−{base - v:.3f})", ha="right", va="center", fontsize=9.5)
    ax.axvline(base, color=ps.INK, lw=1.2)
    ax.text(base + 0.001, len(rows) - 0.35, f"run 39 today\n{base:.3f}", fontsize=9, va="bottom")
    ax.set_yticks(y, ["Fix " + r[0] for r in rows])
    ax.set_xlim(0.0, 0.106)
    ax.set_ylim(-0.6, len(rows) + 0.3)
    ax.set_xlabel("Search score if that error class were fixed perfectly (lower is better)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Headroom: what each class of error is worth")
    ps.subtitle(ax, "Run 39 with the LM decoder, on held-out voices and an unseen Bible book (1,811 clips)")
    ps.save(fig, FIG / "headroom.png")


def research_log():
    d = pd.read_csv(RES / "research_log_daily.csv", parse_dates=["date"])
    sub = pd.read_csv(RES / "submissions.csv", parse_dates=["date"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.3, 1]})
    bottom = np.zeros(len(d))
    for col, c, lab in [("keep", GREEN, "kept (adopted)"), ("drop", RED, "dropped (death certificate)"),
                        ("diagnostic", ps.BLUE_RAMP[1], "diagnostic / measurement")]:
        a.bar(d["date"], d[col], bottom=bottom, color=c, width=0.75, label=lab, edgecolor="white", linewidth=1)
        bottom += d[col].to_numpy()
    a.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    a.set_ylabel("Log entries per day")
    k, dr, dg = d["keep"].sum(), d["drop"].sum(), d["diagnostic"].sum()
    a.set_title(f"A) {k + dr + dg} logged experiments and measurements")
    ps.subtitle(a, f"{k} kept, {dr} dropped: {k / (k + dr):.0%} of decided ideas survived")
    a.legend(loc="upper left")
    a.grid(axis="x", visible=False)

    valid = sub[sub["status"] == "within-budget"].sort_values("date")
    best = valid.groupby("date")["public_score"].min().cummin()
    spend = d.set_index("date")["logged_usd"].cumsum()
    days = pd.date_range("2026-11-23", "2026-12-09")
    best = best.reindex(days).ffill()
    spend = spend.reindex(days).ffill().fillna(0)
    b.step(spend.values, best.values, where="post", color=BLUE)
    b.scatter(spend.values, best.values, s=18, color=BLUE, zorder=3)
    notes = {"2026-11-27": "all data + recipe", "2026-11-30": "Whisper rescorer",
             "2026-12-02": "50 fps", "2026-12-03": "noisy student", "2026-12-09": "soup"}
    for dt, t in notes.items():
        ts = pd.Timestamp(dt)
        b.annotate(t, (spend[ts], best[ts]), textcoords="offset points", xytext=(6, 6), fontsize=8.5,
                   color=ps.INK2)
    b.set_yscale("log")
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    b.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:.2f}" if round(v, 2) in (0.07, 0.09) else ""))
    b.set_xlabel("Cumulative GPU spend in the log's cost fields (USD)")
    b.set_ylabel("Best compliant public score (log)")
    b.set_title("B) Score bought per dollar")
    s27 = spend[pd.Timestamp("2026-11-27")]
    ps.subtitle(b, f"Free Kaggle GPUs not counted. The first ${s27:.0f} bought 0.211 → 0.083; the next ${spend.iloc[-1] - s27:.0f}, 0.083 → 0.071")
    fig.tight_layout(w_pad=4)
    ps.save(fig, FIG / "research_log.png")


if __name__ == "__main__":
    for f in (attribution, measurement, training_curves, cpu_frontier, headroom, research_log):
        f()
        print("wrote", f.__name__)
