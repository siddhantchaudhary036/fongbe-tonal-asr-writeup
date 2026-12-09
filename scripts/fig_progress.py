"""Figure: public leaderboard score of every submission, with the running best.
Left: the whole journey. Right: zoom on the last 13 days, where the gains got small."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import plotstyle as ps

ROOT = Path(__file__).resolve().parents[1]
ps.apply()
df = pd.read_csv(ROOT / "results" / "submissions.csv", parse_dates=["date"])
df["x"] = df["date"] + pd.to_timedelta(df.groupby("date").cumcount() * 3, unit="h")
ok = df["status"] == "within-budget"
df["best"] = df["public_score"].where(ok).cummin().ffill()
LEADER = 0.059944


def draw(ax, d, labels, legend=False):
    ax.step(d["x"], d["best"], where="post", color=ps.SERIES[0], lw=2.2, label="Best within the CPU budget", zorder=2)
    m = d.status == "within-budget"
    ax.scatter(d.loc[m, "x"], d.loc[m, "public_score"], s=40, color=ps.SERIES[0], edgecolor="white", lw=1.4, zorder=3,
               label="Submission within the CPU budget")
    m = d.status == "over-budget"
    ax.scatter(d.loc[m, "x"], d.loc[m, "public_score"], s=46, marker="D", color=ps.SERIES[1], edgecolor="white", lw=1.4,
               zorder=3, label="Over the CPU budget (A/B only)")
    m = d.status == "ruled-out"
    ax.scatter(d.loc[m, "x"], d.loc[m, "public_score"], s=60, marker="X", color=ps.SERIES[6], edgecolor="white", lw=1,
               zorder=3, label="Trained on test audio (later ruled out)")
    ax.axhline(LEADER, color=ps.NEUTRAL, lw=1, ls=(0, (4, 3)), zorder=1)
    for n, (text, dx, dy, ha) in labels.items():
        r = d[d.n == n].iloc[0]
        ax.annotate(text, xy=(r.x, r.public_score), xytext=(r.x + pd.Timedelta(hours=dx), r.public_score + dy), ha=ha,
                    fontsize=9, color=ps.INK, arrowprops=dict(arrowstyle="-", color=ps.AXIS, lw=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    if legend:
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.06))


fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.18})

draw(a1, df, {1: ("fp32 w2v-BERT 2.0\nfine-tune", 14, -0.004, "left"),
              2: ("int8 + character LM\n(fits the CPU budget)", 14, 0.008, "left"),
              3: ("longer training,\nbetter recipe", 18, 0.03, "left")})
a1.set_yscale("log")
a1.set_ylim(0.055, 0.25)
a1.set_yticks([0.06, 0.08, 0.1, 0.15, 0.2])
a1.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))
a1.minorticks_off()
a1.xaxis.set_major_locator(mdates.DayLocator(interval=4))
a1.text(df.x.iloc[-1], LEADER * 0.965, "leaderboard #1, 5 Dec: 0.0599", ha="right", va="top", color=ps.INK2, fontsize=9)
a1.set_ylabel("Public score, log scale (lower is better)")
a1.set_title("0.211 → 0.071 in 17 days")
ps.subtitle(a1, "Every public submission, 23 Nov – 9 Dec 2026")

z = df[df.date >= "2026-11-27"]
draw(a2, z, {5: ("+ Whisper-small\nN-best rescorer", -10, 0.0024, "center"),
             9: ("50 fps encoder", 4, 0.0035, "center"),
             10: ("test-audio pseudo-labels\n(ruled out 4 Dec)", -36, -0.0048, "center"),
             15: ("noisy student: teacher\nlabels on uncertain clips", 6, 0.0052, "left"),
             18: ("split letter/tone\npicker, 16 candidates", -10, -0.0034, "center"),
             22: ("5 changes in one run:\n+0.0018 worse", 10, 0.0022, "center"),
             23: ("soup of 3 students\n0.07107", -20, 0.0032, "center")}, legend=True)
a2.set_ylim(0.0585, 0.0865)
a2.text(z.x.iloc[-1], LEADER + 0.0004, "leaderboard #1, 5 Dec: 0.0599", ha="right", color=ps.INK2, fontsize=9)
a2.set_title("Zoom: the last 13 days")
ps.subtitle(a2, "Each step down is one idea that held up on the public board")
ps.save(fig, ROOT / "figures" / "lb_progress.png")
print("ok")
