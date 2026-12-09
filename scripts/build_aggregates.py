"""Build the aggregate tables behind every EDA figure.

Runs only next to the (confidential) competition data, which is not in this
repo. It writes counts, hours, shares and histograms - never a transcript, an
audio path, a clip id or a speaker id - into results/eda/.

usage: python build_aggregates.py <competition_repo_root>
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / "results" / "eda"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC / "data"))
import syllabify as syl  # the organisers' syllabifier (not redistributed here)

rel = pd.read_csv(SRC / "data/Train_reliable.csv")
unc = pd.read_csv(SRC / "data/Train_uncertain.csv")
bib = pd.read_csv(SRC / "data/Train_religious.csv")
idx = pd.read_csv(SRC / "research/weirdness_hunt_01/audio_hash_index.csv.gz")
flags = pd.read_csv(SRC / "research/data_cleaning_01/clip_flags.csv.gz")

# 1. hours, clips and speakers per source ---------------------------------
rows = []
def add(name, d, spk=True):
    rows.append({"source": name, "clips": len(d), "hours": d["duration"].sum() / 3600,
                 "speakers": d["speaker_id"].nunique() if spk else np.nan})
add("Reliable (train)", rel[rel.recommended_validation == 0])
add("Reliable (validation voices)", rel[rel.recommended_validation == 1])
for p in ["p1", "p2", "p3"]:
    add(f"Uncertain {p}", unc[unc.protocol == p])
add("Religious (1 reader)", bib)
for g, name in [("test_gen", "Test general"), ("test_rel", "Test religious")]:
    t = idx[idx.grp == g]
    rows.append({"source": name, "clips": len(t), "hours": (t["n"] / 16000).sum() / 3600, "speakers": np.nan})
pd.DataFrame(rows).round(3).to_csv(OUT / "hours_by_source.csv", index=False)

# 2. clip-length histograms ----------------------------------------------
bins = np.arange(0, 30.5, 0.5)
groups = {"Reliable": rel.duration, "Uncertain": unc.duration, "Religious": bib.duration,
          "Test general": idx.loc[idx.grp == "test_gen", "n"] / 16000,
          "Test religious": idx.loc[idx.grp == "test_rel", "n"] / 16000}
hist = []
for g, d in groups.items():
    c, _ = np.histogram(d.clip(upper=29.99), bins=bins)
    for left, n in zip(bins[:-1], c):
        hist.append({"group": g, "bin_left_s": left, "clips": int(n), "share": n / len(d)})
pd.DataFrame(hist).round(5).to_csv(OUT / "duration_hist.csv", index=False)
q = pd.DataFrame({g: d.quantile([0.01, 0.5, 0.99]).values for g, d in groups.items()}, index=["p01", "median", "p99"]).T
q["max"] = [d.max() for d in groups.values()]
q.round(2).to_csv(OUT / "duration_quantiles.csv")

# 3. speaker concentration (Lorenz curve; no ids) -------------------------
lor = []
for name, d in [("Reliable", rel), ("Uncertain", unc)]:
    h = np.sort(d.groupby("speaker_id")["duration"].sum().values)[::-1]
    cum = np.concatenate([[0], np.cumsum(h) / h.sum()])
    spk = np.arange(len(cum)) / len(h)
    pts = np.unique(np.clip(np.round(np.linspace(0, len(h), 101)).astype(int), 0, len(h)))
    for i in pts:
        lor.append({"source": name, "speaker_share": spk[i], "hours_share": cum[i], "n_speakers": len(h)})
pd.DataFrame(lor).round(4).to_csv(OUT / "speaker_lorenz.csv", index=False)

# 4. Bible books ----------------------------------------------------------
b = bib.groupby("book").agg(hours=("duration", lambda s: s.sum() / 3600), chapters=("chapter", "nunique"),
                            clips=("duration", "size")).reset_index()
b["role"] = np.where(b.book == "JDG", "held out (validation)", "train")
b.sort_values("hours", ascending=False).round(3).to_csv(OUT / "bible_books.csv", index=False)

# 5. tone marks per syllable + 6. syllable / word coverage ----------------
TONE_NAME = {"": "unmarked", "1": "high (acute)", "2": "low (grave)", "3": "rising (caron)"}
tone_rows, syl_count, word_count = [], Counter(), Counter()
srcs = [("Reliable", rel)] + [(f"Uncertain {p}", unc[unc.protocol == p]) for p in ["p1", "p2", "p3"]] + [("Religious", bib)]
for name, d in srcs:
    c = Counter()
    for t in d.transcription.fillna(""):
        s = syl.syllabify(t).split()
        syl_count.update(s)
        word_count.update(syl.tonal_target(t).split())
        for x in s:
            dig = "".join(ch for ch in x if ch.isdigit())
            c[TONE_NAME.get(dig, "other")] += 1
    tot = sum(c.values())
    for k, v in c.items():
        tone_rows.append({"source": name, "tone": k, "syllables": v, "share": v / tot})
pd.DataFrame(tone_rows).round(5).to_csv(OUT / "tone_marks.csv", index=False)

cov = []
for unit, cnt in [("tonal syllable", syl_count), ("word", word_count)]:
    f = np.sort(np.array(list(cnt.values())))[::-1]
    cum = np.cumsum(f) / f.sum()
    ranks = np.unique(np.round(np.logspace(0, np.log10(len(f)), 200)).astype(int))
    for r in ranks:
        cov.append({"unit": unit, "rank": int(r), "token_share": cum[r - 1], "vocab": len(f)})
pd.DataFrame(cov).round(5).to_csv(OUT / "coverage.csv", index=False)

# 7. speaking rate and syllables per clip ---------------------------------
SET = {"reliable": "Reliable", "unc_p1": "Uncertain p1", "unc_p2": "Uncertain p2", "unc_p3": "Uncertain p3",
       "religious": "Religious"}
r = []
for s, d in flags.groupby("set"):
    for col in ["rate", "nsyl"]:
        qs = d[col].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        r.append({"set": SET[s], "measure": col, **{f"q{int(k*100):02d}": v for k, v in qs.items()}})
pd.DataFrame(r).round(3).to_csv(OUT / "rate_nsyl_quantiles.csv", index=False)

# 8. label-agreement (model vs label segment error) ------------------------
eb = np.arange(0, 1.05, 0.05)
e = []
for s, d in flags.groupby("set"):
    c, _ = np.histogram(d["err_seg"].dropna().clip(upper=1.0 - 1e-9), bins=eb)
    for left, n in zip(eb[:-1], c):
        e.append({"set": SET[s], "bin_left": round(left, 2), "share": n / c.sum()})
pd.DataFrame(e).round(5).to_csv(OUT / "label_agreement_hist.csv", index=False)

# 9. segmentation fingerprint ---------------------------------------------
idx["family"] = idx.grp.str.replace(r"religious_.*", "religious (train books)", regex=True)
idx.groupby("family")["grid20"].mean().round(4).rename("share_whole_20ms").to_csv(OUT / "grid20_by_group.csv")
print("wrote", sorted(p.name for p in OUT.iterdir()))
