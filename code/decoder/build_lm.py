"""Build n-gram LMs over ALLOWED training text only, and measure held-out perplexity on the frozen val text.

Allowed LM text (conventions §5; frozen split in shared/data.py):
    rel = Train_reliable, split == train      (recommended_validation==1 voices excluded: they are val_general)
    bib = Train_religious, split == train     (book JDG excluded: it is val_religious)
    unc = Train_uncertain (all train)         (optional; tones uncertain)
Val/test text is NEVER used for training; val text is only used to MEASURE perplexity.

    python work/c-decoding/build_lm.py --unit syl --order 5 --sources rel,bib,unc --cutoffs 1,1,2,2,2 --out out/lm/syl5.npz
    python work/c-decoding/build_lm.py --check          # fonsyl == organisers' syllabify on all training text
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(HERE))
from data import DATA, load_all  # noqa: E402

sys.path.insert(0, str(DATA))
from normalize import tonal_target  # noqa: E402  (organisers' normalize.py; training-time only)

from fonsyl import text_syllables, word_syllables  # noqa: E402
from kn_lm import perplexity, train_kn  # noqa: E402

SOURCES = {"rel": "reliable", "bib": "religious", "unc": "uncertain"}


def corpus(df, sources: list[str], split: str = "train") -> list[str]:
    srcs = {SOURCES[s] for s in sources}
    d = df[(df.split == split) & (df.source.isin(srcs))]
    return [tonal_target(t) for t in d.transcription.tolist()]


def to_units(texts: list[str], unit: str) -> list[list[str]]:
    if unit == "syl":
        return [text_syllables(t) for t in texts]
    if unit == "char":
        return [list(t.replace(" ", "|")) for t in texts]
    raise ValueError(unit)


def check(df) -> None:
    from syllabify import syllabify
    texts = df[df.source.isin(["reliable", "religious", "uncertain"])].transcription.tolist()
    bad = 0
    for t in texts:
        if text_syllables(tonal_target(t)) != syllabify(t).split():
            bad += 1
    print(f"fonsyl vs syllabify: {bad} mismatches / {len(texts)} sentences")
    # incremental property used by the decoder: all syllables of a word prefix except the last are final
    words = {w for t in texts for w in tonal_target(t).split()}
    viol = 0
    for w in words:
        full = word_syllables(w)
        for k in range(1, len(w)):
            s = word_syllables(w[:k])[:-1]
            if full[: len(s)] != s:
                viol += 1
    print(f"prefix-stability violations: {viol} over {len(words)} distinct words")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", default="syl", choices=["syl", "char"])
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--sources", default="rel,bib,unc")
    ap.add_argument("--cutoffs", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    df = load_all()
    if a.check:
        check(df)
        return
    t0 = time.time()
    train = to_units(corpus(df, a.sources.split(",")), a.unit)
    cut = tuple(int(x) for x in a.cutoffs.split(",")) if a.cutoffs else None
    lm = train_kn(train, a.order, cut)
    t_train = time.time() - t0
    res = {"unit": a.unit, "order": a.order, "sources": a.sources, "cutoffs": a.cutoffs,
           "train_sents": len(train), "train_tokens": sum(map(len, train)), "vocab": lm.V,
           "ngrams": lm.num_ngrams(), "train_s": round(t_train, 1)}
    for split, srcs in (("val_general", ["rel"]), ("val_religious", ["bib"])):
        res[split] = perplexity(lm, to_units(corpus(df, srcs, split), a.unit))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        lm.save(a.out)
        res["file"] = a.out
        res["bytes"] = os.path.getsize(a.out)
    print(json.dumps(res, ensure_ascii=False))
    if a.json:
        with open(a.json, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
