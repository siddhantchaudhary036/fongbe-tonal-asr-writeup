"""Frugal inference: int8 ONNX w2v-BERT CTC (50 fps) + char 12-gram LM beam search, int8 ONNX Whisper-small and a retrieval cache over the training text.
CPU, offline, one thread, numpy + onnxruntime.

    python infer.py --csv {csv} --root {root} --output {output} [--dump dump.jsonl]

1. first pass: 8 beams. If beam 1 - beam 2 <= cut, a second pass on the audio shifted by 10 ms; both passes then give 16 beams each.
2. evidence per candidate: exact CTC log P (mean over passes), char LM log P, unit count n, tone-mark count, retrieval f (cache asked with beam 1),
   Whisper log P(text | audio). Each of CTC / LM / f / Whisper is split into a LETTERS part (logsumexp over the candidates with the same toneless
   text) and a TONES part (the rest), each with its own weight (picker_config.json "w"): tones lean on the acoustics, letters on the text.
3. Whisper only for candidates within `gap` nats of the best pre-Whisper score (max 24)
4. pick = smallest expected syllable edit distance under softmax(score / T)   (MBR)
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ctc_exact import ctc_logp_batch  # noqa: E402
from infer_base import fbank, make_session, read_wav  # noqa: E402
from lm_decode import CACHE_MAX, Decoder  # noqa: E402
from rescore import WhisperRescorer  # noqa: E402
from retrieval import Retrieval, toneless  # noqa: E402
import unicodedata  # noqa: E402
from runaway_guard import collapse_loops  # noqa: E402
from syllabify import syllabify  # noqa: E402


def edit(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q, p[0] = p[0], i
        for j, y in enumerate(b, 1):
            q, p[j] = p[j], min(p[j] + 1, p[j - 1] + 1, q + (x != y))
    return p[-1]


MARKS = set("́̌̀̂̄")


def split(x, gi, wl, wt):
    """letters part = logsumexp of x over the candidate's toneless group, tones part = x - that; weighted."""
    seg = np.empty(len(x))
    for g in set(gi):
        m = gi == g
        v = x[m]
        seg[m] = v.max() + np.log(np.exp(v - v.max()).sum())
    return wl * (seg - seg.max()) + wt * (x - seg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "whisper", "picker_config.json"))
    ap.add_argument("--dump")
    a = ap.parse_args()
    rc = json.load(open(a.config, encoding="utf-8"))
    sess = make_session(os.path.join(HERE, "model.int8.onnx"), 1)
    fb = np.load(os.path.join(HERE, "fbank.npz"))
    dec = Decoder(HERE)
    cd = dec.decs["general"]
    pad_s = dec.cfg["frontend"]["pad_s"]
    alpha, beta = dec.cfg["decoder"]["alpha"], dec.cfg["decoder"]["beta"]
    wr = WhisperRescorer(os.path.join(HERE, "whisper"), lambda p: make_session(p, 1), rc)
    rt = Retrieval(np.load(os.path.join(HERE, "retrieval.npz")), {"K": rc["K"], "kap": rc["kap"]})
    t2i = {t: j for j, t in enumerate(dec.labels)}

    def acoustic(audio, pad):
        x = np.concatenate([np.zeros(int(round(pad * 16000)), np.float32), audio])
        return dec.prep(sess.run(None, {"input_features": fbank(x, fb["mel"], fb["window"])})[0][0])

    def beams(lp):
        b = {}
        for t, v in cd.decode_beams(lp)[:16]:
            t = collapse_loops(t, dec.max_repeat)
            b[t] = max(b.get(t, -1e30), float(v))
        cd.lm.reset_cache(CACHE_MAX)
        return b

    def lm_score(txt):
        st, tot, u = cd.lm.initial(), 0.0, 0.0
        for ch in txt.replace(" ", "|"):
            st, d, dn = cd.lm.advance(st, ch)
            tot += d
            u += dn
        d, dn = cd.lm.finish(st)
        return tot + d, u + dn

    clock = {}

    def tick(k, t0):
        clock[k] = clock.get(k, 0.0) + time.perf_counter() - t0
        return time.perf_counter()

    def pick(audio):
        t0 = time.perf_counter()
        lp = [acoustic(audio, pad_s)]
        t0 = tick("acoustic1", t0)
        b = beams(lp[0])
        t0 = tick("beams1", t0)
        if not b:
            return "", {}
        v = list(b.values())
        two = len(v) > 1 and v[0] - v[1] <= rc["cut"]
        if two:
            lp.append(acoustic(audio, pad_s + 0.01))
            t0 = tick("acoustic2", t0)
            c = list(dict.fromkeys(list(b) + list(beams(lp[1]))))
            t0 = tick("beams2", t0)
        else:
            c = list(b)[:rc.get("nb", 8)]               # first-pass candidates kept (16 since picker_16cands_01)
        q = c[0]
        if len(c) == 1:
            return c[0], {"two": two, "n": 1}
        seqs = [[t2i["|" if h == " " else h] for h in t if ("|" if h == " " else h) in t2i] for t in c]
        ac = np.mean([np.concatenate([ctc_logp_batch(x, seqs[j:j + 4], dec.blank) for j in range(0, len(seqs), 4)]) for x in lp], 0)   # chunks: bounded memory
        t0 = tick("ctc", t0)
        L = np.array([lm_score(t) for t in c])
        cd.lm.reset_cache(CACHE_MAX)
        t0 = tick("lm", t0)
        u, tt = rt.cache(rt.neighbours(" ".join(list(b)[:rc.get("query_k", 1)]), rc["K"]))   # kiro_cpu_fixes_01: query = first-pass beams 1..query_k (serve = fit feature)
        f = np.array([rt.feature(u, tt, t, rc["kap"]) for t in c])
        keys = [" ".join(unicodedata.normalize("NFC", toneless(w)) for w in t.split()) for t in c]
        gi = np.array([{k: i for i, k in enumerate(dict.fromkeys(keys))}[k] for k in keys])
        mk = np.array([sum(ch in MARKS for ch in unicodedata.normalize("NFD", t)) for t in c], float)
        W = rc["w"]
        s = (split(np.asarray(ac, float), gi, W["ac.L"], W["ac.T"]) + split(L[:, 0], gi, W["lm.L"], W["lm.T"]) + split(f, gi, W["f.L"], W["f.T"])
             + W["n"] * (L[:, 1] - L[:, 1].max()) + W["mk"] * (mk - mk.max()))
        o = np.argsort(-s, kind="stable")
        o = o[s[o] >= s.max() - rc["gap"]][:24]
        if len(o) == 1:
            return c[o[0]], {"two": two, "n": 1}
        c, s, gi = [c[i] for i in o], s[o], gi[o]
        t0 = tick("retrieval_split", t0)
        wh = wr.score(audio, c[:8])
        for j in range(8, len(c), 8):                       # packs of <= 8 (memory grows with the square of the packed length)
            wh += wr.score(audio, c[j:j + 8])
        s = s + split(np.array(wh), gi, W["wh.L"], W["wh.T"])
        t0 = tick("whisper", t0)
        p = np.exp((s - s.max()) / rc["T"])
        p /= p.sum()
        o = np.argsort(-p, kind="stable")[:8]                 # MBR over the 8 most likely (the rest carry ~no mass at T 1)
        o = o[p[o] >= 1e-4 * p[o[0]]]
        c, p = [c[i] for i in o], p[o] / p[o].sum()
        Y = [syllabify(t).split() for t in c]
        D = np.zeros((len(c), len(c)))
        for i in range(len(c)):
            for k in range(i):
                D[i, k] = D[k, i] = edit(Y[i], Y[k])
        tick("mbr", t0)
        return c[int(np.argmin(D @ p))], {"two": two, "n": len(c)}

    with open(a.csv, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    dump = open(a.dump, "w", encoding="utf-8") if a.dump else None
    with open(a.output, "w", encoding="utf-8", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["id", "transcription"])
        for r in rows:
            t0 = time.perf_counter()
            audio = read_wav(os.path.join(a.root, r["audio_path"]))
            t, info = pick(audio)
            out.writerow([r["id"], t])
            if dump:
                dump.write(json.dumps({"id": r["id"], "text": t, "sec": round(len(audio) / 16000, 3),
                                       "t": round(time.perf_counter() - t0, 3), **info}, ensure_ascii=False) + "\n")
    if dump:
        dump.close()
    if os.environ.get("FONGBE_STAGE_LOG"):                   # diagnostics only: seconds per stage
        json.dump(clock, open(os.environ["FONGBE_STAGE_LOG"], "w"))


if __name__ == "__main__":
    main()
