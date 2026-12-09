"""CTC prefix beam search with n-gram LM shallow fusion. numpy + pure python, single thread, no compiled deps.

    from ctc_decoder import CTCDecoder, SylLM, CharLM, load_labels
    labels, blank = load_labels("model/vocab.json")           # HF Wav2Vec2CTCTokenizer vocab
    dec = CTCDecoder(labels, blank, lm=SylLM(NgramLM.load("syl6.npz")), alpha=0.5, beta=1.0, beam=8)
    text = dec.decode(logp)                                     # logp: [T, V] log-softmax (or raw logits)

Scoring of a prefix:  ln P_ctc(prefix) + alpha * ln P_lm(units) + beta * n_units
    SylLM: units are Fon syllables (fonsyl.word_syllables, == organisers' syllabify); a syllable is scored as soon
           as it is final (all syllables of the current word except the last; the rest at '|' or end of utterance).
           Word boundaries are not modelled by the LM (the metric ignores them).
    CharLM: units are output characters (incl. '|').
Output text follows the tokenizer's greedy decode: '|' -> space, [UNK]/[PAD] dropped, runs of spaces collapsed,
tone marks with no letter before them dropped (as normalize.tonal_target does).

Pruning knobs: beam (max prefixes), token_min_logp (chars below are not expanded; the frame's best char is always
expanded), max_cands (at most this many chars expanded per frame), beam_prune_logp (drop prefixes this far below
the best).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from fonsyl import TONES, word_syllables

NEG_INF = float("-inf")


def load_labels(vocab_json: str | Path) -> tuple[list[str], int]:
    vocab = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
    labels = [""] * len(vocab)
    for tok, i in vocab.items():
        labels[i] = tok
    blank = vocab["[PAD]"]
    return labels, blank


def _lse(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


# ------------------------------------------------------------------ LM adapters
class SylLM:
    """Syllable n-gram LM over the decoder's character stream. state = (ngram_state, current_word, n_scored_in_word)."""

    def __init__(self, lm, unk_logp: float | None = None):
        self.lm = lm
        self.unk_logp = unk_logp
        self._seg: dict[str, tuple[int, ...]] = {}
        self._cache: dict = {}
        self._score_cache: dict = {}

    def initial(self):
        return (self.lm.bos_state(), "", 0)

    def _syl_ids(self, word: str) -> tuple[int, ...]:
        r = self._seg.get(word)
        if r is None:
            idx, unk = self.lm.index, self.lm.unk
            r = tuple(idx.get(s, unk) for s in word_syllables(word))
            self._seg[word] = r
        return r

    def _score(self, st, w):
        key = (st, w)
        r = self._score_cache.get(key)
        if r is None:
            lp, st2 = self.lm.score(st, w)
            if w == self.lm.unk and self.unk_logp is not None:
                lp = self.unk_logp
            r = (lp, st2)
            self._score_cache[key] = r
        return r

    def _commit(self, st, ids):
        tot = 0.0
        for w in ids:
            lp, st = self._score(st, w)
            tot += lp
        return st, tot

    def advance(self, state, ch: str):
        key = (state, ch)
        r = self._cache.get(key)
        if r is not None:
            return r
        st, word, k = state
        if ch == "|":
            ids = self._syl_ids(word)
            st2, lp = self._commit(st, ids[k:])
            r = ((st2, "", 0), lp, len(ids) - k)
        else:
            word2 = word + ch
            ids = self._syl_ids(word2)
            stable = max(len(ids) - 1, k)
            st2, lp = self._commit(st, ids[k:stable])
            r = ((st2, word2, stable), lp, stable - k)
        self._cache[key] = r
        return r

    def finish(self, state):
        st, word, k = state
        ids = self._syl_ids(word)
        st2, lp = self._commit(st, ids[k:])
        lp2, _ = self._score(st2, self.lm.eos)
        return lp + lp2, len(ids) - k

    def reset_cache(self, max_items: int = 2_000_000):
        if len(self._cache) > max_items:
            self._cache.clear()
        if len(self._score_cache) > max_items:
            self._score_cache.clear()
        if len(self._seg) > max_items:
            self._seg.clear()


class CharLM:
    """Character n-gram LM over the output characters (word delimiter '|' is a token)."""

    def __init__(self, lm):
        self.lm = lm
        self._cache: dict = {}

    def initial(self):
        return self.lm.bos_state()

    def advance(self, state, ch: str):
        key = (state, ch)
        r = self._cache.get(key)
        if r is None:
            lp, st2 = self.lm.score(state, self.lm.index.get(ch, self.lm.unk))
            r = (st2, lp, 1)
            self._cache[key] = r
        return r

    def finish(self, state):
        lp, _ = self.lm.score(state, self.lm.eos)
        return lp, 0

    def reset_cache(self, max_items: int = 2_000_000):
        if len(self._cache) > max_items:
            self._cache.clear()


class ComboLM:
    """Weighted sum of several LM adapters, e.g. ComboLM([CharLM(c), SylLM(s)], [1.0, 0.5]).
    The insertion bonus (beta) counts the units of adapter `unit_of` (default: the first)."""

    def __init__(self, adapters, weights, unit_of: int = 0):
        self.adapters, self.weights, self.unit_of = list(adapters), list(weights), unit_of

    def initial(self):
        return tuple(a.initial() for a in self.adapters)

    def advance(self, state, ch: str):
        sts, lp, dn = [], 0.0, 0
        for i, (a, w, s) in enumerate(zip(self.adapters, self.weights, state)):
            s2, d, n = a.advance(s, ch)
            sts.append(s2)
            lp += w * d
            if i == self.unit_of:
                dn = n
        return tuple(sts), lp, dn

    def finish(self, state):
        lp, dn = 0.0, 0
        for i, (a, w, s) in enumerate(zip(self.adapters, self.weights, state)):
            d, n = a.finish(s)
            lp += w * d
            if i == self.unit_of:
                dn = n
        return lp, dn

    def reset_cache(self, max_items: int = 2_000_000):
        for a in self.adapters:
            a.reset_cache(max_items)


# ------------------------------------------------------------------ decoder
class CTCDecoder:
    def __init__(self, labels: list[str], blank: int, lm=None, alpha: float = 0.5, beta: float = 0.0,
                 beam: int = 8, token_min_logp: float = -8.0, beam_prune_logp: float = -12.0,
                 max_cands: int = 8, delimiter: str = "|"):
        self.labels = labels
        self.blank = blank
        self.lm = lm
        self.alpha = alpha if lm is not None else 0.0
        self.beta = beta if lm is not None else 0.0
        self.beam = beam
        self.token_min_logp = token_min_logp
        self.beam_prune_logp = beam_prune_logp
        self.max_cands = max_cands
        self.delim = delimiter
        # tokens that produce no text (special tokens)
        self.silent = {i for i, t in enumerate(labels) if t.startswith("[") and t.endswith("]")} | {blank}
        self.is_tone = [t in TONES for t in labels]

    def decode(self, logp: np.ndarray) -> str:
        return self.decode_beams(logp)[0][0]

    def decode_beams(self, logp: np.ndarray) -> list[tuple[str, float]]:
        logp = np.asarray(logp, dtype=np.float32)
        if logp.ndim != 2:
            raise ValueError("logp must be [T, V]")
        if np.any(logp > 0):          # raw logits -> log-probs
            logp = log_softmax(logp)
        labels, blank, delim = self.labels, self.blank, self.delim
        silent, is_tone = self.silent, self.is_tone
        alpha, beta, B = self.alpha, self.beta, self.beam
        lm = self.lm
        lm0 = lm.initial() if lm is not None else None
        # beam entry: prefix -> [pb, pnb, last_id, lm_state, lm_logp, n_units]
        beams = {"": [0.0, NEG_INF, -1, lm0, 0.0, 0]}
        thr = self.token_min_logp
        # per-frame candidate tokens (vectorised): the max_cands best non-silent tokens above token_min_logp,
        # and always the frame's best non-silent token
        masked = logp.copy()
        masked[:, sorted(silent)] = NEG_INF
        K = max(1, min(self.max_cands, masked.shape[1]))
        top = np.argsort(-masked, axis=1, kind="stable")[:, :K]
        topv = np.take_along_axis(masked, top, axis=1)
        ok = topv >= thr
        ok[:, 0] = np.isfinite(topv[:, 0])
        for t in range(logp.shape[0]):
            row = logp[t].tolist()
            cand = top[t][ok[t]].tolist()
            pblank = row[blank]
            nxt: dict[str, list] = {}

            def add(prefix, pb, pnb, last, st, lml, nu):
                e = nxt.get(prefix)
                if e is None:
                    nxt[prefix] = [pb, pnb, last, st, lml, nu]
                else:
                    e[0] = _lse(e[0], pb)
                    e[1] = _lse(e[1], pnb)

            for prefix, (pb, pnb, last, st, lml, nu) in beams.items():
                ptot = _lse(pb, pnb)
                # blank (and silent special tokens, which the tokenizer drops) keep the prefix
                p_stay_b = ptot + pblank
                p_stay_nb = pnb + row[last] if last >= 0 else NEG_INF
                add(prefix, p_stay_b, p_stay_nb, last, st, lml, nu)
                for c in cand:
                    pc = row[c]
                    ch = labels[c]
                    if c == last:
                        p_new = pb + pc       # repeat needs a blank in between
                    else:
                        p_new = ptot + pc
                    if p_new == NEG_INF:
                        continue
                    end = prefix[-1:] if prefix else ""
                    if (ch == delim and (not prefix or end == delim)) or (is_tone[c] and (not prefix or end == delim)):
                        # produces no text: '|' at start / after '|', tone with no letter before it
                        if prefix:
                            add(prefix, NEG_INF, p_new, c, st, lml, nu)
                        else:
                            add(prefix, p_new, NEG_INF, -1, st, lml, nu)
                        continue
                    if lm is not None:
                        st2, dlm, dn = lm.advance(st, ch)
                        add(prefix + ch, NEG_INF, p_new, c, st2, lml + dlm, nu + dn)
                    else:
                        add(prefix + ch, NEG_INF, p_new, c, None, 0.0, 0)
            # prune
            scored = sorted(((_lse(e[0], e[1]) + alpha * e[4] + beta * e[5], p) for p, e in nxt.items()), reverse=True)
            best = scored[0][0]
            keep = [p for s, p in scored[:B] if s >= best + self.beam_prune_logp] if B > 0 else [scored[0][1]]
            beams = {p: nxt[p] for p in keep}
        # finish: flush LM, choose
        final = []
        for prefix, (pb, pnb, last, st, lml, nu) in beams.items():
            sc = _lse(pb, pnb)
            if lm is not None:
                dlm, dn = lm.finish(st)
                sc += alpha * (lml + dlm) + beta * (nu + dn)
            final.append((sc, prefix))
        final.sort(key=lambda x: (-x[0], x[1]))
        if lm is not None and hasattr(lm, "reset_cache"):
            lm.reset_cache()
        return [(self._to_text(p), s) for s, p in final]

    def _to_text(self, prefix: str) -> str:
        return " ".join(prefix.replace(self.delim, " ").split())


def greedy_decode(logp: np.ndarray, labels: list[str], blank: int, delimiter: str = "|") -> str:
    """Reference greedy CTC decode, equivalent to HF batch_decode(argmax, skip_special_tokens=True) followed by
    the tone-after-space removal of normalize.tonal_target."""
    ids = np.asarray(logp).argmax(axis=1).tolist()
    out, prev = [], -1
    for i in ids:
        if i != prev:
            tok = labels[i]
            if i != blank and not (tok.startswith("[") and tok.endswith("]")):
                out.append(tok)
        prev = i
    s = "".join(out).replace(delimiter, " ")
    # drop tones with no letter before them (start or after a space), as tonal_target does
    res = []
    for ch in s:
        if ch in TONES and (not res or res[-1] == " "):
            continue
        res.append(ch)
    return " ".join("".join(res).split())
