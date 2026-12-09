"""Interpolated modified Kneser-Ney n-gram LM in numpy: training, count pruning, compact storage, fast queries.

    lm = train_kn(sentences_of_token_ids, vocab, order=5, cutoffs=(1, 1, 1, 2, 2))
    lm.save("syl5.npz"); lm = NgramLM.load("syl5.npz")
    st = lm.bos_state(); lp, st = lm.score(st, tok_id)   # natural-log prob, next state; lm.score(st, lm.eos)

Storage is a trie flattened into sorted arrays (kenlm-like, but numpy only):
    order 1: dense arrays over the vocab (logp, bow)
    order n>=2: keys = ctx_index * V + token (int64, sorted), logp (ln), bow (ln backoff, orders < N), suf (index of
                the (n-1)-gram suffix, for state truncation/backoff).
A state is (m, h): the longest stored history, of order m, at index h in table m. States are small int pairs, so the
decoder can hash/merge/cache them.

Pruning: n-grams with raw count < cutoffs[n-1] are dropped after the KN statistics are computed on the full counts;
their discounted mass is moved to the backoff weight, so every conditional distribution stays normalised (tested).
Any n-gram needed as a context or suffix of a kept higher-order n-gram is kept.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


class NgramLM:
    def __init__(self, vocab: list[str], order: int, p1, bow1, keys, logp, bow, suf):
        self.vocab = list(vocab)
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.V = len(self.vocab)
        self.order = order
        self.bos, self.eos, self.unk = self.index[BOS], self.index[EOS], self.index[UNK]
        self.p1 = np.asarray(p1, dtype=np.float64)       # ln P1(w)
        self.bow1 = np.asarray(bow1, dtype=np.float64)   # ln bow of unigram histories
        # orders 2..N stored at list index n (index 0, 1 unused)
        self.keys, self.logp, self.bow, self.suf = keys, logp, bow, suf
        # python-side views for speed in the scalar query loop
        self._p1 = self.p1.tolist()
        self._bow1 = self.bow1.tolist()
        self._keys = [None, None] + [k for k in keys[2:]]
        self._len = [0, self.V] + [len(k) for k in keys[2:]]
        self._logp = [None, None] + [np.asarray(x, dtype=np.float32) for x in logp[2:]]
        self._bow = [None, None] + [None if x is None else np.asarray(x, dtype=np.float32) for x in bow[2:]]
        self._suf = [None, None] + [np.asarray(x) for x in suf[2:]]

    # ---------------- queries
    def bos_state(self) -> tuple[int, int]:
        return (1, self.bos)

    def score(self, state: tuple[int, int], w: int) -> tuple[float, tuple[int, int]]:
        """ln P(w | state) and the next state."""
        m, h = state
        lp = 0.0
        V, N = self.V, self.order
        while m > 0:
            n = m + 1
            keys = self._keys[n]
            k = h * V + w
            i = int(np.searchsorted(keys, k))
            if i < self._len[n] and keys[i] == k:
                lp += float(self._logp[n][i])
                if n == N:
                    return lp, (N - 1, int(self._suf[N][i])) if N > 2 else (1, w)
                return lp, (n, i)
            if m == 1:
                lp += self._bow1[h]
                m = 0
            else:
                lp += float(self._bow[m][h])
                h = int(self._suf[m][h])
                m -= 1
        return lp + self._p1[w], (1, w)

    def sentence_logprob(self, ids: list[int], eos: bool = True) -> float:
        st = self.bos_state()
        tot = 0.0
        for w in ids:
            lp, st = self.score(st, w)
            tot += lp
        if eos:
            lp, st = self.score(st, self.eos)
            tot += lp
        return tot

    def ids(self, toks: list[str]) -> list[int]:
        return [self.index.get(t, self.unk) for t in toks]

    def num_ngrams(self) -> list[int]:
        return [self.V] + [len(k) for k in self.keys[2:]]

    # ---------------- storage
    def save(self, path: str | Path, half: bool = True) -> None:
        ft = np.float16 if half else np.float32
        arrs = {"order": np.array([self.order]), "vocab": np.frombuffer("\n".join(self.vocab).encode("utf-8"), np.uint8),
                "p1": self.p1.astype(np.float32), "bow1": self.bow1.astype(np.float32)}
        for n in range(2, self.order + 1):
            arrs[f"keys{n}"] = self.keys[n]
            arrs[f"logp{n}"] = np.asarray(self.logp[n]).astype(ft)
            if n < self.order:
                arrs[f"bow{n}"] = np.asarray(self.bow[n]).astype(ft)
            ii = np.asarray(self.suf[n])
            arrs[f"suf{n}"] = ii.astype(np.int32 if ii.max(initial=0) < 2**31 else np.int64)
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path: str | Path) -> "NgramLM":
        z = np.load(path)
        order = int(z["order"][0])
        vocab = bytes(z["vocab"]).decode("utf-8").split("\n")
        keys, logp, bow, suf = [None, None], [None, None], [None, None], [None, None]
        for n in range(2, order + 1):
            keys.append(z[f"keys{n}"])
            logp.append(z[f"logp{n}"])
            bow.append(z[f"bow{n}"] if n < order else None)
            suf.append(z[f"suf{n}"])
        return cls(vocab, order, z["p1"], z["bow1"], keys, logp, bow, suf)


# ---------------------------------------------------------------- training
def _discounts(c: np.ndarray) -> tuple[float, float, float]:
    n1, n2, n3, n4 = (int(np.sum(c == k)) for k in (1, 2, 3, 4))
    if min(n1, n2, n3, n4) == 0:            # tiny corpora: fall back to a single absolute discount
        d = n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.5
        d = min(max(d, 0.1), 0.9)
        return d, d, d
    y = n1 / (n1 + 2 * n2)
    d1 = 1 - 2 * y * n2 / n1
    d2 = 2 - 3 * y * n3 / n2
    d3 = 3 - 4 * y * n4 / n3
    return max(d1, 0.05), max(d2, 0.05), max(d3, 0.05)


def train_kn(sents: list[list[str]], order: int, cutoffs: tuple[int, ...] | None = None,
             min_unigram: int = 1) -> NgramLM:
    """sents: token sequences (strings). cutoffs[n-1]: keep n-grams (n>=2) with raw count >= cutoffs[n-1]."""
    assert order >= 2
    cutoffs = tuple(cutoffs or ()) + (1,) * order
    from collections import Counter
    uc = Counter(t for s in sents for t in s)
    toks = sorted(t for t, c in uc.items() if c >= min_unigram)
    vocab = [BOS, EOS, UNK] + toks
    index = {t: i for i, t in enumerate(vocab)}
    V = len(vocab)
    unk = index[UNK]
    # flat stream with sentence boundaries
    stream, pos = [], []
    for s in sents:
        ids = [0] + [index.get(t, unk) for t in s] + [1]
        stream.extend(ids)
        pos.extend(range(len(ids)))
    tok = np.asarray(stream, dtype=np.int64)
    pos = np.asarray(pos, dtype=np.int64)
    T = len(tok)

    # g[n][t] = index of the n-gram ending at t in table n (-1 if it would cross a sentence start)
    g = [None, tok.copy()]
    ctx, wrd, suf, raw, first = [None, None], [None, None], [None, None], [None, np.bincount(tok, minlength=V)], \
        [None, np.arange(V, dtype=np.int64)]
    for n in range(2, order + 1):
        valid = np.nonzero(pos >= n - 1)[0]
        key = g[n - 1][valid - 1] * V + tok[valid]
        uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        gn = np.full(T, -1, dtype=np.int64)
        gn[valid] = inv
        g.append(gn)
        c_idx = uniq // V
        ctx.append(c_idx)
        wrd.append(uniq % V)
        s = np.empty(len(uniq), dtype=np.int64)
        s[inv] = g[n - 1][valid]
        suf.append(s)
        raw.append(cnt)
        first.append(first[n - 1][c_idx])
    del g

    # modified counts: raw for top order and for <s>-initial grams, continuation counts otherwise
    mc = [None] * (order + 1)
    mc[order] = raw[order].astype(np.int64)
    for n in range(order - 1, 0, -1):
        cont = np.bincount(suf[n + 1], minlength=len(raw[n])).astype(np.int64)
        bos_init = first[n] == 0
        cont[bos_init] = raw[n][bos_init]
        mc[n] = cont
    mc[1][0] = 0  # P(<s>) = 0

    # pruning (top-down propagation of needed contexts/suffixes)
    keep = [None, np.ones(V, dtype=bool)]
    for n in range(2, order + 1):
        keep.append(raw[n] >= cutoffs[n - 1])
    for n in range(order, 2, -1):
        kn = keep[n]
        keep[n - 1][ctx[n][kn]] = True
        keep[n - 1][suf[n][kn]] = True

    # order 1 (dense): discount + interpolate with uniform over V-1 tokens (all but <s>)
    c1 = mc[1].astype(np.float64)
    d1, d2, d3 = _discounts(mc[1][1:])
    D = np.where(c1 == 0, 0.0, np.where(c1 == 1, d1, np.where(c1 == 2, d2, d3)))
    tot = c1.sum()
    gamma0 = (d1 * np.sum(mc[1] == 1) + d2 * np.sum(mc[1] == 2) + d3 * np.sum(mc[1] >= 3)) / tot
    P1 = np.maximum(c1 - D, 0) / tot + gamma0 / (V - 1)
    P1[0] = 0.0
    P_prev = P1                      # probabilities of kept grams of the previous order (full index space)
    bows = [None, np.zeros(V)]       # ln bow per order, full index space
    probs = [None, P1]
    for n in range(2, order + 1):
        c = mc[n].astype(np.float64)
        d1, d2, d3 = _discounts(mc[n])
        D = np.where(c == 1, d1, np.where(c == 2, d2, d3))
        H = len(raw[n - 1])
        cx = ctx[n]
        denom = np.bincount(cx, weights=c, minlength=H)
        gnum = np.bincount(cx, weights=D * (c > 0), minlength=H)   # sum of discounts per history
        safe = np.where(denom > 0, denom, 1.0)
        alpha = np.maximum(c - D, 0) / safe[cx]
        gamma = gnum / safe
        pruned_mass = np.bincount(cx, weights=alpha * (~keep[n]), minlength=H)
        gamma = gamma + pruned_mass
        P = alpha + gamma[cx] * P_prev[suf[n]]
        bow = np.where(denom > 0, np.log(np.maximum(gamma, 1e-300)), 0.0)
        bows.append(None)
        bows[n - 1] = bow
        probs.append(P)
        P_prev = P

    # re-index kept grams
    newidx = [None, np.arange(V, dtype=np.int64)]
    for n in range(2, order + 1):
        newidx.append(np.cumsum(keep[n], dtype=np.int64) - 1)
    keys, logp, bowl, sufl = [None, None], [None, None], [None, None], [None, None]
    for n in range(2, order + 1):
        kn = keep[n]
        cx = newidx[n - 1][ctx[n][kn]]
        keys.append(cx.astype(np.int64) * V + wrd[n][kn])
        assert np.all(np.diff(keys[-1]) > 0), "trie keys must be strictly increasing"
        logp.append(np.log(probs[n][kn]))
        bowl.append(bows[n][kn] if n < order else None)
        sufl.append(newidx[n - 1][suf[n][kn]])
    with np.errstate(divide="ignore"):
        p1 = np.log(P1)
    p1[0] = -99.0
    return NgramLM(vocab, order, p1, bows[1], keys, logp, bowl, sufl)


def perplexity(lm: NgramLM, sents: list[list[str]]) -> dict:
    tot, n, oov = 0.0, 0, 0
    for s in sents:
        ids = lm.ids(s)
        oov += sum(1 for i in ids if i == lm.unk)
        tot += lm.sentence_logprob(ids)
        n += len(ids) + 1
    return {"ppl": math.exp(-tot / max(n, 1)), "tokens": n, "oov": oov, "logprob": tot}
