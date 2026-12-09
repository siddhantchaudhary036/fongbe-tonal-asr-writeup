"""Retrieval-cache rescorer (numpy only): adds, to each of a clip's candidate texts, a unigram score from the training sentences most like the
clip's own current best text. JML speakers answer shared prompts, so a training sentence on the same prompt says which words (and spellings) to
expect. Query and similarity are toneless word uni/bigrams (tf-idf, cosine); the cache counts words WITH tones.

    f(c) = sum over words x of c:  log( (1-kap) + kap * P_cache(x) / P_pool(x) )       P_cache: similarity-weighted counts over the top K texts
    pick = argmax s + lambda * whisper + gamma * f
"""
import math
import unicodedata

import numpy as np

TONES = set("́̌̀̂̄")
VOW = set("aeiouɔɛ")


def toneless(w):
    out, base = [], ""
    for c in unicodedata.normalize("NFD", w):
        if c in TONES and base in VOW:
            continue
        if c not in TONES:
            base = c
        out.append(c)
    return unicodedata.normalize("NFD", "".join(out))


def grams(words):
    t = [toneless(w) for w in words]
    return t + [a + " " + b for a, b in zip(t, t[1:])]


def build(texts):
    """texts: tonal_target strings -> dict of arrays (np.savez)."""
    docs = [t.split() for t in texts]
    vocab, gid = {}, {}
    tok, ptr = [], [0]
    post_d, post_g, post_v = [], [], []
    df = {}
    G = []
    for d in docs:
        tok += [vocab.setdefault(w, len(vocab)) for w in d]; ptr.append(len(tok))
        g = {}
        for x in grams(d):
            k = gid.setdefault(x, len(gid)); g[k] = g.get(k, 0) + 1
        G.append(g)
        for k in g:
            df[k] = df.get(k, 0) + 1
    n = len(docs)
    idf = np.array([math.log((1 + n) / (1 + df[k])) + 1 for k in range(len(gid))], np.float32)
    for j, g in enumerate(G):
        ks = np.fromiter(g, np.int64, len(g)); v = (1 + np.log(np.fromiter(g.values(), np.float64, len(g)))) * idf[ks] if g else np.zeros(0)
        nm = np.sqrt((v ** 2).sum()) or 1.0
        post_d += [j] * len(ks); post_g += ks.tolist(); post_v += (v / nm).tolist()
    pd_, pg, pv = np.array(post_d, np.int32), np.array(post_g, np.int32), np.array(post_v, np.float32)
    o = np.argsort(pg, kind="stable"); gp = np.r_[0, np.cumsum(np.bincount(pg, minlength=len(gid)))].astype(np.int64)
    cnt = np.bincount(np.array(tok), minlength=len(vocab)).astype(np.int64)
    join = lambda d: np.frombuffer("\n".join(d).encode("utf-8"), np.uint8)
    return dict(vocab=join(vocab), grams=join(gid), tok=np.array(tok, np.int32), ptr=np.array(ptr, np.int64), idf=idf, gp=gp, pd=pd_[o], pv=pv[o].astype(np.float16), cnt=cnt)


class Retrieval:
    def __init__(self, z, cfg):
        get = (lambda k: z[k])
        self.vocab = get("vocab").tobytes().decode("utf-8").split("\n"); self.v2i = {w: i for i, w in enumerate(self.vocab)}
        self.gid = {w: i for i, w in enumerate(get("grams").tobytes().decode("utf-8").split("\n"))}
        self.tok, self.ptr, self.idf, self.gp, self.pd = get("tok"), get("ptr"), get("idf"), get("gp"), get("pd")
        self.pv = get("pv").astype(np.float32); self.cnt = get("cnt"); self.N = int(self.cnt.sum()); self.n = len(self.ptr) - 1
        self.cfg = cfg

    def sims(self, text):
        g = {}
        for x in grams(text.split()):
            g[x] = g.get(x, 0) + 1
        s = np.zeros(self.n, np.float32); nm = 0.0
        top = float(self.idf.max())
        for x, c in g.items():
            k = self.gid.get(x)
            v = (1 + math.log(c)) * (float(self.idf[k]) if k is not None else 0.0)
            nm += v * v
            if k is not None:
                a, b = self.gp[k], self.gp[k + 1]; s[self.pd[a:b]] += v * self.pv[a:b]
        return s / (math.sqrt(nm) or 1.0)

    def neighbours(self, text, K, skip=None):
        s = self.sims(text); m = min(self.n, K + (256 if skip else 0))
        o = np.argpartition(-s, m - 1)[:m]; o = o[np.lexsort((o, -s[o]))]          # ties broken by index: same pick everywhere
        out = [(int(j), float(s[j])) for j in o if s[j] > 0 and not (skip and skip(int(j)))]
        return out[:K]

    def cache(self, nb):
        u, t = {}, 0.0
        for j, s in nb:
            for w in self.tok[self.ptr[j]:self.ptr[j + 1]]:
                u[int(w)] = u.get(int(w), 0.0) + s; t += s
        return u, t

    def feature(self, u, t, text, kap):
        f = 0.0
        for w in text.split():
            i = self.v2i.get(w)
            p = (u.get(i, 0.0) / t) if (t and i is not None) else 0.0
            q = ((self.cnt[i] if i is not None else 0) + 1) / (self.N + 1e5)
            f += math.log((1 - kap) + kap * p / q)
        return f

    def features(self, query, cands):
        u, t = self.cache(self.neighbours(query, self.cfg["K"]))
        return [self.feature(u, t, c, self.cfg["kap"]) for c in cands]
