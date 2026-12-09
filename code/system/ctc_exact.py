"""Exact CTC log-likelihood of candidate texts (numpy)."""
import numpy as np

NEG = -1e30


def ctc_logp_batch(logp, seqs, blank):
    """Exact CTC log-likelihood of each label sequence (list of id lists) under logp (T, V). Batched forward."""
    T = logp.shape[0]
    C = len(seqs)
    Smax = 2 * max((len(s) for s in seqs), default=0) + 1
    ext = np.full((C, Smax), blank, dtype=np.int64)
    valid = np.zeros((C, Smax), dtype=bool)
    skip = np.zeros((C, Smax), dtype=bool)
    send = np.zeros(C, dtype=np.int64)
    for i, s in enumerate(seqs):
        S = 2 * len(s) + 1
        ext[i, 1:S:2] = s
        valid[i, :S] = True
        if len(s) > 1:
            a = np.asarray(s)
            skip[i, 3:S:2] = a[1:] != a[:-1]
        send[i] = S
    lp = np.take_along_axis(np.broadcast_to(logp[:, None, :], (T, C, logp.shape[1])),
                            np.broadcast_to(ext[None], (T, C, Smax)), axis=2)          # (T, C, Smax)
    lp = np.where(valid[None], lp, NEG)
    a = np.full((C, Smax), NEG)
    a[:, 0] = lp[0, :, 0]
    if Smax > 1:
        a[:, 1] = np.where(send > 1, lp[0, :, 1], NEG)
    for t in range(1, T):
        a1 = np.concatenate([np.full((C, 1), NEG), a[:, :-1]], axis=1)
        a2 = np.concatenate([np.full((C, 2), NEG), a[:, :-2]], axis=1)
        a2 = np.where(skip, a2, NEG)
        m = np.maximum(np.maximum(a, a1), a2)
        a = m + np.log(np.exp(a - m) + np.exp(a1 - m) + np.exp(a2 - m)) + lp[t]
        a = np.maximum(a, NEG)
    idx = np.arange(C)
    last = a[idx, send - 1]
    prev = np.where(send > 1, a[idx, np.maximum(send - 2, 0)], NEG)
    m = np.maximum(last, prev)
    return (m + np.log(np.exp(last - m) + np.exp(prev - m))).tolist()
