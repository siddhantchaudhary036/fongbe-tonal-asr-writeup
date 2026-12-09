"""Whisper-small rescorer for the frugal system: score candidate transcriptions of one clip with an int8 ONNX Whisper
(teacher-forced, no autoregressive decoding). numpy + onnxruntime + pure python only (no torch / transformers).

  - log-mel front end = transformers' WhisperFeatureExtractor (numpy path): pad/trim to 16.5 s (encoder_pad_s null) or to
    the clip length + encoder_pad_s, centred reflect-padded
    STFT (n_fft 400, hop 160, periodic Hann), power, 80 mel filters (whisper/mel.npz), log10, floor at max-8,
    (x + 4) / 4, last frame dropped -> (1, 80, 1650).
  - tokenizer = Whisper's byte-level BPE (whisper/bpe.json: vocab, merges, special ids) with the GPT-2 pre-tokenizer
    pattern written for Python's `re`; ids then mapped to the pruned output vocabulary (whisper/keep_ids.npy), a
    dropped token being split greedily into kept tokens.
  - score(text) = sum log P(text tokens + <|endoftext|> | <|startoftranscript|><|yo|><|transcribe|><|notimestamps|>,
    audio), log-softmax over the kept tokens.
"""
from __future__ import annotations

import json
import os
import re
import time

import numpy as np

N_SAMPLES, N_FFT, HOP = 264_000, 400, 160

# GPT-2 pre-tokenizer: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
_L = r"[^\W\d_]"                     # letters (Unicode)
_N = r"\d"                           # numbers
_PAT = re.compile(rf"'s|'t|'re|'ve|'m|'ll|'d| ?{_L}+| ?{_N}+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+", re.UNICODE)


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class BPE:
    def __init__(self, path):
        d = json.load(open(path, encoding="utf-8"))
        self.vocab = d["vocab"]
        self.ranks = {tuple(m.split(" ") if isinstance(m, str) else m): i for i, m in enumerate(d["merges"])}
        self.special = d["special"]
        self.b2u = _bytes_to_unicode()
        self.cache = {}

    def _bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            pairs = [(self.ranks.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))]
            r, i = min(pairs)
            if r == 1 << 30:
                break
            a, b = parts[i], parts[i + 1]
            out, j = [], 0
            while j < len(parts):
                if j < len(parts) - 1 and parts[j] == a and parts[j + 1] == b:
                    out.append(a + b); j += 2
                else:
                    out.append(parts[j]); j += 1
            parts = out
        self.cache[word] = parts
        return parts

    def encode(self, text):
        ids = []
        for piece in _PAT.findall(text):
            u = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            ids.extend(self.vocab[t] for t in self._bpe(u))
        return ids


class WhisperRescorer:
    def __init__(self, d, make_session, rc):
        self.pad_s = rc.get("encoder_pad_s")                  # None = the 16.5 s input Whisper was trained on
        self.last = None
        self.mel = np.load(os.path.join(d, "mel.npz"))["mel"]                     # (201, 80)
        n = np.arange(N_FFT)
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT)).astype(np.float64)   # periodic Hann
        self.bpe = BPE(os.path.join(d, "bpe.json"))
        keep = np.load(os.path.join(d, "keep_ids.npy")).astype(np.int64)
        self.keep = set(int(x) for x in keep)
        self.remap = {int(t): i for i, t in enumerate(keep)}
        id2tok = {i: t for t, i in self.bpe.vocab.items()}
        self.kept_by_str = {id2tok[i]: i for i in self.keep if i in id2tok}
        self.id2tok = id2tok
        sp = self.bpe.special
        self.prefix = [self.remap[sp[k]] for k in ("<|startoftranscript|>", "<|yo|>", "<|transcribe|>", "<|notimestamps|>")]
        self.eot = self.remap[sp["<|endoftext|>"]]
        self.enc = make_session(os.path.join(d, "encoder.onnx"))
        self.dec = make_session(os.path.join(d, "decoder.onnx"))

    def features(self, audio):
        n = N_SAMPLES if self.pad_s is None else min(N_SAMPLES, -(-(len(audio) + int(self.pad_s * 16000)) // 5120) * 5120)
        a = np.zeros(n, dtype=np.float64)
        a[:min(len(audio), n)] = audio[:n]
        p = np.pad(a, (N_FFT // 2, N_FFT // 2), mode="reflect")
        nfr = 1 + (len(p) - N_FFT) // HOP
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(nfr)[:, None]
        spec = np.abs(np.fft.rfft(p[idx] * self.window, n=N_FFT, axis=1)) ** 2       # (frames, 201)
        m = np.log10(np.maximum(spec @ self.mel, 1e-10)).T[:, :-1]                   # (80, 1650)
        m = np.maximum(m, m.max() - 8.0)
        return ((m + 4.0) / 4.0).astype(np.float32)[None]

    def _ids(self, text):
        out = []
        for t in self.bpe.encode(text):
            if t in self.keep:
                out.append(self.remap[t]); continue
            s = self.id2tok[t]
            while s:                                      # greedy longest match over kept tokens (rare)
                for L in range(len(s), 0, -1):
                    if s[:L] in self.kept_by_str:
                        out.append(self.remap[self.kept_by_str[s[:L]]]); s = s[L:]; break
                else:
                    break
        return out

    def score(self, audio, texts):
        """All candidates packed in one decoder sequence (block-causal mask, cross K/V computed once)."""
        t0 = time.perf_counter()
        h = self.enc.run(None, {"input_features": self.features(audio)})[0]
        t1 = time.perf_counter()
        ids, pos, seg, tgt, P = [], [], [], [], len(self.prefix)
        for c, t in enumerate(texts):
            full = self.prefix + self._ids(t) + [self.eot]
            for j in range(P - 1, len(full) - 1):
                tgt.append((c, len(ids) + j, full[j + 1]))
            ids += full[:-1]; pos += range(len(full) - 1); seg += [c] * (len(full) - 1)
        lp = self.dec.run(None, {"h": h, "ids": np.asarray([ids], np.int64), "pos": np.asarray([pos], np.int64),
                                 "seg": np.asarray([seg], np.int64)})[0][0]
        out = [0.0] * len(texts)
        for c, p, t in tgt:
            out[c] += float(lp[p, t])
        self.last = [round(t1 - t0, 3), round(time.perf_counter() - t1, 3), len(ids)]
        return out
