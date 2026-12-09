"""Frugal inference: audio -> tonal transcription with an int8 ONNX w2v-BERT CTC model. CPU, offline, one thread.

Dependencies: numpy, onnxruntime (soundfile optional, only for non-PCM wavs). No torch, no transformers.
Everything else is in this folder: model.int8.onnx, vocab.json, fbank.npz (mel filters + window of the
SeamlessM4T front end).

    python infer.py --csv {csv} --root {root} --output {output} [--dump-logits logits.npz]

--csv has id,audio_path (audio_path relative to --root); --output gets id,transcription (plain text; the
submission CSV is made from it with shared/submission.py). --dump-logits (optional, off by default) also saves the
raw pre-softmax CTC logits of every utterance as float16 arrays (T, vocab) in one .npz keyed by id.
"""
import argparse
import csv
import json
import os
import wave

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))


def read_wav(path):
    """Mono float32 in [-1, 1] at 16 kHz."""
    try:
        with wave.open(path) as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw != 2:
            raise wave.Error("not 16-bit PCM")
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            audio = audio.reshape(-1, ch).mean(axis=1)
    except wave.Error:
        import soundfile as sf
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    if sr != 16000:  # not expected for this competition; linear resampling as a safe fallback
        n = int(round(len(audio) * 16000 / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


def fbank(audio, mel, window):
    """SeamlessM4TFeatureExtractor (transformers), vectorised: Kaldi-style log-mel, 25 ms / 10 ms, 80 bins,
    per-utterance mean/variance normalisation, stride-2 frame stacking -> (1, T/2, 160) float32."""
    w = audio.astype(np.float64) * 32768.0
    n = 1 + (len(w) - 400) // 160
    if n < 2:
        w = np.pad(w, (0, max(0, 400 + 160 - len(w)))); n = 2
    idx = np.arange(400)[None, :] + 160 * np.arange(n)[:, None]
    f = w[idx]
    f = f - f.mean(axis=1, keepdims=True)
    f = np.concatenate([f[:, :1] * (1 - 0.97), f[:, 1:] - 0.97 * f[:, :-1]], axis=1)
    f = f * window
    p = np.abs(np.fft.rfft(f, n=512, axis=1)) ** 2
    x = np.log(np.maximum(1.192092955078125e-07, p @ mel))
    x = (x - x.mean(0, keepdims=True)) / np.sqrt(x.var(0, ddof=1, keepdims=True) + 1e-7)
    t = x.shape[0] - x.shape[0] % 2
    return x[:t].reshape(t // 2, 160).astype(np.float32)[None]


def ctc_greedy(logits, vocab):
    """Greedy CTC decode like Wav2Vec2CTCTokenizer.batch_decode(skip_special_tokens=True)."""
    inv = {i: c for c, i in vocab.items()}
    pad, delim, unk = vocab["[PAD]"], vocab["|"], vocab.get("[UNK]")
    ids = np.asarray(logits).argmax(-1)
    if len(ids) == 0:
        return ""
    keep = np.concatenate([[True], ids[1:] != ids[:-1]])
    toks = [int(i) for i in ids[keep] if i != pad and i != unk]
    return " ".join("".join(" " if i == delim else inv[i] for i in toks).split())


def make_session(path, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_cpu_mem_arena = False
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=os.path.join(HERE, "model.int8.onnx"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--dump-logits", help="optional .npz: float16 pre-softmax logits (T, vocab) per id")
    a = ap.parse_args()

    sess = make_session(a.model, a.threads)
    fb = np.load(os.path.join(HERE, "fbank.npz"))
    mel, window = fb["mel"], fb["window"]
    vocab = json.load(open(os.path.join(HERE, "vocab.json"), encoding="utf-8"))

    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    dump = {} if a.dump_logits else None
    with open(a.output, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "transcription"])
        for r in rows:
            x = fbank(read_wav(os.path.join(a.root, r["audio_path"])), mel, window)
            logits = sess.run(None, {"input_features": x})[0][0]
            out.writerow([r["id"], ctc_greedy(logits, vocab)])
            if dump is not None:
                dump[r["id"]] = logits.astype(np.float16)
    if dump is not None:
        np.savez(a.dump_logits, **dump)


if __name__ == "__main__":
    main()
