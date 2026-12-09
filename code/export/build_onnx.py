"""Build a frugal system folder from a trained Wav2Vec2BertForCTC checkpoint (HF folder).

    PYTHONUTF8=1 USE_TF=0 python work/d-compression/build_onnx.py --model <hf_dir> --out out/<run>/system \
        --check-wavs a.wav b.wav ...

Steps (defaults = the retired_trainpool_acoustic_int8_01 recipe): SmoothQuant alpha 0.5 calibrated on 16 train utterances (folded into the weights,
1/s as a Mul before each MatMul) -> fp32 ONNX export (TorchScript exporter, opset 17, external data, temp dir) ->
onnxruntime dynamic quantisation of every weight MatMul, QUInt8 per-channel weights (exact u8u8 integer math on AVX2
and VNNI CPUs alike) -> system folder with model.int8.onnx, vocab.json, fbank.npz, infer.py, plus requirements.txt
and README.md from work/d-compression/system_files/. Then: run_parallel.py (preds + logits), measure_frugality.py.

Export-time rewrites (exact math): conformer pointwise convs (kernel 1) as linear layers, so they quantise to int8
MatMulInteger (onnxruntime has no int8-weight ConvInteger CPU kernel); the relative_key position term einsum("bhld,lrd->bhlr", q, E[dist]) materialises a
(T, T, 64) tensor per layer; it is replaced by gather(q @ E^T, dist): a (T, 73) matmul + gather, same sums.
The model is exported for batch 1 without attention_mask (one utterance at a time, no padding).

50 fps models (adapter kernel 1, stride 1): the adapter's residual_conv / self_attn_conv are kernel-1 Conv1d too, but HF's adapter forward
never applies inv_s, so they are left out of SmoothQuant (and stay fp32 Conv). Before 3 Dec 2026 they were smoothed, which broke the
model (research/audits/20261203-legal-submission-audit.md). The build stops if the rewritten model differs from the original one.

Checks (printed and written to <out>/../build_meta.json): numpy front end vs transformers front end; per check wav,
logits max|diff| and argmax agreement of the patched torch model, fp32 ONNX and int8 ONNX vs the unpatched torch fp32.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC  # noqa: E402
from transformers.models.wav2vec2_bert import modeling_wav2vec2_bert as w2vb  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from infer import ctc_greedy, fbank  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--check-wavs", nargs="*", default=[])
ap.add_argument("--ops", default="MatMul", help="op types to quantise")
ap.add_argument("--per-channel", type=int, default=1, help="1: per-channel weight scales (default), 0: per-tensor")
ap.add_argument("--weight-type", default="QUInt8", choices=["QInt8", "QUInt8"],
                help="QUInt8 (u8u8): exact integer math on every x86 (no vpmaddubsw saturation on AVX2-only CPUs)")
ap.add_argument("--reduce-range", action="store_true")
ap.add_argument("--smooth", type=float, default=0.5, help="SmoothQuant alpha (0 = off; retired_trainpool_acoustic_int8_01 used 0.5)")
ap.add_argument("--calib-n", type=int, default=16, help="train utterances for SmoothQuant calibration")
ap.add_argument("--exclude", help="sensitivity.json (from sensitivity.py) to keep the --exclude-top worst MatMuls fp32")
ap.add_argument("--exclude-top", type=int, default=0)
ap.add_argument("--check-only", action="store_true", help="stop after the rewritten-model check: no export, no system")
ap.add_argument("--max-rewrite-diff", type=float, default=2e-2, help="largest allowed |logit difference| of the rewritten torch model / fp32 ONNX")
ap.add_argument("--keep-fp32", help="also keep the fp32 onnx (+ external data) in this folder (debug)")
a = ap.parse_args()
src, out = Path(a.model), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
meta = {"source_model": str(src), "ops": a.ops, "per_channel": bool(a.per_channel), "weight_type": a.weight_type,
        "reduce_range": a.reduce_range, "smooth": a.smooth, "calib_n": a.calib_n, "exclude_top": a.exclude_top,
        "versions": {"torch": torch.__version__, "onnxruntime": ort.__version__}}

fe = SeamlessM4TFeatureExtractor.from_pretrained(src)
np.savez(out / "fbank.npz", mel=fe.mel_filters.astype(np.float64), window=fe.window.astype(np.float64))
shutil.copy(src / "vocab.json", out / "vocab.json")
shutil.copy(HERE / "infer.py", out / "infer.py")
for f in (HERE / "system_files").glob("*"):
    shutil.copy(f, out / f.name)

model, info = Wav2Vec2BertForCTC.from_pretrained(src, dtype=torch.float32, output_loading_info=True)
model = model.eval()
print("loading info:", {k: len(v) for k, v in info.items()}, flush=True)
assert not info["missing_keys"], info["missing_keys"]

# torch fp32 reference logits on the check wavs, BEFORE the export rewrite; one synthetic clip is always checked
mel, window = fe.mel_filters.astype(np.float64), fe.window.astype(np.float64)
checks = []
_x = fbank((np.random.default_rng(0).standard_normal(48000) * 0.05).astype(np.float32), mel, window)
with torch.no_grad():
    checks.append({"wav": "synthetic_noise_3s", "x": _x, "torch": model(input_features=torch.from_numpy(_x)).logits[0].numpy(), "fbank_frames": [0, int(_x.shape[1])], "fbank_maxdiff": 0.0})
for w in a.check_wavs:
    audio, _ = sf.read(w, dtype="float32")
    ref = fe(audio, sampling_rate=16000, return_tensors="np")["input_features"]
    mine = fbank(audio, mel, window)
    with torch.no_grad():
        lt = model(input_features=torch.from_numpy(mine)).logits[0].numpy()
    # transformers pads an odd frame count with one frame of 1.0 (pad_to_multiple_of=2, masked by attention_mask in
    # batched inference); infer.fbank drops that half frame instead, so compare the common frames
    n = mine.shape[1]
    checks.append({"wav": Path(w).name, "x": mine, "torch": lt, "fbank_frames": [int(ref.shape[1]), int(n)],
                   "fbank_maxdiff": float(np.abs(ref[:, :n] - mine).max())})


class SmoothLinear(torch.nn.Module):
    """SmoothQuant: y = (x / s) @ (W * s)^T + b, so the int8 activation quantiser sees x / s (outlier channels
    shrunk) and the weight absorbs s. Same math in fp32; the Mul stays a separate (cheap) op in the graph."""
    def __init__(self, lin, s):
        super().__init__()
        self.lin = lin
        with torch.no_grad():
            lin.weight.mul_(s[None, :])
        self.register_buffer("inv_s", (1.0 / s).float())

    def forward(self, x):
        return self.lin(x * self.inv_s)


def smooth_model(model, alpha, n):
    """Calibrate per-input-channel |x| max on n train utterances, then smooth every linear / pointwise conv."""
    sys.path.insert(0, str(HERE.parents[1] / "shared"))
    from data import DATA, load_all
    from infer import read_wav
    df = load_all()
    cal = df[df.split == "train"].sample(n, random_state=0)
    amax, hooks = {}, []
    targets = {name: m for name, m in model.named_modules()
               if isinstance(m, torch.nn.Linear)
               # only these convs get inv_s in a rewritten forward (_conv_forward); a 50 fps adapter's kernel-1 convs do not
               or (isinstance(m, torch.nn.Conv1d) and m.kernel_size == (1,) and name.endswith(("conv_module.pointwise_conv1", "conv_module.pointwise_conv2")))}

    def hook(name):
        def f(m, inp, out):
            x = inp[0].transpose(1, 2) if isinstance(m, torch.nn.Conv1d) else inp[0]
            v = x.detach().abs().reshape(-1, x.shape[-1]).max(0).values
            amax[name] = torch.maximum(amax[name], v) if name in amax else v
        return f
    for name, m in targets.items():
        hooks.append(m.register_forward_hook(hook(name)))
    with torch.no_grad():
        for p in cal.audio_path:
            model(input_features=torch.from_numpy(fbank(read_wav(str(DATA / p)), mel, window)))
    for h in hooks:
        h.remove()
    for name, m in targets.items():
        w = m.weight[:, :, 0] if isinstance(m, torch.nn.Conv1d) else m.weight
        wmax = w.detach().abs().max(0).values.clamp(min=1e-5)
        s = (amax[name].clamp(min=1e-5) ** alpha / wmax ** (1 - alpha)).clamp(1e-3, 1e3)
        if isinstance(m, torch.nn.Conv1d):
            with torch.no_grad():
                m.weight.mul_(s[None, :, None])
            m.register_buffer("inv_s", (1.0 / s).float())
        else:
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent) if parent else model, child, SmoothLinear(m, s))
    print(f"smoothed {len(targets)} layers (alpha {alpha}, {n} calibration utterances)", flush=True)


def _attn_forward(self, hidden_states, attention_mask=None, relative_position_embeddings=None, output_attentions=False):
    """Wav2Vec2BertSelfAttention.forward for position_embeddings_type relative_key / None, export-friendly."""
    b, t, _ = hidden_states.size()
    q = self.linear_q(hidden_states).view(b, -1, self.num_heads, self.head_size).transpose(1, 2)
    k = self.linear_k(hidden_states).view(b, -1, self.num_heads, self.head_size).transpose(1, 2)
    v = self.linear_v(hidden_states).view(b, -1, self.num_heads, self.head_size).transpose(1, 2)
    scores = torch.matmul(q, k.transpose(-2, -1))
    if self.position_embeddings_type != "relative_key":  # adapter attention: no position term
        assert self.position_embeddings_type is None, self.position_embeddings_type
        scores = scores / (self.head_size ** 0.5)
        if attention_mask is not None:
            scores = scores + attention_mask
        h = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).reshape(b, -1, self.num_heads * self.head_size)
        return self.linear_out(h), None
    pos_l = torch.arange(q.shape[2], dtype=torch.long).view(-1, 1)
    pos_r = torch.arange(k.shape[2], dtype=torch.long).view(1, -1)
    dist = torch.clamp(pos_r - pos_l, -self.left_max_position_embeddings, self.right_max_position_embeddings)
    dist = dist + self.left_max_position_embeddings                                    # (T, T) in [0, L+R]
    rel = torch.matmul(q, self.distance_embedding.weight.t())                           # (b, h, T, L+R+1)
    rel = torch.gather(rel, 3, dist.unsqueeze(0).unsqueeze(0).expand(b, self.num_heads, -1, -1))
    scores = (scores + rel) / (self.head_size ** 0.5)
    if attention_mask is not None:
        scores = scores + attention_mask
    probs = torch.softmax(scores, dim=-1)
    h = torch.matmul(probs, v).transpose(1, 2).reshape(b, -1, self.num_heads * self.head_size)
    return self.linear_out(h), probs


def _conv_forward(self, hidden_states, attention_mask=None):
    """Wav2Vec2BertConvolutionModule.forward with the kernel-1 pointwise convs as linear layers (-> MatMul, which
    onnxruntime quantises to int8 MatMulInteger; ConvInteger has no int8-weight CPU kernel). Same math."""
    h = self.layer_norm(hidden_states)
    if attention_mask is not None:
        h = h.masked_fill(~attention_mask.bool().unsqueeze(-1), 0.0)
    pw1, pw2 = self.pointwise_conv1, self.pointwise_conv2
    if hasattr(pw1, "inv_s"):
        h = h * pw1.inv_s
    h = torch.nn.functional.linear(h, pw1.weight[:, :, 0], pw1.bias)                  # (b, T, 2C)
    h = torch.nn.functional.glu(h, dim=-1)                                              # (b, T, C)
    h = h.transpose(1, 2)
    h = torch.nn.functional.pad(h, (self.depthwise_conv.kernel_size[0] - 1, 0))
    h = self.depthwise_conv(h)
    h = self.depthwise_layer_norm(h.transpose(1, 2))
    h = self.activation(h)
    if hasattr(pw2, "inv_s"):
        h = h * pw2.inv_s
    return torch.nn.functional.linear(h, pw2.weight[:, :, 0], pw2.bias)


if a.smooth > 0:
    smooth_model(model, a.smooth, a.calib_n)
cm = model.wav2vec2_bert.encoder.layers[0].conv_module
assert cm.pointwise_conv1.kernel_size == (1,) and cm.pointwise_conv2.kernel_size == (1,) and cm.glu.dim == 1
w2vb.Wav2Vec2BertConvolutionModule.forward = _conv_forward
print("patched conv module (pointwise convs as linear)", flush=True)
if model.config.position_embeddings_type == "relative_key":
    w2vb.Wav2Vec2BertSelfAttention.forward = _attn_forward
    print("patched relative_key attention (gather form)", flush=True)
if checks:
    for c in checks:
        with torch.no_grad():
            lp = model(input_features=torch.from_numpy(c["x"])).logits[0].numpy()
        c["patched_maxdiff"] = float(np.abs(lp - c["torch"]).max())
        c["patched_agree"] = float((lp.argmax(-1) == c["torch"].argmax(-1)).mean())
        print(f"rewrite check {c['wav']}: max|diff| {c['patched_maxdiff']:.2e}, |logit| max {np.abs(c['torch']).max():.2f}, argmax agreement {c['patched_agree']:.4f}", flush=True)
    bad = [c["wav"] for c in checks if not c["patched_maxdiff"] <= a.max_rewrite_diff]
    if bad:
        raise SystemExit(f"BUILD STOPPED: the rewritten model is not the original one on {bad}")
if a.check_only:
    raise SystemExit(0)


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, input_features):
        return self.m(input_features=input_features).logits


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


td = Path(tempfile.mkdtemp(prefix="d-onnx-", dir=str(out.parent)))
fp32 = td / "model.fp32.onnx"
t0 = time.time()
torch.onnx.export(Wrap(model), (torch.randn(1, 300, 160),), str(fp32), input_names=["input_features"],
                  output_names=["logits"], dynamic_axes={"input_features": {1: "t"}, "logits": {1: "t2"}},
                  opset_version=17, do_constant_folding=True, dynamo=False)
meta["fp32_onnx_mb"] = sum(f.stat().st_size for f in td.iterdir()) / 1e6
print(f"exported fp32 onnx {meta['fp32_onnx_mb']:.1f} MB ({len(list(td.iterdir()))} files) in {time.time() - t0:.0f}s",
      flush=True)

so = ort.SessionOptions(); so.intra_op_num_threads = 4
s32 = ort.InferenceSession(str(fp32), so, providers=["CPUExecutionProvider"])
for c in checks:
    lo = s32.run(None, {"input_features": c["x"]})[0][0]
    c["fp32_maxdiff"] = float(np.abs(lo - c["torch"]).max())
    c["fp32_agree"] = float((lo.argmax(-1) == c["torch"].argmax(-1)).mean())
del s32
if any(not c["fp32_maxdiff"] <= a.max_rewrite_diff for c in checks):
    raise SystemExit(f"BUILD STOPPED: fp32 ONNX differs from the torch model: {[(c['wav'], c['fp32_maxdiff']) for c in checks]}")

t0 = time.time()
# quantise in a fresh process: in-process (torch + onnxruntime loaded together) it segfaulted on Windows
excl = [r["onnx"] for r in json.load(open(a.exclude))[:a.exclude_top]] if a.exclude and a.exclude_top else []
meta["excluded_nodes"] = excl
qcode = ("import sys, json; from onnxruntime.quantization import QuantType, quantize_dynamic; "
         "quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=getattr(QuantType, sys.argv[5]), "
         "per_channel=sys.argv[3] == '1', reduce_range=sys.argv[6] == '1', op_types_to_quantize=sys.argv[4].split(','), "
         "nodes_to_exclude=json.loads(sys.argv[7]), use_external_data_format=False)")
subprocess.run([sys.executable, "-c", qcode, str(fp32), str(out / "model.int8.onnx"), "1" if a.per_channel else "0",
                a.ops, a.weight_type, "1" if a.reduce_range else "0", json.dumps(excl)], check=True)
print(f"quantised in {time.time() - t0:.0f}s", flush=True)
if a.keep_fp32:
    Path(a.keep_fp32).mkdir(parents=True, exist_ok=True)
    for f in td.iterdir():
        shutil.move(str(f), str(Path(a.keep_fp32) / f.name))
shutil.rmtree(td, ignore_errors=True)

vocab = json.load(open(out / "vocab.json", encoding="utf-8"))
s8 = ort.InferenceSession(str(out / "model.int8.onnx"), so, providers=["CPUExecutionProvider"])
for c in checks:
    lo = s8.run(None, {"input_features": c["x"]})[0][0]
    c["int8_maxdiff"] = float(np.abs(lo - c["torch"]).max())
    c["int8_agree"] = float((lo.argmax(-1) == c["torch"].argmax(-1)).mean())
    c["text_torch"] = ctc_greedy(c["torch"], vocab)
    c["text_int8"] = ctc_greedy(lo, vocab)
    c["frames"] = int(c["x"].shape[1])
    del c["x"], c["torch"]
    print(json.dumps(c, ensure_ascii=False), flush=True)

meta["checks"] = checks
meta["size_mb"] = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
meta["model_int8_sha256"] = sha(out / "model.int8.onnx")
print(f"system folder: {meta['size_mb']:.1f} MB; model sha256 {meta['model_int8_sha256']}", flush=True)
json.dump(meta, open(out.parent / "build_meta.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
