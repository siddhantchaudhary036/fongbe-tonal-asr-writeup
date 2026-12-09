# Compute: GPU training and CPU inference

## Spend

| Item | Number |
|---|---|
| Modal spend logged per experiment, 22 Nov – 9 Dec | ≈ $515 (sum of per-entry cost fields plus two known under-logged runs) |
| Likely true Modal spend | up to ~$650: cost fields missed ~25 % of one cycle's cash |
| Kaggle (free T4×2) | ~60 session-hours found in the log (lower bound) |
| H100 price measured | $4.92/h |
| One full-data training run | $16–23 (H100, 4.3–5 h, 47–55k steps × 16 clips) |

The biggest lines:

| Run | GPU | Cost |
|---|---|---:|
| Whisper large-v3 teacher tuning (two sweeps) | H100 | ~$51 |
| heldout_acoustic_36 | H100 | $23 |
| heldout_acoustic_39 (final noisy student) | H100 | $23 |
| heldout_acoustic_41 (five-change bundle) | H100 | $22.4 |
| full_acoustic_34 (model A) | H100 | $21 |
| heldout_acoustic_37 | H100 | $16 |
| Gemma 4 E4B teacher | H100 | $16 |
| omniASR 1B teacher | H100 | $13.5 |
| full_acoustic_35 (model B, 50 fps) | Kaggle T4×2, ~21 h | $0 |

Two teachers never finished: **Voxtral 24B** was held because training it cost more than the remaining credit, and
**Nemotron 30B** died at weight load.

## Training throughput (w2v-BERT 2.0, 606M params, H100)

| Setting | s/step |
|---|---:|
| fp16, grad checkpointing, 8×2 micro-batches (GPU 26 % busy) | 1.66 |
| fp16, grad checkpointing, 16×1 | 0.98 |
| fp16, no checkpointing, 16×1 | 0.73 |
| **bf16 + TF32, no checkpointing, 16×1** | **0.29** |

bf16, TF32 and fp16 were changed together, so their separate contributions are unknown.

| GPU | s/step | $ per 1k steps |
|---|---:|---:|
| H100 | 0.29 | 0.34 |
| A100-80GB | 0.46 | 0.36 |
| L40S | 0.55 | 0.34 |

**Other step times:**

| Model / setup | Time per step | Notes |
|---|---|---|
| Kaggle T4×2 at 25 fps | 2.5 s | |
| Kaggle T4×2 at 50 fps | 2.2–2.4 s | |
| Whisper-small on H100 | 0.143 s | data wait 0.002 s; 30,475 steps in 73 min |
| Nemotron 30B (H100) | 2.92 s | 81.8 GB peak |
| Voxtral 24B (H100) | 1.70 s | |

**Pipeline:**
- Stage audio to local disk once: 16.7k WAVs in 7–58 s with 64 threads.
- Store audio as FLAC: 19.3 → 8.3 GB, lossless.
- Use 3 DataLoader workers; 7 were no faster.
- Size the container at 4 CPU / 24 GB; RAM peaked at ~10 GB.
- Cap each batch at 60 padded seconds, since attention memory grows with length².

## Operational rules learned the hard way

| Rule | Why |
|---|---|
| Checkpoint every ~5 minutes | A 1-hour interval plus a spend limit lost a pilot at step 1,400 of 1,800. |
| Launch with `modal deploy` + `.spawn()`, not `modal run --detach` | Killing the detached client cancelled the run 3 times. |
| `max_containers` ≤ 32, retries ≤ 1, test one input first | An uncapped `starmap` took all 250 containers in the workspace. |
| On Windows, kill the whole process tree, then check the container list | Orphans kept launching GPU jobs (~$4, 2 GPUs for 40 min). |
| `single_use_containers` for training | A warm container still held 68 GB of GPU memory; the next run hit out-of-memory at step 1. |
| Fresh containers after a redeploy | Warm containers ran stale code. |
| Time the data pipeline before launch; check GPU use in the first minutes | Slow CPU augmentation, downloads and file checks idled H100s. |
| Expect early preemption | Modal can preempt an H100 in its first minutes and restart it from the top. |

## CPU inference (one AVX2 thread)

**Acoustic model quantisation:**

| Variant | Size | Acoustic RTF | Score vs u8 |
|---|---:|---:|---:|
| ORT int8 u8 | 654 MB | 0.58–0.64 | – |
| **ORT int8 s8** | 653 MB | **0.47–0.48** | −0.0007 |
| ORT int4 | 428 MB | 0.83–0.85 | +0.0029 |
| OpenVINO int4 weights | 340 MB | 0.92–0.95 | +0.0053 |
| OpenVINO fp32 | 2,426 MB | 0.89–0.94 | – |
| OpenVINO static int8 | – | – | NaN outputs |

**Differences between CPU types:**

- fp32 output is bit-identical across instruction sets.
- int8 output matched on only 70–84 % of clips between AVX2 and AVX-512 VNNI hosts.
- Score drift between the two by variant: u8 0.00098, s8 0.00297, **s8 with `reduce_range` 0.00040** (shipped).
- VNNI hosts are ~2× faster (acoustic RTF 0.25 vs 0.40–0.58).

**Whisper-small rescorer:**

- Vocabulary pruned to 4,233 tokens.
- int8 encoder 96.5 MB + decoder 132.7 MB = 229 MB.
- Keys and values computed once for all candidates, and the encoder runs on the true clip length.
- Cost ~0.43 RTF (encoder 0.15 + scoring 8 candidates 0.28). It kept its full gain (int8 0.1148 vs reference 0.1150).

**Whisper size vs speed** (random weights, one core):
- Medium's encoder runs at RTF 0.22–0.29, against 0.065–0.093 for small.
- Turbo with 16 layers was too big (342 MB).
- Medium also lost to small on held-out data.

**Official checks:**

| System | RTF | Size | Peak RAM | Result |
|---|---:|---:|---:|---|
| int8 + LM + Whisper-small (first fit, 25 fps) | 0.998 | 900.6 MB | 1.59 GB | pass, no margin |
| run 39 (50 fps) + LM + Whisper, encoder pad 1 s | 0.761 | 849 MB | 1.55 GB | pass |
| #19 split picker + second pass cut 0.2 | 0.9515 | 857.5 MB | 1.62 GB | pass |
| #18 second pass cut 0.8 | 1.1465 | 857.5 MB | 1.57 GB | **fail** |
| q5 retrieval fix (faster host) | 0.8824 | 857.5 MB | 1.88 GB | pass |

**Speed rule:** only the official script on the slowest plausible CPU counts. A per-stage estimate of 0.87 was measured
at 1.148.
