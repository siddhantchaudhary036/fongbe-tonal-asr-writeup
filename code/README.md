# Code

Reference code from the competition, copied as it ran. **It is not a turnkey package.** It needs things this repo
cannot include:

- the competition data;
- the organisers' `syllabify.py` and `normalize.py` (from the competition page);
- trained weights;
- the LM;
- the retrieval cache.

The weights, LM and cache were all built from the confidential training data.

| Folder | File | What it does |
|---|---|---|
| `system/` | `infer.py` | The shipped CPU pipeline (submission #20 system, with the retrieval-query fix of #21). Two-pass candidates, exact CTC + LM + Whisper + retrieval evidence split into letters and tones, picker. One thread, numpy + onnxruntime. |
| | `infer_base.py` | Audio reading, log-mel front end in numpy, ONNX Runtime session setup (single thread). |
| | `lm_decode.py` | CTC prefix beam search with char n-gram shallow fusion, as packaged in the system. |
| | `rescore.py` | Int8 ONNX Whisper-small scoring of N-best candidates with a pruned vocabulary. |
| | `ctc_exact.py` | Exact CTC log-likelihood of a text under the logits (forward algorithm, batched). |
| | `retrieval.py` | Nearest-neighbour similarity of a candidate to the training text. |
| | `runaway_guard.py` | Collapses runaway repeated syllables. |
| `decoder/` | `ctc_decoder.py` | The decoder used for experiments and tuning. |
| | `kn_lm.py` | Modified Kneser–Ney n-gram LM in numpy (train, save, score). |
| | `build_lm.py` | Builds the character 12-gram from training transcripts. |
| `export/` | `build_onnx.py` | Exports the fine-tuned w2v-BERT 2.0 to ONNX and quantises it to int8 (s8, `reduce_range`). Asserts output equality before writing. |
| `train/` | `heldout_acoustic_37.py` | The full-data training script (Modal, H100, with bf16 / TF32 switches): 50 fps adapter, tone-mark vocabulary, `[NUM]` token, batches capped at 60 padded seconds, a checkpoint every 5 minutes. Run 39 (the noisy student) is this script with teacher labels added for the uncertain and external clips. |
