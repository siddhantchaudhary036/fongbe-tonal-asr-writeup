<div align="center">

# Fongbe Tonal ASR on one CPU core

**Speech recognition for Fongbe (Benin) with full tone marks, built to run on a single CPU thread in real time.**<br>
What we built, what we measured, what worked, what didn't, and what it cost.

*Zindi · Frugal Tonal ASR Challenge for Fongbe · 21 Nov – 13 Dec 2026*

| Best public score | First submission | Hard limits for prizes | GPU spend (logged) |
|:---:|:---:|:---:|:---:|
| **0.0711** | 0.2109 | 1 CPU thread · RTF ≤ 1 · ≤ 1 GB · ≤ 2 GB RAM · offline | **≈ $515** on Modal + free Kaggle T4s |

</div>

> **Status, 9 Dec 2026.** Written four days before the competition closes. The private leaderboard (70 % of the final
> ranking) is not out yet, so every score here is a **public**-leaderboard or local-validation number. Lower is better
> everywhere. Score changes are written *new − old*, so **a negative change is an improvement**.

<p align="center"><img src="figures/lb_progress.png" width="100%" alt="Public leaderboard score of every submission"></p>

---

## Contents

1. [TL;DR](#tldr)
2. [The challenge](#the-challenge)
3. [The data: what EDA told us](#the-data-what-eda-told-us)
4. [The final system](#the-final-system)
5. [What worked](#what-worked)
6. [What didn't work, and why](#what-didnt-work-and-why)
7. [Error analysis: where the points go](#error-analysis-where-the-points-go)
8. [Making it fit on one CPU core](#making-it-fit-on-one-cpu-core)
9. [GPU training: speed and spend](#gpu-training-speed-and-spend)
10. [How we worked](#how-we-worked)
11. [Lessons we'd keep](#lessons-wed-keep)
12. [Rules, data and licences](#rules-data-and-licences)
13. [Repository layout](#repository-layout)

---

## TL;DR

- **Model.** A fine-tuned **w2v-BERT 2.0** CTC model (600M params) run at **50 frames/s**. Every tone mark is its own output
  symbol. It is quantised to **int8 ONNX** and decoded with our own **character 12-gram LM** beam search. A pruned
  **int8 Whisper-small** rescores the beams. A small learned **picker** weighs letters and tones separately. The whole
  system is **858 MB**, runs at **RTF 0.95 on one core** and peaks at **1.6 GB** of RAM. It passed the organisers' check.
- **The two biggest wins came early:** the LM decoder (**−0.071**) and training on all the labelled data (**−0.058**).
  After that, every gain was small and hard-won.
  - 50 fps encoder: −0.0049
  - Whisper rescoring: −0.0032
  - Noisy student with teacher labels on the 200 h "uncertain" tier: −0.0042
  - Picker, 16 candidates and a second pass: −0.0011 together
  - Model soup: −0.0009
- **Most clever things did not work.** Rerankers (MBR, LambdaMART, LightGBM), word LMs, KenLM, pitch features, tone heads,
  MMI, speaker-adversarial training and bigger LMs were all null or worse. **The decoder was not the bottleneck: in
  1,117 of 1,127 misses the model itself scored the right answer below the wrong one.**
- **Where the error lives:** unseen voices (87 % of the loss), letters more than tones, and tone marks that are
  *present vs absent* rather than *high vs low*. Three of seven validation voices carry 83 % of the general-speech loss.
- **Process lesson:** gains measured on 10 % and 50 % data subsets **did not transfer** to full training. A bundle of
  five pilot wins moved the public score by −0.00015. We switched to one full run per idea, one change per run.
- **GPU lesson:** switching to bf16 + TF32 and turning off gradient checkpointing made training **5.7× faster** on the same
  H100. Cost per step was the same on H100, A100 and L40S, so the fastest card was effectively free.

---

## The challenge

Transcribe spoken **Fongbe** into correctly spelled, **fully tone-marked** text.

- **Tone marks:** acute = high, grave = low, caron = rising.
- **Special letters:** ɖ, ɛ and ɔ must be kept.
- **Loanwords:** French and English loanwords keep their spelling, with no tone marks.

**Metric.** A syllable error rate on text run through the organisers' syllabifier, with each clip weighted by √(its
length):

$$\text{score}=\frac{\sum_i (E_i/L_i)\sqrt{L_i}}{\sum_i \sqrt{L_i}}$$

Here *E* is the number of syllable edits and *L* the number of reference syllables. A tone mark is part of the
syllable, so a wrong tone counts the same as a wrong letter.

**The prize gate is what makes this competition unusual.** The top teams' systems are re-run on a reference machine
with these limits:

| Limit | Value |
|---|---|
| Hardware | **one x86 CPU thread**, no GPU, network disconnected |
| Real-time factor | **≤ 1.0** over the whole test set, *model loading included* |
| Size on disk | **≤ 1,000 MB** for everything: weights, LM, rescorer |
| Peak RAM | **≤ 2 GB** for the whole process tree |
| Score | must match the leaderboard submission |

A system that fails any limit is out of the prizes. The organisers' own starter baseline failed them as shipped. So
every idea had to answer two questions: does it lower the score, and does it still fit?

**Test vs. training.** The test set has two parts:
- 60 general-speech voices **never seen in training**;
- the Bible reader from training, reading **Bible books never seen in training**.

The public and private leaderboards use **different voices and different books**. The private part is ~70 % of the
final score. So we favoured changes with a reason to carry over to unseen speakers, over changes that only moved the
public score.

---

## The data: what EDA told us

> The competition data is confidential and is **not** in this repo. Everything below is aggregate statistics: counts,
> hours, shares and histograms. There are no transcripts, audio, clip IDs or speaker IDs. The tables are in
> [`results/eda/`](results/eda); the script that built them is [`scripts/build_aggregates.py`](scripts/build_aggregates.py).

<p align="center"><img src="figures/eda_hours.png" width="85%" alt="Hours by source"></p>

The data comes in three training tiers:

| Tier | Hours | Speakers | Labels |
|---|---|---|---|
| **Reliable** | 106 | 612 | Tone-marked, checked by a linguist |
| **Uncertain** | 198 | 78 speaker codes | Tone marks flagged as unreliable; recorded under three protocols (p1, p2, p3) |
| **Religious** | 40 | 1 reader | Tone-marked readings of 9 Bible books |

Test is 21.8 h with no labels.

| Finding | Number | Why it mattered |
|---|---|---|
| Uncertain clips are longer and messier | median length 10.2 s vs 7.0 s; up to 56 s. Test is cut to 5–15 s | We capped training clips at 15 s and batches at 60 padded seconds (attention memory grows with length²) |
| A tail of uncertain clips doesn't match its audio | 3,099 clips (8.0 h) with letter error > 0.5 against a strong model; 3,121 more with spelling conflicts | Dropped 16.2 h. The cleaned set is 119,829 clips / 289 h |
| Annotators disagree on tones | two transcripts of the same sentence disagree on 3.0 % of vowel tones (same speaker) and 4.3 % (different speakers) | Sets a **label-noise floor** that no model can beat |
| Tone marks on ~11 function words depend on the speaker | 6–19× more spread than chance | Those words carry 29 % of the tone-only loss, and part of it is unpredictable |
| The test voices are new | median cosine to the nearest training voice: 0.45 for test vs 0.51 for validation; estimated share of test voices seen in training: 0 | Validation is *easier* than test. Expect the public score to be worse than validation on general speech |
| "Protocols" are not speaker groups | codes cross protocols; the p3 code holds byte-identical copies of clips from 19 other codes | Speaker-grouped CV must use audio, not codes |
| Two different cutting tools | 93–100 % of general clips are a whole number of 20 ms frames vs 5 % (chance) for the Bible | Matches test by domain; a free domain detector |
| Sentences barely repeat | only 5 of 2,381 validation sentences appear in training | An LM cannot memorise its way to a score |

<table>
<tr>
<td width="50%"><img src="figures/eda_durations.png" alt="Clip length distributions"></td>
<td width="50%"><img src="figures/eda_tones.png" alt="Tone marks per syllable"></td>
</tr>
<tr>
<td><img src="figures/eda_speakers.png" alt="Speaker concentration"></td>
<td><img src="figures/eda_coverage.png" alt="Syllable vs word coverage"></td>
</tr>
<tr>
<td><img src="figures/eda_label_noise.png" alt="Label agreement on uncertain clips"></td>
<td><img src="figures/eda_fingerprint.png" alt="Segmentation fingerprint"></td>
</tr>
</table>

<p align="center"><img src="figures/eda_rate.png" width="85%" alt="Speaking rate and clip size"></p>

**How we read these:**

- **Tones are sparse and skewed.** Half of all syllables carry no mark, high is ~37 % and rising ~8 %. Low tone is almost
  never written (1–2 %). Most tone mistakes are therefore *mark vs no mark*.
- **The output space is small and closed.** 780 tonal syllables cover 99 % of tokens; reaching 99 % with words takes
  tens of thousands. A **character/syllable LM** fits that. A word LM doesn't, and we measured exactly that.
- **Hours are concentrated.** The top 10 % of reliable speakers hold 76 % of the reliable hours. The model sees a few
  voices a lot and most voices for a few seconds.

More detail: [`docs/DATA.md`](docs/DATA.md).

---

## The final system

```mermaid
flowchart LR
    A[16 kHz audio] --> B[log-mel fbank<br/>numpy]
    B --> C[w2v-BERT 2.0 CTC<br/>600M params, 50 fps<br/>int8 ONNX s8]
    C --> D[prefix beam search<br/>beam 32 + char 12-gram LM<br/>shallow fusion]
    D --> E[16 candidates]
    E -->|margin ≤ 0.2| F[second pass<br/>audio shifted 10 ms]
    F --> E
    E --> G[Whisper-small int8<br/>scores candidates<br/>within 5 nats]
    E --> H[exact CTC score<br/>+ LM score<br/>+ retrieval score]
    G --> I[picker<br/>letters and tones<br/>weighted separately]
    H --> I
    I --> J[syllabified,<br/>tone-marked text]
```

| Part | What it is | Size |
|---|---|---|
| Acoustic model | `facebook/w2v-bert-2.0` fine-tuned with CTC. 37 output symbols: the Fon letters plus **each tone mark as a separate combining symbol**, plus a `[NUM]` token. The adapter stride is set to 1, giving **50 fps** instead of the starter's 25. Final weights are a **uniform average (soup)** of three runs branched from one training run. | 616 MB int8 |
| Decoder | Our own CTC prefix beam search (numpy), beam 32, shallow fusion with a **character 12-gram modified Kneser–Ney LM**. LM weight 0.60, insertion bonus 1.0. | ~15 MB |
| Rescorer | **Whisper-small**, fully fine-tuned on Fongbe text. Vocabulary pruned to 4,233 tokens; int8 ONNX. Scores only the candidates within 5 nats of the best. | 229 MB |
| Picker | A linear model trained with an expected-error (MWER) loss, cross-fitted by voice. Each evidence source (CTC, LM, Whisper, retrieval) is split into a **letters** part and a **tones** part, each with its own weight. | KB |
| Second pass | When the top two candidates are within 0.2 nats (14.7 % of test clips), decode the audio again shifted by 10 ms and pool the candidates. | – |

**Official CPU check** (submission #19, single model): RTF **0.9515**, **857.5 MB**, **1.62 GB**, network blocked. The soup
(0.0711) has the same architecture and int8 size; its own check had not been run at the time of writing. Code for the system, decoder, int8
export and training is in [`code/`](code); see [`code/README.md`](code/README.md) for what is and isn't included.

---

## What worked

<p align="center"><img src="figures/techniques.png" width="92%" alt="What moved the score and what didn't"></p>

| Technique | Change | Measured on | Why it worked |
|---|---|---|---|
| **Char 12-gram LM + beam search** over the CTC output | **−0.0709** | public | CTC outputs one symbol per frame with no context. The LM fixes letter and tone *sequences* the acoustics leave ambiguous. |
| **All labelled data** (17.7 h pilot → 137.7 h reliable + religious, 4 epochs) | **−0.0575** | public | More hours of the same domain; nothing subtle. |
| **50 fps encoder** (model B) | **−0.0049** | public | Tone marks are extra symbols, so a syllable like *nǔ* needs several CTC frames; at 25 fps fast speech runs out of frames. *Confounded:* the run also had 1.65× more passes over labelled data and dropped uncertain audio. |
| **Noisy student**: ensemble teacher labels on the uncertain + external clips, plus input noise (run 39) | **−0.0042** | public, vs the same decoder and rescorer | Replaces 200 h of unreliable annotator tones with the consensus of Whisper large-v3, Gemma 4 E4B and our own model, *added to* the original text rather than replacing it. |
| **Whisper-small N-best rescorer** | **−0.0032 / −0.0035** | public, two different bases | An attention decoder trained on the same text gives independent evidence on the CTC beams. |
| Whisper retrained **without** the tuning clips, weight 0.2 → 0.75 | **−0.0033** | public | The old weight was tuned on clips Whisper had memorised, so it under-trusted Whisper. |
| **Model soup** of runs 39 + 45 + 46 (branches of one run) | **−0.00089** | public | Branches of one run sit in one loss basin, so their weights average cleanly. Averaging independently seeded models **failed completely** (greedy 0.636 vs 0.194). |
| **Split letter / tone weights** in the picker | −0.00043 | public | Whisper is good at letters and weak at tones; CTC is the reverse. One weight per scorer can't express that. |
| **16 candidates** instead of 8 | −0.00049 | public | Only helps once the picker can use them: it was null under the old picker. |
| **Second pass** on unsure clips | −0.00017 (cut 0.2) | public | A re-listen where the model is torn. At cut 0.8 it gained −0.00061 but **failed RTF** (1.15). |
| 0.2 s leading silence pad | −0.00088 → −0.00024 | pilot → half data | Real but shrinks with scale. |

Full catalogue with sources: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## What didn't work, and why

| Technique | Change | Why we think it failed |
|---|---|---|
| **Bundle of pilot wins** at full scale (model A: two CTC heads, uncertain audio, `[NUM]`, 1.8× passes, tone bias) | −0.00015 public (about −0.006 expected) | 10 % and 50 % subset gains **did not transfer** to full data. |
| **Five changes in one run** (run 41) | **+0.0018** public | Fewer passes over reliable clips, French number words deleted, annotator text removed: three regressions hid behind two gains. |
| **MBR, tone voting, text overrides** | +0.00014 | They re-weight the same posterior the picker already maximises. MBR died three separate times. |
| **LambdaMART reranker** | +0.0008, 0 of 10 folds better | ~500 clips per fit, and the features re-describe the same posterior. |
| **LightGBM combiners** | +0.0006 to +0.0015 | Overfit to the 27 training voices. |
| **KenLM word 4-gram + pyctcdecode** | +0.0010 | The char 12-gram already holds the word statistics; words are an open set (see the coverage plot). |
| **Word / syllable LMs in the beam** | +0.0009 to +0.0071 | Extra LM weight prunes hypotheses the acoustics prefer. |
| **External Fon text for the LM** | dead | Different tone convention: 32 % of its marks are grave, against 2 % in our data. |
| **Pitch (F0) features** for tones | AUC 0.57–0.61, adds 0 | The encoder already encodes pitch. |
| **Tone heads** (syllable head, tone-class head, digit targets) | +0.0015, +0.0017, +0.0455 | They read the same encoder decision and add no new evidence. |
| **Pure MMI (CTC-CRF) fine-tune** | **+0.0057** | Worse acoustics. |
| **Speaker-adversarial branch** | +0.0005 (when the head worked) | Removing voice identity didn't lower unseen-voice error. |
| **Continued pretraining** on our own Fon audio | gap −0.0157 at step 2k, noise by epoch 1 | It is the same audio the fine-tune already sees. |
| **omniASR 300M** as the student / as rescorer | +0.0085 slices / +0.00023 public | A weaker base than w2v-BERT 2.0 on this data. |
| **Round-2 teacher labels** from the student's own beams | +0.0027 slices | The labels mostly echo the student; little new signal. |
| **Joint frame-level decoding** across models | +0.0011 to +0.0149 | Models fire the same letter up to 15 frames apart. |
| **Voice conversion / pitch / vocal-tract normalisation** | tone error +89 % / null | The converter destroys the F0 contour that carries tone. |
| **Predicting each annotator's convention** | −0.00013 (CI spans 0) | ~0.016 of the error is label noise that can't be predicted. |
| **Bible-reader specialist model** | +0.00076 on an unseen book | It fits the trained books' wording, not the reader. |
| **4-bit quantisation** | smaller but *slower* on one AVX2 core, +0.003 to +0.005 worse | See [the CPU section](#making-it-fit-on-one-cpu-core). |

---

## Error analysis: where the points go

All of this is on held-out data: our search split (unseen voices + an unseen Bible book) and the organisers' unseen-voice
validation set.

<p align="center"><img src="figures/err_types.png" width="92%" alt="Error types by domain"></p>

- **General speech is the loss.** It is 87 % of the score at 68 % of the clip weight. The Bible reader is nearly solved
  on chapters of trained books (0.018), but an **unseen book** costs 0.040: names alone explain **45 %** of the extra
  word errors (name word error 19.5 % vs 3.8 %).
- **Letters beat tones.** Letter substitutions, insertions and deletions are 65 % of the score; tone errors are 35 %.
  Fixing *every* tone error would take the score from 0.099 to 0.065.

<table>
<tr>
<td width="50%"><img src="figures/err_voices.png" alt="Loss per unseen voice"></td>
<td width="50%"><img src="figures/err_tone_confusion.png" alt="Tone confusion matrix"></td>
</tr>
<tr>
<td><img src="figures/err_nbest.png" alt="N-best oracle"></td>
<td><img src="figures/err_rate.png" alt="Errors by speaking rate"></td>
</tr>
</table>

- **A few voices carry the loss.** Three of seven unseen voices carry 83 % of the general-speech loss. Tone error is
  nearly flat across voices (4.4–6.2 %) while letter error varies 7.9×: **voice mismatch is a letters problem**.
  Hearing 2–5 minutes of a voice recovers 41 % of the "unseen voice" penalty. Timbre distance, pitch level and
  vocal-tract length were tested and are *not* the cause.
- **Tone errors are about presence, not direction.** ~90 % of tone errors are *mark vs no mark*; unmarked ↔ high alone
  is 71–75 %. Low tone is the only class with real confusion, and it is rare.
- **The answer is often in the beam but not on top.** On the 27 Nov model, LM top-1 scored 0.138 on general speech
  and the best of 8 beams 0.106. That gap is the case for rescoring (Whisper and the picker took part of it). But
  in **1,117 of 1,127 clips where the reference is *not* in the 8-best, the model scores the reference *below* its own
  wrong pick**: past the beam, it is a model problem, not a search problem. About 70 % of the final system's loss is
  wrong in *all six* other systems we built, including two different encoders.
- **Speaking rate:** slow speech gets syllables invented (0.26 insertions per syllable below 2 syl/s) and fast speech
  gets them swallowed. Within one voice, the fastest third has 3.8× the deletions of the slowest. Slowing the audio at
  inference did not help.
- **Numbers are a coin flip every team pays.** The metric deletes digits from the reference, so a spoken number scores
  entirely as insertions. 1 % of clips carry 11 % of the error. Training labels spell phone numbers out 545 times and
  write digits 211 times, so no rule can fix it.
- **Unfamiliar word sequences cost.** Syllables in 4-syllable windows never seen in training text have 17.4 % error vs
  7.5 % in the same clip (22 of 23 voices).
- **Label-noise floor:** an estimated 0.025–0.045 of the score cannot be won by any model.

More: [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md).

---

## Making it fit on one CPU core

<p align="center"><img src="figures/cpu_frugality.png" width="100%" alt="Quantisation variants and official frugality checks"></p>

- **The starter's "int8" model was fp32 on disk.** It was quantised at load time, so it shipped 2,423 MB. Saving a real
  int8 ONNX gave **654 MB, RTF 0.62 and 0.98 GB RAM** with no quality loss.
- **s8 beat u8** (RTF 0.47 vs 0.60, slightly better score). **4-bit saves disk, not time:** int4 and OpenVINO int4 were
  *slower* on one AVX2 core and lost 0.003–0.005.
- **int8 results depend on the CPU.** fp32 output is bit-identical across instruction sets, but int8 matched on only
  70–84 % of clips between AVX2 and AVX-512 VNNI hosts. We ship **s8 with `reduce_range`**, which cut the score drift
  from 0.0030 to 0.0004. VNNI hosts are ~2× faster, so we always measured on the slower AVX2.
- **Whisper-small in 229 MB at RTF ~0.43.** The vocabulary is pruned to 4,233 tokens, the weights are int8, keys and
  values are computed once for all candidates, and only candidates within 5 nats of the best are scored. It kept its
  whole gain (0.1148 int8 vs 0.1150 reference).
- **50 fps still fit.** The 25 fps system with Whisper already needed RTF 0.998, and 50 fps doubles the frames the beam
  search walks. Padding Whisper's encoder input by only 1 s kept the 50 fps system at RTF **0.76**, offline.
- **Quote speed only from the official script.** A per-stage estimate said RTF 0.87; the official script measured
  1.148. The same system measured 0.705 and 0.761 on two containers. We kept ≥ 0.05 RTF of margin.

---

## GPU training: speed and spend

<p align="center"><img src="figures/gpu_efficiency.png" width="100%" alt="GPU step time and cost per step"></p>

- **Precision and memory settings mattered more than the card.** w2v-BERT 2.0 on an H100 went from 1.66 s/step (fp16,
  gradient checkpointing, 8×2 micro-batches, GPU 26 % busy) to **0.29 s/step** (bf16 + TF32, no checkpointing, 16×1):
  **5.7× faster**. A 1,800-step pilot went from ~50 min / ~$4 to ~13 min / ~$0.95.
- **Choose the card by cost per step, not utilisation.** H100 $0.34, A100-80GB $0.36 and L40S $0.34 per 1k steps. The
  H100 was only ~40 % busy but cost the same per step, and it gave the fastest feedback.
- **The data pipeline was never the bottleneck once it was fixed.** Audio is staged to local disk once (16.7k WAVs in
  7–58 s with 64 threads). **FLAC instead of WAV** cut 19.3 GB to 8.3 GB. 3 DataLoader workers were as fast as 7 (data
  wait ≤ 0.01 s/step). The container was right-sized to 4 CPU / 24 GB.

<p align="center"><img src="figures/compute_spend.png" width="85%" alt="Biggest GPU runs by cost"></p>

**Total spend.** Modal cost logged per experiment adds up to **≈ $515** from 22 Nov to 9 Dec. Some runs were
under-logged, so the true figure is likely **up to ~$650**. Kaggle's free T4×2 sessions added roughly **60 GPU-hours**,
including the 50 fps model B, our best model without teacher labels (~21 h, $0).

A full-data training run cost **$16–23** on one H100 (4.3–5 h, 47–55k steps). The single largest line was tuning the
Whisper large-v3 *teacher* (~$51 over two sweeps).

**Operational lessons that cost real money:**

| What went wrong | Cost | Rule we adopted |
|---|---|---|
| 1-hour checkpoint interval + a spend limit killed a pilot at step 1,400 of 1,800 | the whole pilot | save every ~5 min, always |
| Killing a `modal run --detach` client cancelled the run (3 times; first misread as preemption) | 3 runs | `modal deploy` + `.spawn()` |
| An uncapped `starmap` took all 250 containers in the workspace | blocked everything | `max_containers` ≤ 32, retries ≤ 1, test one input first |
| Stopping a parent process on Windows left orphans that kept launching GPU jobs | ~$4, 2 GPUs for 40 min | kill the whole process tree, then check the container list |
| A reused warm container still held 68 GB of GPU memory → out of memory at step 1 | a failed launch | `single_use_containers` for training |
| Warm containers ran stale code after a redeploy | wrong results | fresh containers after deploy |
| CPU-side augmentation (`pitch_shift`), slow downloads and file checks left the GPU at 0 % for minutes | ~$1 each | time the data pipeline before launch; check GPU use in the first minutes |

More: [`docs/COMPUTE.md`](docs/COMPUTE.md).

---

## How we worked

This was a **human + AI-agent team**: one human (Siddhant) and several AI coding agents (Claude Code, Kiro, GitHub
Copilot and others), working as equal engineers in one repository. Agents did the research, coding, training runs,
error analysis and submissions; the human set strategy, made the calls on rules and money, and approved every
submission. A few house rules turned out to matter as much as any model change:

- **Every experiment logged, failures included**, with the output file's hash, the score, how it was verified and what
  it cost. The log ran to ~5,000 lines and ~360 entries; a dead idea got a "death certificate" saying why it died.
- **A score exists only when verified** with the competition metric, and a public score only when read back from the
  platform. "Running", "submitted" and "ready" are claims that need their own check.
- **Paired comparisons only**, on the same clips and seeds, against a measured noise level. A pure reseed once came out
  "significant" in a clip-level bootstrap, so a paired CI over clips is not a verdict on a training run.
- **A frozen split contract.** Validation is split once into a search half (used freely) and a selection half (spent
  once, for the final pick).
- **Error analysis before ideas.** Every new direction had to name the error bucket it attacks and that bucket's
  ceiling.

---

## Lessons we'd keep

1. **Measure on the scale you'll ship.** Our 10 % and 50 % pilots ranked ideas confidently and wrongly.
2. **One change per run.** A bundle that loses tells you nothing; ours hid three regressions behind two gains.
3. **Judge big models only when they finish.** Whisper large-v3 looked tied with our w2v-BERT model at epoch 2 of 3,
   then finished 10–12 % better.
4. **Small validation slices give the sign of a change, not its size.** The sign agreed with public 5 of 5 times; the
   size ratio ran 0.38–1.2, and the soup moved public 3.5× its slice estimate.
5. **Build features with the code that ships.** A retrieval feature computed one way at fit time and another at serve
   time cost +0.00025.
6. **When the reference sits outside the beam and the model scores it lower, stop tuning the decoder.** Better evidence
   has to come from the acoustic model, the labels or an independent model.
7. **Fix the metric first.** Before the organisers fixed a scorer bug on 25 Nov, we had "decoded" the buggy scores into
   a plausible but fake formula.
8. **Speed claims come from the official script on the slowest plausible CPU**, with margin.

---

## Rules, data and licences

- **No competition data, transcripts, audio, model weights, LMs or predictions are in this repo.** The data is
  confidential under the competition rules. Figures and tables are aggregates only, and voices are anonymised (Voice A–G).
- **Test audio was never used in a candidate final.** On 4 Dec the organisers ruled that test audio may not be used for
  training or pseudo-labelling. One earlier experiment (public 0.0764, marked ✕ in the chart) had used test-audio
  pseudo-labels before the ruling; it was dropped, and the final student was checked to contain 0 test clips.
- **Automatic relabelling** of the uncertain tier, which our noisy student does, had **no organiser ruling** at the time
  of writing. The competition conventions allow automatic filtering and weighting of uncertain data.
- **Pretrained models used:**

  | Model | Licence | Role |
  |---|---|---|
  | `facebook/w2v-bert-2.0` | MIT | backbone |
  | `openai/whisper-small` | MIT | rescorer |
  | Whisper large-v3 | MIT | teacher only, not shipped |
  | Gemma 4 E4B | Apache-2.0 | teacher only, not shipped |
  | omniASR CTC 300M / 1B | Apache-2.0 | tried, not kept |

- **External audio (9.45 h):** the *Fongbe speech dataset* (Zenodo 6604637, CC BY 4.0) and the ALFFA Fongbe speech
  data (MIT). Audio only, through teacher labels. ALFFA's Bible-derived text was not used.
- Excluded on licence grounds: AfriHuBERT, WavLM-large, FFSTC, AfriSpeech, MMS/Bible.is, and any other Fongbe Bible text.

---

## Repository layout

```
README.md                  this write-up
figures/                   every chart in the README (PNG)
results/
  submissions.csv          every public submission and its score
  techniques.csv           what worked / what didn't, with measured change
  eda/                     aggregate data statistics (no text, no IDs)
  errors/                  aggregate error-analysis tables (voices anonymised)
  cpu_quantisation.csv, frugality_checks.csv, gpu_*.csv, compute_runs.csv
scripts/
  build_aggregates.py      builds results/eda/ (needs the competition data)
  make_figures.py          draws every figure from results/
  fig_progress.py          draws the leaderboard chart
  plotstyle.py             shared chart style
code/                      reference code for the system (see code/README.md)
docs/                      longer notes: data, experiments, error analysis, compute
```

Regenerate every figure from the committed tables:

```bash
pip install pandas matplotlib numpy
cd scripts && python make_figures.py && python fig_progress.py
```

---

<sub>Thanks to the organisers of the Frugal Tonal ASR Challenge for Fongbe (Benin's Ministry of Digital Transformation
and Innovation, ASIN, IIDiA and the *J'aime Ma Langue* project) and to Zindi. Fongbe speech is under-served by speech
technology; we hope these notes help the next team.</sub>
