<div align="center">

# Fongbe Tonal ASR on one CPU core

**Speech recognition for Fongbe (Benin) with full tone marks, built to run in real time on a single CPU thread.**<br>
A research write-up: what we built, how we measured it, what worked, what didn't, and why.

*Zindi · Frugal Tonal ASR Challenge for Fongbe · 21 Nov – 13 Dec 2026*

| Best public score | First submission | Hard limits for prizes | Experiments logged | GPU spend (logged) |
|:---:|:---:|:---:|:---:|:---:|
| **0.0711** | 0.2109 | 1 CPU thread · RTF ≤ 1 · ≤ 1 GB · ≤ 2 GB RAM · offline | **374** | **≈ $515** on Modal + free Kaggle T4s |

</div>

> **About the numbers.** The competition closed on 13 Dec 2026. Every score in this write-up is a **public**-leaderboard
> or local-validation number; the private leaderboard (70 % of the final ranking) uses other voices and books. Lower is
> better everywhere. Score changes are written *new − old*, so **a negative change is an improvement**.

<p align="center"><img src="figures/lb_progress.png" width="100%" alt="Public leaderboard score of every submission"></p>

---

## Abstract

Fongbe is a tonal language with about two million speakers and almost no speech technology. This challenge asks for
**fully tone-marked** transcripts and gates the prizes on a frugal deployment: **one CPU thread, real time including
model loading, under 1 GB on disk and 2 GB of RAM, offline**. We fine-tuned **w2v-BERT 2.0** with CTC, making **each tone
mark a separate output symbol** and running the encoder at **50 frames/s**. We quantised it to **int8 ONNX** and decoded it
with a **character 12-gram Kneser–Ney LM**. An **int8 Whisper-small** rescores the beams, and a small learned picker
weighs **letters and tones separately**. The acoustic model is trained as a **noisy student** of an ensemble teacher and
**weight-averaged** across three branches of one run. The system scores **0.0711** on the public leaderboard, down from
0.2109. It is **858 MB**, runs at **RTF 0.95 on one core** and peaks at **1.6 GB**.

Three results generalise beyond this competition:

1. **The decoder was not the bottleneck.** In 1,117 of 1,127 errors where the reference was outside the 8-best, the model
   scored the reference *below* its own wrong answer. Past the beam, gains have to come from the acoustic model, the
   labels or an independent model.
2. **Cheap estimates mislead.** Gains on 10 % and 50 % data pilots overstated full-scale gains by up to **40×**. A pure
   reseed passed a paired-bootstrap significance test. Small validation slices got the *sign* right 6 times out of 6,
   but missed the *size* by up to 3.6×.
3. **The error is mostly letters on unseen voices, not tones.** Unseen voices carry 87 % of the loss and letters 65 %.
   Most tone errors are *mark vs no mark*, not *high vs low*. An estimated 0.025–0.045 of the score is label noise that
   no model can win.

---

## What made this system work

Most of the score came from reading the data closely, then building the model around what we found. Each row below is
one technique: the observation that led to it, what we built and what it was worth.

| # | What the data or the errors showed | What we built | Result |
|---|---|---|---|
| 1 | Tone is a **separate layer** on top of the letters. Half of all syllables carry no mark, and **780 tonal syllables cover 99 %** of tokens. | **Tones as their own output symbols.** Text is decomposed into Unicode NFD, so *ǒ* becomes *o* + a combining caron. The CTC head predicts 37 symbols. Each tone is learned once and shared by every vowel. | A small output layer, and later a way to score letters and tones **separately** (row 5). |
| 2 | Tone marks are extra symbols, so a syllable like *nǔ* needs several CTC frames. On fast speech, 25 frames/s ran out of room. | Set the w2v-BERT 2.0 adapter stride to 1, giving **50 frames/s**. | **−0.0049** public (confounded with other changes in that run). It still fit the CPU budget at RTF 0.76. |
| 3 | Words are an **open set**: only **5 of 2,381** validation sentences appear in training. The syllable inventory is closed. | A **character 12-gram modified Kneser–Ney LM**, fused into our own numpy CTC prefix beam search. A word 4-gram was the control. | **−0.0709**, the largest single gain. The word LM made things *worse* (+0.0010). |
| 4 | The 200 h "uncertain" tier is noisy. Annotators disagree on **3–4 % of vowel tones**, and **3,099 clips** don't match their audio. | A **noisy student**. Whisper large-v3, Gemma 4 E4B and our own model label the noisy audio, and their consensus is **added to** the annotators' text rather than replacing it. | **−0.0042** public. Held-out letters fell 9 % and tone errors 14 %, so the teachers fixed letters too. |
| 5 | Whisper is strong on **letters** and weak on **tones**; CTC is the reverse. A single weight per model can't use both. | **Whisper-small rescores the CTC beams**: pruned to 4,233 tokens, int8, keys and values computed once per clip. A picker trained with an expected-error loss gives **letters and tones separate weights**. | **−0.0032 / −0.0035** from the rescorer on two bases, plus −0.0004 from the split. |
| 6 | Branches of one training run sit in one loss basin; independently seeded models don't. | A **model soup**: a uniform average of three branches of one run. | **−0.0009**, our best score (0.0711). Averaging independent seeds broke the model (greedy 0.636 vs 0.194). |
| 7 | int8 outputs **differ between CPUs**: only 70–84 % of clips matched between AVX2 and AVX-512 VNNI. | Signed int8 with `reduce_range`, always timed on the slower AVX2 core. | Score drift between CPUs fell from 0.0030 to **0.0004**. Shipped at RTF 0.95, 858 MB and 1.6 GB of RAM. |

### Reading the data before modelling

These findings came from exploratory analysis before training. Each one changed a decision:

- **Test voices are new.** A speaker-embedding comparison put test voices further from training than validation voices
  (median cosine 0.45 vs 0.51). So validation is easier than test, and we preferred changes that should carry over to
  unseen voices.
- **"Speaker codes" are not speakers.** One code held byte-identical copies of clips from 19 other codes, so
  speaker-grouped cross-validation had to group by audio, not by code.
- **Two cutting tools left a fingerprint.** 93–100 % of general-speech clips are a whole number of 20 ms frames,
  against 5 % for the Bible reader. That gave a free domain detector.
- **Label noise sets a floor.** Annotators disagree with each other, so an estimated 0.025–0.045 of the score cannot be
  won by any model.

### Knowing when to stop tuning

Error analysis told us where the remaining points were, and where they weren't:

- **The decoder was not the bottleneck.** In 1,117 of 1,127 clips where the reference was not among the 8 best beams,
  the model scored the reference *below* its own wrong answer. A wider beam or a better decoder can't fix that. So we
  moved effort to the acoustic model, the labels and an independent rescorer.
- **Letters on unseen voices, not tones, carry the loss.** General speech is 87 % of the score and letters 65 %. About
  90 % of tone errors are *mark vs no mark*, not *high vs low*.
- **Cheap tests mislead.** Pilot gains on 10 % and 50 % of the data overstated full-scale gains by up to 40×, and a
  pure reseed passed a paired-bootstrap test. We moved to one full-scale run per idea and one change per run.

The rest of this write-up gives the evidence for each row, and the 68 ideas that did not work.

---

## Key findings at a glance

| # | Finding | Evidence |
|---|---|---|
| 1 | **Two steps gave 92 % of the total improvement**: a character LM (−0.071) and all labelled data (−0.058). The other eight kept steps gave 8 %. | [Attribution](#where-the-improvement-came-from) |
| 2 | **Teacher labels beat annotator tones on noisy data.** Held-out error was lower at almost every checkpoint, and letters fell too, not only tones. Public −0.0042. | [Training curves](#the-noisy-student-in-training) |
| 3 | **Separate letter and tone weights** let a rescorer that is good at letters (Whisper) and one that is good at tones (CTC) both contribute. | [What worked](#what-worked) |
| 4 | **The beam holds better answers, but the model ranks them lower.** The 8-best oracle is 0.106 against 0.138 for top-1 on general speech. Beyond the beam, the model prefers its own errors. | [Error analysis](#error-analysis-where-the-points-go) |
| 5 | **Pilots overstate; slices give the sign.** Up to 40× overstatement at 10 %/50 % scale; sign right 6/6 on validation slices, size off by up to 3.6×. | [Measurement](#how-we-knew-a-gain-was-real) |
| 6 | **int8 is not portable.** Outputs matched on only 70–84 % of clips between AVX2 and AVX-512 VNNI CPUs. Signed int8 with `reduce_range` cut the score drift from 0.0030 to 0.0004. | [CPU](#making-it-fit-on-one-cpu-core) |
| 7 | **4-bit saved disk but not time.** It was slower than int8 on one AVX2 core and lost 0.003–0.005. | [CPU](#making-it-fit-on-one-cpu-core) |
| 8 | **Precision settings beat hardware.** bf16 + TF32 with no gradient checkpointing made training 5.7× faster on the same H100. Cost per step was equal across H100, A100 and L40S. | [GPU](#gpu-training-speed-and-spend) |

---

## Contents

0. [What made this system work](#what-made-this-system-work)
1. [The problem](#the-problem)
2. [The data: what EDA told us](#the-data-what-eda-told-us)
3. [The final system](#the-final-system)
4. [Where the improvement came from](#where-the-improvement-came-from)
5. [What worked](#what-worked) · [What didn't](#what-didnt-work-and-why)
6. [Error analysis: where the points go](#error-analysis-where-the-points-go)
7. [How we knew a gain was real](#how-we-knew-a-gain-was-real)
8. [Making it fit on one CPU core](#making-it-fit-on-one-cpu-core)
9. [GPU training: speed and spend](#gpu-training-speed-and-spend)
10. [How we worked: a human + AI-agent research team](#how-we-worked-a-human--ai-agent-research-team)
11. [Limitations and threats to validity](#limitations-and-threats-to-validity)
12. [Open questions](#open-questions)
13. [Lessons we'd keep](#lessons-wed-keep)
14. [Rules, data and licences](#rules-data-and-licences) · [Reproducing the figures](#reproducing-the-figures) · [Citation](#citation) · [References](#references)

---

## The problem

### Fongbe in one paragraph

Fongbe (Fɔ̀ngbè, or Fon) is a Gbe language of the Niger–Congo family. It is spoken mainly in southern Benin by about two
million first-language speakers. It is **tonal**: pitch changes meaning, so a transcript without tones is incomplete.
The written standard marks tone with diacritics:
- acute = high;
- grave = low;
- caron = rising.

The alphabet adds **ɖ, ɛ and ɔ** to the Latin letters. French and English loanwords are common in everyday speech and
keep their own spelling. Before this challenge, public Fongbe speech corpora were small (for example ALFFA;
[Laleye et al., 2016](#references)).

### The task

Transcribe spoken Fongbe into correctly spelled, **fully tone-marked** text.

**Metric.** A syllable error rate on text run through the organisers' syllabifier, with each clip weighted by √(its
length):

$$\text{score}=\frac{\sum_i (E_i/L_i)\sqrt{L_i}}{\sum_i \sqrt{L_i}}$$

Here *E* is the number of syllable edits and *L* the number of reference syllables. A tone mark is part of the
syllable, so a wrong tone costs as much as a wrong letter.

### The frugality gate

This is what makes the competition unusual. The top teams' systems are re-run on a reference machine with these limits:

| Limit | Value |
|---|---|
| Hardware | **one x86 CPU thread**, no GPU, network disconnected |
| Real-time factor | **≤ 1.0** over the whole test set, *model loading included* |
| Size on disk | **≤ 1,000 MB** for everything: weights, LM, rescorer |
| Peak RAM | **≤ 2 GB** for the whole process tree |
| Score | must match the leaderboard submission |

A system that fails any limit is out of the prizes. The organisers' own starter baseline failed them as shipped. So
every idea had to answer two questions: does it lower the score, and does it still fit?

### Distribution shift

The test set has two parts:
- 60 general-speech voices **never seen in training**;
- the Bible reader from training, reading **Bible books never seen in training**.

The public and private leaderboards use **different voices and different books**, and the private part is ~70 % of the
final score. So we favoured changes with a reason to carry over to unseen speakers over changes that only moved the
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

**Design choices and why:**

- **Tones as separate symbols.** Tone marks become separate CTC symbols rather than part of each letter. That keeps the
  output layer small (37 symbols). It also lets the model learn tone once for every vowel, and lets the picker score
  letters and tones apart.
- **50 fps.** It doubles the frames available for those extra symbols. Fast speech at 25 fps ran out of frames.
- **Character n-gram, not words.** Fongbe words are an open set in this data, while 780 tonal syllables cover 99 % of
  tokens.
- **Rescoring, not ensembling.** Two acoustic models would not fit the CPU budget. A text-conditioned decoder scoring
  16 candidates costs RTF ~0.4.

**Official CPU check** (submission #20, single model): RTF **0.9515**, **857.5 MB**, **1.62 GB**, network blocked. The
soup (0.0711) has the same architecture and int8 size; its own check had not been run at the time of writing. Code for
the system, decoder, int8 export and training is in [`code/`](code); see [`code/README.md`](code/README.md) for what is
and isn't included.

---

## Where the improvement came from

<p align="center"><img src="figures/attribution.png" width="100%" alt="Each step of the best system and its gain, log scale"></p>

Each bar is one kept step on the path to the best system, measured on the public board against the step before it. The
gains span **three orders of magnitude**. The first two steps were large, cheap and obvious in hindsight:
- an LM over the CTC output;
- training on all labelled data instead of a pilot subset.

Every later step was worth 0.0002–0.004 and had to be measured with care (see [measurement](#how-we-knew-a-gain-was-real)).

### The noisy student in training

<p align="center"><img src="figures/training_curves.png" width="100%" alt="Held-out error during training, run 37 vs run 39"></p>

Run 39 adds two things to run 37's recipe:
- **ensemble-teacher labels** for the 200 h "uncertain" tier and 9.45 h of external audio. The teachers were Whisper
  large-v3, Gemma 4 E4B and our own model. The teacher's text is *added to* the annotators' text rather than replacing it;
- light input noise.

Held-out error is lower at nearly every checkpoint, and the final gap is 4.85 % → 4.35 % character error. **Both parts
fell:** letters by 9 % and the part added by tone marks by 14 %. The teachers fixed letters in the noisy tier as well
as tones. On the public board the change was worth **−0.0042** against the same decoder and rescorer.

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

Negative results are most of the work. 68 ideas were dropped, each with a written "death certificate" naming the
cause, the evidence and what would reopen it.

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

**The pattern.** Ideas that re-weighted evidence the system already had failed again and again: rerankers, MBR, tone
voting and auxiliary tone heads. Ideas that added *new* evidence worked: an LM, an independent rescorer, better labels and more
frames.

---

## Error analysis: where the points go

All of this is on held-out data: our search split (unseen voices + an unseen Bible book) and the organisers' unseen-voice
validation set.

<p align="center"><img src="figures/err_types.png" width="92%" alt="Error types by domain"></p>

- **General speech is the loss.** It is 87 % of the score at 68 % of the clip weight. The Bible reader is nearly solved
  on chapters of trained books (0.018), but an **unseen book** costs 0.040: names alone explain **45 %** of the extra
  word errors (name word error 19.5 % vs 3.8 %).
- **Letters beat tones.** Letter substitutions, insertions and deletions are 65 % of the score; tone errors are 35 %.

<p align="center"><img src="figures/headroom.png" width="92%" alt="Score if each error class were fixed"></p>

**Headroom.** Fixing *every* tone error would take run 39 from 0.099 to 0.065 on search. Fixing every letter error
would take it to 0.034, inside the estimated label-noise floor. Substitutions are the largest single letter class, and
insertions the next.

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

## How we knew a gain was real

Late in the competition, the changes worth making were 0.0002–0.001. At that size, bad measurement can make noise look
like a result. We spent a lot of care on this; the full protocol is in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

<p align="center"><img src="figures/measurement.png" width="100%" alt="Seed noise and estimate-vs-actual calibration"></p>

**A) Seed noise beats a clip-level bootstrap.** We retrained one pilot recipe twice with only the seed changed. One
reseed came out **+0.0059 worse with a paired-bootstrap CI of [+0.0013, +0.0098]**. A clip-level bootstrap resamples
clips, not training runs, so it cannot see run-to-run variance. From then on, a single-seed pilot difference counted
only above ~0.010 (2× the single-run difference SD). The same issue is studied in
[Bouthillier et al. (2021)](#references).

**B) Cheap estimates against what we shipped.** Each point pairs a cheap estimate of a change with its measured effect at
full scale.

- **Pilots (orange) overstated.** Five pilot wins predicted to give about −0.006 together gave −0.00015 at full scale,
  a 40× overstatement.
- **Validation slices (blue) were reliable for sign, not size.** We used 2,728 digit-matched clips from unseen voices and
  unseen Bible chapters. They agreed with the public board in sign 6 times out of 6, with the size off by 0.4–3.6×.

What we changed as a result:

1. **One full-scale held-out run per idea.** Each run trains on all data except the validation voices and the tuning
   slices, and is scored on search and as a paired public A/B. No more 10 %/50 % screens.
2. **One change per run.** Our one five-change bundle (run 41) hid three regressions behind two gains, at +0.0018.
3. **Slices are a sign test.** A slice number is never quoted as the expected public gain.
4. **A frozen split contract.** Validation was split once into a *search* half, used freely, and a *selection* half,
   spent once for the final pick.

---

## Making it fit on one CPU core

<p align="center"><img src="figures/cpu_frontier.png" width="100%" alt="Accuracy against official RTF and size"></p>

Every system we shipped is a point on these two charts. The second pass at cut 0.8 (#19) was the most accurate system we
built, but it **failed the RTF limit at 1.15**, so it was never a candidate. The cut-0.2 version kept a quarter of its
gain at RTF 0.95.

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
  1.148. The same system measured 0.705 and 0.761 on two containers. We kept ≥ 0.05 RTF of margin. A small speed model
  fitted to official measurements only predicted #20 at 0.933 against 0.9515 measured.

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

**Total spend.** Modal cost logged per experiment adds up to **≈ $515** from 22 Nov to 9 Dec (cost fields plus two
known under-logged runs). The true figure is likely **up to ~$650**. Kaggle's free T4×2 sessions added roughly
**60 GPU-hours**, including the 50 fps model B, our best model without teacher labels (~21 h, $0).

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

## How we worked: a human + AI-agent research team

This was run as a small research lab with **one human (Siddhant) and several AI coding agents** (Claude Code, Kiro and
others), working as equal engineers in one repository. Agents did the literature search, coding, training runs, error
analysis and submissions. The human set strategy, made the calls on rules and money, and approved every submission.

<p align="center"><img src="figures/research_log.png" width="100%" alt="Experiments per day and score against spend"></p>

**374 log entries in 18 days.**
- 42 ideas were adopted, 68 dropped and 264 were diagnostics or measurements.
- 38 % of decided ideas survived.
- The first $5 of logged GPU spend, plus free Kaggle GPUs, took the score from 0.211 to 0.083; the next $480 took it
  from 0.083 to 0.071.

House rules that mattered as much as any model change:

- **Every experiment logged, failures included.** Each entry records the output file's hash, the score, how it was
  verified and what it cost. A dead idea gets a *death certificate*: the cause class, the evidence, and the condition
  that would reopen it.
- **A score exists only when verified** with the competition metric, and a public score only when read back from the
  platform. "Running", "submitted" and "ready" are claims that need their own check.
- **Error analysis before ideas.** Every new direction had to name the error bucket it attacks and that bucket's
  ceiling (the [headroom chart](#error-analysis-where-the-points-go) is one such ceiling).
- **Interpretations are assumptions until tested.** Words like "frozen", "saturated" or "the same speaker" go into an
  assumptions register as *assumed* or *tested* before they are allowed to choose work.
- **Periodic retrospectives** ("dreaming passes"). They re-read the log, list every heuristic that proved wrong, and
  re-check the triggers that would reopen closed ideas.

---

## Limitations and threats to validity

- **Public leaderboard only.** Every score is on the public ~30 % of test. The private part uses other voices and books,
  and our own measurements show unseen voices vary 7.9× in letter error. Rankings may shift.
- **Mostly single-seed full runs.** We could afford one run per idea at full scale ($16–23 each). Seed noise at full
  scale was never measured. Public A/B differences under ~0.001 rest on a single sample per arm.
- **Confounded wins.** The 50 fps run also changed the number of passes over labelled data and dropped uncertain audio;
  the split of its −0.0049 is unmeasured. The bundle results (model A, run 41) cannot be attributed to single changes.
- **Small validation.** The search split has 7 general voices, 3 of them hard. That is why we moved to slices for
  ranking and to the public board for size.
- **Label noise in references.** References come from human annotators who disagree on 3–4 % of tones. Some of what is
  counted as error here is convention.
- **Costs are a lower bound.** Cost fields missed some runs; the true Modal spend may be ~25 % higher.
- **Pending checks.** The 0.0711 soup has the same architecture and int8 size as the checked system, but its own
  frugality check had not been run at the time of writing.

---

## Open questions

These come straight out of the error analysis. Each names the bucket it attacks.

1. **Unseen-voice letters** (87 % of the loss is general speech; three voices carry 83 % of it). Hearing 2–5 min of a
   voice recovers 41 % of the penalty. Can unsupervised test-time adaptation get that without labels, inside one CPU
   core? (Test audio was off limits in this competition, so we did not try.)
2. **Tone presence** (~90 % of tone errors are *mark vs no mark*, concentrated on ~11 function words whose marking
   depends on the speaker). Is this a modelling problem or an orthography problem? A per-annotator convention model did
   not help (CI spans 0).
3. **Numbers** (1 % of clips, 11 % of the error). The references delete digits while the labels mix spelled-out and digit
   forms. Fixing this needs a normalisation decision upstream of the model.
4. **Teacher quality vs CPU budget.** Whisper large-v3 finished 10–12 % better than our w2v-BERT model as a teacher but
   cannot ship. How much of a large teacher can be distilled into a 600M CTC student at 50 fps?
5. **Cheap proxies that predict full-scale gains.** Our pilots overstated by up to 40×. What makes a proxy faithful for
   fine-tuning decisions on low-resource speech?

---

## Lessons we'd keep

1. **Measure on the scale you'll ship.** Our 10 % and 50 % pilots ranked ideas confidently and wrongly.
2. **One change per run.** A bundle that loses tells you nothing; ours hid three regressions behind two gains.
3. **Judge big models only when they finish.** Whisper large-v3 looked tied with our w2v-BERT model at epoch 2 of 3,
   then finished 10–12 % better.
4. **Small validation slices give the sign of a change, not its size.** The sign agreed with public 6 of 6 times; the
   size ratio ran 0.4–3.6×.
5. **Seed noise is not in a clip-level bootstrap.** A significant paired CI on one seed per arm can be a reseed.
6. **Build features with the code that ships.** A retrieval feature computed one way at fit time and another at serve
   time cost +0.00025.
7. **When the reference sits outside the beam and the model scores it lower, stop tuning the decoder.** Better evidence
   has to come from the acoustic model, the labels or an independent model.
8. **Fix the metric first.** Before the organisers fixed a scorer bug on 25 Nov, we had "decoded" the buggy scores into
   a plausible but fake formula.
9. **Speed claims come from the official script on the slowest plausible CPU**, with margin.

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

## Reproducing the figures

Every figure is drawn from the aggregate tables committed in [`results/`](results):

```bash
pip install pandas matplotlib numpy
cd scripts
python make_figures.py            # EDA, errors, techniques, CPU, GPU
python fig_progress.py            # leaderboard journey
python make_research_figures.py   # attribution, measurement, training curves, frontier, headroom, research log
```

The models themselves cannot be rebuilt from this repo: the training data is confidential. The reference code in
[`code/`](code) documents exactly what the system does.

```
README.md                  this write-up
CITATION.cff               how to cite it
figures/                   every chart in the README (PNG)
results/
  submissions.csv          every public submission and its score
  champion_lineage.csv     the kept steps of the best system
  techniques.csv           what worked / what didn't, with measured change
  estimate_vs_actual.csv   pilot and slice estimates vs measured gains
  reseed_noise.csv         the reseed experiment
  training_curves.csv      held-out curves of runs 37 and 39
  cpu_frontier.csv         official CPU measurements per system
  research_log_daily.csv   log entries and logged spend per day
  eda/                     aggregate data statistics (no text, no IDs)
  errors/                  aggregate error-analysis tables (voices anonymised)
  cpu_quantisation.csv, frugality_checks.csv, gpu_*.csv, compute_runs.csv
scripts/                   figure and aggregate builders, shared chart style
code/                      reference code for the system (see code/README.md)
docs/                      data, experiments, error analysis, methodology, compute
```

---

## Citation

```bibtex
@misc{chaudhary2026fongbe,
  author       = {Chaudhary, Siddhant},
  title        = {Fongbe Tonal {ASR} on One {CPU} Core: A Frugal Tone-Marked Speech Recogniser and What We Learned Building It},
  year         = {2026},
  howpublished = {GitHub repository},
  note         = {Zindi Frugal Tonal ASR Challenge for Fongbe}
}
```

## References

- Bouthillier, X. et al. (2021). *Accounting for Variance in Machine Learning Benchmarks.* MLSys.
- Chen, S. F. & Goodman, J. (1999). *An Empirical Study of Smoothing Techniques for Language Modeling.* Computer Speech & Language.
- Chung, Y.-A. et al. (2021). *w2v-BERT: Combining Contrastive Learning and Masked Language Modeling for Self-Supervised Speech Pre-Training.* ASRU.
- Graves, A. et al. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks.* ICML.
- Jacob, B. et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR.
- Kneser, R. & Ney, H. (1995). *Improved Backing-Off for M-Gram Language Modeling.* ICASSP.
- Laleye, F. A. A. et al. (2016). *First Automatic Fongbe Continuous Speech Recognition System: Development of Acoustic Models and Language Models.* FedCSIS.
- Park, D. S. et al. (2020). *Improved Noisy Student Training for Automatic Speech Recognition.* Interspeech.
- Prabhavalkar, R. et al. (2018). *Minimum Word Error Rate Training for Attention-Based Sequence-to-Sequence Models.* ICASSP.
- Radford, A. et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision.* ICML.
- Seamless Communication et al. (2023). *Seamless: Multilingual Expressive and Streaming Speech Translation.* arXiv:2312.05187 (introduces w2v-BERT 2.0).
- Toshniwal, S. et al. (2018). *A Comparison of Techniques for Language Model Integration in Encoder-Decoder Speech Recognition.* SLT.
- Wortsman, M. et al. (2022). *Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy without Increasing Inference Time.* ICML.
- Xie, Q. et al. (2020). *Self-Training with Noisy Student Improves ImageNet Classification.* CVPR.

---

<sub>Thanks to the organisers of the Frugal Tonal ASR Challenge for Fongbe (Benin's Ministry of Digital Transformation
and Innovation, ASIN, IIDiA and the *J'aime Ma Langue* project) and to Zindi. Fongbe speech is under-served by speech
technology; we hope these notes help the next team.</sub>
