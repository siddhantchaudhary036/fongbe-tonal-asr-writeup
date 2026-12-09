# Methodology: how we decided what was real

Late in the competition the changes worth making were 0.0002–0.001 on a score near 0.07. This page describes the
evaluation protocol we used to tell those changes from noise, and what each part of it caught.

Score changes are *new − old*: **negative = better**.

## 1. Data splits

| Split | What it is | Used for |
|---|---|---|
| **Train** | All labelled tiers, minus the validation voices, one held-out Bible book and the two tuning slices | Training every full-scale `heldout_` run |
| **Search** | Half of the organisers' validation set (7 unseen general voices + an unseen Bible book; 1,811 clips) | Error analysis and decoder tuning; scored only through a logged scorer gate |
| **Selection** | The other half of the validation set | Spent **once**, for the final pick |
| **Slices** | 2,728 clips from held-out voices and Bible chapters, digit-matched to test | Ranking changes to the picker and acoustic model, as a sign test |
| **Public board** | ~30 % of test: 60 unseen voices + unseen Bible books | The size of a change, as a paired A/B against the current best |

The split was built once by a script on day one and frozen as a *contract* that every experiment shared. The scorer
logged all 782 calls with the prediction file's hash, so any number in the log can be traced to the file it came from.

Two rules came out of mistakes:

- **Tune on data that relates to training the way test does.** Decoder weights tuned on held-out *clips* of *seen*
  voices improved held-out train on 5 of 5 models and hurt unseen-voice search on 4 of 5. For the general domain, a
  tuning set must hold out whole speakers.
- **Build evaluation features with the code that ships.** One retrieval feature was computed differently at fit and
  serve time; it cost +0.00025 on the public board before we caught it.

## 2. Paired comparisons and their limits

Every comparison is **paired**: the same clips, the same decoder and the same rescorer, only one change. We report:
- the score change with a bootstrap CI over clips;
- the number of voices that improved, for example *16 of 23*;
- for public A/Bs, the read-back public score of both arms.

**What a clip-level bootstrap cannot see.** It resamples clips, not training runs. We retrained one pilot recipe
three times with only the seed changed: 0.1943, 0.2002 and 0.1940 on search. One reseed came out +0.0059 worse with a
paired CI of [+0.0013, +0.0098], fully "significant" for a change that was no change. At pilot scale, a single-seed
difference therefore counted only above ~0.010 (2× the single-run difference SD of 0.0050, from three seeds). Below
that, an idea needed two or more seeds per arm, or it was called a tie. (Bouthillier et al., 2021, study the same
effect across ML benchmarks.)

**Detectable gain.** We defined the smallest change we would treat as evidence as **2× the largest measured noise**:
- CV bootstrap;
- public-sample spread;
- validation-to-public gap spread.

On search this was 0.0129, which is why search was used for error analysis and the slices and public board for ranking.

## 3. Calibrating cheap estimates

Every cheap measurement was later checked against what it was supposed to predict (`results/estimate_vs_actual.csv`):

| Estimate | Predicts | Agreement |
|---|---|---|
| 10 % / 50 % data pilots | the full-data run | **Poor.** A bundle of five pilot wins predicted ~−0.006 and gave −0.00015 (40× over). 50 fps transferred in sign (−0.0101 pilot → −0.0049 public). |
| Validation slices | the public board | **Sign 6/6, size 0.4–3.6×.** Good enough to rank changes down to ~0.0002, not to quote a public gain. |
| Search split | the public board | **Sign 0 of 2**, both changes under the detectable gain (one run's test-audio labels were invisible to search by construction). Search has 7 general voices, 3 of them hard. |
| Per-stage CPU timings | the official RTF | **Poor** (0.87 estimated vs 1.148 measured). A model fitted only on official measurements predicted 0.933 vs 0.9515. |

The response was structural:
- one full-scale held-out run per big idea;
- one change per run;
- slices as a sign test;
- speed quoted only from the official script.

## 4. Ceilings before ideas

Before a direction got compute, it had to name the error bucket it attacks and that bucket's **ceiling**: the score if the
bucket were fixed perfectly. Three ceilings shaped most decisions:

- **N-best oracle.** Best-of-8 was 0.106 against 0.138 for top-1 on general speech, which justified rescoring. But in
  1,117 of 1,127 misses outside the 8-best, the model scored the reference below its own answer. That closed decoder
  tuning as a direction.
- **Error-class removal** (`results/errors/loss_budget_run39_search.json`). Perfect tones would give 0.065 and perfect
  letters 0.034. Letters, not tones, are the larger prize.
- **Label-noise floor.** Two annotations of the same sentence disagree on 3.0–4.3 % of vowel tones. We estimate that
  0.025–0.045 of the score cannot be won by any model.

## 5. Records

- **An append-only experiment log.** It has 374 entries, failures included. Each records:
  - what changed;
  - the score and how it was verified;
  - the output's hash;
  - the cost.
- **Death certificates.** Each of the 68 dropped ideas has one: the cause class, the evidence for the cause, what the
  conclusion rests on, and the condition that would reopen it.
- **An assumptions register.** Interpretations like "frozen", "saturated" or "the same speaker" are recorded as
  *assumed* or *tested*. Only tested ones can close a direction.
- **Retrospectives** ("dreaming passes"). These run every ~25 log entries. Each lists the heuristics that proved wrong
  since the last pass, re-checks every reopen condition, and audits spend against return.

## 6. Measuring frugality

- Only the organisers' official script counts, run with the network blocked, model loading included.
- Measured on the slower CPU we could find (AVX2 without VNNI), since int8 kernels are ~2× faster on VNNI hosts.
- At least 0.05 RTF of margin: the grader's sample and host are unknown, and the share of clips that trigger the
  second pass alone moves RTF by ~0.3.
- int8 outputs differ across instruction sets (70–84 % of clips identical between AVX2 and VNNI). We shipped the
  quantisation mode that kept score drift under 0.0005 across hosts.
