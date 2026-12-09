# Error analysis

Numbers come from different systems and splits, so each one names its system. "Points" are additive shares of the
√-weighted score, so they sum to the total. Tables: [`../results/errors/`](../results/errors).

## Decomposition (final student, run 39 + LM, search split, score 0.0992)

| | Points | Share |
|---|---:|---:|
| General speech (7 unseen voices, 68 % of weight) | 0.0865 | 87 % |
| Religious (Judges, an unseen book) | 0.0127 | 13 % |
| Letter substitutions | 0.0280 | 28 % |
| Insertions | 0.0211 | 21 % |
| Deletions | 0.0157 | 16 % |
| Tone mark added | 0.0166 | 17 % |
| Tone mark dropped | 0.0140 | 14 % |
| Wrong tone mark | 0.0039 | 4 % |

**What-if:**

- Removing every tone error gives 0.0648 (−0.034).
- Removing every letter-level error gives 0.0345 (−0.065).

For the shipped system (#20) on our 2,728-clip slices (0.065), the split is different:

- tone-only substitutions 43 %
- letter substitutions 26 %
- deletions 15 %
- insertions 15 %

## Voices

- **Concentration:** three of seven search voices carry 83 % of the general loss (72 % of all search loss). On the
  23-voice general slice, most voices score 0.064–0.094, with outliers at 0.118 and 0.167. With only 7 voices, part of
  the 83 % is a sampling effect.
- **Tones vs letters:** tone error is nearly flat across voices (4.4–6.2 %); letter error varies 7.9× (1.9–14.8 %).
- **How much of the penalty is learnable:**
  - "Unseen voice identity" is worth about −0.0054 on the general slice.
  - Having heard 2–5 minutes of a voice recovers −0.0022 of it (41 %).
  - A speaker-adversarial branch recovered −0.00125 in one seed, but this did not hold at full scale.
- **What was ruled out:** timbre distance, pitch level and vocal-tract length do not explain which voices are hard.

## Tones

| ref \ hyp | unmarked | high | low | rising |
|---|---:|---:|---:|---:|
| unmarked | 95.4 % | 3.6 % | 0.3 % | 0.7 % |
| high | 4.6 % | 94.9 % | 0.1 % | 0.5 % |
| low | 10.2 % | 6.6 % | 82.0 % | 1.3 % |
| rising | 2.9 % | 2.9 % | 0.2 % | 94.0 % |

(Syllables whose letters are right, unseen general voices.)

- ~90 % of tone errors are present vs absent; unmarked ↔ high alone is 71–75 %.
- **Function words:**
  - 11 function words with speaker-dependent marking carry 0.0104 points, 29 % of the tone-only loss.
  - When our pick disagrees with the reference on tone, it matches the training-label majority more often than the
    reference does (870 vs 664 cases).
  - Words whose training labels are themselves split carry 0.0173 of 0.0256 tone-word points.

## Model vs decoder

- **Out-of-beam misses are model errors.**
  - 1,117 of the 1,127 clips whose reference is not in the 8-best score the reference *below* the wrong pick.
  - Plain CTC prefers the wrong answer in 95 % of them.
- **Shared errors:** about 70 % of #20's loss (0.046 of 0.065) is wrong in all six other systems we built, including
  two different encoders.
- **Oracles:**
  - The best-system-per-clip oracle is 0.0519.
  - N-best oracle on the 27 Nov model: LM top-1 0.1086, best of 8 0.0807, best of 32 0.0724, letters-only top-1 0.0698.
- **In-beam ranking error is real:**
  - 0.031 of 0.102 on unseen voices is already inside the 8-best.
  - 63 % of the Bible error is inside the 8-best.
  - This is what the picker and Whisper attack.

## Speaking rate, length, numbers

- **Speaking rate (27 Nov model, unseen voices):**
  - 0.26 insertions per syllable below 2 syl/s.
  - 0.12 deletions per syllable above 6 syl/s.
  - Within one voice, the fastest third has 3.8× the deletions of the slowest.
  - On #20 the rate–error link is weak (rank correlation 0.12), and slowing audio to 95 % does not help.
- **Digits:** the metric drops digits from the reference, so spoken numbers score as insertions. 1 % of clips carry
  11 % of unseen-voice error. Training labels spell phone numbers out 545 times and write digits 211 times. A blanket
  rule costs +0.0048.
- **Familiar words still dominate:** words seen 100+ times in training carry 56 % of the loss.
- **Unseen sequences:** syllables in 4-syllable windows never seen in training text have 17.4 % vs 7.5 % error within the
  same clip (22 of 23 voices). About half survives when only common words are kept.

## Unseen Bible books

- **Score gap:** Judges, never trained on, scores 0.0399, against 0.0178 on unseen chapters of trained books.
- **Names:** name word error is 19.5 % vs 3.8 % for other words. Names explain 45 % of the excess word errors.
- **Letters, not tones:** the excess is mostly letter errors (substitutions 8×); tone is only 1.4×.
- **Size on test:** Bible clips are ~31 % of the test weight and about 0.008 of a ~0.072 public score.

## The floor

- **Tones:** two annotators disagree on 3.0–4.3 % of vowel tones.
- **Letters:** the letter-level floor is 1–4.5 % of syllables, depending on the matching threshold.
- **Overall:** the estimated label-noise floor is 0.025–0.045 of a 0.115 search score.
- **Annotator choice:** this costs about 0.016–0.025 of #20's 0.065 on the slices. It cannot be predicted from context,
  voice or model scores, and every team pays it.
