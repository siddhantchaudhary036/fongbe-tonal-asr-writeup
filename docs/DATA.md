# Data notes

Aggregate facts only. The competition data is confidential and not included. Tables: [`../results/eda/`](../results/eda).

## Inventory

| Set | Clips | Hours | Speakers | Notes |
|---|---:|---:|---:|---|
| Reliable (train) | 47,927 | 100.8 | 598 | Linguist-checked tones |
| Reliable (validation voices) | 2,396 | 5.3 | 14 | Organisers' recommended unseen-voice validation |
| Uncertain p1 | 34,468 | 106.4 | 66 codes | Tone accuracy flagged uncertain |
| Uncertain p2 | 33,193 | 85.8 | 42 codes | |
| Uncertain p3 | 1,764 | 5.6 | 1 code | Holds byte-identical copies of clips filed under 19 other codes |
| Religious | 16,275 | 39.9 | 1 reader | 9 Bible books, GEN largest (6.4 h), JDG held out for validation (2.8 h) |
| Test general | 6,418 | 14.0 | 60 new voices | Routed by a domain detector |
| Test religious | 2,989 | 7.7 | the same reader | 6 books never in training |

All audio is 16 kHz, mono, 16-bit WAV. The cleaned training set, after the validation hold-out, the 15 s cap and
dropping 6,220 bad uncertain clips (16.2 h), is **119,829 clips / 289 h**.

## Clip lengths (seconds)

| Set | p01 | median | p99 | max |
|---|---:|---:|---:|---:|
| Reliable | 5.2 | 7.0 | 14.6 | 21.5 |
| Uncertain | 4.7 | 10.2 | 20.8 | 55.9 |
| Religious | 4.0 | 8.7 | 14.4 | 103.8 |
| Test general | 5.2 | 7.4 | 14.4 | 16.2 |
| Test religious | 5.1 | 9.2 | 14.8 | 15.0 |

There is a sharp spike of uncertain clips at ~10 s (a cutting rule); 891 of the 893 training clips over 20 s are uncertain.

## Tones

After the organisers' syllabifier:

| Source | unmarked | high | rising | low |
|---|---:|---:|---:|---:|
| Reliable | 53.3 % | 36.8 % | 9.0 % | 1.0 % |
| Religious | 51.6 % | 39.3 % | 8.2 % | 0.9 % |
| Uncertain p1 | 56.2 % | 34.7 % | 7.5 % | 1.6 % |
| Uncertain p2 | 52.4 % | 38.0 % | 7.7 % | 1.9 % |
| Uncertain p3 | 60.3 % | 30.6 % | 7.6 % | 1.5 % |

Uncertain transcripts under-mark tones a little: p1 and p3 have fewer marks per vowel (0.44 and 0.40) than the
reliable tier (0.47) and the Bible (0.48).

## Vocabulary

- 3,755 distinct tonal syllables. 780 of them cover 99 % of running tokens.
- 48,055 distinct words (after normalisation). Reaching 99 % of tokens with words needs tens of thousands of them.
- Sentences are nearly unique: 5 of 2,381 validation sentences occur in training.
- Character noise in the labels:
  - `đ` written for `ɖ` 1,522 times
  - combining breve 334 times
  - Greek `ε` 38 times
  - U+FFFD 16 times
  - digits in 787 rows (the metric drops digits)

## Speakers

- Reliable speakers: median 0.013 h each, p90 0.66 h, max 3.7 h. The top 10 % of speakers hold 76 % of the hours.
- Uncertain speaker codes: median 0.68 h, p90 7.6 h, max 21.2 h.

## Speaking rate (syllables per second, median)

Reliable 3.3 · uncertain p1 2.8 · p2 3.1 · p3 2.7 · religious 2.7.

## Label quality

- **Uncertain clips vs a strong model:**
  - 3,099 clips (4.9 %, 8.0 h) have letter error > 0.5; their text does not match their audio.
  - Another 6,960 clips (18.2 h) sit between 0.25 and 0.5.
- **Repeated sentences:**
  - Two transcripts of the same sentence disagree on 3.0 % of vowel tones (same speaker) and 4.3 % (different speakers).
  - Tone marking on about 11 function words varies across speakers 6–19× more than chance.

## Train / validation / test shift

Speaker-embedding cosine to the nearest training speaker (median):

| Clips | Cosine |
|---|---:|
| Training speakers' own held-out clips | 0.580 |
| The 14 validation voices | 0.506 (CI90 0.476–0.530) |
| Test general | **0.449**, below 99.8 % of bootstrap medians |

- The estimated share of test voices seen in training is 0 (CI90 0–0.045).
- No duplicate audio crosses train, validation and test.

**Validation is easier than test.**

- **Segmentation fingerprint:**
  - 93–100 % of general-speech clip lengths are a whole number of 20 ms frames.
  - The Bible books sit at 4.4–5.9 % (chance is 5 %): millisecond-precision cutting.
  - Test general is 94.0 % and test religious 5.1 %, so the two cutting tools also separate the test domains.
- **Bible edges:** ~19 % of training Bible clips have speech at a clip edge, against 2–4 % in test. 611 training Bible clips
  fall outside 5–15 s; test religious never does.
