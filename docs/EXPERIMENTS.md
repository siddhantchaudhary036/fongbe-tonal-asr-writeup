# Experiments: the full catalogue

Score changes are *new − old*: **negative = better**.

Where a change was measured:

- **public** — the public leaderboard, as a paired A/B against the same decoder and rescorer.
- **search** — our scorer-gated half of the frozen validation set.
- **slices** — 2,728 clips from unseen voices and unseen Bible chapters, digit-matched.

Run names follow `heldout_acoustic_NN`: the full recipe on all labelled data except the validation voices and slices.

## Submission history

See [`../results/submissions.csv`](../results/submissions.csv) for all 23 public submissions. The milestones:

| Date | Public | System |
|---|---:|---|
| 23 Nov | 0.2109 | Starter-style w2v-BERT 2.0 fine-tune (fp32; fails the CPU limits) |
| 23 Nov | 0.1400 | int8 + char LM: first system inside the CPU budget |
| 27 Nov | 0.0825 | All reliable + religious data, 4 epochs |
| 30 Nov | 0.0805 | + Whisper-small rescorer |
| 1 Dec | 0.0786 | Model B: 50 fps |
| 2 Dec | 0.0767 | B + held-out Whisper (weight 0.75) |
| 3 Dec | 0.0731 | Run 39: noisy student |
| 4 Dec | 0.0726 → 0.0721 → 0.0720 | split picker → 16 candidates → second pass (cut 0.2) |
| 9 Dec | **0.0711** | Soup of runs 39 + 45 + 46 |

## Worked

| Technique | Change | Where | Notes |
|---|---:|---|---|
| Char 12-gram KN LM + CTC beam search | −0.0709 | public | Same acoustic model; our own numpy decoder. |
| All labelled data (17.7 → 137.7 h), 4 epochs | −0.0575 | public | |
| 50 fps (adapter stride 1) | −0.0049 | public | Pilot −0.0101 (2 seeds). Confounded with 1.65× labelled passes and no uncertain audio. On 77 unseen uncertain-only voices it did not beat 25 fps (+0.0008, CI spans 0). |
| Noisy student (teacher labels on uncertain + external, noise) | −0.0042 | public | Teachers: Whisper large-v3 (LoRA r64 and r32), Gemma 4 E4B, our model B. Teacher text added to the annotator text, not replacing it. Labels and noise were not separated. |
| Whisper-small rescores 8 beams | −0.0032 / −0.0035 / −0.0017 | public | Old base / model A / model B. Its gain halves on the stronger 50 fps model. |
| Held-out Whisper at weight 0.75 | −0.0033 | public | The old weight of 0.2 was a memorisation artefact. |
| Relabelled uncertain tones + test-audio pseudo-labels (run 36) | −0.0036 | public | **Not used:** test audio was later ruled out for training. |
| Model soup (runs 39 + 45 + 46) | −0.00089 | public | Slices predicted −0.00025. Pilot-scale soups −0.0023 (3 of 3 seeds). |
| Split letter/tone weights in the picker | −0.00043 | public | Slices −0.00225 vs −0.00158 for one weight per scorer. |
| 16 candidates | −0.00049 | public | Null (−0.0002) under the old picker. |
| Second pass, 10 ms shift, cut 0.2 | −0.00017 | public | Cut 0.8: −0.00061 but RTF 1.15. |
| Retrieval feature | −0.0006 | slices | Train/serve fix (q5): +0.00003 public (tie). |
| LR 3e-5 | 0.11656 vs 0.11739 (2e-5) vs 0.11915 (5e-5) | search, half data | |
| 0.2 s leading silence | −0.00088 → −0.00024 | pilot → half | Shrinks with scale. |

## Didn't work

| Technique | Change | Where | Why |
|---|---:|---|---|
| Model A: full-scale bundle of pilot wins | −0.00015 | public | About −0.006 was expected; subset gains did not transfer. |
| Run 41: five changes in one run | +0.0018 | public | Reliable clips got ~35 % fewer passes; French number words deleted; annotator text removed. |
| Round-2 teacher labels (run 43) | +0.0027 | slices | Labels from the student's own beams. |
| MBR / tone vote / text-context overrides | +0.00014 | search | Re-weight the posterior the picker already maximises. |
| LambdaMART | +0.0008, 0 of 10 folds | nested CV | ~500 clips per fit. |
| LightGBM combiners | +0.0006 to +0.0015 | slices | Overfit 27 voice groups. |
| KenLM word 4-gram + pyctcdecode | +0.0010 | search | Char 12-gram already covers words. |
| Word / syllable LMs in the beam | +0.0009 to +0.0071 | slices | Extra LM weight prunes good acoustic hypotheses. |
| Bigger LM, LM on uncertain text, domain LMs, external tone text | dead | search | External text uses another tone convention (32 % grave vs 2 %). |
| Pitch (YIN) features | AUC 0.57–0.61, +0 | search | Already inside the encoder. |
| Tone classifier post-pass | ~−3.5 % of mark errors after leak fixes, frozen | search | First reading (−41 %) was a leak. |
| Syllable head / tone-class head / spaced digit targets | +0.0015 / +0.0017 / +0.0455 | search | No new evidence. |
| Tone rule post-pass | +0.0039 to −0.0003 | search | Information already in the char LM. |
| MWER fine-tune (sampled paths) | −0.00012 (noise) | search | Samples differ in letters, not tones. |
| MMI (CTC-CRF) fine-tune | +0.0057 | slices | Worse acoustics. |
| CR-CTC | parked after ~5 GPU-h | – | No published evidence of gains for 500M+ pretrained encoders. |
| Speaker adversary | +0.00017 (head collapsed), +0.0005 (head worked) | slices | One early 4k-step branch gave −0.00125, which did not hold. |
| Light dropout late in training (run 45) | +0.0002 | slices | |
| Continued pretraining on Fon audio | gap −0.0157 → noise | slices | The same audio as the fine-tune. |
| omniASR 300M student / as rescorer | +0.0085 / +0.00023 | slices / public | |
| Uncertain clips' own tones in the tonal head | dropping them −0.0013 | slices | Label noise. |
| Graph picker / confusion network / tone variants | +0.00005 to +0.0005 | slices | Same posterior. |
| Joint frame-level decoding across models | +0.0011 to +0.0149 | slices | Frame offsets of up to 15 frames. |
| Soup of independently seeded models | greedy 0.636 vs 0.194 | – | Unrelated CTC heads. |
| XLS-R, DONDO init, 12-layer member, Whisper-medium | dead / tie | – | Weaker members. |
| Voice conversion; pitch and vocal-tract normalisation | tone error +89 % / null | – | Loses the F0 contour. |
| Annotator-convention prediction | −0.00013 (CI spans 0) | slices | Unpredictable noise. |
| Bible-reader specialist (run 47) | +0.00076 on an unseen book | slices | Fits trained wording. |

## Process lessons with numbers

- **Seed noise vs significance:** a pure reseed came out "significant" (0.0059 better, CI excludes 0) in a clip-level
  paired bootstrap.
- **Slices vs public:** slices got the sign of the public change right 5 of 5 times, but the size ratio ran 0.38–1.2.
- **Rescorer gains:** Whisper's search gain transferred to public 1:1.
- **Mid-training numbers mislead:** Whisper large-v3 at epoch 2 of 3 scored 0.0917 (looked tied); finished, it scored
  0.0818.
- **Check the scorer before reading scores:** a Zindi scorer bug (fixed 25 Nov) briefly produced public scores of
  2.0–3.4.
