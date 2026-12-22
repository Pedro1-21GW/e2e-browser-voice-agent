# 4. The quality estimators

**Core idea:** a MOS estimator is a model trained to predict the 1–5 score a panel of listeners would give a clip.
They save a listening test, but they only know the kind of speech they were trained on. Asked about Brazilian
Portuguese, they gave real human speech the lowest score of all.

## The analogy: a wine judge abroad

A judge who has tasted thousands of French wines can rank French wines reliably. Hand them a Brazilian wine and they
still give a score with total confidence, but the score now partly measures "how French does this taste?". The
estimators here learned from listener ratings that were mostly about English (UTMOS) or about noisy and cleaned-up
recordings (DNSMOS).

| Estimator | Learned from | What it rewards |
|---|---|---|
| **UTMOS22** (strong learner, VoiceMOS 2022 winner) | listener scores of synthetic and converted speech, mostly English | sounding like good, natural TTS |
| **UTMOSv2** (VoiceMOS 2024; fold 0 of 5) | a newer, larger mix of rated speech datasets | the same, with a stronger model |
| **DNSMOS P.835** | listener scores of noisy and denoised recordings | a clean signal (SIG), quiet background (BAK), overall (OVRL) |

## The real numbers

Mean over 30 sentences, 95% confidence interval:

| | UTMOS22 | UTMOSv2 | DNSMOS overall |
|---|---|---|---|
| **Real people** (TAGARELA podcasts) | **2.29** [2.16, 2.42] | 2.48 [2.38, 2.58] | **3.02** [2.97, 3.08] |
| Windows Maria | 2.63 [2.56, 2.70] | **1.98** [1.88, 2.07] | 3.13 [3.08, 3.19] |
| Pocket TTS | 3.66 [3.60, 3.71] | 3.27 [3.21, 3.33] | 3.22 [3.18, 3.26] |
| Pocket TTS 24L | 3.51 [3.45, 3.56] | 3.18 [3.11, 3.25] | 3.21 [3.15, 3.26] |
| MOSS-TTS-Nano | 3.10 [3.02, 3.17] | 2.66 [2.58, 2.75] | 3.12 [3.07, 3.17] |

![every metric with 95% confidence intervals](../results/fig_metrics.png)

Rank given to each, 1 = best:

```
               real people   Maria   Pocket   Pocket 24L   MOSS
UTMOS22             5          4        1          2          3
UTMOSv2             4          5        1          2          3
DNSMOS overall      5          3        1          2          4
```

## The surprising part

**UTMOS22 and DNSMOS rank real human speech last**, below a 2000s-style robotic system voice. Part of it is the
anchor: spontaneous podcast speech (hesitations, fast casual delivery, a 16 kHz recording cleaned by a vocoder) is
not the careful read speech the estimators learned to love. But a listener would still not prefer the robotic voice.
UTMOSv2 at least puts Maria last, which matches what most people would say.

What the estimators *do* agree on: **Pocket TTS > Pocket 24L > MOSS**, all three times, with the differences
statistically significant for UTMOS22 and UTMOSv2. So they are useful to **rank similar TTS systems against each
other**, not as an absolute "how good is this voice" for Brazilian Portuguese.

They also say almost nothing about the words: the correlation between any quality estimator and the word error
rate is at most 0.34 in size. A voice can score well and still mumble.

**Bottom line:** use MOS estimators to compare TTS engines with each other, report several, anchor them with real
speech, and confirm with real listeners before claiming that a voice "sounds natural" in Portuguese.
