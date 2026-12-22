# TTS evaluation wiki: small voices for Brazilian Portuguese

This part of the wiki explains, in plain language, how we compared four text-to-speech engines for a Brazilian
Portuguese voice assistant that should one day run inside a browser tab, and what the comparison taught us about
the *measuring* as much as about the voices. Every number comes from [the evaluation](../README.md), run on one
laptop (Intel i5-9300HF, 8 GB RAM, CPU only).

> **Experimental.** 30 sentences, one voice per engine, no human listening test yet. Inputs for a paper, not a
> finished study.

## The result in one table

| Engine | Speed on this CPU | Words misheard* | Estimated quality (UTMOS22) |
|---|---|---|---|
| Windows "Maria" (the device's own voice) | 14.7× faster than speech | 1–2% | 2.63 |
| **Pocket TTS (100M)** | **1.6× faster than speech** | **3–4%** | **3.66** |
| Pocket TTS, 24 layers | 0.6× (slower than speech) | 4% or 23%, depending on the recognizer | 3.51 |
| MOSS-TTS-Nano (100M) | 0.3× (slower than speech) | 24–34% | 3.10 |
| *Real human speech (anchor)* | – | – | *2.29* |

\* Word error rate of a Portuguese speech recognizer listening to the voice.

**Pocket TTS is the one worth porting to the browser.** And the last row is the surprise: the quality estimator gave
real people the *lowest* score.

## Reading order

| # | Page | The question it answers |
|---|---|---|
| 1 | [How to judge a voice without listeners](01-how-to-judge-a-voice.md) | What do "intelligibility", "MOS" and "× real time" measure, and how did we get each one? |
| 2 | [The contenders](02-the-contenders.md) | What are these four engines, how big are they, and how were they run? |
| 3 | [Intelligibility: who said the words right](03-intelligibility.md) | Which engines garble words, and why did two recognizers disagree? |
| 4 | [The quality estimators](04-mos-estimators.md) | Why did the estimators rank real speech last, and how far can they be trusted? |
| 5 | [Speed, memory and the browser](05-speed-and-the-browser.md) | Which engine can keep up with speech on a laptop, and what would running it in a tab take? |
| 6 | [Method and pitfalls](06-method-and-pitfalls.md) | How the numbers were produced, the statistics, the bugs we hit, and what is still missing |

## Words used on these pages

| Word | Meaning here |
|---|---|
| **TTS** | Text to speech: a model that reads text aloud. |
| **WER / CER** | Word / character error rate: the share of words (characters) a recognizer got wrong. |
| **MOS** | Mean opinion score: people rate a clip from 1 (bad) to 5 (excellent) and the ratings are averaged. |
| **MOS estimator** | A model trained to *predict* that score without people (UTMOS22, UTMOSv2, DNSMOS). |
| **× real time** | Seconds of audio produced per second of computing. Above 1 = faster than speech. |
| **Seed** | The starting value of a model's random choices; a different seed gives a slightly different reading. |
| **Confidence interval (CI)** | The range in which the true average probably lies (here 95%), given only 30 sentences. |
| **Anchor** | A reference everyone agrees on (real human speech) that shows where the estimator's scale sits. |
