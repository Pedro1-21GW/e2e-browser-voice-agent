# 6. Method and pitfalls

**Core idea:** a comparison is only as good as its fairness and its bookkeeping: the same sentences, the same audio
format and the same statistics for every engine, and every bug that would have skewed a number found and fixed
before it reached a table. This page lists both.

## The protocol, step by step

```
sentences.txt (30)
   │
   ├─▶ synth.py <engine> [seeds] [sentences]   one engine per process (8 GB laptop), timing each sentence
   │       out/<engine>/s<seed>_<NN>.wav + timing.json
   ├─▶ synth.py natural                         30 real pt-br clips (TAGARELA) as the anchor
   ├─▶ score.py <metric>                        16 kHz mono copies; resumable cache per metric
   │       scores/asr_nvidia, asr_parakeet, utmos22, utmosv2, dnsmos
   ├─▶ report.py                                tables, CIs, pairwise tests, listening page
   └─▶ analysis.py                              metric agreement, recognizer agreement, seed variability, figures
```

| Choice | Why |
|---|---|
| Numbers written out in the sentences | no engine depends on a text normalizer, which some don't have for Portuguese |
| Seeds 1 and 2 for the sampling engines | to see how much of a result is chance (a lot, for two of them) |
| Sentence as the statistical unit | the 30 sentences are what's sampled; seeds are averaged within a sentence |
| 95% bootstrap confidence intervals | no assumption about how the scores are distributed |
| Wilcoxon signed-rank + Holm correction | engines read the same sentences (paired), many comparisons at once |
| Same 16 kHz mono audio for every metric | MOSS's 48 kHz stereo gets no advantage or penalty |
| Real speech as an anchor | shows where the estimators' scale sits for Portuguese (see page 4) |

## The pitfalls we hit (and fixed)

| Symptom | Cause | Fix |
|---|---|---|
| Maria "misheard" 30% of the words; "Brasil é" became "Brasil **marca registrada**" | the text reached PowerShell in the wrong code page: "é" arrived as "®", which the voice read aloud | `[Console]::InputEncoding = UTF8`; Maria's error rate dropped to 0.9% |
| A second Windows voice ("Daniel") produced *identical* audio to Maria | it's a newer OneCore voice that the old System.Speech API can't see, so it silently fell back to Maria | dropped Daniel |
| Pocket TTS failed to start on Windows | the package opens its config files without an encoding (the Windows code page can't read them) | run Python in UTF-8 mode (`PYTHONUTF8=1`) |
| MOSS crashed reading the reference audio | newer torchaudio needs an extra package (torchcodec) to read files | swap its file loader for `soundfile` in our script (same samples) |
| UTMOSv2 couldn't download its weights | its downloader calls `wget`, which Windows lacks | fetch the checkpoints with `huggingface_hub` into its cache |
| Background runs were killed halfway | the laptop ran out of memory (8 GB, with the browser open) | every step resumable, run in short foreground chunks |

The first one is the most instructive: an encoding bug made a perfectly clear voice look like the worst engine in
the table. Without reading the transcripts, it would have gone into the results.

## What's still missing

- **A human listening test** (MOS, and "Brazilian or European Portuguese?"): the only way to settle the recognizer
  disagreement (page 3) and to calibrate the estimators (page 4).
- More voices per engine, more sentences, and other hardware.
- All 5 UTMOSv2 folds (only fold 0 used) and Kitten TTS 2.

**Bottom line:** every number was produced the same way for every engine, the statistics account for both the
small sample and the randomness of the models, and the bugs that would have distorted the comparison are documented
alongside the fixes.
