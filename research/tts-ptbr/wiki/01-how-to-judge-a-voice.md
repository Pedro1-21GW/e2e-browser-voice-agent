# 1. How to judge a voice without listeners

**Core idea:** a good assistant voice says the right words, sounds pleasant, and is ready before you notice the
wait. We measured each of the three with a different machine stand-in for a human: a speech recognizer for the
words, a quality estimator for the pleasantness, and a stopwatch for the speed.

## The analogy: a stand-in jury

Picture a talent show with no audience. Three stand-ins take their place:

- a **transcriber** writes down what each singer said. If the transcript differs from the lyrics, the words weren't
  clear;
- a **critic** who has heard thousands of performances (in another language) gives each one a score from 1 to 5;
- a **stage manager** with a stopwatch checks whether the singer is ready on cue.

None of them is the real audience. Each is fast and repeatable, and each has blind spots, which is what pages 3 and 4
are about.

```
30 Portuguese sentences ──▶ TTS engine ──▶ audio ──┬──▶ speech recognizer ──▶ transcript ──▶ WER / CER vs the text
                              │                    ├──▶ UTMOS22, UTMOSv2   ──▶ estimated MOS (1–5)
                              │                    └──▶ DNSMOS             ──▶ signal, background, overall (1–5)
                              └──▶ stopwatch ──▶ seconds of audio ÷ seconds of compute = × real time
```

## The three measurements

| What | How we got it | Good value |
|---|---|---|
| **Intelligibility** | Two Portuguese recognizers (NVIDIA's FastConformer and a Parakeet fine-tuned for Portuguese) transcribe the clip; we count the wrong words (WER) and characters (CER) | close to 0% |
| **Quality** | Three estimators: UTMOS22 and UTMOSv2 (trained to predict listener scores for synthetic speech), DNSMOS (trained to rate noisy and cleaned-up recordings: signal, background noise, overall) | close to 5 |
| **Speed** | Time to generate each sentence on 4 CPU threads, after a warm-up | above 1× real time, with margin |

For an assistant, speed is a hard line rather than a preference. A voice that produces 1 second of audio in 2
seconds of compute (0.5× real time) can never keep up while speaking; the user hears gaps.

## The real numbers, for one clip

Pocket TTS (seed 1) reading "Olá! Eu sou o seu assistente de voz. Como posso ajudar você hoje?":

```
recognizer heard:   "Olá. Eu sou seu assistente de voz, como posso ajudar você hoje?"   → 1 of 13 words wrong ("o" missing): WER 7.7%
UTMOS22 3.51 · UTMOSv2 3.74 · DNSMOS overall 3.41
5.7 s of audio in 3.2 s of compute                                                     → 1.8× real time
```

Punctuation and capitals don't count: both texts are lower-cased and stripped of punctuation before comparing.

## The surprising part

The three quality estimators don't agree with each other as much as their names suggest. Across all 210 synthetic
clips, the two UTMOS versions agree well (rank correlation 0.76), but either one agrees with DNSMOS only weakly
(0.25–0.31). They measure different things: UTMOS asks "how natural does this TTS sound?", DNSMOS asks "how clean
is this recording?".

**Bottom line:** we judged each voice on words, pleasantness and speed with machine stand-ins; they are quick and
consistent, but each stand-in has to be checked, which the next pages do.
