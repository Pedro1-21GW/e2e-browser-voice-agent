# Small TTS models for Brazilian Portuguese on a laptop CPU

> **Experimental.** One laptop, 30 sentences, one voice per engine. Inputs for a paper, not a finished study.

Plain-language explanations of everything below: [the TTS evaluation wiki](wiki/Home.md). Open work: [TODO.md](TODO.md).

**Question.** Which small, open text-to-speech models are worth running *on-device* (ultimately inside a browser
tab) for a Brazilian Portuguese voice assistant, and how far can automatic metrics be trusted to say so?

## Protocol

| | |
|---|---|
| Hardware | Intel i5-9300HF (4 cores / 8 threads), 8 GB DDR4-2400 (single channel), CPU only, Windows 11 |
| Software | Python 3.12, PyTorch 2.14.1 (CPU), ONNX Runtime 1.30, NeMo 3.0, torchmetrics 1.9 |
| Text | 30 assistant-style sentences ([sentences.txt](sentences.txt)): 10 general + 20 covering Brazilian Portuguese features (palatalized t/d, r variants, coda s, nasal vowels/diphthongs, lh/nh, the four sounds of x, avó/avô), numbers written out, no text normalizer |
| Engines | Pocket TTS `portuguese` (voice *rafael*) and `portuguese_24l`; MOSS-TTS-Nano 100M, official ONNX CPU runtime, voice cloned from a Brazilian reference; Windows "Microsoft Maria" (System.Speech; the browser's device voice) |
| Seeds | 2 (1, 2) for the sampling engines (Pocket, Pocket 24L, MOSS); 1 for Maria (deterministic) |
| Reference voice (MOSS) | [pick_reference.py](pick_reference.py): the TAGARELA `pt-br` clip (6–12 s) with the highest DNSMOS OVRL among 80 candidates |
| Natural anchor | 30 real `pt-br` clips from TAGARELA (spontaneous podcast speech, other texts), scored by the same estimators |
| Intelligibility | WER/CER from two Portuguese recognizers: NVIDIA `stt_pt_fastconformer_hybrid_large_pc` and `yuriyvnv/parakeet-tdt-0.6b-portuguese`; text lower-cased, punctuation removed |
| Quality estimators | UTMOS22 strong learner (SpeechMOS v1.2.0 reimplementation); UTMOSv2 (fold 0 only); DNSMOS P.835 (SIG/BAK/OVRL) + P.808 (torchmetrics). All see the same 16 kHz mono audio |
| Speed | generation time per sentence after one warm-up call, 4 threads; × real time = seconds of audio / seconds of compute |
| Statistics | sentence = unit (seeds averaged per sentence); mean with 95% bootstrap CI (10,000 resamples); pairwise Wilcoxon signed-rank on paired sentences, Holm-corrected |

## Results

Mean over 30 sentences [95% bootstrap CI] ([results/summary.md](results/summary.md), per clip: [results/per_utterance.csv](results/per_utterance.csv)):

| Engine | × real time | WER % NVIDIA | WER % Parakeet-pt | UTMOS22 | UTMOSv2 | DNSMOS OVRL |
|---|---|---|---|---|---|---|
| Natural speech (TAGARELA, other texts) | – | (21.4) | (12.3) | 2.29 [2.16, 2.42] | 2.48 [2.38, 2.58] | 3.02 [2.97, 3.08] |
| Windows Maria | 14.72 | 0.9 [0.0, 2.0] | 2.2 [0.2, 5.1] | 2.63 [2.56, 2.70] | 1.98 [1.88, 2.07] | 3.13 [3.08, 3.19] |
| **Pocket TTS** | **1.64** | **4.4 [1.9, 7.8]** | **2.9 [1.0, 5.5]** | **3.66 [3.60, 3.71]** | **3.27 [3.21, 3.33]** | **3.22 [3.18, 3.26]** |
| Pocket TTS 24L | 0.57 | 22.8 [15.7, 30.9] | 4.2 [1.7, 7.2] | 3.51 [3.45, 3.56] | 3.18 [3.11, 3.25] | 3.21 [3.15, 3.26] |
| MOSS-TTS-Nano | 0.31 | 33.8 [26.8, 41.3] | 23.7 [17.4, 30.5] | 3.10 [3.02, 3.17] | 2.66 [2.58, 2.75] | 3.12 [3.07, 3.17] |

![quality vs speed](results/fig_quality_speed.png)
![all metrics](results/fig_metrics.png)

Pairwise tests: [results/pairwise.md](results/pairwise.md). Metric agreement and recognizer agreement:
[results/agreement.md](results/agreement.md). Seed variability: [results/seeds.md](results/seeds.md).
Listening page (seed 1 of every engine, with each clip's UTMOS22 and transcript): `out/index.html`.

## Findings

1. **Pocket TTS (100M, `portuguese`) is the only engine both good and faster than real time on this CPU**: best on
   every quality estimator (UTMOS22 3.66, UTMOSv2 3.27, DNSMOS OVRL 3.22), few word errors (2.9–4.4%), 1.64× real
   time. All its UTMOS differences to the other engines are significant (Holm-corrected Wilcoxon, p < 0.05).
2. **The larger variants are not better.** Pocket TTS 24L is slower than real time (0.57×) and does not improve
   any metric. MOSS-TTS-Nano, despite "CPU-friendly" claims measured on Apple M4, runs at 0.31× real time here and
   garbles a third of the words (both recognizers agree, ρ = 0.83).
3. **The recognizer changes the intelligibility conclusion.** For Pocket TTS 24L, NVIDIA's model gives 22.8% WER
   and Parakeet-pt 4.2%, with no utterance-level agreement (ρ = 0.03). NVIDIA hears clipped word endings
   ("Mesm assimos trê amigos chegara cedo estaç"); Parakeet-pt, fine-tuned partly on synthetic speech, returns the
   intended sentence. Either it repairs what is missing or NVIDIA's model is less robust: only listeners can tell.
4. **The MOS estimators do not transfer cleanly to Brazilian Portuguese.** UTMOS22 ranks real human speech *last*
   (2.29, below the robotic Maria voice at 2.63); UTMOSv2 puts it fourth; DNSMOS ranks it last. The two UTMOS
   versions agree with each other (ρ = 0.76) but barely with DNSMOS (ρ = 0.25–0.31) and hardly with WER
   (|ρ| ≤ 0.15). They are useful to rank similar TTS systems, not as absolute quality for this language and domain.
5. **Sampling noise is engine-dependent.** Between two seeds, the same sentence's WER changes by 3.3 pp on average
   for Pocket TTS, 17.3 pp for Pocket 24L and 20.2 pp for MOSS: single-seed evaluations of the latter two would be
   unreliable.

## Limitations

- One CPU; speed on other hardware (Apple M-series, recent x86) will differ, as MOSS's own claims illustrate.
- 30 sentences, one voice per engine, at most two seeds. Kitten TTS 2 (1.7 B) was started but deferred: 0.05× real
  time and ~4 GB of RAM on this laptop (20 of 30 sentences parked in `out_pending/`).
- No human listening test yet. The MOS estimators were trained mostly on English read speech, so their absolute
  values for Portuguese are not MOS; whether a voice sounds Brazilian or European Portuguese is not measured at all.
- The natural anchor is spontaneous podcast speech (TAGARELA, enhanced with Vocos at 16 kHz), not read speech of
  the same sentences; its WER is not comparable with the TTS rows.
- MOSS clones a voice from one reference clip; other references, or its built-in voices, may behave differently.
  Its output (48 kHz stereo) was mixed to mono and resampled to 16 kHz like everything else.
- Licenses: Pocket TTS CC-BY-4.0 (gated; the voice-cloning-free variant is open); MOSS-TTS-Nano Apache-2.0 (the
  README still says "not yet licensed for redistribution", the LICENSE file is Apache-2.0); TAGARELA CC-BY-NC-SA-4.0.

## Next for a paper

- A human listening test (MOS + "Brazilian or European?") on a subset, to measure how well each estimator and
  recognizer tracks listeners in Brazilian Portuguese.
- All 5 UTMOSv2 folds (fold 1 is already downloaded) and Kitten TTS 2 to complete the table.
- The same engines inside the browser (WebAssembly / WebGPU), the setting that motivates the study.

## Reproduce

```bash
pip install pocket-tts kittenml jiwer timm matplotlib nemo_toolkit[asr]
pip install --no-deps -e <path to sarulab-speech/UTMOSv2>   # weights: ~/.cache/utmosv2/models/fusion_stage3/fold0_s42_best_model.pth
git clone https://github.com/OpenMOSS/MOSS-TTS-Nano ~/Documents/GitProjects/MOSS-TTS-Nano   # ONNX weights download on first use
export PYTHONUTF8=1
python research/tts-ptbr/pick_reference.py
python research/tts-ptbr/synth.py natural
python research/tts-ptbr/synth.py maria
python research/tts-ptbr/synth.py pocket 1,2;  python research/tts-ptbr/synth.py pocket24 1,2;  python research/tts-ptbr/synth.py moss 1,2
for m in asr_nvidia asr_parakeet utmos22 utmosv2 dnsmos; do python research/tts-ptbr/score.py $m; done
python research/tts-ptbr/report.py && python research/tts-ptbr/analysis.py
```

`PYTHONUTF8=1` because pocket-tts opens its config files without an encoding (fails on Windows' code page).
UTMOSv2's own downloader calls `wget`, which Windows lacks; the fold checkpoints were fetched with `huggingface_hub`.
