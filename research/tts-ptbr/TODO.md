# TODO: Brazilian Portuguese TTS evaluation

Open work, in the order it should happen. Results so far: [README.md](README.md); explanations: [wiki](wiki/Home.md).

## 1. Finish Kitten TTS 2 (deferred on 2026-10-12)

Kitten TTS 2 (1.7B, voice "Portuguese") runs at ~0.05× real time on the test laptop (~95 s per sentence) and needs
~4 GB of free RAM, so it was stopped to finish the other engines first.

**Done:** sentences 1–20, seed 1, parked in `out_pending/kitten/` (not in git; `timing.json` holds rows 1–20.
Clips 21 and 22 were written before the stop but have no timing row: regenerate them).

**To do** (close the browser first; one chunk ≈ 8 minutes, run in the foreground so a low-memory kill can't hit a
background job):

```bash
export PYTHONUTF8=1
mv research/tts-ptbr/out_pending/kitten research/tts-ptbr/out/kitten
python research/tts-ptbr/synth.py kitten 1 21-24
python research/tts-ptbr/synth.py kitten 1 25-28
python research/tts-ptbr/synth.py kitten 1 29-30
for m in dnsmos utmos22 asr_nvidia asr_parakeet utmosv2; do python research/tts-ptbr/score.py $m 480; done   # resumable: repeat until "0 left"
python research/tts-ptbr/report.py && python research/tts-ptbr/analysis.py
```

Then add Kitten to `analysis.py`'s engine lists and labels, and to the README and wiki tables.

## 2. Human listening test (the paper's main gap)

- A subset (e.g. 10 sentences × each engine + natural anchors), Brazilian listeners.
- Ask: MOS (1–5) and "Brazilian or European Portuguese?".
- Use it to check: which recognizer was right about Pocket TTS 24L (clipped word endings or not), and how well
  UTMOS22 / UTMOSv2 / DNSMOS track listeners in Brazilian Portuguese.

## 3. Strengthen the estimates

- UTMOSv2 with all 5 folds (only fold 0 used; fold 1 is downloaded in `~/.cache/utmosv2`, folds 2–4 are 818 MB
  each). First measure the spread between folds on ~30 clips; use 5 if it's larger than ~0.05.
- More voices per engine (Pocket's other voices, MOSS with other references and its built-in voices), more seeds.
- The same measurements on other hardware (recent x86, Apple M-series): MOSS's own speed claims come from an M4.

## 4. Back up the audio

The audio (`out/`, `out_pending/`, `out_prelim/`, ~70 MB) is only on the laptop: git ignores it. Before the paper,
publish it somewhere citable (e.g. a Hugging Face dataset), keeping TAGARELA's CC-BY-NC-SA terms for the natural
anchors and the reference voice.

## 5. Port Pocket TTS to the browser engine (Hypothesis 2, milestone M4)

Plan in [wiki page 5](wiki/05-speed-and-the-browser.md): look for existing ports, profile in Python, quantize the
transformer core, reuse the LLM kernels, add the audio decoder, check against PyTorch and against this evaluation's
WER, target ≥ 2× real time on CPU (WebAssembly) and ≥ 10× on GPU (WebGPU).
