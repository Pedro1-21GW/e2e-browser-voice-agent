# 2. The contenders

**Core idea:** we compared three small open models that say they speak Portuguese against the voice already built
into the computer. "Small" matters: the goal is a voice that fits inside a browser tab, so a model's size is as
important as its sound.

## The four engines (and the one we deferred)

| Engine | Size | How it speaks Portuguese | How we ran it | License |
|---|---|---|---|---|
| **Windows "Maria"** | built in | Microsoft's Brazilian system voice (what a browser uses for its "device voice") | System.Speech, through PowerShell | part of Windows |
| **Pocket TTS** (Kyutai) | ~100M parameters | `language="portuguese"`, voice *rafael* | `pocket-tts` package, PyTorch, 4 threads | CC-BY-4.0 |
| **Pocket TTS 24L** | larger (24 layers) | `language="portuguese_24l"`, voice *rafael* | same package | CC-BY-4.0 |
| **MOSS-TTS-Nano** (OpenMOSS) | 0.1B model + 20M audio codec | listed language "pt"; no ready Portuguese voice, so it **clones** a Brazilian reference recording | official ONNX Runtime CPU version, 4 threads | Apache-2.0 (LICENSE file) |
| *Kitten TTS 2 (deferred)* | *1.7B* | *voice "Portuguese"* | *`kittenml`, PyTorch* | *Stellon community license* |

None of the three model cards says whether its Portuguese is Brazilian or European. That can only be judged by
listening.

## What "size" buys, in the analogy of a bakery

A small bakery (100M parameters) can bake bread for a neighbourhood on one oven; a factory (1.7B) makes beautiful
bread but needs a building. Kitten TTS 2 is the factory: in the preliminary test it read every word perfectly, but
needed **~95 seconds per sentence** and **~4 GB of RAM** on this laptop. A browser tab can't host that, so it was
deferred (20 of 30 sentences are done and parked).

## Two details that change what each engine has to do

**MOSS produces 48 kHz stereo; the others produce 24 kHz (Pocket) or 22 kHz mono (Maria).** For a voice assistant,
16 kHz mono is enough. A codec that writes 48,000 × 2 samples per second does ~4× the output work of one writing
24,000 × 1, work the listener never hears. (Every engine was evaluated at 16 kHz mono, so no one gained from it.)

**MOSS needs a reference voice.** To be fair, the reference was chosen objectively: among 80 Brazilian (`pt-br`)
clips of 6–12 s from the TAGARELA podcast dataset, the one with the highest DNSMOS "overall" score (the cleanest).

```
TAGARELA (pt-br podcasts) ──▶ 80 clips of 6–12 s ──▶ DNSMOS overall ──▶ best: 11 s, OVRL 3.36 ──▶ MOSS clones it
```

## The surprising part

MOSS-TTS-Nano's README promises it "runs smoothly on a single CPU core on a MacBook Air M4". On this 2019 Intel
laptop, with 4 threads, it produced **0.31 seconds of audio per second of compute**: three times slower than speech.
Claims measured on one chip family don't carry over to another.

**Bottom line:** three of the engines are small enough for a browser in principle; the comparison decides which of
them is good enough to be worth the porting work.
