# 5. Speed, memory and the browser

**Core idea:** an assistant must produce speech faster than it is spoken, on the user's machine, next to a speech
recognizer and a language model. On this laptop's CPU only Pocket TTS clears that line, and with a small margin.

## The analogy: a conveyor belt

The speaker plays audio at a fixed speed, like a conveyor belt. The TTS puts boxes on it. If it fills the belt
faster than the belt moves (more than 1× real time), there is always something to play. If not, the belt runs empty
and the listener hears gaps.

```
× real time:   0.31          0.57          1.0                1.64                          14.7
               MOSS          Pocket 24L    │ the belt's speed  Pocket TTS                    Maria
               ◀── gaps: can't keep up ────┤──── keeps up ─────────────────────────────────────▶
```

## The real numbers (4 threads, i5-9300HF)

| Engine | × real time | Load time | Memory (process) |
|---|---|---|---|
| Windows Maria | 14.7 | – | ~40 MB |
| **Pocket TTS** | **1.64** | 8 s | 0.7 GB |
| Pocket TTS 24L | 0.57 | 10 s | 1.8 GB |
| MOSS-TTS-Nano (ONNX) | 0.31 | 12 s | 2.2 GB |
| Kitten TTS 2 (deferred) | 0.05 | 42–59 s | 3.7–4.1 GB |

![quality vs speed](../results/fig_quality_speed.png)

Pocket TTS's 1.64× is measured with the CPU to itself. In the assistant, the same CPU also runs the language model
(28–33 tokens/s on our own engine) and the speech recognizer, so the margin shrinks. That's why the plan is to
**port** it to the engine written for this project, rather than run it as is.

## What running it in a browser tab would take

The engine in [Hypothesis 2](../../../h2-own-inference-engine/README.md) already runs a 0.5B language model with
hand-written WebGPU kernels and C compiled to WebAssembly. Pocket TTS has a similar transformer core plus an audio
decoder, so the plan is:

```
0. look for existing ports (C++, Rust, ONNX)          4. check each part against PyTorch, then WER on the 30 sentences
1. profile in Python: where does the time go?         5. targets: ≥ 2× real time on CPU (WASM), ≥ 10× on GPU (WebGPU),
2. read the weights directly, quantize the core          first audio < 300 ms
3. reuse the LLM kernels; add the audio decoder      6. stream it into the voice agent, sharing the CPU with the LLM
```

Lowering the output to 16 kHz would help only if the audio decoder, not the transformer, dominates the time, and
only with a decoder retrained for that rate (the upsampling factors are baked into its weights). 8 kHz is not an
option: it's telephone quality, which hurts both listeners and recognizers.

## The surprising part

Bigger was slower **and** not better here: Pocket 24L and MOSS lose to the 100M Pocket on every quality estimator
and on speed. And the biggest model of all, Kitten TTS 2, said every word right in the preliminary test but needed
95 seconds per sentence. For an on-device assistant, the smallest model that's good enough is the best model.

**Bottom line:** Pocket TTS is the only candidate that keeps up with speech on a laptop CPU; porting it to the
browser engine is the next step, and the other three are out for now.
