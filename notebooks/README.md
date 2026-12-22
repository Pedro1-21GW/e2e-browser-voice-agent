# Notebooks

Step-by-step, runnable deep dives into what the two hypotheses built and measured. Both are executed, so the outputs
and figures render on GitHub without running anything.

| Notebook | Covers | Needs |
|---|---|---|
| [01_h1_browser_voice_agent.ipynb](01_h1_browser_voice_agent.ipynb) | Hypo 1: VAD and end-pointing, log-mel features, the speech encoder's cost, ternary weights, the TDT decoder loop, clause-level streaming into TTS, the latency rounds, the roofline model, memory accounting. Mostly **mock** stages, checked against the measured numbers in the README. | numpy, torch, matplotlib |
| [02_h2_inference_engine_deep_dive.ipynb](02_h2_inference_engine_deep_dive.ipynb) | Hypo 2: a GGUF reader, Q4_0 / Q8_0 byte layouts, the BPE tokenizer, every piece of the transformer on a tiny mock model, KV cache and prefix reuse, sampling, then the **real Qwen2.5-0.5B** run by the notebook's own code and checked against Hugging Face; the CPU engine's int8 integer dot products; GPU kernel concepts (workgroups, DP4A, tiling); the thread-barrier race. | the above + `regex`; the model file for Parts 2-4, 9-11 |

```bash
pip install numpy torch matplotlib regex jupyter
jupyter lab notebooks/
```

Notebook 2 reads `../models/qwen2.5-0.5b-instruct-q4_0.gguf` and `../h2-own-inference-engine/m1-llm/reference.json`.
Without the model file every cell that needs it prints a skip message and the mock-model parts still run
(the model is downloaded by the H2 lab page; `models/` is git-ignored). Real-model parts need ~1.5 GB of free RAM and take about 80 s in total on the test laptop.
