# PT-BR `< 1 s` Browser Voice Agent — Status & Próximos Passos

Registro do estado atual do perfil experimental `?profile=ptbr` e do roadmap para torná-lo público no GitHub Pages com um LLM mais inteligente em português do Brasil.

---

## 1. O que já foi implementado e medido localmente

Perfil `?profile=ptbr` em [h1-browser-libs/index.html](h1-browser-libs/index.html):

| Etapa | Modelo / Módulo | Hardware | Notas |
|---|---|---|---|
| **VAD** | Silero VAD v5 | **CPU** (ORT WASM separado) | Isolado do `ortGpu` para evitar concorrência de heap WASM |
| **Detecção de turno** | Smart Turn v3 ([smart-turn.js](h1-browser-libs/smart-turn.js)) | **GPU** (WebGPU) + `fastMel` JS | FFT *mixed-radix* 16×25 pulando zeros: **5 ms** Mel + **62 ms** WebGPU (**67 ms** total, auto-verificado `< 0.02` vs. Transformers.js) |
| **STT (streaming nativo)** | Nemotron 3.5 PT-BR INT4 ([nemotron-ptbr.js](h1-browser-libs/nemotron-ptbr.js)) | **GPU** (encoder INT4) + **CPU** (decoder/joint) | Streaming *cache-aware* em chunks de 560 ms; flush especulativo aos 128 ms de silêncio |
| **LLM** | Qwen2.5-0.5B-Instruct Q4_0 ([llm.js](h2-own-inference-engine/engine/llm.js)) | **GPU** (WebGPU, motor próprio H2) | Prefill especulativo (`llm.prefill()`) em paralelo com Smart Turn v3 |
| **TTS (streaming)** | Kyutai Pocket TTS PT-BR (`rafael`, Q8 GGUF) | **GPU** (WebGPU via `phonon-tts@0.4.0-rc.2`, 1 thread) | 4.44× real-time, pre-buffer de 2 chunks (160 ms), **0 underruns** |

### Benchmark real (Chrome, GTX 1050 3 GB, `MIC=h1-browser-libs/bench/mic_ptbr.wav`)

| Turno | `endpointMs` | `asrWaitMs` | `llmTtftMs` | `llmFirstSentenceMs` | `ttsFirstMs` | `ttsUnderruns` | **`v2vMs`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 (*"você prefere café com leite..."*) | 493 ms | **0 ms** | **0 ms** | 141 ms | 202 ms | **0** | **878 ms** |
| 2 (*"vou marcar a reunião..."*) | 612 ms | **0 ms** | 67 ms | 269 ms | 91 ms | **0** | **1012 ms** |

* **Carga (cache):** `15.2 s` · **Memória de pico:** GPU `2816 MB`, Renderer `2004 MB`.

---

## 2. Próximos passos (em ordem de prioridade)

### Passo 1 — Publicar os pesos do Pocket TTS PT-BR no Hugging Face (habilitar no GitHub Pages)
Hoje `POCKET_PT_BASE` em [h1-browser-libs/index.html](h1-browser-libs/index.html) aponta localmente para `../research/tts-ptbr/browser/models/pocket-pt/` (gitignored, ~110 MB, pesos **CC-BY-4.0** da Kyutai).

1. Criar um repo público no Hugging Face (ex.: `Pedro-121GW/pocket-tts-ptbr-phonon`, licença `cc-by-4.0` com atribuição a `kyutai/pocket-tts-without-voice-cloning`).
2. Subir apenas os 4 arquivos necessários de `research/tts-ptbr/browser/models/pocket-pt/`:
   * `model.q8.gguf`
   * `tokenizer.json`
   * `config.json`
   * `embeddings/rafael.safetensors`
   ```bash
   huggingface-cli login
   huggingface-cli upload Pedro-121GW/pocket-tts-ptbr-phonon research/tts-ptbr/browser/models/pocket-pt/model.q8.gguf model.q8.gguf
   huggingface-cli upload Pedro-121GW/pocket-tts-ptbr-phonon research/tts-ptbr/browser/models/pocket-pt/tokenizer.json tokenizer.json
   huggingface-cli upload Pedro-121GW/pocket-tts-ptbr-phonon research/tts-ptbr/browser/models/pocket-pt/config.json config.json
   huggingface-cli upload Pedro-121GW/pocket-tts-ptbr-phonon research/tts-ptbr/browser/models/pocket-pt/embeddings/rafael.safetensors embeddings/rafael.safetensors
   ```
3. Atualizar `POCKET_PT_BASE` em [h1-browser-libs/index.html](h1-browser-libs/index.html) para:
   `https://huggingface.co/Pedro-121GW/pocket-tts-ptbr-phonon/resolve/main/`
4. Fazer `git push origin main` para liberar `?profile=ptbr` no GitHub Pages.

### Passo 2 — Deixar o LLM muito mais inteligente em PT-BR (mantendo `< 1 s`)
Nos testes, o `Qwen2.5-0.5B` apresentou erros gramaticais em PT-BR (*"O reunião está planejado..."*). Ordem recomendada:

1. **Teste imediato com `Qwen2.5-1.5B-Instruct` (Q4_0 GGUF)** — mesma arquitetura `qwen2` já suportada pelo motor H2 (basta passar `?profile=ptbr&h2model=<url_qwen25_1.5b_q4_0.gguf>` e validar se cabe nos 3 GB de VRAM da GTX 1050 junto com o Nemotron; se ficar apertado na 3 GB, testar também com Parakeet v3 208 MB).
2. **Suporte a `Qwen3-0.6B` / `Qwen3-1.7B` (`/no_think`) no motor H2** — adicionar **QK-Norm** em [webgpu.js](h2-own-inference-engine/engine/webgpu.js) e [kernels.c](h2-own-inference-engine/engine/kernels.c) (Qwen3 foi treinado em 36T tokens — 2× mais dados e PT-BR muito superior).
3. **Vocabulary Pruning (152k → ~32k PT-BR + EN + pontuação)** — a tabela `lm_head` do Qwen ocupa ~153 MB (~35% do arquivo e ~35% do tempo por token). Podar tokens CJK/árabe/cirílico e remapear o GGUF + `tokenizer.json` gera **−100 a −120 MB de RAM/VRAM** e **+25–30% de tok/s** sem perda em PT-BR.
4. **Destilação / LoRA conversacional em PT-BR** — gerar 10k–20k turnos falados curtos com um modelo professor forte (cobrindo ruído de ASR, respostas de 1–2 frases próprias para TTS, sem markdown, e abertura com cláusula curta de 4–6 palavras para disparar o TTS mais cedo) e treinar LoRA/QLoRA + exportar para Q4_0 GGUF.

### Passo 3 — Otimizações extras de latência, VRAM e mobile (iPhone)
* **VRAM na GTX 1050 (3 GB):** hoje `ptbr` bate `2816 MB` de GPU. Comparar `Nemotron INT4` (~690 MB) vs. `Parakeet Redux 2-bit` (208 MB, ~1 GB a menos de VRAM e `asrWaitMs = 0 ms` com especulação) em PT-BR, para ter um perfil PT-BR que também caiba com folga em GPUs de 3–4 GB junto com um LLM de 1.5B.
* **Tiled MatMul no prefill GPU do H2** ([webgpu.js](h2-own-inference-engine/engine/webgpu.js)): reduzir prefill de conversas longas (256 tokens: 766 ms → ~120 ms).
* **Multithreading no `phonon-tts` (quando quiser liberar CPU/mobile):** servir `wasm-threads/` na mesma origem (GitHub Pages) para liberar 2–3 threads WASM no Phonon sem bloqueio cross-origin do Rayon.
* **Perfil mobile / iPhone com voz neural leve:** testar variantes menores do Phonon (6.8M / 13M, ~15–28 MB) com `lite`/`superlite` e adicionar aviso suave no UI se um usuário mobile escolher um perfil pesado (`normal`, `h2`, `ptbr`).
* **Limpeza do repositório:** revisar e commitar os arquivos pendentes de `notebooks/`, `research/tts-ptbr/`, `README.md` e `wiki/`.

---

## Como rodar localmente agora

```bash
cd e2e-browser-voice-agent
python serve.py
# Abrir no Chrome/Edge:
# http://127.0.0.1:8765/h1-browser-libs/?profile=ptbr
```

Benchmark reproduzível:
```powershell
$env:VERSION="ptbr"
$env:MIC="h1-browser-libs/bench/mic_ptbr.wav"
python h1-browser-libs/bench/latency_test.py
```
