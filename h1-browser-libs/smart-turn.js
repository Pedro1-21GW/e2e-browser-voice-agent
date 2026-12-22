// Smart Turn v3 (Pipecat) semantic endpointing in the browser (23 languages including PT-BR).
// Analyzes prosody, intonation and hesitations on the last <= 8 s of raw 16 kHz audio (left-padded with zeros)
// to decide whether the speaker finished their turn (~200-250 ms) or merely paused mid-sentence.

import { AutoFeatureExtractor } from "@huggingface/transformers";

const MODEL_ID = "onnx-community/smart-turn-v3-ONNX";
const BASE = `https://huggingface.co/${MODEL_ID}/resolve/main/onnx/`;
const CACHE_NAME = "voice-agent-models";
const SR = 16000;
const WINDOW_SAMPLES = 8 * SR;   // 128,000 samples (8 s)
const N_FFT = 400, HOP = 160, N_MELS = 80, N_FRAMES = 800, N_BINS = 201;

// Fast mixed-radix (16 × 25 = 400) real-input DFT for Whisper's 400-pt STFT.
// Skips leading zero-padded frames of the 8 s window, cutting feature extraction from ~170 ms to ~5 ms.
function buildFastWhisperMel(melFilters) {
  // Periodic Hann window of length 400.
  const win = new Float32Array(N_FFT);
  for (let n = 0; n < N_FFT; n++) win[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / N_FFT));

  // Flatten melFilters ([80][201] or flat Float32Array) into sparse non-zero ranges per bin for fast matmul.
  const rows = [];
  for (let m = 0; m < N_MELS; m++) {
    const src = Array.isArray(melFilters[0]) || ArrayBuffer.isView(melFilters[0])
      ? melFilters[m]
      : melFilters.subarray(m * N_BINS, (m + 1) * N_BINS);
    let lo = N_BINS, hi = -1;
    for (let k = 0; k < N_BINS; k++) if (src[k] !== 0) { if (k < lo) lo = k; if (k > hi) hi = k; }
    const w = new Float32Array(Math.max(0, hi - lo + 1));
    for (let k = lo; k <= hi; k++) w[k - lo] = src[k];
    rows.push({ lo, hi, w });
  }

  // Precompute cos/sin for radix-25 and twiddle factors for 16 × 25 Cooley-Tukey.
  const c25 = new Float32Array(25 * 25), s25 = new Float32Array(25 * 25);
  for (let k = 0; k < 25; k++) {
    for (let n = 0; n < 25; n++) {
      const a = (-2 * Math.PI * k * n) / 25;
      c25[k * 25 + n] = Math.cos(a);
      s25[k * 25 + n] = Math.sin(a);
    }
  }
  const twRe = new Float32Array(16 * 25), twIm = new Float32Array(16 * 25);
  for (let r = 0; r < 16; r++) {
    for (let k = 0; k < 25; k++) {
      const a = (-2 * Math.PI * r * k) / 400;
      twRe[r * 25 + k] = Math.cos(a);
      twIm[r * 25 + k] = Math.sin(a);
    }
  }
  // Precompute radix-16 twiddles (bit-reversed 16-pt FFT).
  const bitRev16 = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
  const r16Re = new Float32Array(8), r16Im = new Float32Array(8);
  for (let k = 0; k < 8; k++) {
    const a = (-2 * Math.PI * k) / 16;
    r16Re[k] = Math.cos(a); r16Im[k] = Math.sin(a);
  }

  const seg = new Float32Array(N_FFT);
  const tRe = new Float32Array(N_FFT), tIm = new Float32Array(N_FFT);
  const bRe = new Float32Array(16), bIm = new Float32Array(16);
  const pow = new Float32Array(N_BINS);
  const out = new Float32Array(N_MELS * N_FRAMES);
  const INV_LN10 = 1 / Math.LN10;

  function dft400Power() {
    // 16 independent 25-pt real-input DFTs: x[16*m + r] -> T[r, k] * twiddle(r, k)
    for (let r = 0; r < 16; r++) {
      const twOff = r * 25;
      for (let k = 0; k < 25; k++) {
        const cOff = k * 25;
        let re = 0, im = 0;
        for (let m = 0; m < 25; m++) {
          const x = seg[16 * m + r];
          re += x * c25[cOff + m];
          im += x * s25[cOff + m];
        }
        const wr = twRe[twOff + k], wi = twIm[twOff + k];
        tRe[k * 16 + r] = re * wr - im * wi;
        tIm[k * 16 + r] = re * wi + im * wr;
      }
    }
    // 25 independent 16-pt radix-2 FFTs -> X[25*q + k]
    for (let k = 0; k < 25; k++) {
      const base = k * 16;
      for (let i = 0; i < 16; i++) {
        const j = bitRev16[i];
        bRe[i] = tRe[base + j]; bIm[i] = tIm[base + j];
      }
      for (let len = 2; len <= 16; len <<= 1) {
        const half = len >> 1, step = 16 / len;
        for (let i = 0; i < 16; i += len) {
          for (let j = 0; j < half; j++) {
            const wr = r16Re[j * step], wi = r16Im[j * step];
            const a = i + j, b = a + half;
            const vr = bRe[b] * wr - bIm[b] * wi, vi = bRe[b] * wi + bIm[b] * wr;
            bRe[b] = bRe[a] - vr; bIm[b] = bIm[a] - vi;
            bRe[a] += vr; bIm[a] += vi;
          }
        }
      }
      for (let q = 0; q < 16; q++) {
        const idx = 25 * q + k;
        if (idx < N_BINS) pow[idx] = bRe[q] * bRe[q] + bIm[q] * bIm[q];
      }
    }
  }

  return function compute(buf, firstNonZeroSample) {
    // Frames entirely inside the left zero-pad have zero energy -> log10(1e-10) = -10.
    const firstActive = Math.max(0, Math.floor((firstNonZeroSample - 200) / HOP));
    out.fill(-10.0);
    let maxLog = -10.0;
    for (let f = firstActive; f < N_FRAMES; f++) {
      const center = f * HOP - 200;
      for (let n = 0; n < N_FFT; n++) {
        let idx = center + n;
        if (idx < 0) idx = -idx;
        else if (idx >= WINDOW_SAMPLES) idx = 2 * WINDOW_SAMPLES - 2 - idx;
        seg[n] = buf[idx] * win[n];
      }
      dft400Power();
      for (let m = 0; m < N_MELS; m++) {
        const { lo, hi, w } = rows[m];
        let acc = 0;
        for (let k = lo; k <= hi; k++) acc += w[k - lo] * pow[k];
        const lv = Math.log(acc > 1e-10 ? acc : 1e-10) * INV_LN10;
        out[m * N_FRAMES + f] = lv;
        if (lv > maxLog) maxLog = lv;
      }
    }
    const floor = maxLog - 8.0;
    for (let i = 0; i < out.length; i++) {
      const v = out[i] < floor ? floor : out[i];
      out[i] = (v + 4.0) * 0.25;
    }
    return out;
  };
}

async function fetchModelBytes(url, expected, onProgress) {
  const cache = await caches.open(CACHE_NAME).catch(() => null);
  const hit = cache && await cache.match(url);
  if (hit) {
    const b = new Uint8Array(await hit.arrayBuffer());
    onProgress(b.length, b.length);
    return b;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching Smart Turn v3`);
  const total = Number(res.headers.get("content-length")) || expected;
  const reader = res.body.getReader();
  let bytes = new Uint8Array(total), got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > bytes.length) {
      const nb = new Uint8Array(Math.max(bytes.length * 2, got + value.length));
      nb.set(bytes.subarray(0, got)); bytes = nb;
    }
    bytes.set(value, got); got += value.length;
    onProgress(got, total);
  }
  bytes = bytes.subarray(0, got);
  if (cache) await cache.put(url, new Response(bytes)).catch(() => {});
  return bytes;
}

export async function loadSmartTurn(ort, { onProgress = () => {}, serialize = (fn) => fn() } = {}) {
  const adapter = navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null);
  const useGpu = !!adapter;
  const hasF16 = useGpu && adapter.features.has("shader-f16");
  // On WebGPU use fp16/fp32 (~55 ms vs ~800 ms for int8 on WASM); on CPU fallback use 8.2 MB int8.
  const file = useGpu ? (hasF16 ? "model_fp16.onnx" : "model.onnx") : "model_int8.onnx";
  const expected = useGpu ? (hasF16 ? 16_000_000 : 32_000_000) : 8_580_000;
  const [extractor, modelBytes] = await Promise.all([
    AutoFeatureExtractor.from_pretrained(MODEL_ID),
    fetchModelBytes(BASE + file, expected, onProgress),
  ]);
  let device = useGpu ? "webgpu" : "wasm";
  let session;
  try {
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: useGpu ? ["webgpu", "wasm"] : ["wasm"],
      graphOptimizationLevel: "all",
    });
  } catch {
    device = "wasm";
    session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
  }
  const inName = session.inputNames[0];
  const outName = session.outputNames[0];
  const isLogit = outName === "logits";
  const buf = new Float32Array(WINDOW_SAMPLES);

  // Build fast mixed-radix Mel extractor using Transformers.js's exact filterbank, and self-verify once.
  let fastMel = null;
  if (extractor.config?.mel_filters) {
    try {
      const candidate = buildFastWhisperMel(extractor.config.mel_filters);
      const probe = new Float32Array(WINDOW_SAMPLES);
      for (let i = WINDOW_SAMPLES - 16000; i < WINDOW_SAMPLES; i++) probe[i] = Math.sin(i * 0.13) * 0.3;
      const ref = (await extractor(probe, { sampling_rate: SR })).input_features.data;
      const got = candidate(probe, WINDOW_SAMPLES - 16000);
      let maxDiff = 0;
      for (let i = 0; i < ref.length; i++) { const d = Math.abs(ref[i] - got[i]); if (d > maxDiff) maxDiff = d; }
      if (maxDiff < 0.02) fastMel = candidate;
    } catch { /* fall back to Transformers.js extractor */ }
  }

  async function predict(wav) {
    const t0 = performance.now();
    // Smart Turn v3 expects the utterance right-aligned in an 8 s buffer (zeros at the start).
    let pad = 0;
    if (wav.length >= WINDOW_SAMPLES) {
      buf.set(wav.subarray(wav.length - WINDOW_SAMPLES));
    } else {
      pad = WINDOW_SAMPLES - wav.length;
      buf.fill(0, 0, pad);
      buf.set(wav, pad);
    }
    let featData, featDims;
    if (fastMel) {
      featData = fastMel(buf, pad);
      featDims = [1, N_MELS, N_FRAMES];
    } else {
      const feats = await extractor(buf, { sampling_rate: SR });
      featData = feats.input_features.data;
      featDims = feats.input_features.dims;
    }
    const t1 = performance.now();
    const tensor = new ort.Tensor("float32", featData, featDims);
    const out = await serialize(() => session.run({ [inName]: tensor }));
    const t2 = performance.now();
    const raw = out[outName].data[0];
    const prob = isLogit ? 1 / (1 + Math.exp(-raw)) : raw;
    return { complete: prob >= 0.5, prob, raw, outName, featMs: t1 - t0, runMs: t2 - t1, ms: t2 - t0 };
  }

  // Warm up twice: first compiles WebGPU shaders, second reports steady-state latency.
  await predict(new Float32Array(SR));
  const warm = await predict(new Float32Array(SR));
  return { predict, device, fastMel: !!fastMel, inName, outName, warm };
}
