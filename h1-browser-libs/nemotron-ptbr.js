// Native cache-aware streaming Brazilian Portuguese ASR in the browser:
// ottema/nemotron-3.5-asr-ptbr-onnx-int4 (NVIDIA Nemotron 3.5 Streaming 0.6B fine-tuned on 366k PT-BR samples).
// Encoder (INT4) runs on WebGPU, RNN-T decoder + joint run on CPU (WASM), and 128-bin Mel features run in pure JS.
// Based on the streaming architecture of ottema/nemotron-3.5-asr-ptbr-webgpu.

const C = {
  BASE: "https://huggingface.co/ottema/nemotron-3.5-asr-ptbr-onnx-int4/resolve/main/",
  CACHE_NAME: "nemotron-asr-ptbr-int4-v1",
  SR: 16000,
  N_FFT: 512,
  HOP: 160,
  WIN: 400,
  N_MELS: 128,
  FMIN: 0,
  FMAX: 8000,
  PREEMPH: 0.97,
  LOG_GUARD: 1e-10,
  NEW_FRAMES: 56,      // 560 ms per streaming encoder step
  CACHE_FRAMES: 9,
  ENC_IN: 65,          // NEW_FRAMES + CACHE_FRAMES
  LAYERS: 24,
  D_MODEL: 1024,
  DEC_HID: 640,
  DEC_LAYERS: 2,
  VOCAB: 13088,
  BLANK: 13087,
  MAX_SYM: 10,
  LANG_ID_PTBR: 12,
};

// ---------- pure-JS 128-bin Mel spectrogram (offline + streaming) ----------
function hzToMel(hz) {
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, logstep = Math.log(6.4) / 27;
  return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logstep : hz / fsp;
}
function melToHz(mel) {
  const fsp = 200 / 3, minLogHz = 1000, minLogMel = minLogHz / fsp, logstep = Math.log(6.4) / 27;
  return mel >= minLogMel ? minLogHz * Math.exp(logstep * (mel - minLogMel)) : fsp * mel;
}
function buildMelFB() {
  const nBins = C.N_FFT / 2 + 1;
  const fft = new Float32Array(nBins);
  for (let i = 0; i < nBins; i++) fft[i] = (i * C.SR) / C.N_FFT;
  const mlo = hzToMel(C.FMIN), mhi = hzToMel(C.FMAX);
  const pts = new Float32Array(C.N_MELS + 2);
  for (let i = 0; i < C.N_MELS + 2; i++) pts[i] = melToHz(mlo + ((mhi - mlo) * i) / (C.N_MELS + 1));
  const fb = [];
  for (let m = 0; m < C.N_MELS; m++) {
    const row = new Float32Array(nBins);
    const lo = pts[m], ce = pts[m + 1], hi = pts[m + 2], enorm = 2 / (hi - lo);
    for (let k = 0; k < nBins; k++) {
      const f = fft[k];
      let w = Math.min((f - lo) / (ce - lo), (hi - f) / (hi - ce));
      row[k] = w > 0 ? w * enorm : 0;
    }
    fb.push(row);
  }
  return fb;
}
function buildWindow() {
  const w = new Float32Array(C.N_FFT);
  const off = (C.N_FFT - C.WIN) >> 1;
  for (let n = 0; n < C.WIN; n++) w[off + n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / C.WIN);
  return w;
}
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang), h = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < h; k++) {
        const a = i + k, b = a + h;
        const vr = re[b] * cr - im[b] * ci, vi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - vr; im[b] = im[a] - vi;
        re[a] += vr; im[a] += vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
}
function reflect(x, i) {
  const N = x.length;
  if (N === 1) return x[0];
  while (i < 0 || i >= N) {
    if (i < 0) i = -i;
    if (i >= N) i = 2 * N - 2 - i;
  }
  return x[i];
}
function frameToMel(seg, off, melFB, win, re, im) {
  for (let k = 0; k < C.N_FFT; k++) { re[k] = seg[off + k] * win[k]; im[k] = 0; }
  fft(re, im);
  const nBins = C.N_FFT / 2 + 1;
  const mel = new Float32Array(C.N_MELS);
  for (let m = 0; m < C.N_MELS; m++) {
    const row = melFB[m];
    let acc = 0;
    for (let b = 0; b < nBins; b++) acc += row[b] * (re[b] * re[b] + im[b] * im[b]);
    mel[m] = Math.log(acc + C.LOG_GUARD);
  }
  return mel;
}
function computeMelOffline(x, melFB, win) {
  const y = new Float32Array(x.length);
  y[0] = x[0];
  for (let n = 1; n < x.length; n++) y[n] = x[n] - C.PREEMPH * x[n - 1];
  const pad = C.N_FFT >> 1, P = y.length + C.N_FFT, padded = new Float32Array(P);
  for (let i = 0; i < P; i++) padded[i] = reflect(y, i - pad);
  const nFrames = 1 + Math.floor(y.length / C.HOP);
  const frames = [], re = new Float32Array(C.N_FFT), im = new Float32Array(C.N_FFT);
  for (let f = 0; f < nFrames; f++) frames.push(frameToMel(padded, f * C.HOP, melFB, win, re, im));
  return frames;
}
class StreamingMel {
  constructor(melFB, win) {
    this.melFB = melFB; this.win = win;
    this.prev = 0; this.buf = new Float32Array(0); this.started = false;
    this.re = new Float32Array(C.N_FFT); this.im = new Float32Array(C.N_FFT);
  }
  push(x) {
    if (!x.length) return [];
    const y = new Float32Array(x.length);
    y[0] = x[0] - C.PREEMPH * this.prev;
    for (let i = 1; i < x.length; i++) y[i] = x[i] - C.PREEMPH * x[i - 1];
    this.prev = x[x.length - 1];
    let head = new Float32Array(0);
    if (!this.started) {
      const pad = C.N_FFT >> 1;
      head = new Float32Array(pad);
      for (let j = 0; j < pad; j++) head[j] = reflect(y, j - pad);
      this.started = true;
    }
    const merged = new Float32Array(this.buf.length + head.length + y.length);
    merged.set(this.buf, 0); merged.set(head, this.buf.length); merged.set(y, this.buf.length + head.length);
    this.buf = merged;
    const frames = [];
    let off = 0;
    while (this.buf.length - off >= C.N_FFT) {
      frames.push(frameToMel(this.buf, off, this.melFB, this.win, this.re, this.im));
      off += C.HOP;
    }
    if (off > 0) this.buf = this.buf.slice(off);
    return frames;
  }
}
function detok(ids, vocab) {
  let s = "";
  for (const id of ids) s += vocab[id] ?? "";
  s = s.replace(/\u2581/g, " ");
  const m = s.match(/\s*<([a-z]{2}-[A-Za-z]{2,3})>\s*$/);
  if (m) s = s.slice(0, m.index);
  return s.replace(/\s+/g, " ").trim();
}

// ---------- cached streaming downloads (externalData uses Blobs to avoid double-buffering 690 MB in JS) ----------
async function fetchBlobCached(url, label, onFileProgress) {
  const cache = await caches.open(C.CACHE_NAME).catch(() => null);
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const len = Number(hit.headers.get("content-length")) || 1;
      onFileProgress(label, len, len);
      return await hit.blob();
    }
  }
  const resp = await fetch(url);
  if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status} fetching ${label}`);
  const total = Number(resp.headers.get("content-length")) || 0;
  let loaded = 0;
  const metered = resp.body.pipeThrough(new TransformStream({
    transform(chunk, ctrl) {
      loaded += chunk.byteLength;
      onFileProgress(label, loaded, total || loaded);
      ctrl.enqueue(chunk);
    },
  }));
  if (cache) {
    try {
      await cache.put(url, new Response(metered, {
        headers: { "Content-Type": "application/octet-stream", "Content-Length": String(total) },
      }));
      const hit = await cache.match(url);
      if (hit) return await hit.blob();
    } catch { /* quota: fall through */ }
    const retry = await fetch(url);
    return await retry.blob();
  }
  return await new Response(metered).blob();
}

async function fetchBytes(url, label, onFileProgress) {
  const blob = await fetchBlobCached(url, label, onFileProgress);
  return new Uint8Array(await blob.arrayBuffer());
}

export async function loadNemotronPTBR(ortGpu, { forceCpu = false, serialize = null, onProgress = () => {} } = {}) {
  const prog = {};
  const report = (label, loaded, total) => {
    prog[label] = [loaded, total];
    const [a, b] = Object.values(prog).reduce(([x, y], [l, t]) => [x + l, y + t], [0, 0]);
    onProgress(a, b, label);
  };

  const vb = await fetchBytes(C.BASE + "vocab.txt", "vocab.txt", report);
  const vocab = new TextDecoder().decode(vb).split("\n");
  const melFB = buildMelFB(), win = buildWindow();

  async function makeSession(modelFile, dataFile, ep) {
    const modelBytes = await fetchBytes(C.BASE + modelFile, modelFile, report);
    const opts = { executionProviders: ep, graphOptimizationLevel: "all" };
    if (dataFile) {
      const blob = await fetchBlobCached(C.BASE + dataFile, dataFile, report);
      opts.externalData = [{ path: dataFile, data: blob }];
    }
    return await ortGpu.InferenceSession.create(modelBytes, opts);
  }

  // Decoder & joint run on CPU (WASM); encoder (INT4, ~690 MB) runs on WebGPU when available.
  const dec = await makeSession("decoder.onnx", "decoder.onnx.data", ["wasm"]);
  const joint = await makeSession("joint.onnx", "joint.onnx.data", ["wasm"]);
  const hasGPU = !forceCpu && navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null);
  let device = hasGPU ? "webgpu" : "wasm";
  let enc;
  try {
    enc = await makeSession("encoder.onnx", "encoder.onnx.data", device === "webgpu" ? ["webgpu", "wasm"] : ["wasm"]);
  } catch (e) {
    if (device === "webgpu") {
      device = "wasm";
      enc = await makeSession("encoder.onnx", "encoder.onnx.data", ["wasm"]);
    } else throw e;
  }

  const f32 = (a, d) => new ortGpu.Tensor("float32", a, d);
  const i64 = (v, d) => new ortGpu.Tensor("int64", BigInt64Array.of(BigInt(v)), d);
  const encBuf = new Float32Array(C.ENC_IN * C.N_MELS);
  const langTensor = i64(C.LANG_ID_PTBR, [1]);

  async function decoderStep(s, token) {
    const r = await dec.run({
      targets: i64(token, [1, 1]),
      h_in: f32(s.h, [C.DEC_LAYERS, 1, C.DEC_HID]),
      c_in: f32(s.c, [C.DEC_LAYERS, 1, C.DEC_HID]),
    });
    s.h = r.h_out.data;
    s.c = r.c_out.data;
    s.decOut = r.decoder_output.data;
  }

  async function jointArgmax(s, encFrame) {
    const r = await joint.run({
      encoder_output: f32(encFrame, [1, 1, C.D_MODEL]),
      decoder_output: f32(s.decOut, [1, 1, C.DEC_HID]),
    });
    const logits = r.joint_output.data;
    let best = 0, bv = logits[0];
    for (let i = 1; i < C.VOCAB; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
  }

  async function newState() {
    const s = {
      cch: new Float32Array(C.LAYERS * 56 * C.D_MODEL),
      cct: new Float32Array(C.LAYERS * C.D_MODEL * 8),
      ccl: 0,
      h: new Float32Array(C.DEC_LAYERS * C.DEC_HID),
      c: new Float32Array(C.DEC_LAYERS * C.DEC_HID),
      decOut: null,
      emitted: [],
    };
    await decoderStep(s, C.BLANK);
    return s;
  }

  async function encoderStep(s, buf, length) {
    const t0 = performance.now();
    const er = await enc.run({
      audio_signal: f32(buf, [1, C.ENC_IN, C.N_MELS]),
      length: i64(length, [1]),
      cache_last_channel: f32(s.cch, [1, C.LAYERS, 56, C.D_MODEL]),
      cache_last_time: f32(s.cct, [1, C.LAYERS, C.D_MODEL, 8]),
      cache_last_channel_len: i64(s.ccl, [1]),
      lang_id: langTensor,
    });
    const t1 = performance.now();
    const out = er.outputs.data, encT = er.outputs.dims[1];
    s.cch = er.cache_last_channel_next.data;
    s.cct = er.cache_last_time_next.data;
    s.ccl = Number(er.cache_last_channel_len_next.data[0]);
    for (let t = 0; t < encT; t++) {
      const fr = out.subarray(t * C.D_MODEL, (t + 1) * C.D_MODEL);
      let sym = 0;
      while (sym < C.MAX_SYM) {
        const k = await jointArgmax(s, fr);
        if (k === C.BLANK) break;
        s.emitted.push(k);
        await decoderStep(s, k);
        sym++;
      }
    }
    const t2 = performance.now();
    return { encMs: t1 - t0, decMs: t2 - t1 };
  }

  // Serialized queue (shared with other ortGpu sessions like Smart Turn) so no two ortGpu runs ever overlap.
  let lock = Promise.resolve();
  const serial = serialize || ((fn) => {
    const p = lock.then(fn, fn);
    lock = p.catch(() => {});
    return p;
  });

  // ---------- offline / clip transcription (for benchmarks & test clips) ----------
  function transcribe(wav) {
    return serial(async () => {
      const t0 = performance.now();
      const mel = computeMelOffline(wav, melFB, win);
      const s = await newState();
      const steps = Math.ceil(mel.length / C.NEW_FRAMES);
      let encMs = 0, decMs = 0;
      for (let step = 0; step < steps; step++) {
        const base = step * C.NEW_FRAMES;
        encBuf.fill(0);
        for (let i = 0; i < C.ENC_IN; i++) {
          const gi = base - C.CACHE_FRAMES + i;
          if (gi >= 0 && gi < mel.length) encBuf.set(mel[gi], i * C.N_MELS);
        }
        const validNew = Math.min(C.NEW_FRAMES, mel.length - base);
        const dt = await encoderStep(s, encBuf, C.CACHE_FRAMES + validNew);
        encMs += dt.encMs; decMs += dt.decMs;
      }
      return { text: detok(s.emitted, vocab), encMs, decMs, ms: performance.now() - t0 };
    });
  }

  // ---------- live cache-aware streaming session ----------
  let stream = null;
  let streamGen = 0;

  function startStream(onPartial = () => {}) {
    const gen = ++streamGen;
    const p = serial(async () => {
      if (gen !== streamGen) return;
      stream = {
        gen,
        state: await newState(),
        mel: new StreamingMel(melFB, win),
        frames: [],
        frameOffset: 0,
        consumed: 0,
        encMs: 0,
        decMs: 0,
        onPartial,
      };
    });
    return p;
  }

  async function runStreamBlock(st, validNew) {
    const base = st.consumed;
    encBuf.fill(0);
    for (let i = 0; i < C.ENC_IN; i++) {
      const gi = base - C.CACHE_FRAMES + i;
      const li = gi - st.frameOffset;
      if (gi >= 0 && li >= 0 && li < st.frames.length) encBuf.set(st.frames[li], i * C.N_MELS);
    }
    const dt = await encoderStep(st.state, encBuf, C.CACHE_FRAMES + validNew);
    st.encMs += dt.encMs; st.decMs += dt.decMs;
    st.consumed += C.NEW_FRAMES;
    const keepFrom = st.consumed - C.CACHE_FRAMES;
    if (keepFrom > st.frameOffset) {
      st.frames.splice(0, keepFrom - st.frameOffset);
      st.frameOffset = keepFrom;
    }
  }

  function pushAudio(samples) {
    const gen = streamGen;
    return serial(async () => {
      if (!stream || stream.gen !== gen) return;
      const newFrames = stream.mel.push(samples);
      for (const fr of newFrames) stream.frames.push(fr);
      while (stream.frames.length + stream.frameOffset - stream.consumed >= C.NEW_FRAMES) {
        if (stream.gen !== streamGen) return;
        await runStreamBlock(stream, C.NEW_FRAMES);
        stream.onPartial(detok(stream.state.emitted, vocab));
      }
    });
  }

  function flushStream() {
    const gen = streamGen;
    return serial(async () => {
      const t0 = performance.now();
      if (!stream || stream.gen !== gen) return { text: "", encMs: 0, decMs: 0, ms: 0 };
      const st = stream;
      const remaining = st.frames.length + st.frameOffset - st.consumed;
      if (remaining > 0) await runStreamBlock(st, Math.min(C.NEW_FRAMES, remaining));
      const text = detok(st.state.emitted, vocab);
      stream = null;
      return { text, encMs: st.encMs, decMs: st.decMs, ms: performance.now() - t0 };
    });
  }

  function cancelStream() {
    streamGen++;
    stream = null;
  }

  function currentPartial() {
    return stream ? detok(stream.state.emitted, vocab) : "";
  }

  return { device, transcribe, startStream, pushAudio, flushStream, cancelStream, currentPartial };
}
