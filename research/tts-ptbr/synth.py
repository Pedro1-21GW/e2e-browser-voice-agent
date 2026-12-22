"""Synthesize the Brazilian Portuguese test sentences with one TTS engine, timing every utterance.

Usage:  PYTHONUTF8=1 python research/tts-ptbr/synth.py <engine> [seeds, e.g. 1,2] [sentences, e.g. 1-5]
  engines: maria, pocket, pocket24, kitten, moss, natural
    natural = real Brazilian Portuguese recordings (TAGARELA), an anchor for the MOS estimators (other texts)
Writes out/<engine>/s<seed>_<NN>.wav and out/<engine>/timing.json. Run one engine per process: the laptop has 8 GB.
"""
import glob, io, json, os, platform, subprocess, sys, time
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
SENTENCES = [l.strip() for l in open(os.path.join(HERE, "sentences.txt"), encoding="utf-8") if l.strip() and not l.startswith("#")]
REF = os.path.join(HERE, "ref", "ptbr_ref.wav")                      # chosen by pick_reference.py
MOSS_REPO = os.path.expanduser("~/Documents/GitProjects/MOSS-TTS-Nano")


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return None


def seed_all(seed):
    import random
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def make_engine(engine, out):
    """Returns (synth(text, seed) -> mono float32 audio, sample_rate, info)."""
    if engine in ("pocket", "pocket24"):
        import torch
        from pocket_tts import TTSModel
        torch.set_num_threads(4)
        model = TTSModel.load_model(language="portuguese" if engine == "pocket" else "portuguese_24l")
        voice = os.environ.get("VOICE", "rafael")
        state = model.get_state_for_audio_prompt(voice)
        def synth(text, seed):
            seed_all(seed)
            return model.generate_audio(state, text).numpy()
        return synth, model.sample_rate, {"voice": voice, "package": "pocket-tts"}
    if engine == "kitten":
        from kittenml import KittenTTS
        model = KittenTTS("KittenML/kitten-tts-2")
        voice = os.environ.get("VOICE", "Portuguese")
        def synth(text, seed):
            seed_all(seed)
            return np.asarray(model.generate(text, voice=voice, normalize=False))   # card: normalize=False for non-English
        return synth, model.sample_rate, {"voice": voice, "package": "kittenml"}
    if engine == "moss":
        # MOSS-TTS-Nano, official ONNX CPU runtime, cloning the Brazilian reference voice. Newer torchaudio needs
        # torchcodec to read files, so its loader is swapped for soundfile (same samples, no new dependency).
        import torch, torchaudio
        def _load(path, *a, **k):
            x, r = sf.read(path, dtype="float32", always_2d=True)
            return torch.from_numpy(x.T.copy()), r
        torchaudio.load = _load
        sys.path.insert(0, MOSS_REPO)
        os.chdir(MOSS_REPO)                                             # the runtime finds ./models from here
        from onnx_tts_runtime import OnnxTtsRuntime
        rt = OnnxTtsRuntime(model_dir=None, thread_count=4, max_new_frames=375, do_sample=True, sample_mode="fixed", execution_provider="cpu")
        tmp = os.path.join(out, "_tmp.wav")
        def synth(text, seed):
            r = rt.synthesize(text=text, voice="", prompt_audio_path=REF, output_audio_path=tmp, sample_mode="fixed",
                              do_sample=True, streaming=True, max_new_frames=375, voice_clone_max_text_tokens=75,
                              enable_wetext=False, enable_normalize_tts_text=True, seed=seed)
            a, _ = sf.read(r["audio_path"], dtype="float32", always_2d=True)
            synth.sr = int(r["sample_rate"])
            return a.mean(1)                                            # 48 kHz stereo → mono
        synth.sr = 48000
        return synth, None, {"voice": "clone of ref/ptbr_ref.wav (TAGARELA)", "package": "MOSS-TTS-Nano ONNX"}
    if engine == "maria":
        name = "Microsoft Maria Desktop"
        def synth(text, seed):
            path = os.path.join(out, "_tmp.wav")
            # Text goes through stdin as UTF-8; without InputEncoding, "é" arrives as "®" (read as "marca registrada").
            ps = ("[Console]::InputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Speech; "
                  "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  f"$s.SelectVoice('{name}'); $s.SetOutputToWaveFile('{path}'); $s.Speak([Console]::In.ReadToEnd()); $s.Dispose()")
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], input=text, text=True, encoding="utf-8", check=True)
            a, r = sf.read(path, dtype="float32")
            synth.sr = r
            return a if a.ndim == 1 else a.mean(1)
        synth.sr = 22050
        return synth, None, {"voice": name, "package": "Windows System.Speech"}
    raise SystemExit(f"unknown engine {engine}")


def run_natural(out):
    """Real recordings as the MOS anchor: TAGARELA pt-br clips of 3–12 s, excluding the reference clip."""
    import pyarrow.parquet as pq
    ref_path = json.load(open(os.path.join(HERE, "ref", "ptbr_ref.json"), encoding="utf-8"))["path"]
    shard = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--freds0--TAGARELA/snapshots/*/data/*.parquet"))[0]
    t = pq.read_table(shard).to_pandas()
    rows = []
    for _, r in t[t.accent == "pt-br"].iterrows():
        if r.path == ref_path: continue
        a, sr = sf.read(io.BytesIO(r.audio["bytes"]), dtype="float32")
        if not 3 <= len(a) / sr <= 12: continue
        i = len(rows) + 1
        sf.write(os.path.join(out, f"s0_{i:02d}.wav"), a, sr)
        rows.append({"i": i, "seed": 0, "text": r.sentence, "gen_s": None, "audio_s": len(a) / sr, "source": r.path})
        if len(rows) == len(SENTENCES): break
    return rows, {"voice": "real speakers", "package": "freds0/TAGARELA (CC-BY-NC-SA-4.0)"}


def main():
    engine = sys.argv[1]
    seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "1").split(",")]
    lo, hi = (int(x) for x in sys.argv[3].split("-")) if len(sys.argv) > 3 else (1, len(SENTENCES))   # slow engines run in chunks
    out = os.path.join(HERE, "out", engine)
    os.makedirs(out, exist_ok=True)
    meta = {"engine": engine, "machine": platform.processor(), "python": platform.python_version()}
    if engine == "natural":
        rows, info = run_natural(out)
        json.dump({**meta, **info, "rows": rows}, open(os.path.join(out, "timing.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"natural: {len(rows)} clips"); return
    t0 = time.time()
    synth, sr, info = make_engine(engine, out)
    load_s = time.time() - t0
    synth("Teste.", 0)                                                  # warm-up
    rows = []
    for seed in seeds:
        for i, text in enumerate(SENTENCES, 1):
            if not lo <= i <= hi: continue
            t = time.time()
            audio = np.asarray(synth(text, seed), dtype=np.float32).reshape(-1)
            dt = time.time() - t
            rate = sr or synth.sr
            sf.write(os.path.join(out, f"s{seed}_{i:02d}.wav"), audio, rate)
            rows.append({"i": i, "seed": seed, "text": text, "gen_s": dt, "audio_s": len(audio) / rate, "sample_rate": rate})
            print(f"seed {seed} {i:2d}  {dt:6.2f} s for {len(audio) / rate:5.2f} s of audio  ({len(audio) / rate / dt:4.1f}x real time)", flush=True)
    # Seeds can be run in separate processes (each run stays short): keep rows of the other seeds from earlier runs.
    tpath = os.path.join(out, "timing.json")
    if os.path.exists(tpath):
        old = json.load(open(tpath, encoding="utf-8"))
        new = {(r["seed"], r["i"]) for r in rows}
        rows = [r for r in old.get("rows", []) if (r["seed"], r["i"]) not in new] + rows
        load_s = min(load_s, old.get("load_s", load_s))
    rows.sort(key=lambda r: (r["seed"], r["i"]))
    gen = sum(r["gen_s"] for r in rows); aud = sum(r["audio_s"] for r in rows)
    res = {**meta, **info, "seeds": sorted({r["seed"] for r in rows}), "load_s": load_s, "gen_s": gen, "audio_s": aud,
           "x_realtime": aud / gen, "rss_mb": rss_mb(), "rows": rows}
    json.dump(res, open(os.path.join(out, "timing.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for f in glob.glob(os.path.join(out, "_tmp.wav")): os.remove(f)
    print(f"{engine}: load {load_s:.1f} s, {aud:.1f} s of audio in {gen:.1f} s = {aud / gen:.2f}x real time, RSS {res['rss_mb']:.0f} MB")


if __name__ == "__main__":
    main()
