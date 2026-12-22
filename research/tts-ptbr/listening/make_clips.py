"""Build the clips for the listening test: a fixed subset of sentences per engine, loudness-matched, MP3, with
names that don't reveal the engine.

Usage:  python research/tts-ptbr/listening/make_clips.py
Writes listening/clips/<id>.mp3 and listening/manifest.json ({id: engine, sentence, seed, text}).
Engines are included only if they have every chosen sentence; rerun after adding an engine.
"""
import hashlib, json, os, subprocess, tempfile
import numpy as np, pyloudnorm, soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "out")
SENTENCES = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28]   # every third sentence: spans both halves of the set
PRACTICE = 2                                         # sentence used only to show the scale (not scored)
ENGINES = ["natural", "maria", "pocket", "pocket_web", "pocket24", "moss", "kitten"]
LUFS, SALT = -23.0, "tts-ptbr-listening-v1"


def first_seed(engine, i):
    for s in (1, 0, 2):
        p = os.path.join(OUT, engine, f"s{s}_{i:02d}.wav")
        if os.path.exists(p): return s, p
    return None, None


def encode(src, dst):
    a, sr = sf.read(src, dtype="float32", always_2d=True)
    a = a.mean(1)
    gain = LUFS - pyloudnorm.Meter(sr).integrated_loudness(a)
    a = a * 10 ** (gain / 20)
    a = a / max(1.0, np.abs(a).max() / 0.89)           # keep peaks below −1 dBFS
    with tempfile.TemporaryDirectory() as t:
        w = os.path.join(t, "x.wav"); sf.write(w, a, sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", w, "-ac", "1", "-codec:a", "libmp3lame", "-q:a", "2", dst], check=True)


def main():
    os.makedirs(os.path.join(HERE, "clips"), exist_ok=True)
    texts = {}
    for e in ENGINES:
        tp = os.path.join(OUT, e, "timing.json")
        if os.path.exists(tp):
            texts[e] = {(r["seed"], r["i"]): r["text"] for r in json.load(open(tp, encoding="utf-8"))["rows"]}
    manifest, practice = {}, {}
    for e in texts:
        if not all(first_seed(e, i)[0] is not None and (first_seed(e, i)[0], i) in texts[e] for i in SENTENCES):
            print(f"skip {e}: not every chosen sentence is synthesized"); continue
        for i in SENTENCES + ([PRACTICE] if e in ("maria", "pocket") else []):
            s, p = first_seed(e, i)
            cid = hashlib.sha1(f"{SALT}/{e}/{i}/{s}".encode()).hexdigest()[:10]
            encode(p, os.path.join(HERE, "clips", f"{cid}.mp3"))
            (practice if i == PRACTICE else manifest)[cid] = {"engine": e, "sentence": i, "seed": s, "text": texts[e][(s, i)]}
    json.dump({"lufs": LUFS, "sentences": SENTENCES, "practice": practice, "clips": manifest},
              open(os.path.join(HERE, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    engines = sorted({c["engine"] for c in manifest.values()})
    print(f"{len(manifest)} test clips ({len(engines)} engines: {', '.join(engines)}) + {len(practice)} practice")


if __name__ == "__main__":
    main()
