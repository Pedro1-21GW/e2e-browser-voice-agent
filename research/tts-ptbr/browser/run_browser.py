"""Synthesize the 30 sentences with Pocket TTS running inside Chrome (phonon-tts, WebAssembly or WebGPU) and save them
like synth.py does, so score.py / report.py treat the browser run as one more engine.

Needs serve.py running on 127.0.0.1:8765 (COOP/COEP for threads) and models/pocket-pt/ (make_model.py).
Usage:  python research/tts-ptbr/browser/run_browser.py [engine] [query] [seeds] [budget_s]
        engine  output folder name, default pocket_web          query  page options, default "threads=4"
        seeds   default 1,2                                     budget_s  stop after this many seconds (resumable)
"""
import base64, json, os, platform, sys, time
from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
engine = sys.argv[1] if len(sys.argv) > 1 else "pocket_web"
query = sys.argv[2] if len(sys.argv) > 2 else "threads=4"
seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "1,2").split(",")]
budget = float(sys.argv[4]) if len(sys.argv) > 4 else 540
OUT = os.path.join(ROOT, "out", engine)
sentences = [l.strip() for l in open(os.path.join(ROOT, "sentences.txt"), encoding="utf-8") if l.strip() and not l.startswith("#")]


def main():
    os.makedirs(OUT, exist_ok=True)
    tp = os.path.join(OUT, "timing.json")
    timing = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {"rows": []}
    done = {(r["seed"], r["i"]) for r in timing["rows"]}
    todo = [(s, i) for s in seeds for i in range(1, len(sentences) + 1) if (s, i) not in done]
    t_start = time.time()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True, args=["--enable-unsafe-webgpu"])
        pg = b.new_page()
        pg.on("pageerror", lambda e: print("[pageerror]", e))
        pg.goto(f"http://127.0.0.1:8765/research/tts-ptbr/browser/?{query}")
        pg.wait_for_function("window.ttsReady === true", timeout=300000)
        info = pg.evaluate("window.ttsInfo")
        # warm-up, as synth.py does
        pg.evaluate("runBatch(['Olá, tudo bem?'], 0)")
        for s, i in todo:
            if time.time() - t_start > budget:
                break
            r = pg.evaluate("([t, s]) => runBatch([t], s)", [sentences[i - 1], s])[0]
            open(os.path.join(OUT, f"s{s}_{i:02d}.wav"), "wb").write(base64.b64decode(r["wav_b64"]))
            timing["rows"].append({"i": i, "seed": s, "text": sentences[i - 1], "gen_s": r["gen_s"], "audio_s": r["audio_s"],
                                   "first_ms": r["first_ms"], "sample_rate": 24000})
            print(f"s{s} {i:02d}  {r['audio_s'] / r['gen_s']:.2f}x  first {r['first_ms']:.0f} ms", flush=True)
        ua = pg.evaluate("navigator.userAgent")
        b.close()
    rows = sorted(timing["rows"], key=lambda r: (r["seed"], r["i"]))
    gen, aud = sum(r["gen_s"] for r in rows), sum(r["audio_s"] for r in rows)
    timing.update({"engine": engine, "machine": platform.processor(), "browser": ua, "voice": "rafael",
                   "package": "phonon-tts 0.4.0-rc.2 (gradium-ai/xn-ptts)", "options": query, "device": info["device"],
                   "threads": info["threads"], "quant": info["quant"], "weights": "model.q8.gguf (make_model.py)" if info["quant"] == "q8" else "model.safetensors", "seeds": seeds, "load_s": info["load_s"],
                   "gen_s": gen, "audio_s": aud, "x_realtime": aud / gen,
                   "first_ms_median": sorted(r["first_ms"] for r in rows)[len(rows) // 2], "rows": rows})
    json.dump(timing, open(tp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{engine}: {len(rows)}/{len(seeds) * len(sentences)} clips, {aud / gen:.2f}x real time")


if __name__ == "__main__":
    main()
