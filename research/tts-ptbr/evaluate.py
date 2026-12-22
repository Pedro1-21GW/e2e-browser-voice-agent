"""PRELIMINARY (10 sentences, out_prelim/). Superseded by score.py + report.py; kept to reproduce the first test.

Intelligibility of each engine's Brazilian Portuguese: transcribe its audio with NVIDIA's Portuguese speech
recognizer (stt_pt_fastconformer_hybrid_large_pc, NeMo) and compare with the text it was asked to say.

Usage:  python research/tts-ptbr/evaluate.py          (after synth.py has run for the engines)
Writes out/results.json, prints a table, and builds out/index.html to listen side by side.
A low error rate means a Portuguese listener-model understands the words; it says nothing about accent
(Brazilian vs European) or naturalness: for those, listen.
"""
import glob, json, os, re, unicodedata
import jiwer, librosa, soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_prelim")
ASR = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--nvidia--stt_pt_fastconformer_hybrid_large_pc/snapshots/*/*.nemo"))[0]


def norm(t):
    t = unicodedata.normalize("NFC", t.lower())
    t = re.sub(r"[^\w\s-]", " ", t).replace("-", " ")
    return re.sub(r"\s+", " ", t).strip()


def main():
    import nemo.collections.asr as nemo_asr
    model = nemo_asr.models.ASRModel.restore_from(ASR, map_location="cpu").eval()
    engines = sorted(d for d in os.listdir(OUT) if os.path.exists(os.path.join(OUT, d, "timing.json")))
    results = {}
    for e in engines:
        timing = json.load(open(os.path.join(OUT, e, "timing.json"), encoding="utf-8"))
        paths = []
        for r in timing["rows"]:
            a, sr = sf.read(os.path.join(OUT, e, f"{r['i']:02d}.wav"), dtype="float32")
            if a.ndim > 1: a = a.mean(1)
            p = os.path.join(OUT, e, f"_16k_{r['i']:02d}.wav")
            sf.write(p, librosa.resample(a, orig_sr=sr, target_sr=16000) if sr != 16000 else a, 16000)
            paths.append(p)
        hyps = model.transcribe(paths, batch_size=4, verbose=False)
        hyps = [h.text if hasattr(h, "text") else str(h) for h in (hyps[0] if isinstance(hyps, tuple) else hyps)]
        refs = [norm(r["text"]) for r in timing["rows"]]
        hn = [norm(h) for h in hyps]
        for p in paths: os.remove(p)
        results[e] = {
            "voice": timing.get("voice"), "x_realtime": timing["x_realtime"], "load_s": timing["load_s"], "rss_mb": timing.get("rss_mb"),
            "wer": jiwer.wer(refs, hn), "cer": jiwer.cer(refs, hn),
            "rows": [{"i": r["i"], "ref": r["text"], "hyp": h, "wer": jiwer.wer(norm(r["text"]), norm(h)) if norm(h) else 1.0}
                     for r, h in zip(timing["rows"], hyps)],
        }
        print(f"{e:10} WER {100 * results[e]['wer']:5.1f}%  CER {100 * results[e]['cer']:5.1f}%  {timing['x_realtime']:5.1f}x real time")
    json.dump(results, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # listening page
    rows = json.load(open(os.path.join(OUT, engines[0], "timing.json"), encoding="utf-8"))["rows"]
    head = "".join(f"<th>{e}<br><small>WER {100 * results[e]['wer']:.0f}% · {results[e]['x_realtime']:.1f}× real time</small></th>" for e in engines)
    body = ""
    for r in rows:
        cells = ""
        for e in engines:
            h = results[e]["rows"][r["i"] - 1]["hyp"]
            cells += f'<td><audio controls preload="none" src="{e}/{r["i"]:02d}.wav"></audio><div class="h">{h}</div></td>'
        body += f"<tr><td class='t'>{r['i']}. {r['text']}</td>{cells}</tr>"
    html = f"""<!doctype html><meta charset="utf-8"><title>TTS PT-BR comparison</title>
<style>body{{font:14px system-ui;margin:20px;background:#111;color:#eee}} table{{border-collapse:collapse}}
td,th{{border:1px solid #333;padding:6px;vertical-align:top}} .t{{max-width:260px}} .h{{color:#aaa;font-size:12px;max-width:240px}}
audio{{width:220px}}</style>
<h1>Brazilian Portuguese TTS, side by side</h1>
<p>Under each player: what NVIDIA's Portuguese recognizer heard. WER = word error rate of that transcript.</p>
<table><tr><th>Sentence</th>{head}</tr>{body}</table>"""
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(html)
    print("listen: out/index.html")


if __name__ == "__main__":
    main()
