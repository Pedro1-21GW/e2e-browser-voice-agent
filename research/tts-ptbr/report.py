"""Turn the cached scores into paper-ready tables, statistics and a listening page.

Usage:  python research/tts-ptbr/report.py
Writes: results/per_utterance.csv, results/summary.csv, results/summary.md, results/pairwise.md, out/index.html

Statistics. The unit is the sentence: for engines run with several seeds, a sentence's score is the mean over its
seeds. Means come with 95% bootstrap confidence intervals (10,000 resamples of sentences). Pairwise differences
between engines use the same 30 sentences, so they are paired: Wilcoxon signed-rank test, with the Holm correction
for the number of comparisons. "natural" (real recordings, other texts) is an anchor for the MOS estimators only.
"""
import csv, glob, json, os
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, SCORES, RES = (os.path.join(HERE, d) for d in ("out", "scores", "results"))
METRICS = [("wer", "WER NVIDIA", "asr_nvidia", "wer"), ("cer", "CER NVIDIA", "asr_nvidia", "cer"),
           ("wer_p", "WER Parakeet-pt", "asr_parakeet", "wer"), ("cer_p", "CER Parakeet-pt", "asr_parakeet", "cer"),
           ("utmos22", "UTMOS22", "utmos22", "utmos22"), ("utmosv2", "UTMOSv2", "utmosv2", "utmosv2"),
           ("dnsmos_ovrl", "DNSMOS OVRL", "dnsmos", "dnsmos_ovrl"), ("dnsmos_sig", "DNSMOS SIG", "dnsmos", "dnsmos_sig"),
           ("dnsmos_bak", "DNSMOS BAK", "dnsmos", "dnsmos_bak"), ("dnsmos_p808", "DNSMOS P.808", "dnsmos", "dnsmos_p808")]
LOWER_IS_BETTER = {"wer", "cer", "wer_p", "cer_p"}
ORDER = ["natural", "maria", "pocket", "pocket_web", "pocket_webgpu", "pocket24", "moss", "kitten"]
NAMES = {"natural": "Natural speech (TAGARELA)", "maria": "Windows Maria (system voice)", "pocket": "Pocket TTS (pt)", "pocket_web": "Pocket TTS (pt) in Chrome (phonon-tts, WASM q8)",
         "pocket_webgpu": "Pocket TTS (pt) in Chrome (phonon-tts, WebGPU q8, GTX 1050)",
         "pocket24": "Pocket TTS (pt, 24 layers)", "moss": "MOSS-TTS-Nano (ONNX, cloned pt-BR voice)", "kitten": "Kitten TTS 2 (Portuguese)"}


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run
    return adj


def main():
    os.makedirs(RES, exist_ok=True)
    sc = {m: json.load(open(os.path.join(SCORES, f"{m}.json"), encoding="utf-8")) for m in {x[2] for x in METRICS}
          if os.path.exists(os.path.join(SCORES, f"{m}.json"))}
    timing = {os.path.basename(os.path.dirname(p)): json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(OUT, "*", "timing.json"))}
    engines = [e for e in ORDER if e in timing]
    rows = []
    for e in engines:
        for r in timing[e]["rows"]:
            key = f"{e}/{r['seed']}/{r['i']}"
            row = {"engine": e, "seed": r["seed"], "sentence": r["i"], "text": r["text"], "audio_s": r["audio_s"], "gen_s": r.get("gen_s")}
            for col, _, m, k in METRICS:
                v = sc.get(m, {}).get(key, {}).get(k)
                row[col] = v
            row["hyp_nvidia"] = sc.get("asr_nvidia", {}).get(key, {}).get("hyp")
            rows.append(row)
    with open(os.path.join(RES, "per_utterance.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # sentence-level values (mean over seeds)
    per = {}
    for e in engines:
        per[e] = {}
        for col, *_ in METRICS:
            by_s = {}
            for r in rows:
                if r["engine"] == e and r[col] is not None: by_s.setdefault(r["sentence"], []).append(r[col])
            per[e][col] = {s: float(np.mean(v)) for s, v in by_s.items()}

    summary = []
    for e in engines:
        t = timing[e]
        s = {"engine": e, "name": NAMES[e], "clips": sum(1 for r in rows if r["engine"] == e), "seeds": len({r["seed"] for r in rows if r["engine"] == e}),
             "x_realtime": t.get("x_realtime"), "load_s": t.get("load_s"), "rss_mb": t.get("rss_mb")}
        for col, *_ in METRICS:
            v = list(per[e][col].values())
            if v:
                lo, hi = boot_ci(v); s[col] = float(np.mean(v)); s[col + "_lo"] = lo; s[col + "_hi"] = hi
        summary.append(s)
    with open(os.path.join(RES, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        keys = sorted({k for s in summary for k in s}, key=lambda k: (k not in ("engine", "name"), k))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summary)

    pct = lambda c: c in LOWER_IS_BETTER
    def cell(s, col):
        if col not in s: return "–"
        f = (lambda v: f"{100 * v:.1f}") if pct(col) else (lambda v: f"{v:.2f}")
        return f"{f(s[col])} [{f(s[col + '_lo'])}, {f(s[col + '_hi'])}]"
    md = ["| Engine | × real time (CPU) | WER % (NVIDIA) | CER % (NVIDIA) | WER % (Parakeet-pt) | UTMOS22 | UTMOSv2 | DNSMOS OVRL | DNSMOS SIG | DNSMOS BAK |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        rt = "–" if not s.get("x_realtime") else f"{s['x_realtime']:.2f}"
        md.append(f"| {s['name']} | {rt} | {cell(s, 'wer')} | {cell(s, 'cer')} | {cell(s, 'wer_p')} | {cell(s, 'utmos22')} | {cell(s, 'utmosv2')} | "
                  f"{cell(s, 'dnsmos_ovrl')} | {cell(s, 'dnsmos_sig')} | {cell(s, 'dnsmos_bak')} |")
    md.append("\nMean over 30 sentences (seeds averaged per sentence) [95% bootstrap CI]. Natural speech: different texts "
              "(spontaneous podcast speech), so its WER is not comparable; it anchors the MOS estimators.")
    open(os.path.join(RES, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))

    # paired comparisons between TTS engines (same sentences)
    tts = [e for e in engines if e != "natural"]
    pw = ["| Metric | A | B | mean(A−B) | Wilcoxon p (Holm) |", "|---|---|---|---|---|"]
    for col, label, *_ in METRICS[:1] + METRICS[4:7]:
        pairs, ps = [], []
        for i, a in enumerate(tts):
            for b in tts[i + 1:]:
                common = sorted(set(per[a][col]) & set(per[b][col]))
                if len(common) < 5: continue
                da = np.array([per[a][col][s] for s in common]); db = np.array([per[b][col][s] for s in common])
                p = wilcoxon(da, db).pvalue if np.any(da != db) else 1.0
                pairs.append((a, b, float((da - db).mean()))); ps.append(p)
        for (a, b, d), p in zip(pairs, holm(np.array(ps)) if ps else []):
            dd = f"{100 * d:+.1f} pp" if col in LOWER_IS_BETTER else f"{d:+.2f}"
            pw.append(f"| {label} | {a} | {b} | {dd} | {p:.3g}{' *' if p < 0.05 else ''} |")
    open(os.path.join(RES, "pairwise.md"), "w", encoding="utf-8").write("\n".join(pw) + "\n")

    # listening page (seed 1 of each engine; natural clips are other texts)
    head = "".join(f"<th>{NAMES[e]}</th>" for e in tts)
    body = ""
    for i in range(1, 31):
        text = next((r["text"] for r in rows if r["engine"] == tts[0] and r["sentence"] == i), "")
        cells = ""
        for e in tts:
            r = next((r for r in rows if r["engine"] == e and r["sentence"] == i and r["seed"] == min(timing[e].get("seeds", [1]) or [1])), None)
            if not r: cells += "<td>–</td>"; continue
            u = "" if r["utmos22"] is None else f"UTMOS22 {r['utmos22']:.2f} · "
            cells += f'<td><audio controls preload="none" src="{e}/s{r["seed"]}_{i:02d}.wav"></audio><div class="h">{u}heard: {r["hyp_nvidia"] or ""}</div></td>'
        body += f"<tr><td class='t'>{i}. {text}</td>{cells}</tr>"
    nat = "".join(f'<audio controls preload="none" src="natural/s0_{i:02d}.wav"></audio>' for i in range(1, 6))
    html = f"""<!doctype html><meta charset="utf-8"><title>TTS PT-BR comparison</title>
<style>body{{font:14px system-ui;margin:20px;background:#111;color:#eee}} table{{border-collapse:collapse}}
td,th{{border:1px solid #333;padding:6px;vertical-align:top}} .t{{max-width:240px}} .h{{color:#aaa;font-size:12px;max-width:230px}}
audio{{width:210px}}</style>
<h1>Brazilian Portuguese TTS, side by side</h1>
<p>Seed 1 of each engine. Under each player: UTMOS22 and what NVIDIA's Portuguese recognizer heard. Natural speech
anchors (TAGARELA, other texts): {nat}</p>
<table><tr><th>Sentence</th>{head}</tr>{body}</table>"""
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(html)
    print("wrote results/ and out/index.html")


if __name__ == "__main__":
    main()
