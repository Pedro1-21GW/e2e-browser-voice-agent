"""Secondary analyses for the paper: metric agreement, recognizer agreement, seed variability, figures.

Usage:  python research/tts-ptbr/analysis.py        (after report.py)
Writes: results/agreement.md, results/seeds.md, results/fig_quality_speed.png, results/fig_metrics.png
"""
import csv, json, os
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
rows = list(csv.DictReader(open(os.path.join(RES, "per_utterance.csv"), encoding="utf-8")))
num = lambda v: None if v in ("", "None", None) else float(v)
for r in rows:
    for k in ("wer", "cer", "wer_p", "cer_p", "utmos22", "utmosv2", "dnsmos_ovrl", "dnsmos_sig", "dnsmos_bak", "dnsmos_p808", "audio_s"):
        r[k] = num(r[k])
tts = [r for r in rows if r["engine"] != "natural"]

# 1. Do the estimators agree? Spearman correlation over all synthetic clips (utterance level).
cols = [("utmos22", "UTMOS22"), ("utmosv2", "UTMOSv2"), ("dnsmos_ovrl", "DNSMOS OVRL"), ("dnsmos_sig", "DNSMOS SIG"), ("wer", "WER NVIDIA"), ("wer_p", "WER Parakeet-pt")]
md = ["## Agreement between metrics (Spearman ρ, synthetic clips, n = %d)" % len(tts), "",
      "| | " + " | ".join(l for _, l in cols) + " |", "|---" * (len(cols) + 1) + "|"]
for a, la in cols:
    cells = []
    for b, _ in cols:
        x = [(r[a], r[b]) for r in tts if r[a] is not None and r[b] is not None]
        rho = spearmanr([u for u, _ in x], [v for _, v in x]).statistic
        cells.append(f"{rho:+.2f}")
    md.append(f"| {la} | " + " | ".join(cells) + " |")

# 2. Engine ranking per estimator (does the natural-speech anchor rank where a listener would?)
ORDER = ["natural", "maria", "pocket", "pocket_web", "pocket_webgpu", "pocket24", "moss", "kitten"]
engines = [e for e in ORDER if any(r["engine"] == e for r in rows)]
md += ["", "## Engine ranking by each estimator (1 = best; mean over sentences)", "",
       "| Estimator | " + " | ".join(engines) + " |", "|---" * (len(engines) + 1) + "|"]
for c, l in cols[:4]:
    means = {e: np.mean([r[c] for r in rows if r["engine"] == e and r[c] is not None]) for e in engines}
    order = sorted(engines, key=lambda e: -means[e])
    md.append(f"| {l} | " + " | ".join(f"{order.index(e) + 1} ({means[e]:.2f})" for e in engines) + " |")

# 3. Do the two recognizers agree on each engine?
md += ["", "## Recognizer agreement per engine (WER %, NVIDIA vs Parakeet-pt)", "", "| Engine | NVIDIA | Parakeet-pt | Spearman ρ (utterance) |", "|---|---|---|---|"]
for e in engines[1:]:
    x = [(r["wer"], r["wer_p"]) for r in rows if r["engine"] == e]
    rho = spearmanr([u for u, _ in x], [v for _, v in x]).statistic
    md.append(f"| {e} | {100 * np.mean([u for u, _ in x]):.1f} | {100 * np.mean([v for _, v in x]):.1f} | {rho:+.2f} |")
open(os.path.join(RES, "agreement.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))

# 4. Seed variability (engines run with seeds 1 and 2): mean |seed1 − seed2| per sentence
sm = ["## Seed variability (mean absolute difference between seed 1 and seed 2, per sentence)", "",
      "| Engine | WER pp | UTMOS22 | UTMOSv2 | DNSMOS OVRL | duration s |", "|---|---|---|---|---|---|"]
for e in [e for e in engines if len({r["seed"] for r in rows if r["engine"] == e}) > 1]:
    by = {}
    for r in rows:
        if r["engine"] == e: by.setdefault(int(r["sentence"]), {})[int(r["seed"])] = r
    pairs = [v for v in by.values() if 1 in v and 2 in v]
    d = lambda k, s=1: np.mean([abs(p[1][k] - p[2][k]) * s for p in pairs])
    sm.append(f"| {e} | {d('wer', 100):.1f} | {d('utmos22'):.2f} | {d('utmosv2'):.2f} | {d('dnsmos_ovrl'):.2f} | {d('audio_s'):.2f} |")
open(os.path.join(RES, "seeds.md"), "w", encoding="utf-8").write("\n".join(sm) + "\n")
print("\n" + "\n".join(sm))

# 5. Figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
summ = {r["engine"]: r for r in csv.DictReader(open(os.path.join(RES, "summary.csv"), encoding="utf-8"))}
label = {"maria": "Windows Maria", "pocket": "Pocket TTS", "pocket_web": "Pocket TTS, browser CPU", "pocket_webgpu": "Pocket TTS, browser GPU", "pocket24": "Pocket TTS 24L",
         "moss": "MOSS-TTS-Nano", "kitten": "Kitten TTS 2"}
fig, ax = plt.subplots(figsize=(6, 4))
for e in engines[1:]:
    s = summ[e]; x = float(s["x_realtime"]); y = float(s["utmos22"]); w = float(s["wer"])
    ax.errorbar(x, y, yerr=[[y - float(s["utmos22_lo"])], [float(s["utmos22_hi"]) - y]], fmt="o", ms=6 + 40 * w, capsize=3)
    ax.annotate(f"{label[e]}\nWER {100 * w:.1f}%", (x, y), textcoords="offset points", xytext=(8, -4), fontsize=8)
ax.axvline(1.0, ls="--", lw=0.8, c="gray"); ax.text(1.02, ax.get_ylim()[0] + 0.05, "real time", fontsize=7, color="gray")
ax.axhline(float(summ["natural"]["utmos22"]), ls=":", lw=0.8, c="gray"); ax.text(0.22, float(summ["natural"]["utmos22"]) + 0.03, "natural speech (UTMOS22)", fontsize=7, color="gray")
ax.set_xscale("log"); ax.set_xlabel("speed on CPU (× real time, log scale)"); ax.set_ylabel("UTMOS22 (95% CI)")
ax.set_title("Brazilian Portuguese TTS: quality vs speed (i5-9300HF, 4 threads)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_quality_speed.png"), dpi=200)

mets = [("wer", "WER NVIDIA (%)", 100), ("wer_p", "WER Parakeet-pt (%)", 100), ("utmos22", "UTMOS22", 1), ("utmosv2", "UTMOSv2", 1), ("dnsmos_ovrl", "DNSMOS OVRL", 1)]
fig, axs = plt.subplots(1, len(mets), figsize=(14, 3.2))
for ax, (k, t, sc) in zip(axs, mets):
    es = [e for e in engines if not (k.startswith("wer") and e == "natural")]
    ys = [float(summ[e][k]) * sc for e in es]
    err = [[(float(summ[e][k]) - float(summ[e][k + "_lo"])) * sc for e in es], [(float(summ[e][k + "_hi"]) - float(summ[e][k])) * sc for e in es]]
    ax.bar(range(len(es)), ys, yerr=err, capsize=3, color=["#888" if e == "natural" else "#d97" for e in es])
    ax.set_xticks(range(len(es))); ax.set_xticklabels([("natural" if e == "natural" else label[e]) for e in es], rotation=40, ha="right", fontsize=7)
    ax.set_title(t, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_metrics.png"), dpi=200)
print("\nwrote results/agreement.md, results/seeds.md, results/fig_quality_speed.png, results/fig_metrics.png")
