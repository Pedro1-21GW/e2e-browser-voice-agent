"""Pick a Brazilian Portuguese reference voice for the engines that clone a voice (MOSS-TTS-Nano).

Candidates: TAGARELA (freds0/TAGARELA, CC-BY-NC-SA-4.0) clips labelled accent == "pt-br", 6–12 s long, from the one
shard in the local Hugging Face cache. The clip with the highest DNSMOS OVRL (cleanest) is chosen, so the choice is
objective rather than by ear. Writes ref/ptbr_ref.wav and ref/ptbr_ref.json (text, source path, scores).
"""
import glob, io, json, os
import numpy as np, pyarrow.parquet as pq, soundfile as sf, torch
from torchmetrics.audio.dnsmos import DeepNoiseSuppressionMeanOpinionScore

HERE = os.path.dirname(os.path.abspath(__file__))
shard = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--freds0--TAGARELA/snapshots/*/data/*.parquet"))[0]
table = pq.read_table(shard).to_pandas()
dns = DeepNoiseSuppressionMeanOpinionScore(fs=16000, personalized=False)
cands = []
for _, r in table[table.accent == "pt-br"].iterrows():
    a, sr = sf.read(io.BytesIO(r.audio["bytes"]), dtype="float32")
    if a.ndim > 1: a = a.mean(1)
    if not 6 <= len(a) / sr <= 12: continue
    p808, sig, bak, ovrl = [float(v) for v in dns(torch.from_numpy(a))]
    cands.append({"ovrl": ovrl, "sig": sig, "bak": bak, "p808": p808, "seconds": len(a) / sr, "text": r.sentence, "path": r.path, "audio": a, "sr": sr})
    if len(cands) >= 80: break
cands.sort(key=lambda c: -c["ovrl"])
best = cands[0]
os.makedirs(os.path.join(HERE, "ref"), exist_ok=True)
sf.write(os.path.join(HERE, "ref", "ptbr_ref.wav"), best["audio"], best["sr"])
meta = {k: v for k, v in best.items() if k != "audio"}
meta.update(source="freds0/TAGARELA (CC-BY-NC-SA-4.0), shard " + os.path.basename(shard), candidates=len(cands),
            top5_ovrl=[round(c["ovrl"], 3) for c in cands[:5]])
json.dump(meta, open(os.path.join(HERE, "ref", "ptbr_ref.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(meta, ensure_ascii=False, indent=1))
