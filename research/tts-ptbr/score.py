"""Score every synthesized clip. Resumable: each metric's scores are cached in scores/<metric>.json and clips
already scored are skipped, so a run can be split or interrupted (the laptop has 8 GB and runs one thing at a time).

Usage:  PYTHONUTF8=1 python research/tts-ptbr/score.py <metric> [max_seconds]
  metrics:
    asr_nvidia   WER/CER with nvidia/stt_pt_fastconformer_hybrid_large_pc (NeMo)
    asr_parakeet WER/CER with yuriyvnv/parakeet-tdt-0.6b-portuguese (NeMo; a second recognizer)
    utmos22      UTMOS22 strong learner (SpeechMOS reimplementation, torch.hub tarepan/SpeechMOS v1.2.0)
    utmosv2      UTMOSv2, fold 0 only (sarulab-speech/UTMOSv2)
    dnsmos       DNSMOS P.808 + P.835 (SIG, BAK, OVRL), torchmetrics
All metrics see the same 16 kHz mono version of each clip (cached in out16/).
"""
import glob, json, os, re, sys, time, unicodedata
import numpy as np, soundfile as sf, librosa

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, OUT16, SCORES = (os.path.join(HERE, d) for d in ("out", "out16", "scores"))


def clips():
    """[(engine, seed, i, wav path, 16 kHz path, reference text)] for every synthesized clip."""
    res = []
    for tp in sorted(glob.glob(os.path.join(OUT, "*", "timing.json"))):
        e = os.path.basename(os.path.dirname(tp))
        if e.startswith("_"): continue
        for r in json.load(open(tp, encoding="utf-8"))["rows"]:
            name = f"s{r['seed']}_{r['i']:02d}.wav"
            res.append((e, r["seed"], r["i"], os.path.join(OUT, e, name), os.path.join(OUT16, e, name), r["text"]))
    return res


def to16k(src, dst):
    if not os.path.exists(dst):
        a, sr = sf.read(src, dtype="float32", always_2d=True)
        a = a.mean(1)
        if sr != 16000: a = librosa.resample(a, orig_sr=sr, target_sr=16000)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sf.write(dst, a, 16000)
    return dst


def norm(t):
    t = unicodedata.normalize("NFC", t.lower())
    t = re.sub(r"[^\w\s-]", " ", t).replace("-", " ")
    return re.sub(r"\s+", " ", t).strip()


def main():
    metric = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    os.makedirs(SCORES, exist_ok=True)
    path = os.path.join(SCORES, f"{metric}.json")
    done = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    todo = [c for c in clips() if f"{c[0]}/{c[1]}/{c[2]}" not in done]
    print(f"{metric}: {len(done)} scored, {len(todo)} to go", flush=True)
    if not todo: return
    for c in todo: to16k(c[3], c[4])
    t0 = time.time()
    save = lambda: json.dump(done, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)

    if metric.startswith("asr_"):
        import jiwer, nemo.collections.asr as nemo_asr
        repo = {"asr_nvidia": "models--nvidia--stt_pt_fastconformer_hybrid_large_pc",
                "asr_parakeet": "models--yuriyvnv--parakeet-tdt-0.6b-portuguese"}[metric]
        nemo_file = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{repo}/snapshots/*/*.nemo"))[0]
        model = nemo_asr.models.ASRModel.restore_from(nemo_file, map_location="cpu").eval()
        for k in range(0, len(todo), 8):
            batch = todo[k:k + 8]
            hyps = model.transcribe([c[4] for c in batch], batch_size=8, verbose=False)
            hyps = hyps[0] if isinstance(hyps, tuple) else hyps
            for c, h in zip(batch, hyps):
                h = h.text if hasattr(h, "text") else str(h)
                ref, hn = norm(c[5]), norm(h)
                done[f"{c[0]}/{c[1]}/{c[2]}"] = {"hyp": h, "wer": jiwer.wer(ref, hn) if hn else 1.0, "cer": jiwer.cer(ref, hn) if hn else 1.0}
            save()
            if time.time() - t0 > budget: break
    elif metric == "utmos22":
        import torch
        model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
        with torch.inference_mode():
            for n, c in enumerate(todo):
                a, _ = sf.read(c[4], dtype="float32")
                done[f"{c[0]}/{c[1]}/{c[2]}"] = {"utmos22": float(model(torch.from_numpy(a).unsqueeze(0), 16000))}
                if n % 10 == 9: save()
                if time.time() - t0 > budget: break
    elif metric == "utmosv2":
        import utmosv2
        model = utmosv2.create_model(pretrained=True, fold=0, device="cpu")
        for n, c in enumerate(todo):
            done[f"{c[0]}/{c[1]}/{c[2]}"] = {"utmosv2": float(model.predict(input_path=c[4], device="cpu", num_workers=0))}
            if n % 5 == 4: save()
            if time.time() - t0 > budget: break
    elif metric == "dnsmos":
        import torch
        from torchmetrics.audio.dnsmos import DeepNoiseSuppressionMeanOpinionScore
        d = DeepNoiseSuppressionMeanOpinionScore(fs=16000, personalized=False)
        for n, c in enumerate(todo):
            a, _ = sf.read(c[4], dtype="float32")
            p808, sig, bak, ovrl = [float(v) for v in d(torch.from_numpy(a))]
            done[f"{c[0]}/{c[1]}/{c[2]}"] = {"dnsmos_p808": p808, "dnsmos_sig": sig, "dnsmos_bak": bak, "dnsmos_ovrl": ovrl}
            if n % 10 == 9: save()
            if time.time() - t0 > budget: break
    else:
        raise SystemExit(f"unknown metric {metric}")
    save()
    left = len([c for c in clips() if f"{c[0]}/{c[1]}/{c[2]}" not in done])
    print(f"{metric}: {len(done)} scored, {left} left ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
