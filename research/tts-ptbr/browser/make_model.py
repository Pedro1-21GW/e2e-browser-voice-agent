"""Build a Portuguese Pocket TTS checkpoint that the phonon-tts browser runtime can load.

phonon-tts (Rust compiled to WebAssembly, github.com/gradium-ai/xn-ptts) ships with an English checkpoint. Kyutai's
Portuguese model has the same architecture, so the only work is packaging:

  - weights: Kyutai's portuguese/model.safetensors (the one the evaluation used), minus `bos_before_voice` and with
    the two voice-cloning tensors (speaker projection, Mimi encoder downsample) replaced by zeros of the shape the
    runtime expects. Neither is used without cloning: the predefined voices are already attention caches.
  - tokenizer.json and the predefined voices (attention caches) unchanged;
  - config.json in phonon's format, with the numbers from pocket_tts/config/portuguese.yaml;
  - model.q8.gguf (needed for WebGPU, and faster on CPU): the layout of phonon's English file, i.e. the 24 matrices
    of the 6-layer transformer in Q8_0 and every other tensor in BF16, no metadata.

Usage:  python research/tts-ptbr/browser/make_model.py [voice ...]     (default voice: rafael)
Writes research/tts-ptbr/browser/models/pocket-pt/ (git-ignored; CC-BY-4.0 weights from kyutai).
"""
import json, os, sys
import numpy as np, torch
import gguf
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

REPO, REV = "kyutai/pocket-tts-without-voice-cloning", "4e1e0a3e611c51c0b4ed8174fc10f32a54644303"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pocket-pt")
# Shapes the runtime expects for the cloning-only tensors (from its English checkpoint).
CLONING_ONLY = {"flow_lm.speaker_proj_weight": (1024, 512), "mimi.downsample.conv.conv.weight": (512, 512, 32)}

CONFIG = {
    "flow_lm": {"d_model": 1024, "num_heads": 16, "num_layers": 6, "dim_feedforward": 4096, "max_period": 10000.0,
                "n_bins": 4000, "lut_dim": 1024, "flow_dim": 512, "flow_depth": 6, "ldim": 32},
    "mimi": {"channels": 1, "sample_rate": 24000, "frame_rate": 12.5, "dimension": 512, "quantizer_dimension": 32,
             "quantizer_output_dimension": 512, "n_filters": 64, "n_residual_layers": 1, "ratios": [6, 5, 4],
             "kernel_size": 7, "last_kernel_size": 3, "residual_kernel_size": 3, "dilation_base": 2, "compress": 2,
             "transformer_d_model": 512, "transformer_num_heads": 8, "transformer_num_layers": 2,
             "transformer_layer_scale": 0.01, "transformer_context": 250, "transformer_max_period": 10000.0,
             "transformer_dim_feedforward": 2048, "downsample_channel_wise": False},
    "lsd_decode_steps": 1, "eos_threshold": -4.0,
    "audio_prompt_min_duration": 10.0, "audio_prompt_max_duration": 10.0, "cfg_null_audio_empty": False,
}


def get(path):
    return hf_hub_download(REPO, f"languages/portuguese/{path}", revision=REV)


def write_gguf(w, path):
    """Q8_0 for the transformer's linear layers, BF16 for the rest (as phonon's own model.q8.gguf)."""
    out = gguf.GGUFWriter(path, arch=None)
    for k in sorted(w):
        a = w[k].float().numpy()
        q8 = k.startswith("flow_lm.transformer.layers.") and k.endswith("weight") and a.ndim == 2
        t = gguf.GGMLQuantizationType.Q8_0 if q8 else gguf.GGMLQuantizationType.BF16
        out.add_tensor(k, gguf.quants.quantize(a, t).view(np.uint8), raw_dtype=t)
    out.write_header_to_file(); out.write_kv_data_to_file(); out.write_tensors_to_file(); out.close()


def main():
    voices = sys.argv[1:] or ["rafael"]
    os.makedirs(os.path.join(OUT, "embeddings"), exist_ok=True)
    w = load_file(get("model.safetensors"))
    w.pop("flow_lm.bos_before_voice")
    for k, shape in CLONING_ONLY.items():
        w[k] = torch.zeros(shape, dtype=w[k].dtype)
    save_file(w, os.path.join(OUT, "model.safetensors"))
    write_gguf(w, os.path.join(OUT, "model.q8.gguf"))
    with open(get("tokenizer.json"), "rb") as f, open(os.path.join(OUT, "tokenizer.json"), "wb") as g:
        g.write(f.read())
    json.dump(CONFIG, open(os.path.join(OUT, "config.json"), "w"), indent=1)
    for v in voices:
        with open(get(f"embeddings/{v}.safetensors"), "rb") as f, open(os.path.join(OUT, "embeddings", f"{v}.safetensors"), "wb") as g:
            g.write(f.read())
    print(f"wrote {OUT}: {len(w)} tensors, voices {voices}")


if __name__ == "__main__":
    main()
