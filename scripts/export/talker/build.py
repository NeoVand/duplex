"""Export the released Dots Talker using the voice returned by the native server."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer
from amphionlive_mlx.talker import DotsTalkerMLX

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph import Mapped
from acoustic import llm, encoder, flow
from vocoder import front, stage


def build(root, cond_path, out):
    out.mkdir(parents=True, exist_ok=True)

    def weights(name):
        return Mapped(root / "talker_mlx" / (name + ".safetensors"))

    talker = DotsTalkerMLX(root, ode_steps=4, quantize_dit_bits=None)
    speaker = mx.array(np.load(cond_path)).astype(mx.float16)
    mods, finals = talker.dit.compute_modulations(speaker, 4)
    mods = np.stack(
        [np.stack([np.asarray(m, dtype=np.float32) for m in stages]) for stages in mods]
    )
    finals = np.stack(
        [
            np.concatenate([np.asarray(x, dtype=np.float32) for x in fs], axis=1)
            for fs in finals
        ]
    )
    stats = np.load(root / "talker_mlx/latent_stats.npz")
    p = weights("projections")
    # Project a finished latent and unconditional hidden exactly as in _append_latent_to_fm.
    p.read("latent_proj.weight").astype("<f4").tofile(out / "project.bin")
    config = dict(
        prefix=talker.prefix_token_ids,
        end=talker.text_cond_end_id,
        steps=4,
        initial=np.load(root / "talker_mlx/initial_silence_patches.npy")[0]
        .reshape(-1)
        .tolist(),
        mean=stats["mean"].reshape(-1).tolist(),
        std=stats["std"].reshape(-1).tolist(),
        unconditioned=p.read("hidden_proj.bias").reshape(-1).tolist(),
        bias=p.read("latent_proj.bias").reshape(-1).tolist(),
        reference="ts004-reference.wav",
        sampleRate=48000,
    )
    del talker
    mx.clear_cache()
    w = weights("llm")
    # Keep the original affine 4-bit embedding table. Fetch only the rows consumed by the Talker.
    with (out / "embeddings.bin").open("wb") as f:
        for start in range(0, w.table["embed_tokens.weight"]["shape"][0], 512):
            rows = slice(start, start + 512)
            arrays = [
                w.read("embed_tokens." + key, rows)
                for key in ("weight", "scales", "biases")
            ]
            f.write(
                np.concatenate(
                    [np.ascontiguousarray(a).view(np.uint8) for a in arrays], axis=1
                ).tobytes()
            )
    tok = root / "talker/dots_base/tokenizer.json"
    shutil.copyfile(tok, out / "tokenizer.json")
    config["tokenizerCheck"] = (
        Tokenizer.from_file(str(tok))
        .encode("The sky is blue.", add_special_tokens=False)
        .ids
    )
    graphs = []
    for i in range(0, 28, 4):
        graphs.append(llm(out, w, p, i))
        print("Exported LLM", i, flush=True)
    graphs.append(encoder(out, weights("patch_encoder")))
    print("Exported patch encoder", flush=True)
    graphs.append(flow(out, weights("dit"), p, mods, finals))
    v = weights("vocoder")
    graphs.append(front(out, v))
    t = 4
    for i, r in enumerate([10, 6, 4, 2, 2, 2]):
        graphs.append(stage(out, v, i, r, t))
        t *= r
        print("Exported AudioVAE stage", i, flush=True)
    config["graphs"] = graphs
    config["files"] = {
        f.name: f.stat().st_size
        for f in sorted(out.iterdir())
        if f.suffix in (".bin", ".onnx") or f.name == "tokenizer.json"
    }
    (out / "bundle.json").write_text(json.dumps(config, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("conditioning", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build(args.weights, args.conditioning, args.out)
