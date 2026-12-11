"""Convert pinned AmphionLive weights into single-frame ONNX browser bundles."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from graph import Mapped
from heads import export_heads
from perception import export_encoder
from thinker import export_thinker
from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--encoder", action="store_true")
    args = ap.parse_args()
    src, out = args.source, args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.encoder:
        g = export_encoder(out, Mapped(src / "encoder_mlx.safetensors"))
        np.load(src / "mel_filters.npy").astype("<f4").tofile(out / "mel.bin")
        meta = {"graphs": [g]}
    else:
        mlx = (src / "thinker_mlx").is_dir()
        td = src / "thinker_mlx" if mlx else src
        c = json.loads((td / "config.json").read_text())
        vocab = Tokenizer.from_file(str(td / "tokenizer.json"))
        w = Mapped(td / "model.safetensors", "language_model.")
        h = Mapped(src / ("duplex_heads.safetensors" if mlx else "heads.safetensors"))
        graphs = export_thinker(out, w, c) + export_heads(
            out,
            h,
            h if mlx else Mapped(src / "audio_proj.safetensors"),
            c["hidden_size"],
        )

        def ids(s):
            return vocab.encode(s, add_special_tokens=False).ids

        # Match the released no-thinking assistant header.
        prompt = "You are a helpful voice assistant. You talk with the user by voice and answer their questions directly."
        meta = {
            "graphs": graphs,
            "dim": c["hidden_size"],
            "ropeDim": c["head_dim"] // (4 if c["model_type"] != "qwen3" else 1),
            "theta": c.get("rope_parameters", {}).get(
                "rope_theta", c.get("rope_theta", 1000000)
            ),
            "prompt": ids("<|im_start|>system\n" + prompt + "<|im_end|>"),
            "header": ids("<|im_start|>assistant\n<think></think>"),
            "pad": vocab.token_to_id("<|endoftext|>"),
            "end": vocab.token_to_id("<|im_end|>"),
            "tool": vocab.token_to_id("<tool_call>"),
            "preset": json.loads((src / "amphionlive.json").read_text())[
                "decode_preset"
            ]
            if mlx
            else {
                "yield_readout": "real",
                "yield_threshold": 0.005,
                "yield_window": 3,
                "min_user_speech_frames": 3,
                "start_pad_bias": -1.5,
                "bias_window": [10, 38],
            },
        }
        # Only decoding is needed at runtime. Qwen uses byte-level BPE.
        inverse = {idx: token for token, idx in vocab.get_vocab().items()}
        (out / "tokens.json").write_text(
            json.dumps(
                [inverse.get(i, "") for i in range(c["vocab_size"])], ensure_ascii=False
            )
        )
    for pattern in ["LICENSE*", "NOTICE*"]:
        for file in src.glob(pattern):
            shutil.copy(file, out / file.name)
    meta["files"] = {
        p.name: p.stat().st_size
        for p in out.iterdir()
        if p.suffix in (".bin", ".onnx") or p.name == "tokens.json"
    }
    (out / "bundle.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
