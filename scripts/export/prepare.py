"""Prepare one browser bundle from immutable upstream Hugging Face snapshots.

Run with: uv run --with numpy --with onnx --with huggingface_hub --with tokenizers
  python scripts/export/prepare.py 1.7B /path/to/export-workspace
"""

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

SOURCES = {
    "0.6B": (
        "AmphionLive/AmphionLive-1.0-0.6B",
        "bee6128355d557c9fd4791dbcff9833f5090f796",
    ),
    "1.7B": (
        "AmphionLive/AmphionLive-1.0-1.7B-MLX-4bit",
        "25fc7abe8623045514ef7684cd5e1557e00737c6",
    ),
    "4B": (
        "AmphionLive/AmphionLive-1.0-4B-MLX-4bit",
        "284e4889d00ff41fb66a0cc86111dc07788b45f6",
    ),
    "9B": (
        "AmphionLive/AmphionLive-1.0-9B-MLX-4bit",
        "319e354e52bf299be7eac13a804e9802a4d4eb61",
    ),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=["shared", *SOURCES])
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    name = args.size
    src = args.directory / "sources" / name
    repo, rev = SOURCES["1.7B" if name == "shared" else name]
    files = ["LICENSE*", "NOTICE*"]
    if name == "shared":
        files += ["encoder/mel_filters.npy", "encoder/encoder_mlx.safetensors"]
    elif name == "0.6B":
        files += ["*.safetensors", "config.json", "tokenizer.json"]
    else:
        files += ["thinker_mlx/*", "duplex_heads.safetensors", "amphionlive.json"]
    snapshot_download(repo, revision=rev, local_dir=src, allow_patterns=files)
    dest = args.directory / "out" / name
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("bundle.py")),
        str(src / "encoder" if name == "shared" else src),
        str(dest),
    ]
    if name == "shared":
        cmd.append("--encoder")
    subprocess.run(cmd, check=True)
    if name == "shared":
        import shutil

        for pattern in ["LICENSE*", "NOTICE*"]:
            for f in src.glob(pattern):
                shutil.copy(f, dest / f.name)


if __name__ == "__main__":
    main()
