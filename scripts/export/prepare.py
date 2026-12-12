"""Prepare one browser bundle from immutable upstream Hugging Face snapshots.

Run with: uv run --with numpy --with onnx --with huggingface_hub --with tokenizers
  python scripts/export/prepare.py 1.7B /path/to/export-workspace
"""

import argparse
import os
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


def prepare_talker(directory):
    """Use the same released weights and reference WAV as the voice studio."""
    src = directory / "sources"
    root = src / "dots-mlx"
    speaker = src / "speaker"
    for folder, url, revision in [
        (
            "amphionlive",
            "https://github.com/AmphionTeam/AmphionLive.git",
            "7684d3846e4492e2b169816c6260e3509b86a153",
        ),
        (
            "dots",
            "https://github.com/rednote-hilab/dots.tts.git",
            "b65ca7149fb43b8fb8d52916aa12738deda7b188",
        ),
    ]:
        checkout = src / folder
        if not checkout.exists():
            checkout.mkdir(parents=True)
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        head = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
        )
        if head.stdout.strip() != revision:
            subprocess.run(
                ["git", "-C", str(checkout), "fetch", "--depth=1", url, revision],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "checkout", "--detach", revision],
                check=True,
            )
    repository, revision = SOURCES["1.7B"]
    snapshot_download(
        repository,
        revision=revision,
        local_dir=root,
        allow_patterns=["talker_mlx/*", "talker/dots_base/*", "amphionlive.json"],
    )
    snapshot_download(
        "AmphionLive/AmphionLive-1.0-Talker",
        revision="9b3d91e0f596f7812e2c07421f0244efaf21330e",
        local_dir=speaker,
        allow_patterns=["speaker_encoder.safetensors"],
    )
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [
                str(src / "amphionlive/mac"),
                str(src / "dots/src"),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
    }
    scripts = Path(__file__).parent / "talker"
    reference = src / "amphionlive/model_serving/voices/ts004-reference.wav"
    subprocess.run(
        [
            sys.executable,
            str(scripts / "reference.py"),
            root,
            speaker / "speaker_encoder.safetensors",
            reference,
            src / "conditioning",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(scripts / "build.py"),
            root,
            src / "conditioning/ts004.npy",
            directory / "out/talker",
        ],
        env=env,
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=["shared", "talker", *SOURCES])
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    if args.size == "talker":
        prepare_talker(args.directory.resolve())
        return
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
