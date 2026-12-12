"""Build Amphion Female conditioning and render reference audio with upstream Dots.

Requires the pinned AmphionLive and dots.tts checkouts in PYTHONPATH (mac/ and src/).
"""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from dots_tts.modules.speaker.encoder import SpeakerXVectorFeatures
from dots_tts.utils.audio import high_quality_resample
from amphionlive_mlx.talker import DotsTalkerMLX, TalkerFrameInput


def conditioning(speaker, reference, talker):
    # Match server.load_wave, speaker_window and voice_condition exactly.
    wave, rate = sf.read(reference, dtype="float32", always_2d=True)
    x = torch.from_numpy(wave.mean(1))[None, :]
    x = high_quality_resample(x, rate, 16000)
    x = high_quality_resample(x, 16000, 48000)
    patch = 7680
    length = (480000 // patch) * patch
    if x.shape[-1] > 480000:
        offset = (x.shape[-1] - length) // 2
        x = x[:, offset : offset + length]
    else:
        x = torch.nn.functional.pad(x, (0, (-x.shape[-1]) % patch))
    encoder = SpeakerXVectorFeatures(sample_rate=48000).eval()
    encoder.load_state_dict(load_file(str(speaker)))
    with torch.inference_mode():
        embedding = encoder(x).numpy()
    cond = talker.projections.project_xvec(mx.array(embedding * 1.5).astype(mx.float16))
    return np.array(cond.astype(mx.float32))


def render(talker, text, filename, seed):
    talker.rng = np.random.default_rng(seed)
    session = talker.new_session("ts004")
    pcm = []
    for i in range(1100):
        data = TalkerFrameInput(
            frame_index=i,
            reply_id=1,
            reply_started=i == 0,
            speech_delay_frames=1,
            reply_text_delta=text if i == 0 else "",
            reply_text=text,
            reply_finished=i == 0,
        )
        step = talker.step_frame(session, data)
        pcm.extend(step.pcm_patches)
        if step.reply_done_reason == "eos":
            break
    if not pcm or i == 1099:
        raise RuntimeError("Dots failed to complete the utterance")
    sf.write(filename, np.frombuffer(b"".join(pcm), "<i2"), 48000)


if __name__ == "__main__":
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("speaker", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--samples", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    talker = DotsTalkerMLX(a.weights, ode_steps=4, quantize_dit_bits=None)
    cond = conditioning(a.speaker, a.reference, talker)
    np.save(a.out / "ts004.npy", cond)
    talker._voice_cache["ts004"] = mx.array(cond).astype(mx.float16)
    if a.samples:
        for i, (name, sample) in enumerate(json.loads(a.samples.read_text()).items()):
            if name.startswith("amphion-"):
                print("Rendering", name, flush=True)
                render(
                    talker,
                    sample["text"] if "text" in sample else sample["transcript"],
                    a.out / (name + ".wav"),
                    19 + i,
                )
