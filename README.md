# Duplex

[Open the voice studio](https://neovand.github.io/duplex/)

Choose a checkpoint, start a session and allow microphone access. Talk normally and interrupt while the model is speaking. The two-channel monitor shows microphone activity and model output. The transcript stays in the tab. Play a recorded reply for any checkpoint to try the studio before downloading weights. Each AmphionLive sample answers the same microphone prompt, “What color is the sky on a clear day?” Supertonic voices those recordings.

| Model                             | Dialogue runtime                                                                                  | Speech output                                                                       |
| --------------------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Haru 4B                           | Haru’s streaming ONNX model on WebGPU                                                             | Haru’s own neural audio decoder                                                     |
| AmphionLive 0.6B, 1.7B, 4B and 9B | AmphionLive’s Nemotron encoder, audio projector, fusion network, Thinker and yield head on WebGPU | A device voice or the local Supertonic English synthesizer reads the generated text |

Use an up-to-date browser with hardware acceleration, ample free storage and a microphone. A desktop or laptop is a good starting point. Haru also requires GPU support for 16-bit floats. AmphionLive uses the device’s speech synthesizer, so voice and timing vary across operating systems. On devices with no installed voice, Duplex downloads a 263 MB English Supertonic model when the first spoken reply is ready. The 9B checkpoint needs considerably more GPU memory than the smaller options.

Weights download from Hugging Face on first use. Duplex caches completed shards in browser storage and reuses the shared encoder across all four AmphionLive sizes. A cancelled download resumes from completed files. Clearing site data removes that cache. In private browsing the app may keep weights in memory for the current session. Microphone audio stays on the device.

## Development

Use Node 26 and pnpm 12.

```sh
pnpm install --frozen-lockfile
pnpm dev
```

```sh
pnpm check
pnpm lint
pnpm exec vitest run
pnpm verify:models
pnpm exec playwright install chromium
pnpm exec playwright test
DUPLEX_BASE=/duplex pnpm build
```

To check the deployed controls and samples, run Playwright against the public URL. To check live inference and speech playback, run the GPU smoke test on a WebGPU-capable machine with a mono WAV containing a spoken prompt followed by a pause.

```sh
DUPLEX_TEST_URL=https://neovand.github.io/duplex/ pnpm exec playwright test
pnpm verify:voice https://neovand.github.io/duplex/ amphion-1.7b prompt.wav
```

GitHub Actions tests pushes and pull requests and verifies that the pinned model bundles are publicly available. Successful builds of `main` publish the static site to GitHub Pages. The model weights are served independently of Pages.

## Models

The browser port uses the published AmphionLive checkpoints. The shared encoder processes two 80 ms frames per call. The dialogue network advances one frame at a time, carrying attention, convolution and recurrent state between calls. The port quantizes matrix weights and uses device speech synthesis for playback. The studio exposes voice Q&A. The browser port completes a session at 3,500 Thinker positions to bound GPU memory. Each model’s output can differ from the authors’ full serving stack.

[AmphionLive paper](https://huggingface.co/papers/2612.13684) · [Upstream implementation](https://github.com/AmphionTeam/AmphionLive) · [Browser model bundles](https://huggingface.co/mohsenvand/AmphionLive-1.0-WebGPU) · [Haru browser export](https://huggingface.co/mohsenvand/Haru-4B-ONNX)

To reproduce a bundle, choose `shared`, `0.6B`, `1.7B`, `4B` or `9B`. The exporter downloads pinned inputs and writes ONNX graphs, external weight files and a size manifest under the output directory.

```sh
uv run --with numpy --with onnx --with huggingface_hub --with tokenizers \
  python scripts/export/prepare.py 1.7B /tmp/duplex-models
```

[Third-party notices](THIRD_PARTY_NOTICES.md)
