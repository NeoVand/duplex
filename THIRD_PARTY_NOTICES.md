# Third-party notices

The Haru-4B checkpoint, character card templates, and Haru reference implementation are distributed by higurashi under the Apache License 2.0. This project converts the checkpoint to ONNX, quantizes the language-model weights, and adapts the audio graphs for WebGPU. The language graph uses the ONNX Community’s optimized Qwen3.5-4B graph structure with Haru parameters. [Apache License 2.0](licenses/Haru-Apache-2.0.txt) · [Haru](https://github.com/higurashi-ai/Haru) · [Qwen graph](https://huggingface.co/onnx-community/Qwen3.5-4B-ONNX-OPT/tree/bb072268d0912bdc5cf4f41c8c6f53a03fd68624)

The acoustic tokenizer includes VibeVoice parameters. Copyright © 2025 Microsoft. The following MIT license applies.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions.

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

DM Sans is distributed under the SIL Open Font License. [Font license](static/fonts/OFL.txt)

The Haru example reply was generated locally by the Haru browser model using a synthesized prompt and reference voice. The AmphionLive examples were generated in Chromium with each corresponding checkpoint and voiced locally with Supertonic.

The AmphionLive browser export adapts the Thinker, audio projector, fusion, yield head and streaming encoder from the AmphionTeam release. It changes weight formats and graph execution for browser WebGPU. Model files retain the associated license and notice files. The original checkpoints incorporate Qwen, MiMo and NVIDIA Nemotron components. [AmphionLive source and Apache 2.0 license](https://github.com/AmphionTeam/AmphionLive/tree/ccd990a03658303f7becec8d32bcdc4c94b2be1a) · [Browser model licenses](https://huggingface.co/mohsenvand/AmphionLive-1.0-WebGPU/tree/main)

Supertonic provides the local English speech fallback. Duplex downloads the ONNX Community export and F1 voice under their published terms. [Supertonic model card](https://huggingface.co/onnx-community/Supertonic-TTS-ONNX)
