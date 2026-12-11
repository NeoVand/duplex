import { env, pipeline, RawAudio } from '@huggingface/transformers';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import moduleUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';

const repo = 'onnx-community/Supertonic-TTS-ONNX';
const revision = 'cff123c84b0655d9d647641f1b532c3cbb8f7faa';
async function load() {
	const wasm = env.backends.onnx.wasm;
	if (wasm) {
		wasm.numThreads = 1;
		wasm.wasmPaths = {
			mjs: new URL(moduleUrl, self.location.origin).href,
			wasm: new URL(wasmUrl, self.location.origin).href
		};
	}
	env.allowLocalModels = false;
	const voice = await fetch(
		'https://huggingface.co/' + repo + '/resolve/' + revision + '/voices/F1.bin',
		{ credentials: 'omit' }
	);
	if (!voice.ok) throw new Error('Could not load the local speech voice.');
	const style = new Float32Array(await voice.arrayBuffer());
	const synth = await pipeline('text-to-speech', repo, { revision, device: 'wasm', dtype: 'fp32' });
	return { synth, style };
}
export type SpeechResult =
	| { pcm: Float32Array<ArrayBuffer>; rate: number; epoch: number }
	| { error: string; epoch: number };
let loaded: ReturnType<typeof load> | undefined;
self.onmessage = async ({ data }: { data: { text: string; epoch: number } }) => {
	try {
		loaded ??= load();
		const { synth, style } = await loaded;
		const response = await synth(data.text, { speaker_embeddings: style, num_inference_steps: 4 });
		const clip: unknown = Array.isArray(response) ? response[0] : response;
		if (!(clip instanceof RawAudio)) throw new Error('The synthesizer returned no audio.');
		const mono = Array.isArray(clip.audio) ? clip.audio[0] : clip.audio;
		const pcm = new Float32Array(mono);
		self.postMessage({ pcm, rate: clip.sampling_rate, epoch: data.epoch } satisfies SpeechResult, {
			transfer: [pcm.buffer]
		});
	} catch (error) {
		loaded = undefined;
		self.postMessage({
			error: error instanceof Error ? error.message : String(error),
			epoch: data.epoch
		} satisfies SpeechResult);
	}
};
