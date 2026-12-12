import * as ort from 'onnxruntime-web/webgpu';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import runtime from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import type { GraphSpec } from '../files';

export const float = (values: Float32Array | number[], dims: number[]) =>
	new ort.Tensor(
		'float32',
		values instanceof Float32Array ? values : Float32Array.from(values),
		dims
	);
export const zeros = (dims: number[]) =>
	float(new Float32Array(dims.reduce((a, b) => a * b, 1)), dims);
export type Feeds = Record<string, ort.Tensor>;

export function configureRuntime() {
	ort.env.wasm.numThreads = 1;
	ort.env.wasm.wasmPaths = {
		mjs: new URL(runtime, self.location.origin).href,
		wasm: new URL(wasm, self.location.origin).href
	};
}

export class Part {
	private banks = new Map<number, Feeds>();
	private constructor(
		readonly spec: GraphSpec,
		private session: ort.InferenceSession
	) {}
	static async open(spec: GraphSpec, files: Map<string, Blob>) {
		const weights = spec.name + '.bin';
		const graph = new Uint8Array(await files.get(spec.name + '.onnx')!.arrayBuffer());
		const locations: Record<string, 'gpu-buffer'> = {};
		for (const name of Object.keys(spec.states)) locations['next_' + name] = 'gpu-buffer';
		if (/^vocoder-(front|[0-4])$/.test(spec.name) || /^talker-llm-(?!24$)/.test(spec.name))
			locations.y = 'gpu-buffer';
		if (spec.name === 'patch-encoder') locations.embedding = 'gpu-buffer';
		const session = await ort.InferenceSession.create(graph, {
			executionProviders: ['webgpu'],
			preferredOutputLocation: locations,
			externalData: [{ path: weights, data: files.get(weights)! }]
		});
		files.delete(weights);
		return new Part(spec, session);
	}
	async run(inputs: Feeds, bank = 0) {
		let state = this.banks.get(bank);
		if (!state) {
			state = Object.fromEntries(
				Object.entries(this.spec.states).map(([name, shape]) => [
					name,
					zeros(shape.map((n) => (typeof n === 'number' ? n : 0)))
				])
			);
			this.banks.set(bank, state);
		}
		const outputs = await this.session.run({ ...state, ...inputs });
		for (const name of Object.keys(state)) {
			state[name].dispose();
			state[name] = outputs['next_' + name];
		}
		return outputs;
	}
	reset() {
		for (const state of this.banks.values())
			for (const tensor of Object.values(state)) tensor.dispose();
		this.banks.clear();
	}
}
