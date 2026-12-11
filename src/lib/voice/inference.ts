import * as ort from 'onnxruntime-web/webgpu';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import moduleUrl from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import { loadFiles, type Files, type Bundle, type GraphSpec } from './files';
import { FeatureExtractor, TokenStream } from './features';
import { rms } from '../haru/trace';
import type { Reply } from './protocol';

type Feeds = Record<string, ort.Tensor>;
const float = (data: Float32Array<ArrayBufferLike>, dims: number[]) =>
	new ort.Tensor('float32', data, dims);
const scalar = (value: number) => float(Float32Array.of(value), [1]);
function zeros(dims: number[]) {
	return float(new Float32Array(dims.reduce((a, b) => a * b, 1)), dims);
}
const send = (reply: Reply) => self.postMessage(reply);

class Graph {
	private constructor(
		private session: ort.InferenceSession,
		private state: Feeds
	) {}
	static async open(spec: GraphSpec, files: Files, cpu: Set<string>) {
		const params = files.files.get(spec.name + '.bin')!;
		const graph = new Uint8Array(await files.files.get(spec.name + '.onnx')!.arrayBuffer());
		const state: Feeds = {};
		const locations: Record<string, 'gpu-buffer' | 'cpu'> = {};
		for (const [name, shape] of Object.entries(spec.states)) {
			state[name] = zeros(shape.map((n) => (typeof n === 'number' ? n : 0)));
			locations['next_' + name] = 'gpu-buffer';
		}
		for (const name of ['encoded', 'y', 'hidden', 'logits', 'probability']) {
			if (
				spec.name === 'perception'
					? name === 'encoded'
					: spec.name === 'readout'
						? ['logits', 'hidden'].includes(name)
						: spec.name === 'yield'
							? name === 'probability'
							: name === 'y'
			) {
				locations[name] = cpu.has(name) ? 'cpu' : 'gpu-buffer';
			}
		}
		const session = await ort.InferenceSession.create(graph, {
			executionProviders: ['webgpu'],
			graphOptimizationLevel: 'all',
			preferredOutputLocation: locations,
			externalData: [{ path: spec.name + '.bin', data: params }]
		});
		return new Graph(session, state);
	}
	async step(inputs: Feeds) {
		const outputs = await this.session.run({ ...this.state, ...inputs });
		for (const name of Object.keys(this.state)) {
			this.state[name].dispose();
			this.state[name] = outputs['next_' + name];
		}
		return outputs;
	}
}

export class AmphionModel {
	private previous: number;
	private position = 0;
	private frame = 0;
	private open = false;
	private talkOver = 0;
	private voiced = 0;
	private lastVoice = -100;
	private answered = true;
	private yieldNext = false;
	private overlap: ort.Tensor[] = [];
	private quietOverlap = 0;
	private yieldPending = false;
	private yieldScores: number[] = [];
	private transcript = '';
	private phrase = '';
	private silence = zeros([1, 1024]);
	private rowCache = new Map<number, ort.Tensor>();
	private constructor(
		private config: Bundle,
		private encoder: Graph,
		private fusion: Graph,
		private layers: Graph[],
		private readout: Graph,
		private yieldHead: Graph,
		private embeddings: Blob,
		private extractor: FeatureExtractor,
		private decoder: TokenStream
	) {
		this.previous = config.pad;
	}

	static async load(size: string) {
		if (!['0.6B', '1.7B', '4B', '9B'].includes(size))
			throw new Error('Unknown AmphionLive checkpoint.');
		const gpu = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
		if (!gpu)
			throw new Error(
				'No WebGPU adapter is available. Enable hardware acceleration and reopen Duplex.'
			);
		ort.env.wasm.numThreads = 1;
		ort.env.wasm.wasmPaths = {
			mjs: new URL(moduleUrl, self.location.origin).href,
			wasm: new URL(wasm, self.location.origin).href
		};
		const progress = (status: string, progress: number | null) =>
			send({ kind: 'progress', status, progress });
		const common = await loadFiles('shared', (q) => progress('Downloading speech encoder', q));
		progress('Loading speech encoder', null);
		const encoder = await Graph.open(common.bundle.graphs[0], common, new Set(['encoded']));
		const filters = new Float32Array(await common.files.get('mel.bin')!.arrayBuffer());
		common.files.clear();
		const files = await loadFiles(size, (q) => progress('Downloading AmphionLive ' + size, q));
		const graphs = new Map<string, Graph>();
		for (const [index, spec] of files.bundle.graphs.entries()) {
			progress('Loading AmphionLive ' + size, index / files.bundle.graphs.length);
			graphs.set(spec.name, await Graph.open(spec, files, new Set(['probability', 'logits'])));
			files.files.delete(spec.name + '.bin');
		}
		const layers = files.bundle.graphs
			.filter((g) => g.name.startsWith('layers-'))
			.map((g) => graphs.get(g.name)!);
		const model = new AmphionModel(
			files.bundle,
			encoder,
			graphs.get('fusion')!,
			layers,
			graphs.get('readout')!,
			graphs.get('yield')!,
			files.files.get('embeddings.bin')!,
			new FeatureExtractor(filters),
			new TokenStream(JSON.parse(await files.files.get('tokens.json')!.text()) as string[])
		);
		progress('Warming up the speech encoder', null);
		const mel = float(new Float32Array(16 * 128).fill(Math.log(2 ** -24)), [1, 1, 16, 128]);
		for (let i = 0; i < 38; i++) (await encoder.step({ mel })).encoded.dispose();
		progress('Preparing the conversation', null);
		for (let i = 0; i < 36; i++)
			(await model.fuse(model.config.pad, model.silence, false, false, false, true)).dispose();
		for (const id of model.config.prompt)
			(await model.forward(await model.fuse(id, model.silence, false, false))).dispose();
		return model;
	}

	private async embedding(id: number) {
		const cached = this.rowCache.get(id);
		if (cached) return cached;
		const width = this.config.dim + 4;
		const buf = await this.embeddings.slice(id * width, (id + 1) * width).arrayBuffer();
		if (buf.byteLength !== width) throw new Error('Invalid token embedding in model cache.');
		const scale = new DataView(buf).getFloat32(0, true);
		const out = float(
			Float32Array.from(new Int8Array(buf, 4), (x) => x * scale),
			[1, this.config.dim]
		);
		if (this.rowCache.size >= 2048) this.rowCache.clear();
		this.rowCache.set(id, out);
		return out;
	}
	private async fuse(
		id: number,
		encoded: ort.Tensor,
		closed: boolean,
		hasAudio: boolean,
		yielded = false,
		prime = false
	) {
		return (
			await this.fusion.step({
				text: await this.embedding(id),
				encoded,
				closed: scalar(+closed),
				has_audio: scalar(+hasAudio),
				prime: scalar(+prime),
				yielded: scalar(+yielded)
			})
		).y;
	}
	private async forward(x: ort.Tensor) {
		const { ropeDim, theta } = this.config;
		const angles = Float32Array.from(
			{ length: ropeDim / 2 },
			(_, j) => this.position * theta ** ((-2 * j) / ropeDim)
		);
		const cos = float(angles.map(Math.cos), [1, angles.length]),
			sin = float(angles.map(Math.sin), [1, angles.length]);
		this.position++;
		for (const layer of this.layers) {
			const out = await layer.step({ x, cos, sin });
			x.dispose();
			x = out.y;
		}
		return x;
	}
	private async read(x: ort.Tensor) {
		const result = await this.readout.step({ x });
		x.dispose();
		return result;
	}
	private best(logits: ort.Tensor, bias = 0) {
		const values = logits.data as Float32Array;
		values[this.config.pad] += bias;
		let idx = 0;
		for (let i = 1; i < values.length; i++) if (values[i] > values[idx]) idx = i;
		return idx;
	}
	private async startReply() {
		const { header, pad } = this.config;
		let hidden: ort.Tensor | undefined;
		for (const id of header) {
			hidden?.dispose();
			hidden = await this.forward(await this.fuse(id, this.silence, false, false));
		}
		const result = await this.read(hidden!);
		const values = result.logits.data as Float32Array;
		values[pad] = -Infinity;
		const first = this.best(result.logits);
		result.logits.dispose();
		result.hidden.dispose();
		if (this.transcript && !this.transcript.endsWith('\n')) this.transcript += '\n\n';
		this.answered = true;
		this.open = true;
		return first;
	}
	private publish(delta: string, end = false) {
		this.transcript += delta;
		this.phrase += delta;
		const flush =
			end ||
			/[.!?。！？,，;:]\s*$/.test(this.phrase) ||
			(this.phrase.length > 85 && /\s/.test(delta));
		const spoken = flush ? this.phrase.trim() : '';
		if (flush) this.phrase = '';
		if (delta || spoken) send({ kind: 'text', text: this.transcript, spoken });
	}
	private async slot(encoded: ort.Tensor, level: number) {
		const cfg = this.config;
		this.frame++;
		if (level >= 0.01) {
			this.voiced++;
			if (this.voiced >= 3) {
				this.lastVoice = this.frame;
				this.answered = false;
			}
		} else this.voiced = 0;
		this.talkOver = level >= 0.02 ? this.talkOver + 1 : 0;
		// The end marker still occupies a text slot before the next listening frame.
		const closed =
			!this.yieldNext && ((!this.open && this.previous !== cfg.end) || this.previous === cfg.pad);
		const result = await this.read(
			await this.forward(await this.fuse(this.previous, encoded, closed, true, this.yieldNext))
		);
		if (this.yieldNext && this.overlap.length) {
			for (const frame of [...this.overlap, encoded]) {
				(await this.forward(await this.fuse(cfg.pad, frame, true, true))).dispose();
			}
		}
		if (this.open && !closed) {
			this.quietOverlap = level >= 0.02 ? 0 : this.quietOverlap + 1;
			if (this.quietOverlap > 3) this.overlap = [];
			else if (!this.quietOverlap || this.overlap.length) {
				this.overlap.push(encoded);
				if (this.overlap.length > 25) this.overlap.shift();
			}
		} else {
			this.overlap = [];
			this.quietOverlap = 0;
		}
		this.yieldNext = false;
		const useNull = cfg.preset.yield_readout === 'null' && !closed;
		const score = (
			await this.yieldHead.step({ encoded, hidden: result.hidden, use_null: scalar(+useNull) })
		).probability;
		if (this.open) this.yieldScores.push(Number(score.data[0]));
		else {
			this.yieldScores = [];
			this.yieldPending = false;
		}
		if (this.yieldScores.length > cfg.preset.yield_window) this.yieldScores.shift();
		const yieldProbability = 1 - this.yieldScores.reduce((keep, p) => keep * (1 - p), 1);
		this.yieldPending ||= yieldProbability >= cfg.preset.yield_threshold;
		score.dispose();
		result.hidden.dispose();
		const gap = this.frame - this.lastVoice;
		let token = this.best(
			result.logits,
			!this.open &&
				!this.answered &&
				gap >= cfg.preset.bias_window[0] &&
				gap <= cfg.preset.bias_window[1]
				? cfg.preset.start_pad_bias
				: 0
		);
		result.logits.dispose();
		if (this.open && this.talkOver >= cfg.preset.min_user_speech_frames && this.yieldPending) {
			this.open = false;
			this.yieldNext = true;
			this.phrase = '';
			this.decoder.finish();
			this.previous = cfg.pad;
			send({ kind: 'interrupt' });
			return;
		}
		if (!this.open && token === cfg.pad && !this.answered && gap >= 20) token = cfg.header[0];
		if (token === cfg.header[0]) token = await this.startReply();
		if (token === cfg.end || token === cfg.tool) {
			this.publish(this.decoder.finish(), true);
			this.open = false;
			send({ kind: 'turn-end' });
			this.previous = cfg.end;
		} else {
			if (this.open && token !== cfg.pad) this.publish(this.decoder.push(token));
			this.previous = token;
		}
	}

	async process(pcm: Float32Array) {
		if (this.position > 3500) {
			this.publish(this.decoder.finish(), true);
			send({ kind: 'ended' });
			return;
		}
		const mel = float(this.extractor.extract(pcm), [1, 1, 16, 128]);
		const { encoded } = await this.encoder.step({ mel });
		const values = encoded.data as Float32Array;
		for (let i = 0; i < 2; i++)
			await this.slot(
				float(values.subarray(i * 1024, (i + 1) * 1024), [1, 1024]),
				rms(pcm.subarray(i * 1280, (i + 1) * 1280))
			);
		encoded.dispose();
	}
}
