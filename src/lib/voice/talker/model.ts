import * as ort from 'onnxruntime-web/webgpu';
import { Tokenizer } from '@huggingface/tokenizers';
import { loadFiles, talkerRelease, type Manifest } from '../files';
import { Part, configureRuntime, float } from './graphs';

interface TalkerManifest extends Manifest {
	prefix: number[];
	end: number;
	steps: number;
	sampleRate: number;
	initial: number[];
	mean: number[];
	std: number[];
	bias: number[];
	unconditioned: number[];
	tokenizerCheck: number[];
	reference: string;
}

function rotary(offset: number, length: number, width: number, theta: number, shape: number[]) {
	const cos = new Float32Array((length * width) / 2),
		sin = new Float32Array(cos.length);
	for (let t = 0; t < length; t++)
		for (let j = 0; j < width / 2; j++) {
			const angle = (offset + t) * theta ** ((-2 * j) / width);
			cos[(t * width) / 2 + j] = Math.cos(angle);
			sin[(t * width) / 2 + j] = Math.sin(angle);
		}
	return { cos: float(cos, shape), sin: float(sin, shape) };
}

function normalNoise() {
	const values = new Float32Array(512);
	for (let i = 0; i < values.length; i += 2) {
		const r = Math.sqrt(-2 * Math.log(1 - Math.random()));
		const a = 2 * Math.PI * Math.random();
		values[i] = r * Math.cos(a);
		values[i + 1] = r * Math.sin(a);
	}
	return values;
}

export class DotsTalker {
	private position = 0;
	private patches = 0;
	private hidden?: Float32Array;
	private eos = 0;
	private lastHidden?: Float32Array;
	private lastLatent?: Float32Array;
	private constructor(
		private config: TalkerManifest,
		private parts: Map<string, Part>,
		private embeddings: Blob,
		private projection: Float32Array,
		private tokenizer: Tokenizer
	) {}
	static async load(report: (status: string, fraction: number | null) => void) {
		configureRuntime();
		const { bundle, files } = await loadFiles<TalkerManifest>(
			'talker',
			(x) => report('Downloading AmphionLive Talker', x),
			talkerRelease
		);
		if (bundle.reference !== 'ts004-reference.wav' || bundle.sampleRate !== 48000)
			throw new Error('Unexpected AmphionLive voice package.');
		const tokenizer = new Tokenizer(
			JSON.parse(await files.get('tokenizer.json')!.text()) as Record<string, unknown>,
			{}
		);
		const ids = tokenizer.encode('The sky is blue.', { add_special_tokens: false }).ids;
		if (ids.join() !== bundle.tokenizerCheck.join())
			throw new Error('Could not initialize the Talker tokenizer.');
		const parts = new Map<string, Part>();
		for (const [i, spec] of bundle.graphs.entries()) {
			report('Preparing AmphionLive Talker', i / bundle.graphs.length);
			try {
				parts.set(spec.name, await Part.open(spec, files));
			} catch (cause) {
				throw new Error('Could not load ' + spec.name + ': ' + String(cause), { cause });
			}
		}
		return new DotsTalker(
			bundle,
			parts,
			files.get('embeddings.bin')!,
			new Float32Array(await files.get('project.bin')!.arrayBuffer()),
			tokenizer
		);
	}
	reset() {
		this.position = this.patches = this.eos = 0;
		this.hidden = this.lastHidden = this.lastLatent = undefined;
		for (const part of this.parts.values()) part.reset();
	}
	tokenize(text: string) {
		return this.tokenizer.encode(text, { add_special_tokens: false }).ids;
	}
	get endToken() {
		return this.config.end;
	}
	private async embed(id: number) {
		const width = 864;
		const bytes = await this.embeddings.slice(id * width, (id + 1) * width).arrayBuffer();
		if (bytes.byteLength !== width) throw new Error('Missing Talker token embedding.');
		const row = new Uint8Array(bytes);
		const scales = new Float16Array(bytes, 768, 24);
		const bias = new Float16Array(bytes, 816, 24);
		const x = Float32Array.from(
			{ length: 1536 },
			(_, i) => ((row[i >> 1] >> ((i % 2) * 4)) & 15) * scales[i >> 6] + bias[i >> 6]
		);
		return float(x, [1, 1536]);
	}
	private async language(x: ort.Tensor) {
		const angle = rotary(this.position++, 1, 128, 1e6, [1, 64]);
		for (let i = 0; i < 28; i += 4) {
			const result = await this.parts.get('talker-llm-' + i)!.run({ x, ...angle });
			x.dispose();
			if (i === 24) {
				this.hidden = new Float32Array(result.hidden.data as Float32Array);
				this.eos = Number(result.eos.data[1]);
				result.eos.dispose();
				result.hidden.dispose();
			} else x = result.y;
		}
	}
	private project(patch: Float32Array) {
		const out = new Float32Array(4096);
		for (let i = 0; i < 4; i++)
			for (let h = 0; h < 1024; h++) {
				let v = this.config.bias[h];
				for (let k = 0; k < 128; k++) v += this.projection[h * 128 + k] * patch[i * 128 + k];
				out[i * 1024 + h] = v;
			}
		return out;
	}
	private async flow(noise: Float32Array) {
		const input = new Float32Array(2 * 6 * 1024);
		for (let b = 0; b < 2; b++) {
			const start = b * 6 * 1024;
			input.set(b ? this.config.unconditioned : this.lastHidden!, start);
			input.set(this.lastLatent!, start + 1024);
			input.set(b ? this.config.unconditioned : this.hidden!, start + 5120);
		}
		const past = (this.patches - 1) * 5;
		const mask = new Float32Array(10 * (past + 10));
		for (let q = 0; q < 5; q++)
			for (let k = past + q + 1; k < past + 10; k++) mask[q * (past + 10) + k] = -1e4;
		const pos = rotary(past, 10, 64, 10000, [1, 1, 10, 32]);
		const inputs = {
			context: float(input, [2, 6, 1024]),
			mask: float(mask, [10, past + 10]),
			...pos
		};
		let latent: ort.Tensor = float(noise, [1, 4, 128]);
		for (let i = 0; i < this.config.steps; i++) {
			const stage = new ort.Tensor('int32', Int32Array.of(i), [1]);
			const r = await this.parts.get('flow')!.run({ ...inputs, stage, latent }, i);
			latent.dispose();
			latent = r.result;
		}
		const result = new Float32Array(latent.data as Float32Array);
		latent.dispose();
		return result;
	}
	async step(id: number | null, ending: boolean, noise = normalNoise()) {
		if (!this.patches)
			for (const prefix of this.config.prefix) await this.language(await this.embed(prefix));
		if (id !== null) await this.language(await this.embed(id));
		const done = ending && this.eos > 0.8;
		const patch = this.patches ? await this.flow(noise) : Float32Array.from(this.config.initial);
		this.lastHidden = this.hidden;
		this.lastLatent = this.project(patch);
		const denorm = float(
			patch.map((x, i) => x * this.config.std[i % 128] + this.config.mean[i % 128]),
			[4, 128]
		);
		const present = this.patches * 2 + 2;
		const mask = new Float32Array(2 * present);
		mask[present - 1] = -1e4;
		const encoded = await this.parts
			.get('patch-encoder')!
			.run({ patch: denorm, mask: float(mask, [2, present]) });
		await this.language(encoded.embedding);
		let x = (await this.parts.get('vocoder-front')!.run({ patch: denorm })).y;
		let pcm = new Float32Array(0);
		for (let i = 0; i < 6; i++) {
			const output = await this.parts.get('vocoder-' + i)!.run({ x });
			x.dispose();
			if (i < 5) x = output.y;
			else {
				if (this.patches) pcm = new Float32Array(output.pcm.data as Float32Array);
				output.pcm.dispose();
			}
		}
		this.patches++;
		return { pcm, done: done || this.patches >= 500 };
	}
}
