/** Nemotron's centered 512-point spectrum, 400-sample Hann and Slaney filters. */
const fftSize = 512;
const window = Float32Array.from({ length: fftSize }, (_, i) =>
	i < 56 || i >= 456 ? 0 : 0.5 - 0.5 * Math.cos((2 * Math.PI * (i - 56)) / 399)
);
const reversed = Uint16Array.from({ length: fftSize }, (_, i) => {
	let n = i,
		result = 0;
	for (let bit = 0; bit < 9; bit++) {
		result = (result << 1) | (n & 1);
		n >>= 1;
	}
	return result;
});
const cos = Float32Array.from({ length: 256 }, (_, i) => Math.cos((-2 * Math.PI * i) / 512));
const sin = Float32Array.from({ length: 256 }, (_, i) => Math.sin((-2 * Math.PI * i) / 512));

export class FeatureExtractor {
	private tail = new Float32Array(512);
	private real = new Float32Array(fftSize);
	private imag = new Float32Array(fftSize);
	private power = new Float32Array(257);
	private bands: { offset: number; weights: Float32Array }[];

	constructor(weights: Float32Array) {
		if (weights.length !== 128 * 257) throw new Error('Invalid mel filterbank.');
		this.bands = Array.from({ length: 128 }, (_, i) => {
			const row = weights.subarray(i * 257, (i + 1) * 257);
			const offset = row.findIndex((x) => x !== 0);
			return { offset, weights: row.subarray(offset, row.findLastIndex((x) => x !== 0) + 1) };
		});
	}
	extract(pcm: Float32Array) {
		if (pcm.length !== 2560) throw new Error('Expected a 160 ms microphone block.');
		const data = new Float32Array(3072);
		data.set(this.tail);
		data.set(pcm, 512);
		this.tail.set(data.subarray(-512));
		const features = new Float32Array(16 * 128);
		for (let frame = 0; frame < 16; frame++) {
			const offset = frame * 160;
			const { real, imag, power } = this;
			imag.fill(0);
			for (let i = 0; i < 512; i++)
				real[reversed[i]] = window[i] * (data[offset + i] - 0.97 * (data[offset + i - 1] ?? 0));
			for (let length = 2; length <= 512; length *= 2) {
				const half = length / 2,
					stride = 512 / length;
				for (let start = 0; start < 512; start += length) {
					for (let j = 0; j < half; j++) {
						const a = start + j,
							b = a + half,
							c = cos[j * stride],
							s = sin[j * stride];
						const re = c * real[b] - s * imag[b],
							im = s * real[b] + c * imag[b];
						real[b] = real[a] - re;
						imag[b] = imag[a] - im;
						real[a] += re;
						imag[a] += im;
					}
				}
			}
			for (let i = 0; i < 257; i++) power[i] = real[i] * real[i] + imag[i] * imag[i];
			this.bands.forEach((b, j) => {
				let sum = 2 ** -24;
				for (let i = 0; i < b.weights.length; i++) sum += b.weights[i] * power[b.offset + i];
				features[frame * 128 + j] = Math.log(sum);
			});
		}
		return features;
	}
}

/** Reverse Qwen's byte-level BPE alphabet, keeping incomplete UTF-8 between tokens. */
export class TokenStream {
	private decoder = new TextDecoder();
	private readonly bytes = new Map<number, number>();
	constructor(private readonly tokens: string[]) {
		let extra = 0;
		for (let b = 0; b < 256; b++) {
			const printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
			this.bytes.set(printable ? b : 256 + extra++, b);
		}
	}
	push(id: number) {
		const token = this.tokens[id] ?? '';
		if (/^(<\|.*\|>|<\/?(?:think|tool_call)>)$/.test(token)) return '';
		const encoded = [...token].map((ch) => this.bytes.get(ch.codePointAt(0)!));
		if (encoded.some((b) => b === undefined)) return token;
		return this.decoder.decode(Uint8Array.from(encoded as number[]), { stream: true });
	}
	finish() {
		return this.decoder.decode();
	}
}
