import { expect, it } from 'vitest';
import { FeatureExtractor, TokenStream } from './features';

it('preserves the encoder silence floor and carries samples into the next audio block', () => {
	const filters = new Float32Array(128 * 257).fill(1 / 257);
	const extract = new FeatureExtractor(filters);
	const silence = new Float32Array(2560);
	const floor = Math.fround(Math.log(2 ** -24));
	expect(extract.extract(silence).every((v) => v === floor)).toBe(true);
	const impulse = silence.slice();
	impulse[2550] = 1;
	extract.extract(impulse);
	const next = extract.extract(silence);
	expect(Math.max(...next)).toBeGreaterThan(floor);
	expect(next.at(-1)).toBe(floor);
});

it('joins split UTF-8 bytes and BPE spaces across token boundaries', () => {
	const stream = new TokenStream(['Ġblue', 'â', 'ĺ', 'ĥ', '<|im_end|>']);
	expect([0, 1, 2, 3, 4].map((id) => stream.push(id)).join('') + stream.finish()).toBe(' blue☃');
});
