import { afterEach, expect, it, vi } from 'vitest';
import type { SpeechCommand, SpeechResult } from './speech.worker';

const model = vi.hoisted(() => ({
	reset: vi.fn(),
	endToken: 99,
	tokenize: (s: string) => Array.from(s, (c) => c.charCodeAt(0)),
	step: vi.fn<
		(id: number | null, end: boolean) => Promise<{ pcm: Float32Array<ArrayBuffer>; done: boolean }>
	>()
}));
vi.mock('./talker/model', () => ({ DotsTalker: { load: () => Promise.resolve(model) } }));
afterEach(() => {
	vi.unstubAllGlobals();
	vi.clearAllMocks();
	vi.resetModules();
});
it('drops an in-flight acoustic patch on interruption and plays only the replacement turn', async () => {
	const self: {
		postMessage: (result: SpeechResult) => void;
		onmessage?: (msg: { data: SpeechCommand }) => Promise<void>;
	} = { postMessage: vi.fn() };
	vi.stubGlobal('self', self);
	await import('./speech.worker');
	const send = (data: SpeechCommand) => self.onmessage!({ data });
	let release!: () => void;
	model.step.mockImplementationOnce(
		() =>
			new Promise((res) => {
				release = () => res({ pcm: Float32Array.of(0.25), done: false });
			})
	);
	model.step.mockImplementation((_, end) =>
		Promise.resolve({ pcm: Float32Array.of(0.5), done: end })
	);
	await send({ kind: 'load' });
	await send({ kind: 'start', epoch: 1 });
	await send({ kind: 'append', epoch: 1, text: 'A' });
	expect(model.step).not.toHaveBeenCalled();
	await send({ kind: 'append', epoch: 1, text: ' ' });
	expect(model.step).toHaveBeenCalledWith(65, false);
	await send({ kind: 'cancel', epoch: 2 });
	await send({ kind: 'start', epoch: 3 });
	await send({ kind: 'append', epoch: 3, text: 'B' });
	await send({ kind: 'finish', epoch: 3 });
	release();
	await vi.waitFor(() =>
		expect(self.postMessage).toHaveBeenCalledWith({ kind: 'complete', epoch: 3 }, { transfer: [] })
	);
	const results = vi.mocked(self.postMessage).mock.calls.map(([data]) => data);
	expect(results.filter((x) => x.kind === 'audio').map((x) => x.epoch)).toEqual([3, 3]);
	expect(model.step.mock.calls.map(([id]) => id)).toEqual([65, 66, 99]);
});
