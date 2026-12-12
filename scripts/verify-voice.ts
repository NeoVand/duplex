/** Exercise the deployed studio with a real browser, local GPU and a recorded microphone prompt. */
import type { SpeechResult } from '../src/lib/voice/speech.worker.ts';
import { chromium } from 'playwright';
import { stat, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import assert from 'node:assert/strict';

const [url, model, wav, capture] = process.argv.slice(2);
assert.ok(url && model && wav, 'Usage: pnpm verify:voice <studio-url> <model-id> <microphone.wav>');
const recording = resolve(wav);
assert.ok((await stat(recording)).isFile(), 'Choose a WAV file with a spoken prompt.');
declare global {
	interface Window {
		nativeProbe: {
			seen: Set<number>;
			played: number;
			finished: boolean;
			systemCalls: number;
			samples: number[][];
			peak: number;
			worker: boolean;
			lastEnd: number;
			maxGap: number;
		};
	}
}
const browser = await chromium.launch({
	args: [
		'--enable-gpu',
		'--enable-unsafe-webgpu',
		'--ignore-gpu-blocklist',
		...(process.platform === 'darwin' ? ['--use-angle=metal'] : []),
		'--use-fake-device-for-media-stream',
		'--use-fake-ui-for-media-stream',
		'--use-file-for-fake-audio-capture=' + recording
	]
});
try {
	const context = await browser.newContext({ permissions: ['microphone'] });
	const page = await context.newPage();
	page.on('pageerror', (error) => console.error(error.message));
	if (model.startsWith('amphion-'))
		await page.addInitScript((save: boolean) => {
			const stats: Window['nativeProbe'] = {
				seen: new Set(),
				played: 0,
				finished: false,
				systemCalls: 0,
				samples: [],
				peak: 0,
				worker: false,
				lastEnd: 0,
				maxGap: 0
			};
			window.nativeProbe = stats;
			function fingerprint(data: Float32Array) {
				let hash = 2166136261;
				for (const v of new Uint32Array(data.buffer, data.byteOffset, data.length))
					hash = Math.imul(hash ^ v, 16777619);
				return hash;
			}
			window.Worker = new Proxy(Worker, {
				construct(target, args) {
					const worker = Reflect.construct(target, args) as Worker;
					if (String(args[0]).includes('speech.worker'))
						worker.addEventListener('message', ({ data }: MessageEvent<SpeechResult>) => {
							if (data.kind === 'ready') stats.worker = true;
							if (data.kind === 'audio' && data.rate === 48000)
								stats.seen.add(fingerprint(data.pcm));
							if (data.kind === 'complete') stats.finished = true;
						});
					return worker;
				}
			});
			if (window.speechSynthesis)
				window.speechSynthesis.speak = () => {
					stats.systemCalls++;
					throw Error('Unexpected system speech');
				};
			// eslint-disable-next-line @typescript-eslint/unbound-method -- apply below preserves the original Web Audio receiver.
			const start = AudioBufferSourceNode.prototype.start;
			AudioBufferSourceNode.prototype.start = function (...args) {
				if (this.buffer?.sampleRate === 48000) {
					const data = this.buffer.getChannelData(0);
					if (stats.seen.has(fingerprint(data))) {
						stats.played++;
						for (const v of data) stats.peak = Math.max(stats.peak, Math.abs(v));
						if (save) stats.samples.push(Array.from(data));
						if (stats.lastEnd)
							stats.maxGap = Math.max(stats.maxGap, (args[0] ?? 0) - stats.lastEnd);
						stats.lastEnd = (args[0] ?? 0) + this.buffer.duration;
					}
				}
				return start.apply(this, args);
			};
		}, Boolean(capture));
	await page.goto(url);
	await page.getByLabel('Voice model').selectOption(model);
	await page.getByRole('button', { name: 'Start session', exact: true }).click();
	const error = page.getByRole('alert');
	const reply = page.locator('.transcript-content p').first();
	const deadline = 20 * 60 * 1000;
	const timer = setInterval(() => {
		void page
			.locator('.session-note')
			.first()
			.textContent({ timeout: 1000 })
			.then((s) => {
				if (s) console.log(s.trim());
			})
			.catch(() => {});
	}, 30_000);
	timer.unref();
	await Promise.race([
		Promise.all([
			page.waitForFunction(
				() =>
					(document.querySelector('.transcript-content p')?.textContent?.trim().length ?? 0) >= 15,
				undefined,
				{ timeout: deadline }
			),
			page.locator('.voice-activity.speaking, .out-meter .hot').first().waitFor({
				state: 'attached',
				timeout: deadline
			})
		]),
		error.waitFor({ state: 'visible', timeout: deadline }).then(async () => {
			throw new Error(await error.innerText());
		})
	]);
	if (model.startsWith('amphion-')) {
		await page.waitForFunction(
			() => window.nativeProbe.finished && window.nativeProbe.played >= 3,
			undefined,
			{ timeout: deadline }
		);
		const result = await page.evaluate(() => {
			const { worker, played, systemCalls, peak, maxGap, samples } = window.nativeProbe;
			return { worker, played, systemCalls, peak, maxGap, samples };
		});
		assert.ok(result.worker && result.peak > 0.01, 'Expected voiced PCM from the native Talker.');
		assert.equal(result.systemCalls, 0);
		console.log(
			'Matched',
			result.played,
			'native 48 kHz patches at Web Audio playback; peak',
			result.peak,
			'largest playback gap (s)',
			result.maxGap
		);
		if (capture) {
			const pcm = result.samples.flat();
			const bytes = Buffer.alloc(44 + pcm.length * 2);
			bytes.write('RIFF');
			bytes.writeUInt32LE(bytes.length - 8, 4);
			bytes.write('WAVEfmt ', 8);
			bytes.writeUInt32LE(16, 16);
			bytes.writeUInt16LE(1, 20);
			bytes.writeUInt16LE(1, 22);
			bytes.writeUInt32LE(48000, 24);
			bytes.writeUInt32LE(96000, 28);
			bytes.writeUInt16LE(2, 32);
			bytes.writeUInt16LE(16, 34);
			bytes.write('data', 36);
			bytes.writeUInt32LE(pcm.length * 2, 40);
			pcm.forEach((v, i) =>
				bytes.writeInt16LE(Math.round(Math.max(-1, Math.min(1, v)) * 32767), 44 + i * 2)
			);
			await writeFile(capture, bytes);
		}
	}
	clearInterval(timer);
	console.log(model, await reply.innerText());
	await page.getByRole('button', { name: 'End session', exact: true }).click();
	await page.getByRole('button', { name: 'Start session', exact: true }).waitFor();
} finally {
	await browser.close();
}
