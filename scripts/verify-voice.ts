/** Exercise the deployed studio with a real browser, local GPU and a recorded microphone prompt. */
import { chromium } from 'playwright';
import { stat } from 'node:fs/promises';
import { resolve } from 'node:path';
import assert from 'node:assert/strict';

const [url, model, wav] = process.argv.slice(2);
assert.ok(url && model && wav, 'Usage: pnpm verify:voice <studio-url> <model-id> <microphone.wav>');
const recording = resolve(wav);
assert.ok((await stat(recording)).isFile(), 'Choose a WAV file with a spoken prompt.');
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
	clearInterval(timer);
	console.log(model, await reply.innerText());
	await page.getByRole('button', { name: 'End session', exact: true }).click();
	await page.getByRole('button', { name: 'Start session', exact: true }).waitFor();
} finally {
	await browser.close();
}
