import { expect, test } from '@playwright/test';
import { defaultModelId, models } from '../lib/voice/catalog';

const haru = models.find((model) => model.family === 'Haru')!;
const alternate = models.find(
	(model) => model.family === 'AmphionLive' && model.id !== defaultModelId
)!;
const studioUrl = process.env.DUPLEX_TEST_URL ?? 'http://localhost:4173/';

test('the library and session picker select the same checkpoint', async ({ page }) => {
	await page.goto(studioUrl);
	const picker = page.getByLabel('Voice model');
	await expect(picker).toHaveValue(defaultModelId);
	const ids = await picker
		.locator('option')
		.evaluateAll((options) => options.map((node) => (node as HTMLOptionElement).value));
	expect(ids).toEqual(models.map(({ id }) => id));
	const trigger = page.getByRole('button', { name: 'Models', exact: true });
	await expect(trigger).toBeEnabled();
	await trigger.focus();
	await page.keyboard.press('Enter');
	const library = page.getByRole('dialog', { name: 'Model library' });
	await expect(library).toBeVisible();
	await page.keyboard.press('Escape');
	await expect(trigger).toBeFocused();
	await page.keyboard.press('Enter');
	await library.locator('button[value="' + alternate.id + '"]').focus();
	await page.keyboard.press('Enter');
	await expect(library).not.toBeVisible();
	await expect(picker).toHaveValue(alternate.id);
	await picker.selectOption(haru.id);
	await expect(picker).toHaveValue(haru.id);
});

test('the recorded Haru sample plays without model setup or microphone access', async ({
	page
}) => {
	await page.goto(studioUrl);
	await page.getByLabel('Voice model').selectOption(haru.id);
	await page.getByRole('button', { name: 'Play Haru sample' }).click();
	await expect(page.getByText('Sample playback')).toBeVisible();
	await expect
		.poll(() => page.locator('audio').evaluate((player: HTMLAudioElement) => player.currentTime))
		.toBeGreaterThan(0);
	await page.getByRole('button', { name: 'Mute output', exact: true }).click();
	await expect
		.poll(() => page.locator('audio').evaluate((player: HTMLAudioElement) => player.muted))
		.toBe(true);
	await page.getByRole('button', { name: 'Pause Haru sample' }).click();
	await expect(page.getByText('Standby', { exact: true })).toBeVisible();
	await expect(page.getByRole('button', { name: 'Start session' })).toBeEnabled();
});

test('switching checkpoints stops playback and loads the matching recording', async ({ page }) => {
	await page.goto(studioUrl);
	const picker = page.getByLabel('Voice model');
	const seen = new Set<string>();
	const audio = page.locator('audio');
	const transcript = page.getByRole('region', { name: 'Transcript' });
	for (const model of models.filter((entry) => entry.family === 'AmphionLive')) {
		await picker.selectOption(model.id);
		const card = page.getByRole('region', { name: model.name + ' ' + model.size + ' sample' });
		await expect(card).toBeVisible();
		await expect(card).toContainText('What color is the sky on a clear day?');
		await expect(card).toContainText('Supertonic voice');
		const source = await audio.evaluate((element: HTMLAudioElement) => element.src);
		expect(source).toMatch(/\.mp3$/);
		expect(seen.has(source)).toBe(false);
		seen.add(source);
		await expect(page.getByText('Standby', { exact: true })).toBeVisible();
		await card.getByRole('button', { name: /^Play / }).click();
		await expect(transcript).toContainText(model.name + ' ' + model.size + ' recording');
		await expect(transcript.locator('.transcript-content p')).toHaveText(/\S/);
		await expect
			.poll(() => audio.evaluate((element: HTMLAudioElement) => element.currentTime))
			.toBeGreaterThan(0);
		const seconds = Math.round(
			await audio.evaluate((element: HTMLAudioElement) => element.duration)
		);
		const duration = [Math.floor(seconds / 60), seconds % 60]
			.map((n) => String(n).padStart(2, '0'))
			.join(':');
		await expect(card).toContainText(duration);
		await expect(card.getByRole('button', { name: /^Pause / })).toBeVisible();
	}
	await picker.selectOption(haru.id);
	await expect(page.getByRole('button', { name: 'Play Haru sample' })).toBeVisible();
	await expect
		.poll(() => page.locator('audio').evaluate((element: HTMLAudioElement) => element.paused))
		.toBe(true);
});

test('a missing GPU leaves the controls usable on a phone', async ({ page }) => {
	await page.setViewportSize({ width: 375, height: 812 });
	await page.addInitScript(() =>
		Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true })
	);
	await page.goto(studioUrl);
	const picker = page.getByLabel('Voice model');
	await picker.selectOption(haru.id);
	await page.getByRole('button', { name: 'Start session' }).click();
	await expect(page.getByRole('alert')).toContainText(/WebGPU|GPU/i);
	await expect(picker).toBeEnabled();
	await expect(page.getByRole('button', { name: 'Try again' })).toBeEnabled();
	expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
});

test('speech output reflects the selected model and installed voices', async ({ page }) => {
	await page.addInitScript(() => {
		const synth = new EventTarget();
		Object.assign(synth, { getVoices: () => [], cancel() {} });
		Object.defineProperty(window, 'speechSynthesis', { value: synth, configurable: true });
	});
	await page.goto(studioUrl);
	const picker = page.getByLabel('Voice model');
	await expect(picker).toBeEnabled();
	await expect(page.getByText('Supertonic (English)', { exact: true })).toBeVisible();
	await expect(page.getByText(/263 MB extra/)).toBeVisible();
	await page.evaluate(() => {
		Object.assign(window.speechSynthesis, {
			getVoices: () => [{ localService: true, lang: 'en-US' }]
		});
		window.speechSynthesis.dispatchEvent(new Event('voiceschanged'));
	});
	await expect(page.getByText('Device voice', { exact: true })).toBeVisible();
	await expect(page.getByText(/263 MB extra/)).not.toBeVisible();
	await picker.selectOption(haru.id);
	await expect(page.getByText('Model audio', { exact: true })).toBeVisible();
	await expect(page.getByText(/263 MB extra/)).not.toBeVisible();
});
