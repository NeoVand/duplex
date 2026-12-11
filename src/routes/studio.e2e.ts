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
