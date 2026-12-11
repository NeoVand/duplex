import { expect, test } from '@playwright/test';

const studioUrl = process.env.DUPLEX_TEST_URL ?? 'http://localhost:4173/';

test('the library and session picker select the same checkpoint', async ({ page }) => {
	await page.goto(studioUrl);
	const picker = page.getByLabel('Voice model');
	const allNames = await picker.locator('option').allTextContents();
	expect(allNames).toHaveLength(5);
	expect(allNames.filter((name) => name.includes('Amphion'))).toHaveLength(4);
	const trigger = page.getByRole('button', { name: 'Models', exact: true });
	await expect(trigger).toBeEnabled();
	await trigger.focus();
	await page.keyboard.press('Enter');
	const library = page.getByRole('dialog', { name: 'Model library' });
	await expect(library).toBeVisible();
	await page.keyboard.press('Escape');
	await expect(trigger).toBeFocused();
	await page.keyboard.press('Enter');
	await library.getByRole('button', { name: /9B/i }).focus();
	await page.keyboard.press('Enter');
	await expect(library).not.toBeVisible();
	await expect(picker.locator('option:checked')).toHaveText(/9B/i);
	await picker.selectOption({ label: allNames.find((name) => name.includes('Haru'))! });
	await expect(picker.locator('option:checked')).toHaveText(/Haru/);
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
	await picker.selectOption({
		label: (await picker.locator('option').allTextContents()).find((name) => name.includes('Haru'))!
	});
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
	await expect(page.getByText('Transcript only', { exact: true })).toBeVisible();
	await expect(page.getByText('Install a system voice for spoken replies.')).toBeVisible();
	await picker.selectOption({
		label: (await picker.locator('option').allTextContents()).find((name) => name.includes('Haru'))!
	});
	await expect(page.getByText('Model audio', { exact: true })).toBeVisible();
	await expect(page.getByText('Install a system voice for spoken replies.')).not.toBeVisible();
});
