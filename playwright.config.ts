import { defineConfig } from '@playwright/test';

export default defineConfig({
	webServer: process.env.DUPLEX_TEST_URL
		? undefined
		: { command: 'pnpm build && pnpm preview', port: 4173 },
	testMatch: '**/*.e2e.{ts,js}'
});
