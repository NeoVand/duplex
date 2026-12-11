import { afterEach, expect, it, vi } from 'vitest';
import { loadFiles } from './files';

afterEach(() => vi.unstubAllGlobals());

it('keeps completed shards and finishes in temporary storage when a cache write runs out of quota', async () => {
	const cached = new Blob(['ok']);
	const dir = {
		getFileHandle: (name: string) =>
			Promise.resolve({
				getFile: () => Promise.resolve(name === 'old.bin' ? cached : new Blob()),
				createWritable: () =>
					Promise.resolve(
						new WritableStream({
							write() {
								throw new DOMException('Storage full', 'QuotaExceededError');
							}
						})
					)
			})
	};
	vi.stubGlobal('navigator', {
		storage: {
			getDirectory: () => Promise.resolve({ getDirectoryHandle: () => Promise.resolve(dir) }),
			estimate: () => Promise.resolve({ quota: 1024, usage: 0 })
		}
	});
	const requests: string[] = [];
	vi.stubGlobal('fetch', (url: string) => {
		requests.push(url.split('/').pop()!);
		return Promise.resolve(
			url.endsWith('.json')
				? Response.json({ files: { 'old.bin': 2, 'new.bin': 3 } })
				: new Response('new')
		);
	});
	const progress: number[] = [];
	const result = await loadFiles('test', (p) => progress.push(p));
	expect(result.files.get('old.bin')).toBe(cached);
	expect(await result.files.get('new.bin')?.text()).toBe('new');
	expect(requests).toEqual(['bundle.json', 'new.bin', 'new.bin']);
	expect(progress.at(-1)).toBe(1);
});
