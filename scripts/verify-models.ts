/** Verify published size manifests against the files actually stored at the pinned Hub revision. */
import assert from 'node:assert/strict';
import { release, talkerRelease, type Bundle } from '../src/lib/voice/files.ts';
import { models } from '../src/lib/voice/catalog.ts';
import { packedModelBase, pinnedExport } from '../src/lib/haru/sources.ts';
import haruFiles from '../src/lib/haru/model-files.json' with { type: 'json' };
import transport from '../src/lib/haru/packed-model.json' with { type: 'json' };

const repo = 'mohsenvand/AmphionLive-1.0-WebGPU';
assert.match(release, /^[a-f0-9]{40}$/, 'Deploy an immutable model revision.');

async function read<T>(url: string): Promise<T> {
	for (let attempt = 0; ; attempt++) {
		try {
			const response = await fetch(url, { signal: AbortSignal.timeout(30_000) });
			if (!response.ok) throw new Error(response.status + ' ' + url);
			return (await response.json()) as T;
		} catch (error) {
			if (attempt === 2) throw error;
			await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)));
		}
	}
}
async function check(folder: string, revision: string = release) {
	assert.match(revision, /^[a-f0-9]{40}$/);
	const [manifest, listing] = await Promise.all([
		read<Bundle>(`https://huggingface.co/${repo}/resolve/${revision}/${folder}/bundle.json`),
		read<{ path: string; size: number }[]>(
			`https://huggingface.co/api/models/${repo}/tree/${revision}/${folder}?limit=100`
		)
	]);
	const lengths = new Map(listing.map((file) => [file.path, file.size]));
	const expected = manifest.graphs.flatMap((graph) => [graph.name + '.onnx', graph.name + '.bin']);
	if (folder === 'talker') {
		const names = new Set(manifest.graphs.map((g) => g.name));
		for (const required of [
			'talker-llm-0',
			'talker-llm-24',
			'patch-encoder',
			'flow',
			'vocoder-front',
			'vocoder-5'
		])
			assert.ok(names.has(required), required);
		expected.push('tokenizer.json', 'project.bin', 'embeddings.bin');
	} else expected.push(...(folder === 'shared' ? ['mel.bin'] : ['tokens.json', 'embeddings.bin']));
	for (const name of expected)
		assert.ok(manifest.files[name] > 0, 'Missing manifest entry ' + name);
	for (const [name, size] of Object.entries(manifest.files))
		assert.equal(lengths.get(folder + '/' + name), size, folder + '/' + name);
	const bytes = Object.values(manifest.files).reduce((a, b) => a + b, 0);
	console.log(folder, expected.length, 'files verified');
	return bytes;
}
async function checkHaru(base: string, files: Record<string, number>) {
	const [repository, revision] = new URL(base).pathname.slice(1, -1).split('/resolve/');
	assert.match(revision, /^[a-f0-9]{40}$/);
	const url = `https://huggingface.co/api/models/${repository}/tree/${revision}?recursive=true&limit=100`;
	const listing = await read<{ path: string; size: number }[]>(url);
	const lengths = new Map(listing.map((file) => [file.path, file.size]));
	for (const [name, size] of Object.entries(files)) assert.equal(lengths.get(name), size, name);
	console.log('Haru', Object.keys(files).length, 'files verified');
}
await Promise.all([
	checkHaru(pinnedExport, haruFiles),
	checkHaru(
		packedModelBase,
		Object.fromEntries(Object.values(transport.files).map((f) => [f.file, f.bytes]))
	)
]);
assert.equal(
	models.find((model) => model.family === 'Haru')?.download,
	(transport.downloadBytes / 1e9).toFixed(2) + ' GB'
);
const sharedBytes = (await check('shared')) + (await check('talker', talkerRelease));
await Promise.all(
	models
		.filter((m) => m.family === 'AmphionLive')
		.map(async (model) => {
			const bytes = sharedBytes + (await check(model.size));
			assert.equal(model.download, (bytes / 1e9).toFixed(2) + ' GB');
		})
);
