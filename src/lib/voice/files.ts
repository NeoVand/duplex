/** Downloads are public anonymous GETs. Every committed file belongs to one immutable export. */
export const release = 'a7bda9853b84a1e97147f8910c28f9e7e37f332c';
export const talkerRelease = '99b9a5d73ae3dca916d53240f09659791c83c463';
const hub = 'https://huggingface.co/mohsenvand/AmphionLive-1.0-WebGPU/resolve/';
export interface GraphSpec {
	name: string;
	states: Record<string, (string | number)[]>;
}
export interface Manifest {
	graphs: GraphSpec[];
	files: Record<string, number>;
}
export interface Bundle extends Manifest {
	dim: number;
	ropeDim: number;
	theta: number;
	prompt: number[];
	header: number[];
	pad: number;
	end: number;
	tool: number;
	preset: {
		yield_readout: string;
		yield_threshold: number;
		yield_window: number;
		min_user_speech_frames: number;
		start_pad_bias: number;
		bias_window: number[];
	};
}
export interface Files<B extends Manifest = Bundle> {
	bundle: B;
	files: Map<string, Blob>;
}

export async function loadFiles<B extends Manifest = Bundle>(
	folder: string,
	report: (fraction: number) => void,
	revision: string = release
): Promise<Files<B>> {
	const base = (import.meta.env.VITE_DUPLEX_MODEL_ROOT || hub + revision + '/') + folder + '/';
	const response = await fetch(base + 'bundle.json', { credentials: 'omit' });
	if (!response.ok)
		throw new Error(
			'Could not fetch the ' + folder + ' model manifest. Check your connection and retry.'
		);
	const bundle = (await response.json()) as B;
	const entries = Object.entries(bundle.files);
	const total = entries.reduce((sum, [, n]) => sum + n, 0);
	const files = new Map<string, Blob>();
	let dir: FileSystemDirectoryHandle | undefined;
	try {
		const root = await navigator.storage.getDirectory();
		dir = await root.getDirectoryHandle('duplex-' + revision + '-' + folder, { create: true });
	} catch {
		/* Private browsing may have only memory storage. */
	}
	const collect = async () => {
		let received = 0;
		const missing: [string, number][] = [];
		for (const [key, size] of entries) {
			if (files.has(key)) {
				received += size;
				continue;
			}
			try {
				const file = await (await dir?.getFileHandle(key))?.getFile();
				if (file?.size === size) {
					files.set(key, file);
					received += size;
					continue;
				}
			} catch {
				/* The first download creates this entry. */
			}
			missing.push([key, size]);
		}
		if (dir && missing.length) {
			const estimate = await navigator.storage.estimate().catch((): StorageEstimate => ({}));
			if (
				estimate.quota !== undefined &&
				estimate.usage !== undefined &&
				estimate.quota - estimate.usage < total - received
			)
				dir = undefined;
		}
		report(received / total);
		let index = 0;
		const controller = new AbortController();
		async function download() {
			while (index < missing.length && !controller.signal.aborted) {
				const [name, size] = missing[index++];
				const result = await fetch(base + name, { credentials: 'omit', signal: controller.signal });
				if (!result.ok || !result.body)
					throw new Error('Download failed for ' + name + '. Start again to resume.');
				let length = 0;
				let lastUpdate = performance.now();
				const body = result.body.pipeThrough(
					new TransformStream<Uint8Array, Uint8Array>({
						transform(chunk, sink) {
							length += chunk.byteLength;
							received += chunk.byteLength;
							if (length > size) throw new Error('Unexpected model file size for ' + name);
							if (performance.now() - lastUpdate > 120) {
								report(received / total);
								lastUpdate = performance.now();
							}
							sink.enqueue(chunk);
						},
						flush() {
							if (length !== size)
								throw new Error('Incomplete ' + name + '. Start again to resume.');
						}
					})
				);
				if (dir) {
					const file = await dir.getFileHandle(name, { create: true });
					await body.pipeTo(await file.createWritable());
					files.set(name, await file.getFile());
				} else files.set(name, await new Response(body).blob());
			}
		}
		await Promise.all(
			Array.from({ length: 2 }, async () => {
				try {
					await download();
				} catch (error) {
					controller.abort(error);
				}
			})
		);
		controller.signal.throwIfAborted();
		report(1);
	};
	const prepare = async () => {
		try {
			await collect();
		} catch (error) {
			if (!dir || !(error instanceof DOMException) || error.name !== 'QuotaExceededError')
				throw error;
			// Some private windows report the regular profile's quota. Keep
			// completed files and stage the remainder as temporary browser blobs.
			dir = undefined;
			await collect();
		}
	};
	if (navigator.locks && dir) await navigator.locks.request('duplex-' + base, prepare);
	else await prepare();
	return { bundle, files };
}
