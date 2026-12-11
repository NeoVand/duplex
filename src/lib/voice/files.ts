/** Downloads are public anonymous GETs. Every committed file belongs to one immutable export. */
export const release = 'main';
const hub = 'https://huggingface.co/mohsenvand/AmphionLive-1.0-WebGPU/resolve/';
export interface GraphSpec {
	name: string;
	states: Record<string, (string | number)[]>;
}
export interface Bundle {
	graphs: GraphSpec[];
	files: Record<string, number>;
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
export interface Files {
	bundle: Bundle;
	files: Map<string, Blob>;
}

export async function loadFiles(
	folder: string,
	report: (fraction: number) => void
): Promise<Files> {
	const base = (import.meta.env.VITE_DUPLEX_MODEL_ROOT || hub + release + '/') + folder + '/';
	const response = await fetch(base + 'bundle.json', { credentials: 'omit' });
	if (!response.ok)
		throw new Error(
			'Could not fetch the ' + folder + ' model manifest. Check your connection and retry.'
		);
	const bundle = (await response.json()) as Bundle;
	const entries = Object.entries(bundle.files);
	const total = entries.reduce((sum, [, n]) => sum + n, 0);
	const files = new Map<string, Blob>();
	let dir: FileSystemDirectoryHandle | undefined;
	try {
		const root = await navigator.storage.getDirectory();
		dir = await root.getDirectoryHandle('duplex-' + release + '-' + folder, { create: true });
	} catch {
		/* Private browsing may have only memory storage. */
	}
	let received = 0;
	const collect = async () => {
		const missing: [string, number][] = [];
		for (const [key, size] of entries) {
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
	try {
		if (navigator.locks && dir) await navigator.locks.request('duplex-' + base, collect);
		else await collect();
	} catch (e) {
		if (e instanceof DOMException && e.name === 'QuotaExceededError')
			throw new Error(
				'There is too little free browser storage. Free space or choose a smaller model.',
				{ cause: e }
			);
		throw e;
	}
	return { bundle, files };
}
