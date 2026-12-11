import { AmphionModel } from './inference';
import type { Command, Reply } from './protocol';

let model: AmphionModel | undefined;
self.onmessage = async ({ data }: MessageEvent<Command>) => {
	try {
		if (data.kind === 'load') {
			model = await AmphionModel.load(data.size);
			self.postMessage({ kind: 'ready' } satisfies Reply);
		} else if (model) {
			await model.process(data.pcm);
			self.postMessage({ kind: 'processed' } satisfies Reply);
		}
	} catch (error) {
		self.postMessage({
			kind: 'error',
			message: error instanceof Error ? error.message : String(error)
		} satisfies Reply);
	}
};
