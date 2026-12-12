import { DuplexAudio, microphoneError } from '../haru/audio';
import { rms } from '../haru/trace';
import type { StudioSnapshot } from './catalog';
import type { SpeechCommand, SpeechResult } from './speech.worker';
import type { Command, Reply } from './protocol';

export class AmphionSession {
	private audio?: DuplexAudio;
	private worker?: Worker;
	private queue: Float32Array<ArrayBuffer>[] = [];
	private processing = false;
	private muted = false;
	private volume = 1;
	private ended = false;
	private speaking = false;
	private generating = false;
	private pendingAudio: Float32Array<ArrayBuffer>[] = [];
	private lastPatch = 0;
	private patchMs = 160;
	private turnComplete = false;
	private speechBlocks = 0;
	private speechEpoch = 0;
	private speechWorker?: Worker;

	constructor(private readonly update: (state: Partial<StudioSnapshot>) => void) {}

	async start(size: string) {
		try {
			if (!navigator.gpu)
				throw new Error('Enable hardware acceleration in a WebGPU browser, then start again.');
			if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode)
				throw new Error('Use a browser with microphone and Web Audio support.');
			this.audio = new DuplexAudio(16000, 2560);
			this.audio.setMuted(this.muted);
			this.audio.setVolume(this.volume);
			this.update({ phase: 'loading', status: 'Checking WebGPU', progress: null });
			await this.audio.activate();
			if (this.ended) return;
			this.worker = new Worker(new URL('./amphion.worker.ts', import.meta.url), { type: 'module' });
			this.worker.onmessage = (e: MessageEvent<Reply>) => this.receive(e.data);
			this.worker.onerror = (e) =>
				this.fail(e.message || 'The browser stopped the model worker. Try a smaller checkpoint.');
			this.worker.postMessage({ kind: 'load', size } satisfies Command);
		} catch (error) {
			this.fail(error instanceof Error ? error.message : String(error));
		}
	}

	private async listen() {
		this.update({ phase: 'connecting', status: 'Waiting for microphone access', progress: null });
		try {
			await this.audio?.listen(
				(pcm) => {
					const energy = rms(pcm);
					// Talker playback can outlast token generation. Let the user cut
					// off buffered playback after the model has finished its turn.
					this.speechBlocks = this.turnComplete && energy >= 0.02 ? this.speechBlocks + 1 : 0;
					if (this.speechBlocks === 2) this.cancelSpeech();
					// Bound latency on GPUs that fall behind. Prefer evicting old silence.
					if (this.queue.length >= 20) {
						const quiet = this.queue.findIndex((block) => rms(block) < 0.006);
						this.queue.splice(Math.max(0, quiet), 1);
					}
					this.queue.push(pcm);
					this.update({
						input: this.muted ? 0 : Math.min(1, energy * 7),
						status:
							this.queue.length > 9
								? 'GPU is catching up'
								: this.speaking
									? 'Speaking'
									: this.generating && this.volume
										? 'Generating speech'
										: 'Listening'
					});
					this.drain();
				},
				(message) => this.fail(message)
			);
			if (!this.ended) this.update({ phase: 'live', status: 'Listening' });
		} catch (error) {
			this.fail(microphoneError(error));
		}
	}
	private drain() {
		if (this.processing || !this.worker) return;
		const pcm = this.queue.shift();
		if (pcm) {
			this.processing = true;
			this.worker.postMessage({ kind: 'audio', pcm } satisfies Command, [pcm.buffer]);
		}
	}
	private receive(reply: Reply) {
		if (this.ended) return;
		switch (reply.kind) {
			case 'progress':
				this.update({ status: reply.status, progress: reply.progress });
				break;
			case 'ready':
				this.prepareTalker();
				break;
			case 'processed':
				this.processing = false;
				this.drain();
				break;
			case 'error':
				this.fail(reply.message);
				break;
			case 'ended':
				this.dispose();
				this.update({ phase: 'idle', status: 'Session complete', input: 0, output: 0 });
				break;
			case 'interrupt':
				this.cancelSpeech();
				break;
			case 'turn-start':
				this.cancelSpeech();
				this.generating = true;
				this.turnComplete = false;
				this.speechWorker?.postMessage({
					kind: 'start',
					epoch: this.speechEpoch
				} satisfies SpeechCommand);
				break;
			case 'turn-end':
				this.speechWorker?.postMessage({
					kind: 'finish',
					epoch: this.speechEpoch
				} satisfies SpeechCommand);
				this.turnComplete = true;
				break;
			case 'text':
				this.turnComplete = false;
				this.update({ text: reply.text });
				this.speechWorker?.postMessage({
					kind: 'append',
					epoch: this.speechEpoch,
					text: reply.delta
				} satisfies SpeechCommand);
				break;
		}
	}
	private prepareTalker() {
		const worker = new Worker(new URL('./speech.worker.ts', import.meta.url), { type: 'module' });
		this.speechWorker = worker;
		worker.onerror = (e) => this.fail(e.message || 'The AmphionLive Talker stopped.');
		worker.onmessage = ({ data }: MessageEvent<SpeechResult>) => {
			if (this.ended) return;
			switch (data.kind) {
				case 'error':
					this.fail('AmphionLive Talker: ' + data.message);
					break;
				case 'progress':
					this.update({ status: data.status, progress: data.progress });
					break;
				case 'ready':
					void this.listen();
					break;
				case 'audio': {
					if (data.epoch !== this.speechEpoch || !this.volume) return;
					const now = performance.now();
					if (this.lastPatch) this.patchMs = 0.65 * this.patchMs + 0.35 * (now - this.lastPatch);
					this.lastPatch = now;
					this.pendingAudio.push(data.pcm);
					// Build enough lead to play coherent speech on GPUs that generate
					// patches slower than their 160 ms playback duration.
					const lead = Math.max(
						4,
						Math.min(
							48,
							Math.ceil(data.remaining * Math.max(0, (1.25 * this.patchMs) / 160 - 1)) + 3
						)
					);
					if (this.speaking || this.pendingAudio.length >= lead) this.playPending(data.epoch);
					break;
				}
				case 'complete':
					if (data.epoch === this.speechEpoch) {
						this.generating = false;
						this.playPending(data.epoch);
					}
					break;
			}
		};
		worker.postMessage({ kind: 'load' } satisfies SpeechCommand);
	}
	private playPending(epoch: number) {
		const blocks = this.pendingAudio.splice(0);
		for (const block of blocks) {
			const level = rms(block);
			if (!Number.isFinite(level)) {
				this.fail('The AmphionLive Talker returned invalid audio.');
				return;
			}
			if (level > 0.001) {
				this.speaking = true;
				this.update({ status: 'Speaking', output: Math.min(1, level * 8) });
			}
			this.audio?.playClip(block, 48000, () => {
				if (!this.ended && epoch === this.speechEpoch) {
					this.speaking = false;
					this.update({ output: 0 });
				}
			});
		}
	}
	private cancelSpeech() {
		this.generating = false;
		this.pendingAudio = [];
		this.lastPatch = 0;
		this.speechEpoch++;
		this.speechWorker?.postMessage({
			kind: 'cancel',
			epoch: this.speechEpoch
		} satisfies SpeechCommand);
		this.audio?.cancelClips();
		this.speaking = false;
		this.update({ output: 0 });
	}
	setMuted(value: boolean) {
		this.muted = value;
		this.audio?.setMuted(value);
		if (value) this.queue = [];
	}
	setVolume(value: number) {
		this.volume = value;
		this.audio?.setVolume(value);
		if (!value) {
			this.pendingAudio = [];
			this.audio?.cancelClips();
			this.speaking = false;
			this.update({ output: 0 });
		}
	}
	private fail(message: string) {
		if (this.ended) return;
		this.dispose();
		this.update({
			phase: 'error',
			status: 'Session unavailable',
			error: message,
			input: 0,
			output: 0,
			progress: null
		});
	}
	dispose() {
		this.ended = true;
		this.worker?.terminate();
		this.worker = undefined;
		this.speechWorker?.terminate();
		this.speechWorker = undefined;
		this.queue = [];
		this.audio?.close();
		this.cancelSpeech();
	}
}
