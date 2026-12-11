import { DuplexAudio, microphoneError } from '../haru/audio';
import { rms } from '../haru/trace';
import type { StudioSnapshot } from './catalog';
import type { SpeechResult } from './speech.worker';
import type { Command, Reply } from './protocol';

export class AmphionSession {
	private audio?: DuplexAudio;
	private worker?: Worker;
	private queue: Float32Array<ArrayBuffer>[] = [];
	private processing = false;
	private muted = false;
	private volume = 1;
	private ended = false;
	private voice?: SpeechSynthesisVoice;
	private speaking = false;
	private turnComplete = false;
	private speechBlocks = 0;
	private speechEpoch = 0;
	private speechWorker?: Worker;
	private phrases: string[] = [];
	private rendering = false;
	private voiceStatus = '';
	private voiceFailed = false;

	constructor(private readonly update: (state: Partial<StudioSnapshot>) => void) {}

	async start(size: string) {
		try {
			if (!navigator.gpu)
				throw new Error('Enable hardware acceleration in a WebGPU browser, then start again.');
			if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode)
				throw new Error('Use a browser with microphone and Web Audio support.');
			if ('speechSynthesis' in window) window.speechSynthesis.getVoices();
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
					// Device speech can outlast token generation. Let the user cut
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
									: this.voiceStatus || 'Listening'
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
				void this.listen();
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
			case 'turn-end':
				this.turnComplete = true;
				break;
			case 'text':
				this.turnComplete = false;
				this.update({ text: reply.text });
				if (reply.spoken) this.speak(reply.spoken);
				break;
		}
	}
	private speak(text: string) {
		if (!this.volume) return;
		const synth = window.speechSynthesis;
		const voices = synth?.getVoices().filter((v) => v.localService) ?? [];
		this.voice ??=
			voices.find((v) => v.lang.startsWith('en') && v.default) ??
			voices.find((v) => v.lang.startsWith('en')) ??
			voices[0];
		if (!this.voice) {
			if (this.voiceFailed) return;
			this.phrases.push(text);
			this.renderPhrase();
			return;
		}
		const utterance = new SpeechSynthesisUtterance(text);
		const epoch = this.speechEpoch;
		utterance.voice = this.voice;
		utterance.volume = this.volume;
		utterance.onstart = () => {
			if (!this.ended && epoch === this.speechEpoch) {
				this.speaking = true;
				this.update({ output: 0.55, status: 'Speaking' });
			}
		};
		utterance.onend = utterance.onerror = () => {
			if (!this.ended && epoch === this.speechEpoch) {
				this.speaking = false;
				this.update({ output: 0 });
			}
		};
		synth.speak(utterance);
	}
	private renderPhrase() {
		if (this.rendering || this.voiceFailed || this.ended || !this.phrases.length) return;
		if (!this.speechWorker) {
			this.voiceStatus = 'Loading the local English voice';
			this.speechWorker = new Worker(new URL('./speech.worker.ts', import.meta.url), {
				type: 'module'
			});
			this.speechWorker.onerror = () => this.speechFailure();
			this.speechWorker.onmessage = ({ data }: MessageEvent<SpeechResult>) => {
				this.rendering = false;
				if ('error' in data) {
					this.speechFailure();
					return;
				}
				if (!this.ended && data.epoch === this.speechEpoch && this.volume) {
					this.voiceStatus = '';
					this.speaking = true;
					this.update({ status: 'Speaking', output: 0.55 });
					this.audio?.playClip(data.pcm, data.rate, () => {
						if (!this.ended && data.epoch === this.speechEpoch) {
							this.speaking = false;
							this.update({ output: 0 });
						}
					});
				}
				this.renderPhrase();
			};
		}
		this.rendering = true;
		this.speechWorker.postMessage({ text: this.phrases.shift(), epoch: this.speechEpoch });
	}
	private speechFailure() {
		this.voiceFailed = true;
		this.phrases = [];
		this.voiceStatus = 'Voice unavailable. Read the transcript or reconnect to retry.';
		this.update({ status: this.voiceStatus });
	}
	private cancelSpeech() {
		this.speechEpoch++;
		this.phrases = [];
		this.audio?.cancelClips();
		this.speaking = false;
		window.speechSynthesis?.cancel();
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
		if (!value) this.cancelSpeech();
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
