import { VoiceSession } from '../haru/session';
import { defaultSettings } from '../haru/settings';
import { AmphionSession } from './amphion-session';
import { initialSnapshot, models, type StudioSnapshot } from './catalog';
export { defaultModelId, initialSnapshot, models, type StudioSnapshot } from './catalog';

export class StudioSession {
	private current?: VoiceSession | AmphionSession;
	private snapshot = { ...initialSnapshot };
	private volume = 1;
	private generation = 0;

	constructor(private readonly change: (state: StudioSnapshot) => void) {}

	private update(patch: Partial<StudioSnapshot>) {
		this.snapshot = { ...this.snapshot, ...patch };
		this.change(this.snapshot);
	}

	async start(id: string) {
		this.dispose();
		const generation = this.generation;
		const model = models.find((m) => m.id === id);
		this.update({ ...initialSnapshot, muted: this.snapshot.muted });
		if (!model) {
			this.update({ phase: 'error', error: 'Choose a model to start a session.' });
			return;
		}
		if (model.family === 'Haru') {
			const session = new VoiceSession((s) => {
				if (this.generation !== generation) return;
				this.update({
					phase: s.phase,
					status: s.status,
					error: s.error,
					progress: s.progress,
					muted: s.muted,
					input: s.level,
					output: s.phase === 'live' ? Math.min(1, (s.trace?.outputRms ?? 0) * 6) : 0,
					text: this.snapshot.text + s.textDelta
				});
			});
			this.current = session;
			session.setVolume(this.volume);
			session.setMuted(this.snapshot.muted);
			await session.start(defaultSettings());
		} else {
			const session = new AmphionSession((patch) => {
				if (this.generation === generation) this.update(patch);
			});
			this.current = session;
			session.setVolume(this.volume);
			session.setMuted(this.snapshot.muted);
			await session.start(model.size);
		}
	}

	stop() {
		this.dispose();
		this.update({
			phase: 'idle',
			status: 'Session ended',
			error: null,
			progress: null,
			input: 0,
			output: 0
		});
	}
	setMuted(value: boolean) {
		this.update({ muted: value });
		this.current?.setMuted(value);
	}
	setVolume(value: number) {
		this.volume = Math.min(1, Math.max(0, value));
		this.current?.setVolume(this.volume);
	}
	dispose() {
		this.generation++;
		this.current?.dispose();
		this.current = undefined;
	}
}
