import { DotsTalker } from './talker/model';

export type SpeechCommand =
	| { kind: 'load' }
	| { kind: 'start' | 'finish' | 'cancel'; epoch: number }
	| { kind: 'append'; epoch: number; text: string };
export type SpeechResult =
	| { kind: 'progress'; status: string; progress: number | null }
	| { kind: 'ready' }
	| { kind: 'audio'; epoch: number; pcm: Float32Array<ArrayBuffer>; rate: 48000; remaining: number }
	| { kind: 'complete'; epoch: number }
	| { kind: 'error'; message: string };
interface Turn {
	epoch: number;
	text: string;
	finished: boolean;
	position: number;
	endPushed: boolean;
	initialized: boolean;
}
let talker: DotsTalker | undefined;
let current: Turn | undefined;
let busy = false;
function send(data: SpeechResult) {
	self.postMessage(data, { transfer: data.kind === 'audio' ? [data.pcm.buffer] : [] });
}
function fail(error: unknown) {
	current = undefined;
	send({ kind: 'error', message: error instanceof Error ? error.message : String(error) });
}
async function pump() {
	if (!talker || busy) return;
	busy = true;
	try {
		while (current) {
			const turn: Turn = current;
			if (!turn.initialized) {
				talker.reset();
				turn.initialized = true;
			}
			// A trailing word may be split differently once the next Thinker token arrives.
			const stable = turn.finished
				? turn.text
				: turn.text.replace(/[\p{Script=Latin}\p{N}'’-]+$/u, '').trimEnd();
			const ids = talker.tokenize(stable);
			let token: number | null = null;
			if (turn.position < ids.length) token = ids[turn.position++];
			else if (!turn.finished) break;
			else if (!turn.endPushed) {
				token = talker.endToken;
				turn.endPushed = true;
			}
			const { pcm, done } = await talker.step(token, turn.endPushed);
			if (current !== turn) continue;
			if (pcm.length)
				send({
					kind: 'audio',
					epoch: turn.epoch,
					pcm,
					rate: 48000,
					remaining: turn.finished
						? Math.max(0, ids.length - turn.position) + 8
						: Math.max(24, ids.length - turn.position + 16)
				});
			if (done) {
				send({ kind: 'complete', epoch: turn.epoch });
				current = undefined;
			}
		}
	} catch (error) {
		fail(error);
	} finally {
		if (!current) talker.reset();
		busy = false;
	}
}
self.onmessage = async ({ data }: MessageEvent<SpeechCommand>) => {
	try {
		if (data.kind === 'load') {
			talker = await DotsTalker.load((status, progress) =>
				send({ kind: 'progress', status, progress })
			);
			send({ kind: 'ready' });
		} else if (data.kind === 'cancel') {
			current = undefined;
		} else if (data.kind === 'start') {
			current = {
				epoch: data.epoch,
				text: '',
				finished: false,
				position: 0,
				endPushed: false,
				initialized: false
			};
		} else if (current?.epoch === data.epoch) {
			if (data.kind === 'append') current.text += data.text;
			if (data.kind === 'finish') current.finished = true;
			void pump();
		}
	} catch (error) {
		fail(error);
	}
};
