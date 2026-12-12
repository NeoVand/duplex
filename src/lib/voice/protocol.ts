export type Command =
	{ kind: 'load'; size: string } | { kind: 'audio'; pcm: Float32Array<ArrayBuffer> };
export type Reply =
	| { kind: 'progress'; status: string; progress: number | null }
	| { kind: 'ready' | 'processed' | 'interrupt' | 'turn-start' | 'turn-end' | 'ended' }
	| { kind: 'text'; text: string; delta: string }
	| { kind: 'error'; message: string };
