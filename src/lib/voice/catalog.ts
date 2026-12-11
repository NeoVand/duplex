export const defaultModelId = 'amphion-1.7b';

export const models = [
	{
		id: 'amphion-0.6b',
		name: 'AmphionLive',
		size: '0.6B',
		family: 'AmphionLive',
		detail: 'The smallest research checkpoint in the series.',
		download: 'About 1.4 GB'
	},
	{
		id: 'amphion-1.7b',
		name: 'AmphionLive',
		size: '1.7B',
		family: 'AmphionLive',
		detail: 'A compact model for live, interruptible conversation.',
		download: 'About 2.2 GB'
	},
	{
		id: 'amphion-4b',
		name: 'AmphionLive',
		size: '4B',
		family: 'AmphionLive',
		detail: 'A larger Qwen3 dialogue model for capable GPUs.',
		download: 'About 3.8 GB'
	},
	{
		id: 'amphion-9b',
		name: 'AmphionLive',
		size: '9B',
		family: 'AmphionLive',
		detail: 'The largest checkpoint, built on the MiMo 9B backbone.',
		download: 'About 7 GB'
	},
	{
		id: 'haru-4b',
		name: 'Haru',
		size: '4B',
		family: 'Haru',
		detail: 'A speech-to-speech model with its own audio decoder.',
		download: '6.03 GB'
	}
] as const;
export type StudioSnapshot = {
	phase: 'idle' | 'loading' | 'connecting' | 'live' | 'error';
	status: string;
	error: string | null;
	progress: number | null;
	input: number;
	output: number;
	text: string;
	muted: boolean;
};
export const initialSnapshot: StudioSnapshot = {
	phase: 'idle',
	status: 'Ready to start',
	error: null,
	progress: null,
	input: 0,
	output: 0,
	text: '',
	muted: false
};
