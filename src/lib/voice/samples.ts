import recordings from './samples.json';
export interface VoiceSample {
	file: string;
	duration: number;
	levels: number[];
	transcript: string;
}
export const samples: Record<string, VoiceSample> = recordings;
