<script lang="ts">
	const symbols = {
		wave: 'M2 12h3l2-7 3 14 3-16 3 18 2-9h4',
		mic: 'M9 11V6a3 3 0 0 1 6 0v5a3 3 0 0 1-6 0Zm-3 0a6 6 0 0 0 12 0m-6 6v4m-3 0h6',
		muted:
			'm3 3 18 18M10 4a3 3 0 0 1 5 2v4M9 9v2a3 3 0 0 0 4.7 2.5M6 11a6 6 0 0 0 10 4.5m2-4.5v1m-6 5v4m-3 0h6',
		sound: 'M3 9h4l5-4v14l-5-4H3Zm12-.5a5 5 0 0 1 0 7m2.5-9.5a8 8 0 0 1 0 12',
		silent: 'M3 9h4l5-4v14l-5-4H3Zm13.5.5 5 5m0-5-5 5',
		headphones:
			'M4 14v-2a8 8 0 0 1 16 0v2m-16 0a2 2 0 0 1 2-2h2v8H6a2 2 0 0 1-2-2Zm16 0a2 2 0 0 0-2-2h-2v8h2a2 2 0 0 0 2-2Z',
		options: 'M3 7h7m4 0h7M3 17h11m4 0h3M10 4v6m6 4v6',
		chevron: 'm7 10 5 5 5-5',
		external: 'M6 18 18 6M6 6h12v12',
		play: 'm8 5 11 7-11 7Z',
		pause: 'M8 5v14m8-14v14',
		stop: 'M6 6h12v12H6z',
		text: 'M3 5h18v12H9l-5 4v-4H3zM7 9h10M7 13h6',
		check: 'm5 12 4 4L19 6',
		close: 'm6 6 12 12M18 6 6 18',
		github:
			'M9 20c-3 1-3-1.5-4.5-2m11 4v-3.3c.2-1.1-.2-1.8-.7-2.3 2.5-.3 5.2-1.2 5.2-5.6a4.3 4.3 0 0 0-1.1-3c.1-.4.5-1.5-.1-3.1 0 0-1-.3-3.2 1.1a11.1 11.1 0 0 0-5.9 0C7.4 4.4 6.4 4.7 6.4 4.7c-.6 1.6-.2 2.7-.1 3.1a4.3 4.3 0 0 0-1.1 3c0 4.4 2.7 5.3 5.2 5.6-.4.4-.8 1-.8 1.9V22',
		download: 'M12 3v11m-5-5 5 5 5-5M4 15v5h16v-5',
		layers: 'm2 8 10-5 10 5-10 5Zm0 5 10 5 10-5m-20 5 10 5 10-5',
		book: 'M3 5c3-1 6-.6 9 1 3-1.6 6-2 9-1v13c-4-1-6-.4-9 1-3-1.4-6-2-9-1zM12 6v13',
		lock: 'M6 10h12v10H6zm3 0V7a3 3 0 0 1 6 0v3',
		clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Zm-9-5v5l3.5 2'
	};
	let { name, size = 18 }: { name: keyof typeof symbols; size?: number } = $props();
</script>

<svg
	width={size}
	height={size}
	viewBox="0 0 24 24"
	fill="none"
	stroke="currentColor"
	stroke-width="1.7"
	stroke-linecap="round"
	stroke-linejoin="round"
	aria-hidden="true"
>
	<path d={symbols[name]} />
</svg>
