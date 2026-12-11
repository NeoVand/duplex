<script lang="ts">
	import { untrack } from 'svelte';
	import { drawSignal } from './signal';
	let {
		input = 0,
		output = 0,
		active = false
	}: {
		input?: number;
		output?: number;
		active?: boolean;
	} = $props();

	function mount(canvas: HTMLCanvasElement) {
		// Read each prop when drawing so audio updates don't recreate the canvas.
		return untrack(() => drawSignal(canvas, () => ({ input, output, active })));
	}
</script>

<canvas aria-hidden="true" {@attach mount}></canvas>
