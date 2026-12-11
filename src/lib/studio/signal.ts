type Signal = { input: number; output: number; active: boolean };

/** Draw two families of phase-shifted traces. Each live channel modulates its own envelope. */
export function drawSignal(canvas: HTMLCanvasElement, read: () => Signal) {
	const context = canvas.getContext('2d');
	if (!context) return;
	const ctx = context;
	const reduced = matchMedia('(prefers-reduced-motion: reduce)');
	let width = 0,
		height = 0,
		frame = 0,
		phase = 0,
		previous = '',
		last = 0;
	let wake: ReturnType<typeof setTimeout>;
	const ink = [
		[111, 221, 252],
		[255, 157, 148]
	];
	const bodies = [0.425, 0.615];

	function render(time: number) {
		if (!width || !height) return;
		const { input, output, active } = read();
		const move = active && !reduced.matches && !document.hidden;
		const next = [width, height, input, output, active].join('/');
		if (move || next !== previous) {
			if (move) phase += Math.min((time - last) / 1000, 0.04) * 0.8;
			previous = next;
			ctx.clearRect(0, 0, width, height);
			const count = width < 500 ? 34 : 45;
			const points = Math.max(116, Math.ceil(width / 3));
			const amplitude = Math.min(height * 0.41, width * 0.17);
			for (let channel = 0; channel < 2; channel++) {
				const [red, green, blue] = ink[channel];
				const activity = Math.min(1, Math.max(0, channel ? output : input));
				const center = bodies[channel] + 0.015 * Math.sin(phase);
				const side = channel ? -1 : 1;
				for (let n = 0; n < count; n++) {
					const strand = n / (count - 1);
					const tilt = strand - 0.5;
					ctx.beginPath();
					ctx.lineWidth = n % 7 === 0 ? 0.95 : 0.65;
					ctx.strokeStyle = `rgba(${red},${green},${blue},${0.47 + 0.44 * strand})`;
					for (let i = 0; i <= points; i++) {
						const u = i / points;
						const local = u - center;
						const envelope =
							Math.exp((-local * local) / 0.058) * Math.pow(Math.sin(u * Math.PI), 0.7);
						const rotation = u * 13.1 - strand * 2.9 + phase + channel * 1.5;
						const ripple =
							Math.sin(rotation) * 0.9 + 0.18 * Math.sin(u * 25 + strand * 1.45 - phase);
						const y =
							height * (0.53 + side * 0.014) -
							amplitude *
								side *
								envelope *
								(ripple + tilt * 0.95) *
								(active ? 0.015 + Math.sqrt(activity) : 0.83);
						if (i) ctx.lineTo(u * width, y);
						else ctx.moveTo(0, y);
					}
					ctx.stroke();
				}
			}
		}
		last = time;
		// Standby and reduced-motion views only repaint when their values change.
		if (move) frame = requestAnimationFrame(render);
		else
			wake = setTimeout(() => {
				frame = requestAnimationFrame(render);
			}, 200);
	}
	function resize() {
		cancelAnimationFrame(frame);
		clearTimeout(wake);
		const bounds = canvas.getBoundingClientRect();
		width = bounds.width;
		height = bounds.height;
		const scale = Math.min(window.devicePixelRatio || 1, 2);
		canvas.width = Math.round(width * scale);
		canvas.height = Math.round(height * scale);
		ctx.setTransform(scale, 0, 0, scale, 0, 0);
		previous = '';
		render(performance.now());
	}
	const observer = new ResizeObserver(resize);
	observer.observe(canvas);
	resize();
	return () => {
		cancelAnimationFrame(frame);
		clearTimeout(wake);
		observer.disconnect();
	};
}
