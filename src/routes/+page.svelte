<script lang="ts">
	import { onMount } from 'svelte';
	import { asset, resolve } from '$app/paths';
	import {
		defaultModelId,
		initialSnapshot,
		models,
		StudioSession,
		type StudioSnapshot
	} from '#lib/voice/studio.ts';
	import Signal from '#lib/studio/Signal.svelte';
	import Icon from '#lib/studio/Icon.svelte';
	import { samples } from '#lib/voice/samples.ts';
	import type { AssetPath } from '$app/types';
	import mark from '#lib/assets/favicon.svg';

	const repository = 'https://github.com/NeoVand/duplex';
	const paper = 'https://huggingface.co/papers/2612.13684';
	const prompt = 'What color is the sky on a clear day?';
	let selected = $state<string>(defaultModelId);
	let ready = $state(false);
	let hasDeviceVoice = $state<boolean | null>(null);
	let model = $derived(models.find((entry) => entry.id === selected) ?? models[0]);
	let sample = $derived(samples[model.id]);
	let sampleName = $derived(model.family === 'Haru' ? 'Haru' : model.name + ' ' + model.size);
	let sampleUrl = $derived(sample && asset(sample.file.slice(1) as AssetPath));
	let waveform = $derived.by(() => {
		if (!sample) return [];
		const count = Math.min(sample.levels.length, 64);
		return Array.from({ length: count }, (_, i) => {
			const start = Math.floor((i * sample.levels.length) / count);
			const end = Math.floor(((i + 1) * sample.levels.length) / count);
			return Math.max(0, ...sample.levels.slice(start, end));
		});
	});
	let snapshot = $state.raw<StudioSnapshot>(initialSnapshot);
	let session: StudioSession | undefined;
	let audio: HTMLAudioElement | undefined;
	let library: HTMLDialogElement | undefined;
	let nowPlaying = $state(false);
	let sampleTime = $state(0);
	let sampleError = $state('');
	let outputOn = $state(true);
	let elapsed = $state(0);
	let startedAt = 0;
	let pending = $derived(snapshot.phase === 'loading' || snapshot.phase === 'connecting');
	let inCall = $derived(snapshot.phase === 'live');
	let occupied = $derived(pending || inCall);
	let stateLabel = $derived(
		nowPlaying
			? 'Sample playback'
			: inCall
				? 'On air'
				: pending
					? 'Preparing'
					: snapshot.phase === 'error'
						? 'Offline'
						: 'Standby'
	);
	let sampleLevel = $derived(
		nowPlaying && outputOn && sample
			? sample.levels[
					Math.min(
						sample.levels.length - 1,
						Math.floor((sampleTime / sample.duration) * sample.levels.length)
					)
				]
			: 0
	);
	let inputLevel = $derived(inCall && !snapshot.muted ? bounded(snapshot.input) : 0);
	let showsSpeechActivity = $derived(model.family === 'AmphionLive' && !nowPlaying);
	let outputMode = $derived(
		model.family === 'Haru'
			? 'Model audio'
			: hasDeviceVoice === false
				? 'Supertonic (English)'
				: hasDeviceVoice
					? 'Device voice'
					: 'Local voice'
	);
	let outputLevel = $derived(
		nowPlaying ? sampleLevel : inCall && outputOn ? bounded(snapshot.output) : 0
	);
	let transcript = $derived(nowPlaying ? sample?.transcript : snapshot.text);
	let audioTime = $derived(timecode(nowPlaying ? sampleTime : elapsed));
	const bars = Array.from({ length: 18 }, (_, i) => i);

	function bounded(value: number) {
		return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
	}
	function timecode(seconds: number) {
		return `${Math.floor(seconds / 60)
			.toString()
			.padStart(2, '0')}:${Math.floor(seconds % 60)
			.toString()
			.padStart(2, '0')}`;
	}
	function update(next: StudioSnapshot) {
		if (next.phase === 'live' && snapshot.phase !== 'live') startedAt = performance.now();
		snapshot = next;
	}
	function stopSample() {
		audio?.pause();
		nowPlaying = false;
	}
	function choose(id: string) {
		if (occupied || !models.some((m) => m.id === id)) return;
		if (selected !== id) {
			stopSample();
			sampleTime = 0;
			sampleError = '';
			session?.dispose();
			session = new StudioSession(update);
			session.setVolume(outputOn ? 1 : 0);
			selected = id;
			snapshot = initialSnapshot;
			elapsed = 0;
		}
		library?.close();
	}
	function startStop() {
		if (!session) return;
		if (occupied) {
			session.stop();
			return;
		}
		stopSample();
		sampleError = '';
		elapsed = 0;
		void session.start(model.id);
	}
	function toggleMic() {
		if (inCall) session?.setMuted(!snapshot.muted);
	}
	function toggleOutput() {
		outputOn = !outputOn;
		session?.setVolume(outputOn ? 1 : 0);
		if (audio) audio.muted = !outputOn;
	}
	async function toggleSample() {
		if (occupied || !audio) return;
		sampleError = '';
		if (nowPlaying) {
			stopSample();
			return;
		}
		const player = audio;
		try {
			// The original Haru recording starts with its listening interval.
			if (model.family === 'Haru' && (player.currentTime < 0.01 || player.ended))
				player.currentTime = 5.1;
			await player.play();
		} catch (error) {
			if (audio === player && !(error instanceof DOMException && error.name === 'AbortError')) {
				sampleError = 'Playback failed. Try playing the sample again.';
			}
		}
	}
	function mountAudio(element: HTMLAudioElement) {
		audio = element;
		return () => {
			element.pause();
			if (audio === element) audio = undefined;
		};
	}
	function mountLibrary(element: HTMLDialogElement) {
		library = element;
		return () => {
			library = undefined;
		};
	}
	function mountTranscript(element: HTMLDivElement) {
		let follow = true;
		const onScroll = () => {
			follow = element.scrollHeight - element.scrollTop - element.clientHeight < 30;
		};
		const observer = new MutationObserver(() => {
			if (follow) element.scrollTop = element.scrollHeight;
		});
		observer.observe(element, { subtree: true, childList: true, characterData: true });
		element.addEventListener('scroll', onScroll);
		return () => {
			observer.disconnect();
			element.removeEventListener('scroll', onScroll);
		};
	}
	onMount(() => {
		const synth = window.speechSynthesis;
		const checkVoices = () => {
			hasDeviceVoice = Boolean(synth?.getVoices().some((voice) => voice.localService));
		};
		checkVoices();
		synth?.addEventListener('voiceschanged', checkVoices);
		ready = true;
		session = new StudioSession(update);
		const timer = setInterval(() => {
			if (snapshot.phase === 'live') elapsed = (performance.now() - startedAt) / 1000;
			if (nowPlaying && audio) sampleTime = audio.currentTime;
		}, 100);
		return () => {
			clearInterval(timer);
			synth?.removeEventListener('voiceschanged', checkVoices);
			session?.dispose();
		};
	});
</script>

<svelte:head>
	<title>Duplex — Voice studio</title>
	<meta
		name="description"
		content="A full-duplex voice studio for Haru and AmphionLive. Choose a model, open your microphone, and follow both sides of the conversation."
	/>
</svelte:head>

<header class="mast">
	<div class="mast-inner">
		<a class="brand" href={resolve('/')} aria-label="Duplex home">
			<img src={mark} alt="" width="35" height="35" /><span>Duplex</span>
		</a>
		<nav aria-label="Main navigation">
			<a class="nav-active" href={resolve('/')} aria-current="page">Studio</a>
			<button type="button" disabled={!ready} onclick={() => library?.showModal()}>Models</button>
		</nav>
		<a
			class="repo-link"
			href={repository}
			target="_blank"
			rel="noreferrer"
			aria-label="Duplex on GitHub"
		>
			<Icon name="github" size={18} /><span>GitHub</span><Icon name="external" size={13} />
		</a>
	</div>
</header>

<main>
	<div class="intro">
		<div>
			<h1>Voice studio</h1>
			<p>Choose a model and start a full-duplex conversation.</p>
		</div>
		<div class="local-label"><span class="local-dot"></span> Local workspace</div>
	</div>

	<div class="console-layout">
		<section class="monitor" aria-labelledby="monitor-title">
			<div class="scope">
				<div class="scope-header">
					<div class="scope-title">
						<Icon name="wave" size={22} />
						<h2 id="monitor-title">Signal monitor</h2>
					</div>
					<span class={['mode-pill', { lit: nowPlaying || inCall }]}><i></i>{stateLabel}</span>
				</div>
				<div class="signal-field">
					<div class="scope-grid"></div>
					<Signal input={inputLevel} output={outputLevel} active={inCall || nowPlaying} />
					<div class="scope-cross cross-a" aria-hidden="true"></div>
					<div class="scope-cross cross-b" aria-hidden="true"></div>
				</div>
				<div class="scope-footer">
					<div class="scope-legend">
						<span><i class="channel-dot input"></i>Mic input</span><span>
							<i class="channel-dot output"></i>{nowPlaying
								? sampleName + ' sample'
								: showsSpeechActivity
									? 'Voice activity'
									: 'Model output'}
						</span>
					</div>
					<span class="timecode"><Icon name="clock" size={14} />{audioTime}</span>
				</div>
			</div>
			<div class="monitor-controls">
				<div class="channel-control">
					<button
						type="button"
						class="channel-button"
						disabled={!inCall}
						onclick={toggleMic}
						aria-label={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'}
						aria-pressed={snapshot.muted}
					>
						<Icon name={snapshot.muted ? 'muted' : 'mic'} size={18} />
					</button>
					<div class="meter-block">
						<span>Microphone</span>
						<div class="meter mic-meter" aria-hidden="true">
							{#each bars as i (i)}<i class={{ hot: inputLevel * bars.length > i }}></i>{/each}
						</div>
					</div>
				</div>
				<div class="channel-control">
					<button
						type="button"
						class="channel-button"
						onclick={toggleOutput}
						aria-label={outputOn ? 'Mute output' : 'Unmute output'}
						aria-pressed={!outputOn}
					>
						<Icon name={outputOn ? 'sound' : 'silent'} size={18} />
					</button>
					<div class="meter-block">
						<span>{showsSpeechActivity ? 'Voice output' : 'Speaker'}</span>
						{#if showsSpeechActivity}
							<small class={['voice-activity', { speaking: inCall && outputLevel > 0 }]}>
								<i></i>{!outputOn ? 'Muted' : inCall && outputLevel > 0 ? 'Speaking' : 'Idle'}
							</small>
						{:else}<div class="meter out-meter" aria-hidden="true">
								{#each bars as i (i)}<i class={{ hot: outputLevel * bars.length > i }}></i>{/each}
							</div>{/if}
					</div>
				</div>
			</div>
		</section>

		<section class="settings panel" aria-labelledby="settings-title">
			<div class="section-title">
				<span class="section-icon"><Icon name="options" size={19} /></span>
				<h2 id="settings-title">Session setup</h2>
			</div>
			<label class="field-label" for="active-model">Voice model</label>
			<div class="select-shell">
				<span class="model-glyph" aria-hidden="true"><Icon name="layers" size={22} /></span>
				<span class="selected-value">
					{model.name}
					{model.size}
				</span>
				<Icon name="chevron" size={16} />
				<select
					id="active-model"
					value={model.id}
					disabled={!ready || occupied}
					onchange={(event) => choose(event.currentTarget.value)}
				>
					{#each models as entry (entry.id)}<option value={entry.id}>
							{entry.name}
							{entry.size}
						</option>{/each}
				</select>
			</div>
			<p class="model-detail">{model.detail}</p>
			<dl class="model-specs">
				<div>
					<dt>Execution</dt>
					<dd>Browser WebGPU</dd>
				</div>
				<div>
					<dt>Speech output</dt>
					<dd>{outputMode}</dd>
				</div>
				<div>
					<dt>First download</dt>
					<dd>{model.download}</dd>
				</div>
			</dl>
			{#if model.family === 'AmphionLive' && hasDeviceVoice === false}<p class="voice-note">
					The local neural voice downloads on demand (263 MB extra).
				</p>{/if}
			<div class="session-action">
				<button class="primary" type="button" disabled={!ready} onclick={startStop}>
					<Icon name={occupied ? 'stop' : 'mic'} size={19} />{inCall
						? 'End session'
						: pending
							? 'Cancel setup'
							: snapshot.phase === 'error'
								? 'Try again'
								: 'Start session'}
				</button>
				{#if pending}
					<p class="session-note" role="status">
						{snapshot.status}{snapshot.progress != null
							? ' · ' + Math.round(bounded(snapshot.progress) * 100) + '%'
							: ''}
					</p>
					{#if snapshot.progress != null}<progress
							aria-label="Model loading"
							max="1"
							value={bounded(snapshot.progress)}
						></progress>{/if}
				{:else if inCall}
					<p class="session-note" role="status">{snapshot.status}</p>
				{:else}
					<p class="session-note"><Icon name="headphones" size={14} />Headphones recommended</p>
				{/if}
			</div>
			{#if snapshot.error}<p class="error" role="alert">{snapshot.error}</p>{/if}
		</section>
	</div>

	<div class="below-layout">
		<section class="transcript panel" aria-labelledby="transcript-title">
			<div class="section-title">
				<span class="section-icon"><Icon name="text" size={19} /></span>
				<h2 id="transcript-title">Transcript</h2>
			</div>
			{#if transcript}
				<div class="transcript-content" {@attach mountTranscript}>
					<span class="transcript-author">
						<i class="channel-dot output"></i>{nowPlaying ? sampleName + ' recording' : model.name}
					</span>
					<p>{transcript}</p>
				</div>
			{:else}
				<p class="transcript-empty">
					{inCall
						? 'Listening for the first reply…'
						: 'Your model’s replies will appear here during a session.'}
				</p>
			{/if}
		</section>

		{#if sample}
			<section class="sample panel" aria-labelledby="sample-title">
				<div class="sample-controls">
					<button
						type="button"
						class="sample-play"
						aria-label={(nowPlaying ? 'Pause ' : 'Play ') + sampleName + ' sample'}
						disabled={!ready || occupied}
						onclick={toggleSample}
					>
						<Icon name={nowPlaying ? 'pause' : 'play'} size={18} />
					</button>
					<div>
						<h2 id="sample-title">{sampleName} sample</h2>
						<p>
							{model.family === 'Haru' ? 'Recorded reply' : 'Supertonic voice'}
							<span aria-hidden="true"> / </span>
							{timecode(Math.round(sample.duration))}
						</p>
					</div>
				</div>
				<div class="clip-wave" aria-hidden="true">
					{#each waveform as v, i (i)}<i
							class={{
								played: (sampleTime / sample.duration) * waveform.length > i && sampleTime > 0
							}}
							style:height={Math.max(2, Math.sqrt(v) * 26) + 'px'}
						></i>{/each}
				</div>
				{#if model.family === 'AmphionLive'}<p class="sample-prompt">
						<strong>Prompt</strong> “{prompt}”
					</p>{/if}
				{#if sampleError}<p class="error" role="alert">{sampleError}</p>{/if}
			</section>
		{/if}
	</div>
	<footer>
		<span><img src={mark} width="18" height="18" alt="" />Duplex</span>
		<a href={paper} target="_blank" rel="noreferrer">
			AmphionLive paper <Icon name="external" size={13} />
		</a>
	</footer>
</main>

{#if sample}{#key sample.file}
		<audio
			src={sampleUrl}
			muted={!outputOn}
			preload="none"
			{@attach mountAudio}
			onplay={(event) => {
				if (event.currentTarget === audio) nowPlaying = true;
			}}
			onpause={(event) => {
				if (event.currentTarget === audio) nowPlaying = false;
			}}
			onended={(event) => {
				if (event.currentTarget === audio) {
					nowPlaying = false;
					sampleTime = 0;
				}
			}}
		></audio>
	{/key}{/if}

<dialog class="library" aria-labelledby="library-title" {@attach mountLibrary}>
	<div class="library-top">
		<div>
			<h2 id="library-title">Model library</h2>
			<p>
				{occupied
					? 'End your session to switch models.'
					: 'Choose a voice model for your next session.'}
			</p>
		</div>
		<button
			class="close"
			type="button"
			aria-label="Close model library"
			onclick={() => library?.close()}
		>
			<Icon name="close" />
		</button>
	</div>
	<div class="library-list">
		{#each models as entry (entry.id)}
			<button
				type="button"
				disabled={!ready || occupied}
				value={entry.id}
				class={{ chosen: model.id === entry.id }}
				onclick={() => choose(entry.id)}
			>
				<div>
					<strong>
						{entry.name}
						{entry.size}
					</strong><small>{entry.detail}</small>
				</div>
				{#if model.id === entry.id}<Icon name="check" size={18} />{/if}
			</button>
		{/each}
	</div>
</dialog>
