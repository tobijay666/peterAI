/**
 * Voice control (phase V): conversation mode, push-to-talk and barge-in.
 *
 * The browser does echo cancellation (getUserMedia) and voice-activity
 * detection (Silero VAD via @ricky0123/vad-web, served from /vad/). Finished
 * utterances go to /ws/voice as 16 kHz int16 PCM; the server streams back
 * approved sentences and their audio. Talking over Peter for longer than the
 * interrupt sensitivity stops playback at once and cancels the turn; anything
 * of that turn still arriving afterwards is dropped.
 *
 * Push-to-talk records the whole hold (the VAD does not cut it), with a short
 * pre-roll so the first syllable survives. Space is push-to-talk only when the
 * user opted in AND nothing interactive has focus; the mic button always works.
 *
 * Privacy: the microphone runs only while conversation mode is on or a
 * push-to-talk key is held (plus a few seconds after, shown as "Mic on"),
 * pauses when the tab is hidden, and a visible indicator shows whenever it is live.
 *
 * The dock is a normal-flow strip at the bottom of the main area, so it never
 * covers the composer or the mind legend.
 */
import type { PeterSocket } from '../live/socket';
import type { ServerConfig } from '../lib/config';
import { prefs, onPrefs } from '../lib/config';
import { getStoredToken } from '../auth/token';
import { h } from '../ui/dom';
import { icon } from '../ui/icons';
import { toast } from '../ui/toast';
import { app } from '../lib/app';
import { PcmPlayer, toPcm16 } from './player';
import { PttRecorder, TurnFilter, INTERACTIVE_SELECTOR } from './logic';

type VState = 'off' | 'listening' | 'hearing' | 'transcribing' | 'thinking' | 'speaking';
type MicVADT = { start(): Promise<void>; pause(): Promise<void>; destroy(): Promise<void>; setOptions(o: Record<string, unknown>): void };

const LABEL: Record<VState, string> = {
  off: 'Voice off', listening: 'Listening', hearing: 'Hearing you…', transcribing: 'Transcribing…', thinking: 'Thinking…', speaking: 'Peter is speaking',
};
const HINT: Record<VState, string> = {
  off: '', listening: 'Speak any time.', hearing: '', transcribing: '', thinking: 'Searching memory', speaking: 'Talk over Peter to interrupt',
};
const WARM_MS = 3000;          // keep the mic warm this long after push-to-talk (no clipped first syllable next time)

/** Mount the voice control; returns dispose() (mic off, socket closed, listeners removed). */
export function mount(slot: HTMLElement, _socket: PeterSocket, cfg: ServerConfig): () => void {
  const ac = new AbortController();
  const { signal } = ac;
  const player = new PcmPlayer();
  const turns = new TurnFilter();
  const maxSamples = 16000 * (cfg.voice.max_utterance_s ?? 30);
  const ptt = new PttRecorder(maxSamples);
  let ws: WebSocket | null = null;
  let vad: MicVADT | null = null;
  let vadLoading: Promise<MicVADT | null> | null = null;
  let conversation = false;      // hands-free mode on
  let pttHeld = false;           // push-to-talk key/button held
  let micLive = false;           // the VAD is running (the mic is on)
  let paused = false;
  let state: VState = 'off';
  let serverBusy = false;
  let queued: ArrayBuffer | null = null;   // an utterance said right after a barge-in
  let bargeTimer = 0;
  let warmTimer = 0;
  let pendingAudio: { sample_rate: number; drop: boolean } | null = null;
  let turnStarted = false;
  let reconnectDelay = 1500;
  let disposed = false;
  let reading: { done?: () => void } | null = null;     // a read-aloud in progress

  // ── UI ─────────────────────────────────────────────── //
  const topBtn = h('button', { class: 'btn voice-btn', type: 'button', 'aria-pressed': 'false', title: 'Conversation mode' },
    icon('mic', 16), h('span', null, 'Voice')) as HTMLButtonElement;
  slot.appendChild(topBtn);

  const orb = h('div', { class: 'voice-orb', 'aria-hidden': 'true' }, ...Array.from({ length: 9 }, () => h('span')));
  const stateEl = h('div', { class: 'voice-state', role: 'status', 'aria-live': 'polite' });
  const hintEl = h('div', { class: 'voice-hint' });
  const said = h('div', { class: 'voice-said' });
  const pauseBtn = h('button', { class: 'btn btn-sm voice-pause', type: 'button' }, icon('pause', 14), 'Pause mic') as HTMLButtonElement;
  const endBtn = h('button', { class: 'btn btn-sm btn-danger', type: 'button' }, icon('x', 14), 'End') as HTMLButtonElement;
  const micFlag = h('span', { class: 'mic-live' }, icon('mic', 12), 'Mic on');
  const dock = h('section', { class: 'voice-dock', 'aria-label': 'Voice conversation', hidden: true },
    orb, h('div', { class: 'voice-col' }, h('div', { class: 'voice-row' }, micFlag, stateEl), hintEl, said),
    h('div', { class: 'voice-actions' }, pauseBtn, endBtn));
  document.querySelector('.main')?.appendChild(dock);

  // composer mic: hold to talk
  const micBtn = h('button', { class: 'ibtn', type: 'button', 'aria-label': 'Hold to talk', title: 'Hold to talk' },
    icon('mic', 18)) as HTMLButtonElement;

  function setState(s: VState): void {
    state = s;
    dock.dataset['state'] = s;
    stateEl.textContent = LABEL[s];
    hintEl.textContent = HINT[s];
    topBtn.classList.toggle('voice-on', conversation);
    topBtn.setAttribute('aria-pressed', String(conversation));
    micBtn.classList.toggle('on', pttHeld || s === 'hearing');
    micFlag.hidden = !micLive;
    pauseBtn.hidden = !conversation;
  }
  function setPaused(p: boolean): void {
    paused = p;
    dock.dataset['paused'] = p ? '1' : '0';
    pauseBtn.replaceChildren(icon(p ? 'mic' : 'pause', 14), p ? 'Resume mic' : 'Pause mic');
  }

  const attachMic = () => { if (app.micSlot && !app.micSlot.contains(micBtn)) app.micSlot.appendChild(micBtn); };
  attachMic();
  const micTimer = window.setInterval(() => { if (app.micSlot) { attachMic(); window.clearInterval(micTimer); } }, 500);

  // ── socket ─────────────────────────────────────────── //
  function connect(): WebSocket {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return ws;
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const sock = new WebSocket(`${proto}://${location.host}/ws/voice?token=${encodeURIComponent(getStoredToken() ?? '')}`);
    sock.binaryType = 'arraybuffer';
    sock.onopen = () => {
      reconnectDelay = 1500;
      sock.send(JSON.stringify({ type: 'options', speak: prefs().speakReplies }));
      if (queued) flushQueued();
    };
    sock.onmessage = (e: MessageEvent) => {
      if (e.data instanceof ArrayBuffer) {
        if (pendingAudio && !pendingAudio.drop) player.enqueue(e.data, pendingAudio.sample_rate);
        pendingAudio = null;
        return;
      }
      let m: Record<string, any>;
      try { m = JSON.parse(String(e.data)); } catch { return; }
      onServer(m);
    };
    sock.onclose = (e: CloseEvent) => {
      if (ws === sock) ws = null;
      serverBusy = false;
      if (disposed) return;
      if (e.code === 4403) { toast('Voice is turned off on this server', { kind: 'warning' }); stopAll(); return; }
      if (e.code === 4409) { stopAll(); return; }          // another tab took over voice
      if (conversation) {
        window.setTimeout(() => { if (conversation && !disposed) connect(); }, reconnectDelay);
        reconnectDelay = Math.min(reconnectDelay * 2, 30000);
      }
    };
    ws = sock;
    return sock;
  }

  function onServer(m: Record<string, any>): void {
    switch (m.type) {
      case 'state':
        serverBusy = m.state === 'transcribing' || m.state === 'thinking' || m.state === 'speaking';
        if (m.state === 'listening') {
          if (!player.playing) setState(conversation ? 'listening' : 'off');
          if (queued) flushQueued();
          if (reading && !player.playing) finishReading();
        } else setState(m.state as VState);
        break;
      case 'transcript':
        said.textContent = `“${m.text}”`;
        app.voiceTurn?.userSaid(String(m.text));
        turnStarted = true;
        break;
      case 'sentence':
        if (!turns.accept(m.turn_id)) break;            // the user already talked over this turn
        if (turnStarted) app.voiceTurn?.sentence(String(m.text));
        break;
      case 'audio':
        pendingAudio = { sample_rate: Number(m.sample_rate) || 24000, drop: !turns.accept(m.turn_id) };
        if (!pendingAudio.drop) vad?.setOptions({ positiveSpeechThreshold: 0.75 });   // stricter while Peter talks (echo margin)
        break;
      case 'turn_end':
        turns.end(m.turn_id);
        if (turnStarted) app.voiceTurn?.end(String(m.text ?? ''), Boolean(m.interrupted), m.turn_id ?? null);
        turnStarted = false;
        if (reading && String(m.turn_id ?? '').startsWith('readaloud') && !player.playing) finishReading();
        break;
      case 'error':
        toast(String(m.message ?? 'Voice error'), { kind: 'warning' });
        if (reading) finishReading();
        break;
    }
  }
  player.onIdle = () => {
    vad?.setOptions({ positiveSpeechThreshold: 0.5 });
    if (reading) finishReading();
    if (!serverBusy) setState(conversation ? 'listening' : 'off');
  };

  function sendUtterance(pcm: ArrayBuffer): void {
    if (serverBusy) { queued = pcm; return; }      // e.g. the barge-in turn is still winding down
    const sock = connect();
    if (sock.readyState === WebSocket.OPEN) sock.send(pcm); else queued = pcm;
  }
  function flushQueued(): void {
    if (!queued || serverBusy || !ws || ws.readyState !== WebSocket.OPEN) return;
    const q = queued; queued = null; ws.send(q);
  }

  function interruptServer(heardMs: number): void {
    turns.interrupt();
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'interrupt', heard_ms: Math.round(heardMs) }));
  }

  function bargeIn(): void {
    if (!player.playing && state !== 'speaking' && state !== 'thinking') return;
    const heard = player.heardMs();
    player.stop();
    interruptServer(heard);
    setState('hearing');
  }

  // ── VAD ────────────────────────────────────────────── //
  async function ensureVad(): Promise<MicVADT | null> {
    if (vad) return vad;
    if (!vadLoading) {
      vadLoading = (async () => {
        try {
          const { MicVAD } = await import('@ricky0123/vad-web');
          const v = await MicVAD.new({
            model: 'v5', baseAssetPath: '/vad/', onnxWASMBasePath: '/vad/', startOnLoad: false,
            submitUserSpeechOnPause: false, positiveSpeechThreshold: 0.5, negativeSpeechThreshold: 0.35,
            redemptionMs: 600, preSpeechPadMs: 300, minSpeechMs: 250,
            getStream: () => navigator.mediaDevices.getUserMedia({ audio: {
              channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } }),
            onFrameProcessed: (_p: unknown, frame: Float32Array) => { ptt.push(frame); },
            onSpeechStart: () => {
              if (player.playing || state === 'speaking') {
                window.clearTimeout(bargeTimer);
                bargeTimer = window.setTimeout(bargeIn, prefs().interruptMs);
              } else if (conversation && state === 'listening') setState('hearing');
            },
            onVADMisfire: () => { window.clearTimeout(bargeTimer); if (state === 'hearing' && !serverBusy && !pttHeld) setState(conversation ? 'listening' : 'off'); },
            onSpeechEnd: (audio: Float32Array) => {
              window.clearTimeout(bargeTimer);
              if (!conversation) return;                   // push-to-talk sends the whole hold on release instead
              if (player.playing) return;                  // a short sound under Peter's voice: ignore
              if (audio.length > maxSamples) { toast('That was too long. Try a shorter question.', { kind: 'warning' }); return; }
              sendUtterance(toPcm16(audio));
              setState('transcribing');
            },
          } as any);
          vad = v as unknown as MicVADT;
          if (disposed) { void vad.destroy(); vad = null; return null; }
          return vad;
        } catch (err) {
          console.error('[voice] VAD failed', err);
          const denied = err instanceof DOMException && (err.name === 'NotAllowedError' || err.name === 'SecurityError');
          toast(denied ? 'Microphone access was blocked. Allow it in the browser to use voice.' : 'The microphone could not start.', { kind: 'danger', ms: 8000 });
          vadLoading = null;
          return null;
        }
      })();
    }
    return vadLoading;
  }
  async function micOn(v: MicVADT): Promise<void> { window.clearTimeout(warmTimer); if (!micLive) { await v.start(); micLive = true; } }
  async function micOff(): Promise<void> { window.clearTimeout(warmTimer); if (micLive) { micLive = false; await vad?.pause(); } setState(state); }

  async function startConversation(): Promise<void> {
    player.unlock();
    const v = await ensureVad();
    if (!v || disposed) return;
    conversation = true;
    setPaused(false);
    connect();
    dock.hidden = false;
    await micOn(v);
    setState('listening');
  }
  function stopAll(): void {
    conversation = false; pttHeld = false;
    window.clearTimeout(bargeTimer);
    player.stop();
    ptt.stop();
    void micOff();
    if (ws && ws.readyState === WebSocket.OPEN && (serverBusy || reading)) interruptServer(0);
    finishReading();
    setPaused(false);
    dock.hidden = true;
    setState('off');
  }

  topBtn.addEventListener('click', () => { if (conversation) stopAll(); else void startConversation(); });
  endBtn.addEventListener('click', stopAll);
  pauseBtn.addEventListener('click', async () => {
    if (!vad || !conversation) return;
    if (paused) { await micOn(vad); setPaused(false); } else { await micOff(); setPaused(true); }
    setState(state);
  });

  // ── push-to-talk ───────────────────────────────────── //
  async function pttDown(): Promise<void> {
    if (conversation || pttHeld) return;
    pttHeld = true;
    player.unlock();
    if (player.playing || reading) { bargeIn(); finishReading(); }
    const v = await ensureVad();
    if (!v || !pttHeld || disposed) { pttHeld = false; return; }
    connect();
    dock.hidden = false;
    await micOn(v);
    ptt.start();
    setState('hearing');
  }
  async function pttUp(): Promise<void> {
    if (!pttHeld) return;
    pttHeld = false;
    const audio = ptt.stop();
    if (audio) { sendUtterance(toPcm16(audio)); setState('transcribing'); }
    else setState(serverBusy ? 'thinking' : 'off');
    // keep the stream warm briefly (the "Mic on" flag stays visible), then release the microphone
    warmTimer = window.setTimeout(() => {
      if (!conversation && !pttHeld) {
        void micOff();
        if (!serverBusy && !player.playing) dock.hidden = true;
      }
    }, WARM_MS);
  }
  micBtn.addEventListener('pointerdown', e => { e.preventDefault(); void pttDown(); });
  micBtn.addEventListener('pointerup', () => void pttUp());
  micBtn.addEventListener('pointerleave', () => void pttUp());
  micBtn.addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && !e.repeat) { e.preventDefault(); void pttDown(); } });
  micBtn.addEventListener('keyup', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); void pttUp(); } });

  // Space anywhere: only when the user opted in and NOTHING interactive has focus,
  // so links, <summary>, buttons, the split handle and the canvas keep their own Space.
  const spaceFree = (t: EventTarget | null): boolean => {
    const a = document.activeElement;
    if (a && a !== document.body && a !== document.documentElement) return false;
    return !(t instanceof Element && t !== document.body && t.closest(INTERACTIVE_SELECTOR));
  };
  window.addEventListener('keydown', e => {
    if (e.code !== 'Space' || e.repeat || !prefs().pushToTalk || e.ctrlKey || e.metaKey || e.altKey) return;
    if (!spaceFree(e.target) || document.querySelector('dialog[open]')) return;
    e.preventDefault();
    void pttDown();
  }, { signal });
  window.addEventListener('keyup', e => { if (e.code === 'Space' && pttHeld) { e.preventDefault(); void pttUp(); } }, { signal });

  // privacy: never listen in a background tab
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && (conversation || pttHeld || micLive)) { stopAll(); toast('Voice paused because the tab was hidden', { kind: 'info' }); }
  }, { signal });

  // "Speak replies" changed in Settings: tell the open socket right away
  const offPrefs = onPrefs(p => { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'options', speak: p.speakReplies })); });

  // ── read-aloud for chat answers (always spoken, even with "Speak replies" off) ── //
  function finishReading(): void {
    const r = reading;
    reading = null;
    r?.done?.();
  }
  if (cfg.voice.tts) {
    app.speak = (text: string, onDone?: () => void) => {
      finishReading();
      player.unlock();
      reading = { done: onDone };
      const sock = connect();
      const send = () => sock.send(JSON.stringify({ type: 'speak', text: text.slice(0, 4000) }));
      if (sock.readyState === WebSocket.OPEN) send(); else sock.addEventListener('open', send, { once: true });
    };
    app.stopSpeaking = () => {
      if (!reading) return;
      const heard = player.heardMs();
      player.stop();
      interruptServer(heard);
      finishReading();
    };
  }
  setPaused(false);
  setState('off');

  return () => {
    disposed = true;
    conversation = false; pttHeld = false;
    ac.abort();
    offPrefs();
    window.clearInterval(micTimer);
    window.clearTimeout(bargeTimer); window.clearTimeout(warmTimer);
    player.stop();
    finishReading();
    const v = vad; vad = null; micLive = false;
    void v?.destroy();
    try { ws?.close(); } catch { /* ignore */ }
    ws = null;
    dock.remove(); topBtn.remove(); micBtn.remove();
  };
}
