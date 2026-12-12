/**
 * Server feature flags (/api/config) and per-browser preferences.
 * Flags are off unless the server says otherwise, so a missing endpoint
 * leaves Peter exactly as he was.
 */
import { apiFetch } from '../api/client';

export interface ServerConfig {
  voice_mode: 'off' | 'shadow' | 'on';
  /** stt: true = ready, 'loading' = the model is still loading, false = unavailable (see stt_reason) */
  voice: { stt: boolean | 'loading'; stt_reason?: string; tts: boolean; voice_name?: string; voices?: string[]; max_utterance_s?: number };
  proactivity_mode: 'off' | 'shadow' | 'on';
  mind_v2: boolean;
  streaming: boolean;
  display_name?: string;
}

const DEFAULTS: ServerConfig = {
  voice_mode: 'off', voice: { stt: false, tts: false }, proactivity_mode: 'off', mind_v2: true, streaming: false,
};

let cached: Promise<ServerConfig> | null = null;

export function serverConfig(): Promise<ServerConfig> {
  if (!cached) {
    cached = apiFetch('/api/config')
      .then(r => (r.ok ? r.json() : DEFAULTS))
      .then(c => ({ ...DEFAULTS, ...c, voice: { ...DEFAULTS.voice, ...(c?.voice ?? {}) } }))
      .catch(() => DEFAULTS);
  }
  return cached;
}

export function resetConfigCache(): void { cached = null; }

// ── local preferences ─────────────────────────────────────────── //
export interface Prefs {
  mindQuality: 'adaptive' | 'high' | 'low' | '2d';
  reduceMotion: boolean;
  pushToTalk: boolean;
  speakReplies: boolean;
  interruptMs: number;
  splitRatio: number;   // chat share of the chat/mind split (0.3–0.7)
  pushToTalkChosen?: boolean;
}
const PREF_KEY = 'peter_prefs_v1';
// push-to-talk on Space is opt-in: it must never take the Space key from keyboard users by default
const PREF_DEFAULTS: Prefs = { mindQuality: 'adaptive', reduceMotion: false, pushToTalk: false, speakReplies: true,
  interruptMs: 250, splitRatio: 0.5 };
const subs: Array<(p: Prefs) => void> = [];

export function prefs(): Prefs {
  try {
    const raw = localStorage.getItem(PREF_KEY);
    const stored = raw ? JSON.parse(raw) : {};
    // an old stored "pushToTalk: true" was the old default, not a choice: only an explicit opt-in counts
    if (!stored.pushToTalkChosen) delete stored.pushToTalk;
    return { ...PREF_DEFAULTS, ...stored };
  } catch { return { ...PREF_DEFAULTS }; }
}

export function setPrefs(patch: Partial<Prefs>): Prefs {
  const next = { ...prefs(), ...patch, ...('pushToTalk' in patch ? { pushToTalkChosen: true } : {}) };
  try { localStorage.setItem(PREF_KEY, JSON.stringify(next)); } catch { /* storage unavailable */ }
  subs.forEach(fn => { try { fn(next); } catch { /* ignore */ } });
  return next;
}

export function onPrefs(fn: (p: Prefs) => void): () => void {
  subs.push(fn);
  return () => { const i = subs.indexOf(fn); if (i !== -1) subs.splice(i, 1); };
}

export function motionReduced(): boolean {
  const sys = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
  return sys || prefs().reduceMotion;
}
