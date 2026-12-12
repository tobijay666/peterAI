/**
 * Settings: voice, proactivity, mind view. Browser-only preferences are
 * stored locally; server-side ones (proactivity) go to /api/insights/settings.
 */
import { h, clear } from '../ui/dom';
import { icon } from '../ui/icons';
import { prefs, setPrefs, serverConfig, type Prefs } from '../lib/config';
import { apiFetch } from '../api/client';
import { toast } from '../ui/toast';
import { skeleton } from '../ui/states';

function row(title: string, desc: string, control: HTMLElement, id?: string): HTMLElement {
  return h('div', { class: 'set-row' }, h('div', { class: 'set-text' },
    h('label', { class: 'set-title', for: id ?? null }, title), h('div', { class: 'set-desc' }, desc)), control);
}

function toggle(id: string, label: string, on: boolean, change: (v: boolean) => void, disabled = false): HTMLButtonElement {
  const b = h('button', { id, class: `toggle${on ? ' on' : ''}`, type: 'button', role: 'switch', 'aria-checked': String(on),
    'aria-label': label, disabled }, h('span')) as HTMLButtonElement;
  b.addEventListener('click', () => {
    const v = b.getAttribute('aria-checked') !== 'true';
    b.setAttribute('aria-checked', String(v)); b.classList.toggle('on', v); change(v);
  });
  return b;
}

function select(id: string, options: Array<[string, string]>, value: string, change: (v: string) => void, disabled = false): HTMLSelectElement {
  const s = h('select', { id, class: 'select', disabled }) as HTMLSelectElement;
  for (const [v, l] of options) s.appendChild(h('option', { value: v, selected: v === value }, l));
  s.addEventListener('change', () => change(s.value));
  return s;
}

export async function mount(root: HTMLElement, signOut?: () => void): Promise<void> {
  clear(root);
  const body = h('div', { class: 'settings' });
  const nav = h('nav', { class: 'settings-nav', 'aria-label': 'Settings sections' },
    ...['Voice', 'Proactivity', 'Mind view', 'Account'].map(t => h('a', { href: `#set-${t.toLowerCase().replace(' ', '-')}`,
      onclick: (e: Event) => { e.preventDefault(); root.querySelector(`#set-${t.toLowerCase().replace(' ', '-')}`)?.scrollIntoView({ behavior: 'smooth' }); } }, t)));
  root.append(h('div', { class: 'settings-wrap' }, nav, body));
  body.appendChild(skeleton(4));

  const cfg = await serverConfig();
  const p = prefs();
  const save = (patch: Partial<Prefs>) => { setPrefs(patch); toast('Saved', { kind: 'success', ms: 1200 }); };
  clear(body);

  // ── voice ─────────────────────────────────────────────── //
  const voiceOn = cfg.voice_mode === 'on';
  const sttNote = cfg.voice.stt === true ? '' : cfg.voice.stt === 'loading'
    ? 'Speech recognition is still loading on the server. ' : `Speech recognition is unavailable: ${cfg.voice.stt_reason || 'not installed'}. `;
  const voiceNote = voiceOn ? sttNote + (cfg.voice.tts ? `Neural voice: ${cfg.voice.voice_name ?? 'default'}` : 'No text-to-speech backend installed.')
    : 'Voice is off on this server (VOICE_MODE). Ask the admin to enable it.';
  const range = h('input', { id: 'set-int', type: 'range', min: '100', max: '600', step: '50', value: String(p.interruptMs),
    'aria-describedby': 'set-int-val', disabled: !voiceOn }) as HTMLInputElement;
  const rangeVal = h('span', { id: 'set-int-val', class: 'mono dim' }, `${p.interruptMs} ms`);
  range.addEventListener('input', () => { rangeVal.textContent = `${range.value} ms`; });
  range.addEventListener('change', () => save({ interruptMs: Number(range.value) }));
  body.appendChild(h('section', { class: 'card set-card', id: 'set-voice' }, h('h2', null, 'Voice'),
    h('p', { class: 'set-note' }, voiceNote),
    row('Speak replies', 'In conversation mode Peter reads his answers aloud', toggle('set-speak', 'Speak replies', p.speakReplies, v => save({ speakReplies: v }), !voiceOn || !cfg.voice.tts), 'set-speak'),
    row('Push to talk', 'Hold Space to talk while no button, link or text box has focus (or hold the mic button)', toggle('set-ptt', 'Push to talk', p.pushToTalk, v => save({ pushToTalk: v }), !voiceOn), 'set-ptt'),
    row('Interrupt sensitivity', 'How long you must speak before Peter stops talking', h('div', { class: 'range-wrap' }, range, rangeVal), 'set-int'),
    h('p', { class: 'set-foot' }, icon('lock', 14), 'Audio is never stored. Transcripts are saved like typed messages.')));

  // ── proactivity (server-side) ─────────────────────────── //
  const pro = h('section', { class: 'card set-card', id: 'set-proactivity' }, h('h2', null, 'Proactivity'));
  body.appendChild(pro);
  if (cfg.proactivity_mode === 'off') {
    pro.appendChild(h('p', { class: 'set-note' }, 'Proactivity is off on this server (PROACTIVITY_MODE). Insights will not be generated.'));
  } else {
    pro.appendChild(skeleton(3));
    try {
      const r = await apiFetch('/api/insights/settings');
      if (!r.ok) throw new Error(String(r.status));
      const s = await r.json();
      pro.lastElementChild?.remove();
      const put = async (patch: Record<string, unknown>) => {
        const res = await apiFetch('/api/insights/settings', { method: 'PUT', body: JSON.stringify(patch) });
        if (res.ok) toast('Saved', { kind: 'success', ms: 1200 }); else toast('Could not save', { kind: 'danger' });
      };
      const qs = h('input', { id: 'set-qs', class: 'input input-time', type: 'time', value: s.quiet_start ?? '22:00', 'aria-label': 'Quiet hours start' }) as HTMLInputElement;
      const qe = h('input', { class: 'input input-time', type: 'time', value: s.quiet_end ?? '07:00', 'aria-label': 'Quiet hours end' }) as HTMLInputElement;
      const tz = browserTz();
      qs.addEventListener('change', () => void put({ quiet_start: qs.value, ...(tz ? { tz } : {}) }));
      qe.addEventListener('change', () => void put({ quiet_end: qe.value }));
      pro.append(
        h('p', { class: 'set-note' }, cfg.proactivity_mode === 'shadow' ? 'Shadow mode: Peter logs insights but does not show them yet.' : 'Peter suggests; he never acts on his own.'),
        row('Interruptions', 'At most this often, important insights only', select('set-gap', [['20', '1 every 20 minutes'], ['45', '1 every 45 minutes'], ['90', '1 every 90 minutes'], ['0', 'Never interrupt']],
          String(s.interrupt_gap_min ?? 45), v => void put({ interrupt_gap_min: Number(v) })), 'set-gap'),
        row('Quiet hours', `Everything goes to the inbox only${tz ? ` (your time, ${tz})` : ''}`, h('div', { class: 'time-pair' }, qs, h('span', { class: 'dim' }, 'to'), qe), 'set-qs'),
        ...Object.entries(s.kinds ?? {}).map(([k, on]) => row(KIND_LABEL[k] ?? k, KIND_DESC[k] ?? '',
          toggle(`set-k-${k}`, KIND_LABEL[k] ?? k, Boolean(on), v => void put({ kinds: { [k]: v } })), `set-k-${k}`)),
      );
    } catch {
      pro.lastElementChild?.remove();
      pro.appendChild(h('p', { class: 'set-note' }, 'Could not load proactivity settings.'));
    }
  }

  // ── mind view ─────────────────────────────────────────── //
  body.appendChild(h('section', { class: 'card set-card', id: 'set-mind-view' }, h('h2', null, 'Mind view'),
    row('Quality', 'Adaptive lowers detail when the frame rate drops below 45 fps',
      select('set-q', [['adaptive', 'Adaptive'], ['high', 'High'], ['low', 'Low'], ['2d', '2D (no WebGL)']], p.mindQuality,
        v => save({ mindQuality: v as Prefs['mindQuality'] })), 'set-q'),
    row('Reduce motion', 'Turns off pulses, bloom and camera flights', toggle('set-rm', 'Reduce motion', p.reduceMotion, v => save({ reduceMotion: v })), 'set-rm'),
    h('p', { class: 'set-foot' }, 'Quality changes apply the next time the mind view opens.')));

  // ── account (the only sign-out on a phone, where the rail has no room for it) ── //
  body.appendChild(h('section', { class: 'card set-card', id: 'set-account' }, h('h2', null, 'Account'),
    row('Signed in', cfg.display_name ? `as ${cfg.display_name}` : 'This browser keeps you signed in for this tab only',
      h('button', { class: 'btn btn-danger set-signout', type: 'button', onclick: () => signOut?.() }, icon('logout', 16), 'Sign out'))));
}

/** The browser's IANA time zone ("Asia/Colombo"), so quiet hours mean the user's night, not the server's. */
export function browserTz(): string {
  try { return Intl.DateTimeFormat().resolvedOptions().timeZone || ''; } catch { return ''; }
}

const KIND_LABEL: Record<string, string> = {
  sleep_report: 'Sleep report', curiosity: 'Curiosity findings', research_done: 'Research done',
  memory_health: 'Memory health',
};
const KIND_DESC: Record<string, string> = {
  sleep_report: 'What Peter merged, learned and forgot overnight',
  curiosity: 'Questions Peter explored at the edge of your topics',
  research_done: 'Follow-ups after Peter researched a gap',
  memory_health: 'Conflicting facts and topics about to be forgotten',
};
