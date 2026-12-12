/**
 * Application shell (phase W).
 *
 *   ┌ rail ┬ topbar ─────────────────────────────────────────┐
 *   │      │ view: Chat (chat | mind) · Mind · Memory ·      │
 *   │      │       Insights · Settings                       │
 *   └──────┴─────────────────────────────────────────────────┘
 *
 * The mind view is mounted once into a persistent host element that moves
 * between the Chat split and the full Mind view, so the WebGL context, camera
 * and live animations survive navigation.
 */
import { clearToken } from '../auth/token';
import { PeterSocket, type SocketStatus } from '../live/socket';
import { h, clear } from '../ui/dom';
import { icon, logo } from '../ui/icons';
import { toast } from '../ui/toast';
import { app, type View, type Digest } from '../lib/app';
import { prefs, setPrefs, serverConfig, resetConfigCache, onPrefs, motionReduced, type ServerConfig } from '../lib/config';
import { apiFetch } from '../api/client';
import { openPalette, closePalette } from '../ui/palette';

const NAV: Array<{ view: View; label: string; ic: string }> = [
  { view: 'chat', label: 'Chat', ic: 'chat' },
  { view: 'mind', label: 'Mind', ic: 'mind' },
  { view: 'memory', label: 'Memory', ic: 'db' },
  { view: 'insights', label: 'Insights', ic: 'inbox' },
  { view: 'settings', label: 'Settings', ic: 'sliders' },
];
const TITLES: Record<View, string> = { chat: 'Chat', mind: 'Mind', memory: 'Memory', insights: 'Insights', settings: 'Settings' };

/**
 * Mount the signed-in shell. Returns dispose(): closes the socket, removes every
 * window/document listener, stops the mind's render loop and WebGL context, the
 * voice control and its microphone, and resets the app bus, so a later sign-in
 * in the same tab starts clean (and a different user never sees stale state).
 */
export function mount(root: HTMLElement): () => void {
  clear(root);
  const socket = new PeterSocket();
  const ac = new AbortController();
  const { signal } = ac;
  const disposers: Array<() => void> = [];
  let disposed = false;
  function dispose(): void {
    if (disposed) return;
    disposed = true;
    ac.abort();
    socket.close();
    closePalette();
    for (const d of disposers.splice(0)) { try { d(); } catch (err) { console.warn('[app] dispose', err); } }
    app.mindNow()?.dispose();
    app.reset();
    resetConfigCache();
    clear(root);
  }
  function signOut(): void { clearToken(); window.location.hash = '#/login'; }   // main.ts disposes on the route change

  // ── rail ──────────────────────────────────────────────── //
  const navLinks = new Map<View, HTMLAnchorElement>();
  const badge = h('span', { class: 'rail-badge', hidden: true });
  const rail = h('nav', { class: 'rail', 'aria-label': 'Main' }, h('div', { class: 'rail-logo', title: 'Peter' }, logo(28)));
  for (const n of NAV) {
    const a = h('a', { class: 'rail-a', href: `#/app/${n.view}` },
      h('span', { class: 'rail-ic' }, icon(n.ic, 20), n.view === 'insights' ? badge : null), n.label);
    navLinks.set(n.view, a);
    rail.appendChild(a);
  }
  rail.appendChild(h('div', { class: 'rail-spacer' }));
  rail.appendChild(h('button', { class: 'rail-a rail-signout', type: 'button', title: 'Sign out',
    onclick: signOut }, icon('logout', 20), 'Sign out'));

  // ── topbar ────────────────────────────────────────────── //
  const title = h('h1', { class: 'topbar-title' }, 'Chat');
  const sub = h('div', { class: 'topbar-sub' });
  const conn = h('span', { class: 'conn', 'data-state': 'connecting', role: 'status' }, h('span', { class: 'conn-dot' }), h('span', { class: 'conn-label' }, 'Connecting…'));
  const search = h('button', { class: 'btn search-btn', type: 'button', onclick: () => openPalette(), 'aria-keyshortcuts': 'Control+K' },
    icon('search', 16), h('span', { class: 'search-label' }, 'Search memory, jump to…'), h('span', { class: 'kbd' }, 'Ctrl K'));
  const voiceSlot = h('div', { class: 'voice-slot' });
  const topbar = h('header', { class: 'topbar' }, h('div', { class: 'topbar-titles' }, title, sub),
    h('div', { class: 'topbar-flex' }), search, conn, voiceSlot);

  const offline = h('div', { class: 'offline-banner', role: 'alert', hidden: true }, icon('wifiOff', 16),
    'Connection lost. Reconnecting… Live updates will resume automatically.');

  // ── views ─────────────────────────────────────────────── //
  const chatHost = h('section', { class: 'chat-host', 'aria-label': 'Chat' });
  const mindHost = h('section', { class: 'mind-host', 'aria-label': 'Mind view' });
  const divider = h('div', { class: 'split-divider', role: 'separator', 'aria-orientation': 'vertical', tabindex: '0',
    'aria-label': 'Resize chat and mind', 'aria-valuemin': '30', 'aria-valuemax': '70' });
  const chatView = h('div', { class: 'view view-chat' }, chatHost, divider);
  const mindView = h('div', { class: 'view view-mind' });
  const memoryView = h('div', { class: 'view view-memory' });
  const insightsView = h('div', { class: 'view view-insights' });
  const settingsView = h('div', { class: 'view view-settings' });
  const views: Record<View, HTMLElement> = { chat: chatView, mind: mindView, memory: memoryView, insights: insightsView, settings: settingsView };
  const main = h('main', { class: 'main', id: 'main' }, offline, chatView, mindView, memoryView, insightsView, settingsView);

  const skip = h('a', { class: 'skip-link', href: '#main', onclick: (e: Event) => { e.preventDefault(); main.focus(); } }, 'Skip to content');
  main.setAttribute('tabindex', '-1');
  const shell = h('div', { class: 'shell' }, skip, rail, h('div', { class: 'shell-body' }, topbar, main));
  root.appendChild(shell);

  // ── split ratio (drag or arrow keys) ─────────────────── //
  function applySplit(r: number): void {
    const ratio = Math.min(0.7, Math.max(0.3, r));
    chatView.style.setProperty('--split', `${ratio * 100}%`);
    divider.setAttribute('aria-valuenow', String(Math.round(ratio * 100)));
  }
  applySplit(prefs().splitRatio);
  divider.addEventListener('pointerdown', (e: PointerEvent) => {
    divider.setPointerCapture(e.pointerId);
    const rect = chatView.getBoundingClientRect();
    const move = (ev: PointerEvent) => applySplit((ev.clientX - rect.left) / rect.width);
    const up = (ev: PointerEvent) => {
      divider.removeEventListener('pointermove', move);
      divider.removeEventListener('pointerup', up);
      setPrefs({ splitRatio: (ev.clientX - rect.left) / rect.width });
    };
    divider.addEventListener('pointermove', move);
    divider.addEventListener('pointerup', up);
  });
  divider.addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    const next = prefs().splitRatio + (e.key === 'ArrowLeft' ? -0.05 : 0.05);
    applySplit(next); setPrefs({ splitRatio: Math.min(0.7, Math.max(0.3, next)) });
  });

  // ── connection state ─────────────────────────────────── //
  const LABEL: Record<SocketStatus, string> = { connecting: 'Connecting…', open: 'Connected', reconnecting: 'Reconnecting…', closed: 'Offline' };
  let offlineTimer = 0;
  socket.onStatus(s => {
    conn.dataset['state'] = s;
    (conn.querySelector('.conn-label') as HTMLElement).textContent = LABEL[s];
    window.clearTimeout(offlineTimer);
    if (s === 'open') offline.hidden = true;
    else if (s === 'reconnecting') offlineTimer = window.setTimeout(() => { offline.hidden = false; }, 2500);
  });

  // ── lazy panel mounts ────────────────────────────────── //
  const mounted = new Set<View>();
  let mindMounted = false;
  function ensureMind(): void {
    if (mindMounted) return;
    mindMounted = true;
    import('../mind/scene').then(m => { if (!disposed) return m.mount(mindHost, socket); }).then(() => {
      if (disposed) app.mindNow()?.dispose();      // signed out while the scene was loading
    }).catch(err => {
      console.error('Mind mount failed', err);
      mindHost.appendChild(h('div', { class: 'state state-error' }, 'The mind view could not start.'));
    });
  }

  function mountView(v: View, query?: string): void {
    if (mounted.has(v)) {
      if (v === 'memory' && query) void import('../panels/memoryBrowser').then(m => (m as any).search?.(query));
      return;
    }
    mounted.add(v);
    if (v === 'chat') {
      void import('../chat/chatPanel').then(m => m.mount(chatHost, socket));
    } else if (v === 'memory') {
      const mem = h('section', { class: 'panel-card mem-col', 'aria-label': 'Memory browser' }, h('h2', { class: 'panel-h' }, 'Memory browser'), h('div', { class: 'panel-body' }));
      const growth = h('section', { class: 'panel-card growth-col', 'aria-label': 'Learning and growth' }, h('h2', { class: 'panel-h' }, 'Learning & growth'), h('div', { class: 'panel-body' }));
      memoryView.append(mem, growth);
      void import('../panels/memoryBrowser').then(m => { m.mount(mem.lastElementChild as HTMLElement, socket); if (query) (m as any).search?.(query); });
      void import('../panels/growth').then(m => m.mount(growth.lastElementChild as HTMLElement, socket));
    } else if (v === 'insights') {
      void import('../insights/insightsView').then(m => m.mount(insightsView, socket, n => {
        badge.hidden = n === 0; badge.textContent = n > 9 ? '9+' : String(n);
      }));
    } else if (v === 'settings') {
      void import('../views/settings').then(m => m.mount(settingsView, signOut));
    }
  }

  // ── routing ──────────────────────────────────────────── //
  let current: View = 'chat';
  const narrow = matchMedia('(max-width: 900px)');
  function show(v: View, opts?: { query?: string }): void {
    current = v;
    for (const [k, el] of Object.entries(views)) el.hidden = k !== v;
    for (const [k, a] of navLinks) {
      a.classList.toggle('on', k === v);
      if (k === v) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
    }
    title.textContent = TITLES[v];
    document.title = `${TITLES[v]} · Peter`;
    // the mind lives beside the chat (wide screens) or in its own view
    if (v === 'mind') { mindView.appendChild(mindHost); ensureMind(); }
    else if (v === 'chat' && !narrow.matches) { chatView.appendChild(mindHost); ensureMind(); }
    void app.mind().then(m => m.setActive(v === 'mind' || (v === 'chat' && !narrow.matches)));
    mountView(v, opts?.query);
    sub.textContent = v === 'chat' ? 'Peter learns from this conversation' : '';
  }
  narrow.addEventListener('change', () => show(current), { signal });
  app.setNavigator((v, opts) => {
    if (window.location.hash !== `#/app/${v}`) history.replaceState(null, '', `#/app/${v}`);
    show(v, opts);
  });
  function fromHash(): View {
    const m = /^#\/app\/(\w+)/.exec(window.location.hash);
    const v = (m?.[1] ?? 'chat') as View;
    return NAV.some(n => n.view === v) ? v : 'chat';
  }
  window.addEventListener('hashchange', () => { if (window.location.hash.startsWith('#/app')) show(fromHash()); }, { signal });
  show(fromHash());

  // insights badge even before the view is opened
  void apiFetch('/api/insights?unread_only=true&limit=50').then(r => r.ok ? r.json() : null).then(b => {
    const n = Array.isArray(b?.insights) ? b.insights.length : 0;
    badge.hidden = n === 0; badge.textContent = n > 9 ? '9+' : String(n);
  }).catch(() => {});
  socket.onEvent(ev => {
    if (ev.type === 'insight' && !mounted.has('insights')) {
      const n = Number(badge.textContent || '0') + 1;
      badge.hidden = false; badge.textContent = n > 9 ? '9+' : String(n);
    }
  });

  // ── voice button (phase V; only when the server can actually recognise speech) ── //
  let voiceTries = 0;
  function maybeVoice(cfg: ServerConfig): void {
    if (disposed || cfg.voice_mode !== 'on') return;
    if (cfg.voice.stt === true) {
      void import('../voice/voiceControl').then(m => { if (!disposed) disposers.push(m.mount(voiceSlot, socket, cfg)); });
    } else if (cfg.voice.stt === 'loading' && voiceTries++ < 20) {
      // the model loads in the background at server start: look again shortly
      const t = window.setTimeout(() => { resetConfigCache(); void serverConfig().then(maybeVoice); }, 6000);
      disposers.push(() => window.clearTimeout(t));
    }
  }
  void serverConfig().then(cfg => {
    if (disposed) return;
    if (cfg.display_name) sub.dataset['user'] = cfg.display_name;
    maybeVoice(cfg);
    if (cfg.proactivity_mode !== 'off') void syncTimeZone();
  });

  // quiet hours are the user's night: tell the server the browser's time zone once
  async function syncTimeZone(): Promise<void> {
    let tz = '';
    try { tz = Intl.DateTimeFormat().resolvedOptions().timeZone || ''; } catch { return; }
    if (!tz) return;
    try {
      const r = await apiFetch('/api/insights/settings');
      if (!r.ok) return;
      const s = await r.json();
      if (s.tz !== tz) await apiFetch('/api/insights/settings', { method: 'PUT', body: JSON.stringify({ tz }) });
    } catch { /* optional */ }
  }

  // in-app "Reduce motion" applies to CSS animations too (not just the 3-D effects)
  const applyMotion = () => { document.documentElement.dataset['motion'] = motionReduced() ? 'reduce' : ''; };
  applyMotion();
  disposers.push(onPrefs(applyMotion));

  // ── keyboard ─────────────────────────────────────────── //
  window.addEventListener('keydown', (e: KeyboardEvent) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openPalette(); }
  }, { signal });

  // proactive toasts arrive through the same socket
  socket.onEvent(ev => {
    if (ev.type !== 'insight' || ev['deliver'] !== 'toast') return;
    toast(String(ev['title'] ?? 'Peter noticed something'), {
      kind: ev['severity'] === 'critical' ? 'warning' : 'info', ms: 9000,
      action: { label: 'Open', run: () => app.navigate('insights') },
    });
  });

  // ── "while you were away" digest ─────────────────────── //
  // Handled here, in the always-mounted shell, whatever view is open. The server
  // keeps it until taken (GET /api/insights/digest), so a digest computed before
  // this page was listening is not lost; the live event covers a later return.
  let digestShown = false;
  function showDigest(d: Digest): void {
    if (disposed || digestShown || !d || !(d.count > 0)) return;
    digestShown = true;
    app.digest = d;
    app.digestHook?.(d);                                           // the chat panel shows the card if mounted
    toast(`While you were away: ${d.count} new insight${d.count === 1 ? '' : 's'}`, {
      kind: 'info', ms: 12000, action: { label: 'Open insights', run: () => app.navigate('insights') },
    });
  }
  socket.onEvent(ev => {
    if (ev.type === 'digest') showDigest(ev as unknown as Digest);
  });
  // the socket connect (mark_active) may compute the digest: ask after it opened
  const offStatus = socket.onStatus(st => {
    if (st !== 'open') return;
    void apiFetch('/api/insights/digest').then(r => r.ok ? r.json() : null).then(b => { if (b?.digest) showDigest(b.digest); })
      .catch(() => {});
  });
  disposers.push(offStatus);

  return dispose;
}
