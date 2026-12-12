/**
 * Chat panel (phase W + V).
 *
 * - Peter's answers render as sanitised markdown with code copy buttons and
 *   source chips pulled from the "Sources:" block.
 * - While a turn runs, its live events build a collapsible "How Peter got
 *   this" step list; "Show in mind" replays that turn in the mind view.
 * - When the server streams (answer_delta events), sentences appear as they
 *   are approved by the output guardrail.
 */
import type { PeterSocket, MindEvent } from '../live/socket';
import { apiFetch } from '../api/client';
import { h, clear, timeLabel } from '../ui/dom';
import { icon, logo } from '../ui/icons';
import { renderMarkdown, extractSources } from '../ui/markdown';
import { toast } from '../ui/toast';
import { app, type Digest } from '../lib/app';

interface Step { ic: string; text: string; tone: 'ok' | 'busy' | 'warn' }
interface Pending {
  article: HTMLElement;
  body: HTMLElement;
  steps: HTMLUListElement;
  stepsBox: HTMLDetailsElement;
  stepsSummary: HTMLElement;
  stepCount: number;
  turnId: string | null;
  streamed: string;
  /** While streaming: plain text nodes are APPENDED here (never re-rendered), so a screen
   *  reader hears each new sentence once and earlier nodes keep their identity. */
  stream: HTMLElement | null;
  /** Peter's thinking, streamed live while he thinks; folds away when the answer starts. */
  thinking: { box: HTMLDetailsElement; text: HTMLElement; label: HTMLElement; started: number; done: boolean } | null;
}

const SUGGESTIONS = [
  'What do you remember about me?',
  'What did you learn while I was away?',
  'Explain how your memory works',
];

let pending: Pending | null = null;

function describe(ev: MindEvent): Step | null {
  switch (ev.type) {
    case 'context_injected': {
      const n = (ev['memory_ids'] as unknown[] | undefined)?.length ?? 0;
      return n ? { ic: 'db', text: `Recalled ${n} memor${n === 1 ? 'y' : 'ies'}`, tone: 'ok' } : null;
    }
    case 'traverse': {
      const n = (ev['path'] as unknown[] | undefined)?.length ?? 0;
      return n ? { ic: 'mind', text: `Followed ${n} topic${n === 1 ? '' : 's'} in memory`, tone: 'ok' } : null;
    }
    case 'gap_detected': return { ic: 'search', text: `Knowledge gap: "${String(ev['term'] ?? '')}". Researching`, tone: 'busy' };
    case 'research_step': {
      try { return { ic: 'globe', text: `Reading ${new URL(String(ev['url'])).hostname}`, tone: 'busy' }; } catch { return null; }
    }
    case 'research_done': return { ic: 'check', text: `Learned ${String(ev['records'] ?? 0)} facts about "${String(ev['topic'] ?? '')}"`, tone: 'ok' };
    case 'delegate': return { ic: 'layers', text: `Asked the ${String(ev['agent'] ?? 'specialist')} agent`, tone: 'busy' };
    case 'tool_call': return { ic: 'spark', text: `Used ${String(ev['tool'] ?? 'a tool').replace(/_/g, ' ')}`, tone: 'ok' };
    default: return null;
  }
}

export function mount(root: HTMLElement, socket: PeterSocket): void {
  clear(root);
  const list = h('div', { class: 'chat-list', role: 'log', 'aria-live': 'polite', 'aria-label': 'Conversation' });
  const scroller = h('div', { class: 'chat-scroll' }, list);
  const status = h('div', { class: 'chat-live', role: 'status', 'aria-live': 'polite' });
  const input = h('textarea', { id: 'chat-input', class: 'composer-input', rows: '1', placeholder: 'Message Peter…',
    'aria-label': 'Message Peter', maxlength: '8000' }) as HTMLTextAreaElement;
  const micSlot = h('span', { class: 'mic-slot' });
  const sendBtn = h('button', { class: 'ibtn ibtn-primary', type: 'submit', 'aria-label': 'Send' }, icon('send', 16));
  const form = h('form', { class: 'composer' }, input, micSlot, sendBtn);
  const hint = h('div', { class: 'composer-hint' }, h('span', null, h('span', { class: 'kbd' }, 'Enter'), ' to send · ',
    h('span', { class: 'kbd' }, 'Shift Enter'), ' for a new line'));
  root.append(h('div', { class: 'chat' }, scroller, h('div', { class: 'composer-wrap' }, status, form, hint)));

  // ── empty state ───────────────────────────────────────── //
  const welcome = h('div', { class: 'chat-welcome' }, logo(40),
    h('h2', null, 'Hi, I\'m Peter.'),
    h('p', { class: 'muted' }, 'I remember what we talk about, sleep on it, and get curious about the gaps. Ask me anything.'),
    h('div', { class: 'suggestions' }, ...SUGGESTIONS.map(s => h('button', { class: 'chip chip-btn', type: 'button',
      onclick: () => { input.value = s; void send(); } }, s))));
  list.appendChild(welcome);

  function scrollDown(force = false): void {
    const near = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 160;
    if (force || near) scroller.scrollTop = scroller.scrollHeight;
  }

  function addUser(text: string): void {
    welcome.remove();
    list.appendChild(h('div', { class: 'msg-user' }, h('div', { class: 'bubble' }, text)));
    scrollDown(true);
  }

  function peterShell(label = 'Peter', at?: Date): { article: HTMLElement; body: HTMLElement; meta: HTMLElement } {
    welcome.remove();
    const body = h('div', { class: 'answer' });
    const meta = h('div', { class: 'msg-meta' }, h('b', null, label), h('span', { class: 'dim' }, ` · ${timeLabel(at)}`));
    const article = h('article', { class: 'msg-peter' }, h('div', { class: 'avatar' }, logo(28)),
      h('div', { class: 'msg-col' }, meta, body));
    list.appendChild(article);
    return { article, body, meta };
  }

  function startPending(at?: Date): Pending {
    const { article, body } = peterShell('Peter', at);
    const steps = h('ul', { class: 'steps' }) as HTMLUListElement;
    const stepsSummary = h('span', null, 'Thinking…');
    const stepsBox = h('details', { class: 'steps-box' }, h('summary', null, icon('layers', 14), stepsSummary), steps) as HTMLDetailsElement;
    body.before(stepsBox);
    body.appendChild(h('div', { class: 'typing', 'aria-label': 'Peter is thinking' }, h('span'), h('span'), h('span')));
    scrollDown(true);
    return { article, body, steps, stepsBox, stepsSummary, stepCount: 0, turnId: null, streamed: '', stream: null,
      thinking: null };
  }

  function addStep(p: Pending, s: Step): void {
    p.stepCount++;
    p.steps.appendChild(h('li', { class: `step step-${s.tone}` }, icon(s.ic, 14), h('span', null, s.text)));
    p.stepsSummary.textContent = `How Peter got this · ${p.stepCount} step${p.stepCount === 1 ? '' : 's'}`;
    status.textContent = s.tone === 'busy' ? `${s.text}…` : '';
  }

  function renderAnswer(container: HTMLElement, text: string): void {
    const { body, sources } = extractSources(text);
    clear(container);
    container.appendChild(renderMarkdown(body));
    if (sources.length) {
      container.appendChild(h('div', { class: 'sources' }, ...sources.map(s => h('a', { class: 'chip', href: s.url,
        target: '_blank', rel: 'noopener noreferrer' }, icon('globe', 13), s.host))));
    }
  }

  /** Peter's thinking as it streams: "Thinking…" with the text growing underneath. */
  function appendThinking(p: Pending, text: string): void {
    if (!text) return;
    if (!p.thinking || p.thinking.done) {
      // a new thinking phase (first, or after a tool call): a fresh live block
      const label = h('span', null, 'Thinking…');
      const textEl = h('div', { class: 'thinking-text' });
      const box = h('details', { class: 'thinking-box live', open: '' },
        h('summary', null, icon('spark', 14), label), textEl) as HTMLDetailsElement;
      p.body.before(box);
      p.thinking = { box, text: textEl, label, started: Date.now(), done: false };
    }
    p.thinking.text.appendChild(document.createTextNode(text));
    p.thinking.text.scrollTop = p.thinking.text.scrollHeight;
    status.textContent = 'Peter is thinking…';
    scrollDown();
  }

  /** Thinking finished: the block folds away to one line ("Done thinking · 12 s"). */
  function doneThinking(p: Pending, seconds?: number): void {
    const t = p.thinking;
    if (!t || t.done) return;
    t.done = true;
    const secs = seconds ?? Math.round((Date.now() - t.started) / 100) / 10;
    t.label.textContent = `Done thinking · ${secs} s`;
    t.box.classList.remove('live');
    t.box.open = false;
  }

  /** Append one approved piece of a streamed answer (keeps its own newlines). */
  function appendStream(p: Pending, piece: string): void {
    if (!piece) return;
    if (!p.stream) {
      clear(p.body);                                           // the typing dots go
      p.stream = h('div', { class: 'answer-stream' });
      p.body.setAttribute('aria-busy', 'true');
      p.body.append(p.stream, h('span', { class: 'caret', 'aria-hidden': 'true' }));
    }
    const sep = p.streamed && !/\s$/.test(p.streamed) && !/^\s/.test(piece) ? ' ' : '';
    p.streamed += sep + piece;
    p.stream.appendChild(document.createTextNode(sep + piece));
    scrollDown();
  }

  function finish(p: Pending, text: string, taskId: string | null, turnId: string | null, userText: string, error = false): void {
    doneThinking(p);
    p.turnId = turnId ?? p.turnId;
    p.stream = null;
    renderAnswer(p.body, text);                                 // markdown is rendered once, at the end
    p.body.removeAttribute('aria-busy');
    status.textContent = error ? '' : 'Peter answered';
    if (error) p.article.classList.add('msg-error');
    if (!p.stepCount) p.stepsBox.remove();
    else p.stepsSummary.textContent = `How Peter got this · ${p.stepCount} step${p.stepCount === 1 ? '' : 's'}`;
    const actions = h('div', { class: 'msg-actions' });
    const copy = h('button', { class: 'ibtn', type: 'button', 'aria-label': 'Copy answer', title: 'Copy',
      onclick: () => { void navigator.clipboard?.writeText(text).then(() => toast('Copied', { kind: 'success', ms: 1500 })); } }, icon('copy', 16));
    actions.appendChild(copy);
    if (taskId && !error) {
      const rate = (rating: 'good' | 'bad', btn: HTMLButtonElement) => async () => {
        try {
          const r = await apiFetch('/api/feedback', { method: 'POST', body: JSON.stringify({ task_id: taskId, rating }) });
          if (!r.ok) throw new Error(String(r.status));
          actions.querySelectorAll<HTMLButtonElement>('.rate').forEach(b => { b.disabled = true; });
          btn.classList.add('on');
          toast('Thanks, Peter will learn from that', { kind: 'success', ms: 2000 });
        } catch { toast('Could not record feedback', { kind: 'danger' }); }
      };
      const good = h('button', { class: 'ibtn rate', type: 'button', 'aria-label': 'Helpful', title: 'Helpful' }, icon('up', 16)) as HTMLButtonElement;
      const bad = h('button', { class: 'ibtn rate', type: 'button', 'aria-label': 'Not helpful', title: 'Not helpful' }, icon('down', 16)) as HTMLButtonElement;
      good.addEventListener('click', rate('good', good));
      bad.addEventListener('click', rate('bad', bad));
      actions.append(good, bad);
    }
    if (app.speak && !error) {
      // toggles: Read aloud ⇄ Stop reading (works with "Speak replies" off too)
      const readBtn = h('button', { class: 'ibtn', type: 'button', 'aria-label': 'Read aloud', 'aria-pressed': 'false',
        title: 'Read aloud' }, icon('vol', 16)) as HTMLButtonElement;
      const idle = () => { readBtn.setAttribute('aria-pressed', 'false'); readBtn.setAttribute('aria-label', 'Read aloud');
        readBtn.title = 'Read aloud'; readBtn.replaceChildren(icon('vol', 16)); };
      readBtn.addEventListener('click', () => {
        if (readBtn.getAttribute('aria-pressed') === 'true') { app.stopSpeaking?.(); idle(); return; }
        readBtn.setAttribute('aria-pressed', 'true'); readBtn.setAttribute('aria-label', 'Stop reading');
        readBtn.title = 'Stop reading'; readBtn.replaceChildren(icon('pause', 16));
        app.speak?.(extractSources(text).body, idle);
      });
      actions.appendChild(readBtn);
    }
    actions.appendChild(h('button', { class: 'ibtn', type: 'button', 'aria-label': 'Retry', title: 'Ask again',
      onclick: () => { input.value = userText; void send(); } }, icon('retry', 16)));
    const tid = p.turnId;
    if (tid && !error) {
      actions.appendChild(h('button', { class: 'btn btn-sm btn-ghost', type: 'button',
        onclick: async () => {
          const m = await app.mind();
          if (window.matchMedia('(max-width: 900px)').matches) app.navigate('mind');
          const ok = await m.replayTurn(tid);
          if (!ok) toast('Nothing to replay for this answer', { kind: 'info' });
        } }, icon('mind', 14), 'Show how Peter thought'));
    }
    p.body.after(actions);
    scrollDown();
  }

  // ── live events → the pending answer ─────────────────── //
  // the shell owns the digest (it is shown whatever view is open); the chat adds a card for it
  let digestCard: HTMLElement | null = null;
  function showDigest(d: Digest): void {
    if (!d || !(d.count > 0)) return;
    digestCard?.remove();
    welcome.remove();
    digestCard = h('section', { class: 'digest-card', 'aria-label': 'While you were away' },
      h('h3', null, icon('moon', 18), 'While you were away'),
      h('ul', null, ...(d.titles ?? []).map(t => h('li', null, t))),
      h('div', { class: 'msg-actions' }, h('button', { class: 'btn btn-sm btn-primary', type: 'button', onclick: () => app.navigate('insights') },
        `Open ${d.count} insight${d.count === 1 ? '' : 's'}`)));
    list.appendChild(digestCard);
    scrollDown();
  }
  app.digestHook = showDigest;
  if (app.digest) showDigest(app.digest);

  socket.onEvent((ev: MindEvent) => {
    if (ev.type === 'research_answer' && ev['answer']) {
      const { body, meta } = peterShell('Peter');
      meta.appendChild(h('span', { class: 'chip chip-sm' }, icon('spark', 12), 'Follow-up after research'));
      renderAnswer(body, String(ev['answer']));
      scrollDown();
      return;
    }
    const p = pending;
    if (!p) return;
    if (ev.type === 'turn_start' && ev['agent'] === 'peter' && !p.turnId) p.turnId = ev.turn_id;
    if (ev.type === 'thinking' && ev['agent'] === 'peter' && (!p.turnId || ev.turn_id === p.turnId)) {
      appendThinking(p, String(ev['text'] ?? ''));
      return;
    }
    if (ev.type === 'thinking_done' && ev['agent'] === 'peter' && (!p.turnId || ev.turn_id === p.turnId)) {
      doneThinking(p, Number(ev['seconds'] ?? 0) || undefined);
      return;
    }
    if (ev.type === 'answer_delta' && (!p.turnId || ev.turn_id === p.turnId)) {
      doneThinking(p);
      appendStream(p, String(ev['text'] ?? ''));
      return;
    }
    const s = describe(ev);
    if (s) addStep(p, s);
  });

  // ── send ──────────────────────────────────────────────── //
  let busy = false;
  async function send(): Promise<void> {
    const text = input.value.trim();
    if (!text || busy) return;
    busy = true;
    sendBtn.setAttribute('disabled', '');
    input.value = '';
    autosize();
    addUser(text);
    const p = startPending();
    pending = p;
    status.textContent = 'Peter is thinking…';
    try {
      const res = await apiFetch('/api/chat', { method: 'POST', body: JSON.stringify({ message: text }) });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        finish(p, `**I couldn't answer that.** ${String(body.detail ?? `The server replied ${res.status}.`)}`, null, null, text, true);
      } else {
        finish(p, String(body.response ?? ''), body.task_id ?? null, body.turn_id ?? null, text);
      }
    } catch {
      finish(p, '**I can\'t reach the server.** Check that it is running, then try again.', null, null, text, true);
    } finally {
      pending = null;
      busy = false;
      sendBtn.removeAttribute('disabled');
      window.setTimeout(() => { if (!pending) status.textContent = ''; }, 3000);   // after "Peter answered" was read
      input.focus();
    }
  }
  app.sendChat = (t: string) => { app.navigate('chat'); input.value = t; void send(); };

  // ── the conversation so far (survives reloads, sign-ins and server restarts) ── //
  interface SavedMessage { id: number; role: 'user' | 'peter'; content: string; task_id: string | null;
    turn_id: string | null; error: boolean; created_at: number; source: string }
  async function loadHistory(): Promise<void> {
    try {
      const r = await apiFetch('/api/chat/history?limit=200');
      if (!r.ok) return;
      const body = await r.json().catch(() => ({}));
      const msgs = (body.messages ?? []) as SavedMessage[];
      if (!msgs.length || pending || busy) return;          // the user already started typing a turn
      let lastUser = '';
      for (const m of msgs) {
        const at = new Date(m.created_at * 1000);
        if (m.role === 'user') { addUser(m.content); lastUser = m.content; continue; }
        const p = startPending(at);
        finish(p, m.content, m.task_id, m.turn_id, lastUser, m.error);
      }
      status.textContent = '';
      scrollDown(true);
    } catch { /* history is a convenience: the chat still works without it */ }
  }
  void loadHistory();

  form.addEventListener('submit', e => { e.preventDefault(); void send(); });
  function autosize(): void {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 180) + 'px';
  }
  input.addEventListener('input', autosize);
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); void send(); }
  });
  app.micSlot = micSlot;   // the voice control mounts its mic button here

  // ── spoken turns (phase V) show up in the conversation too ── //
  let voicePending: Pending | null = null;
  let voiceUserText = '';
  app.voiceTurn = {
    userSaid(text: string) {
      voiceUserText = text;
      addUser(text);
      voicePending = startPending();
      pending = voicePending;
    },
    sentence(text: string) {
      const p = voicePending;
      if (!p) return;
      appendStream(p, text);
    },
    end(text: string, interrupted: boolean, turnId: string | null) {
      const p = voicePending;
      if (!p) return;
      voicePending = null;
      if (pending === p) pending = null;
      // interrupted: the server's text is what the user actually HEARD (from heard_ms)
      finish(p, text || p.streamed || '…', null, turnId, voiceUserText);
      if (interrupted) p.article.querySelector('.msg-meta')?.appendChild(h('span', { class: 'chip chip-sm' }, 'Interrupted'));
    },
  };
  input.focus();
}
