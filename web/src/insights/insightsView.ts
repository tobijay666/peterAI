/**
 * Insights inbox (phase P). Everything Peter noticed lands here; only a few
 * insights ever interrupt (as toasts). Actions only suggest chat prompts.
 */
import type { PeterSocket, MindEvent } from '../live/socket';
import { apiFetch } from '../api/client';
import { h, clear, relTime } from '../ui/dom';
import { icon } from '../ui/icons';
import { skeleton, emptyState, errorState } from '../ui/states';
import { toast } from '../ui/toast';
import { app } from '../lib/app';

interface Insight {
  id: string; kind: string; severity: string; title: string; body: string; node_ids: string[];
  actions: Array<{ label: string; prompt: string }>; created_at: number; read: boolean; feedback: string | null;
}

const KIND_IC: Record<string, string> = { sleep_report: 'moon', curiosity: 'spark', research_done: 'check', memory_health: 'db' };
const SEV_LABEL: Record<string, string> = { info: 'Info', useful: 'Useful', important: 'Important', critical: 'Critical' };
type Filter = 'all' | 'unread' | 'important';

export function mount(root: HTMLElement, socket: PeterSocket, onUnread: (n: number) => void): void {
  clear(root);
  let items: Insight[] = [];
  let mode = 'on';
  let filter: Filter = 'all';
  const listEl = h('div', { class: 'ins-list', role: 'list', 'aria-label': 'Insights' });
  const filterBar = h('div', { class: 'ins-filters', role: 'toolbar', 'aria-label': 'Filter insights' });
  const budgetEl = h('div', { class: 'card ins-side-card' });
  // the former "morning report": what Peter's evolution loop noted since the last visit
  const sinceEl = h('section', { class: 'card ins-side-card ins-since', 'aria-label': 'Since your last visit', hidden: true });
  const markAll = h('button', { class: 'btn btn-sm', type: 'button', onclick: async () => {
    await apiFetch('/api/insights/read_all', { method: 'POST' }).catch(() => null);
    items.forEach(i => { i.read = true; }); render();
  } }, icon('check', 14), 'Mark all read');
  root.append(h('div', { class: 'ins-wrap' },
    h('div', { class: 'ins-main' }, h('div', { class: 'ins-head' }, filterBar, h('span', { class: 'topbar-flex' }), markAll), listEl),
    h('aside', { class: 'ins-side', 'aria-label': 'Attention budget' }, budgetEl, sinceEl,
      h('div', { class: 'card ins-side-card' }, h('div', { class: 'lbl' }, 'How this works'),
        h('p', { class: 'muted ins-small' }, 'Peter only suggests. Acting on an insight sends a normal chat message, so everything still goes through his usual checks.'),
        h('button', { class: 'btn btn-sm', type: 'button', onclick: () => app.navigate('settings') }, icon('sliders', 14), 'Proactivity settings')))));
  listEl.appendChild(skeleton(4));

  const unread = () => items.filter(i => !i.read).length;

  function renderFilters(): void {
    clear(filterBar);
    const important = items.filter(i => ['important', 'critical'].includes(i.severity)).length;
    const opts: Array<[Filter, string]> = [['all', `All · ${items.length}`], ['unread', `Unread · ${unread()}`],
      ['important', `Important · ${important}`]];
    for (const [f, label] of opts) {
      filterBar.appendChild(h('button', { class: `chip chip-btn${filter === f ? ' chip-on' : ''}`, type: 'button',
        'aria-pressed': String(filter === f), onclick: () => { filter = f; render(); } }, label));
    }
  }

  async function act(i: Insight, what: 'read' | 'dismiss'): Promise<void> {
    const r = await apiFetch(`/api/insights/${encodeURIComponent(i.id)}/${what}`, { method: 'POST' }).catch(() => null);
    if (!r?.ok) { toast('Could not update the insight', { kind: 'danger' }); return; }
    if (what === 'dismiss') items = items.filter(x => x.id !== i.id); else i.read = true;
    render();
  }

  function card(i: Insight): HTMLElement {
    const actions = h('div', { class: 'ins-actions' });
    i.actions.forEach((a, k) => actions.appendChild(h('button', { class: `btn btn-sm${k === 0 ? ' btn-primary' : ''}`, type: 'button',
      onclick: () => { void act(i, 'read'); app.sendChat(a.prompt); } }, a.label)));
    if (i.node_ids.length) {
      actions.appendChild(h('button', { class: 'btn btn-sm', type: 'button', onclick: async () => {
        void act(i, 'read');
        app.navigate('mind');
        const m = await app.mind();
        m.highlight(i.node_ids);
        m.focus(i.node_ids[0]);
      } }, icon('mind', 14), 'Show in mind'));
    }
    if (!i.feedback) {
      actions.appendChild(h('button', { class: 'btn btn-sm btn-ghost', type: 'button', onclick: async () => {
        const r = await apiFetch(`/api/insights/${encodeURIComponent(i.id)}/feedback`, { method: 'POST', body: JSON.stringify({ useful: false }) }).catch(() => null);
        if (r?.ok) { i.feedback = 'not_useful'; i.read = true; render(); toast('Got it. Peter will show fewer of these.', { kind: 'success' }); }
      } }, 'Not useful'));
    }
    actions.appendChild(h('button', { class: 'ibtn ibtn-sm', type: 'button', 'aria-label': `Dismiss: ${i.title}`, title: 'Dismiss',
      onclick: () => void act(i, 'dismiss') }, icon('x', 14)));
    const el = h('article', { class: `card ins-card sev-${i.severity}${i.read ? '' : ' unread'}`, role: 'listitem' },
      h('div', { class: `ins-ic kind-${i.kind}` }, icon(KIND_IC[i.kind] ?? 'bell', 18)),
      h('div', { class: 'ins-col' },
        h('div', { class: 'ins-top' }, i.read ? null : h('span', { class: 'ins-dot', 'aria-label': 'Unread' }),
          h('h3', null, i.title), h('span', { class: `chip chip-sev sev-${i.severity}` }, SEV_LABEL[i.severity] ?? i.severity),
          h('span', { class: 'topbar-flex' }), h('time', { class: 'dim ins-small' }, relTime(i.created_at))),
        h('p', { class: 'ins-body' }, i.body), actions));
    el.addEventListener('click', e => { if (!i.read && !(e.target as HTMLElement).closest('button')) void act(i, 'read'); });
    return el;
  }

  function render(): void {
    onUnread(unread());
    renderFilters();
    clear(listEl);
    if (mode === 'off') { listEl.appendChild(emptyState('Proactivity is off', 'The server has PROACTIVITY_MODE=off, so Peter will not generate insights.', 'bell')); return; }
    if (mode === 'shadow' && !items.length) {
      listEl.appendChild(emptyState('Proactivity is in shadow mode', 'Peter is logging what he would suggest without showing it yet. Set PROACTIVITY_MODE=on to start the inbox.', 'moon'));
      return;
    }
    const shown = items.filter(i => filter === 'all' || (filter === 'unread' ? !i.read : ['important', 'critical'].includes(i.severity)));
    if (!shown.length) {
      listEl.appendChild(emptyState(filter === 'all' ? 'Nothing yet' : 'Nothing here',
        filter === 'all' ? 'After Peter sleeps or finishes research, what he noticed will appear here.' : 'Try another filter.', 'inbox'));
      return;
    }
    shown.forEach(i => listEl.appendChild(card(i)));
  }

  async function renderBudget(): Promise<void> {
    try {
      const r = await apiFetch('/api/insights/settings');
      if (!r.ok) throw new Error();
      const s = await r.json();
      const gap = Number(s.interrupt_gap_min ?? 45);
      const last = s.last_interrupt ? Number(s.last_interrupt) : null;
      const used = last !== null && gap > 0 && Date.now() / 1000 - last < gap * 60;
      clear(budgetEl);
      budgetEl.append(h('div', { class: 'lbl' }, 'Attention budget'),
        h('div', { class: 'ins-budget' }, h('b', null, gap === 0 ? 'Never' : used ? '1 of 1' : '0 of 1'),
          h('span', { class: 'dim ins-small' }, gap === 0 ? 'interruptions are off' : `interruptions used in the last ${gap} min`)),
        h('div', { class: 'ins-bar' }, h('i', { style: `width:${used ? 100 : 0}%` })),
        h('div', { class: 'ins-quiet muted ins-small' }, icon('moon', 14), `Quiet hours ${s.quiet_start}–${s.quiet_end}`));
    } catch { clear(budgetEl); budgetEl.appendChild(h('div', { class: 'dim ins-small' }, 'Budget unavailable.')); }
  }

  async function load(): Promise<void> {
    try {
      const r = await apiFetch('/api/insights?limit=100');
      if (!r.ok) throw new Error(String(r.status));
      const b = await r.json();
      items = b.insights ?? []; mode = b.mode ?? 'on';
      render();
    } catch {
      clear(listEl); listEl.appendChild(errorState('Could not load insights.', () => void load()));
    }
  }

  socket.onEvent((ev: MindEvent) => {
    if (ev.type !== 'insight') return;
    const i = ev as unknown as Insight;
    if (!items.some(x => x.id === i.id)) { items.unshift({ ...i, read: false, feedback: null }); render(); }
    if (ev['deliver'] === 'toast') void renderBudget();
  });
  async function renderSince(): Promise<void> {
    try {
      const r = await apiFetch('/api/report/morning?last_n=20');
      if (!r.ok) return;
      const entries = ((await r.json()).entries ?? []) as Array<Record<string, unknown>>;
      const notes = entries.map(e => ({ text: String(e['note'] ?? e['summary'] ?? e['step'] ?? '').trim(), ts: Number(e['ts'] ?? 0) }))
        .filter(n => n.text).slice(-5).reverse();
      if (!notes.length) return;
      sinceEl.replaceChildren(h('div', { class: 'lbl' }, 'Since your last visit'),
        h('ul', { class: 'ins-since-list' }, ...notes.map(n => h('li', null, n.text.length > 160 ? n.text.slice(0, 159) + '…' : n.text,
          n.ts ? h('time', { class: 'dim ins-small' }, ` · ${relTime(n.ts)}`) : null))));
      sinceEl.hidden = false;
    } catch { /* optional card */ }
  }

  void load();
  void renderBudget();
  void renderSince();
}
