/**
 * Memory growth panel — shows live memory stats as clean stat cards.
 *
 * Phase 6: polls /api/memory/stats every 30 s so the numbers update as
 * Peter learns during the session.
 */
import { apiFetch }     from '../api/client';
import type { PeterSocket, MindEvent } from '../live/socket';
import { h, clear } from '../ui/dom';
import { nsLabel } from './memoryBrowser';

// How often (ms) to re-fetch stats while the panel is open
const POLL_INTERVAL = 30_000;
const KIND_NAMES: Record<string, string> = {
  episode: 'Conversations', semantic: 'Facts', claim: 'Researched facts', finding: 'Findings', skill_trigger: 'Skills', legacy_finding: 'Older notes', task: 'Tasks',
};

interface MemoryStats {
  total:      number;
  limit:      number;
  namespaces: Record<string, number>;
  by_kind:    Record<string, number>;
}

/** Built with h() only (namespace names come from stored data). */
export function mount(root: HTMLElement, socket?: PeterSocket): void {
  clear(root);
  const totalEl = h('span', null, '–');
  const limitEl = h('span', { class: 'growth-usage-limit' }, '/ –');
  const barEl = h('div', { class: 'growth-progress-bar' });
  const bar = h('div', { class: 'growth-progress-wrap', role: 'progressbar', 'aria-label': 'Memory used',
    'aria-valuemin': '0', 'aria-valuemax': '100' }, barEl);
  const nsEl = h('div', { class: 'growth-ns-list' });
  const kindEl = h('div', { class: 'growth-kind-list' });
  root.appendChild(h('div', { class: 'growth-wrap' },
    h('div', { class: 'growth-usage-row' }, h('span', { class: 'growth-usage-label' }, 'Total memories'),
      h('span', { class: 'growth-usage-value' }, totalEl, ' ', limitEl)),
    bar,
    h('div', { class: 'growth-section-title' }, 'By source'), nsEl,
    h('div', { class: 'growth-section-title' }, 'By kind'), kindEl));

  async function refresh(): Promise<void> {
    if (!root.isConnected) { window.clearInterval(tid); return; }
    try {
      const res = await apiFetch('/api/memory/stats');
      if (!res.ok) return;
      renderStats(await res.json() as MemoryStats);
    } catch { /* network hiccup — ignore */ }
  }

  function renderStats(stats: MemoryStats): void {
    const { total, limit, namespaces, by_kind } = stats;
    totalEl.textContent = String(total);
    limitEl.textContent = `/ ${limit}`;
    const pct = limit > 0 ? Math.min(100, Math.round((total / limit) * 100)) : 0;
    barEl.style.width = `${pct}%`;
    bar.setAttribute('aria-valuenow', String(pct));
    barEl.classList.toggle('near-limit', total > limit * 0.9);

    const sortedNs = Object.entries(namespaces).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
    const nsMax = sortedNs[0]?.[1] ?? 1;
    nsEl.replaceChildren(...sortedNs.map(([ns, count]) => {
      const fill = h('div', { class: 'growth-ns-bar' });
      fill.style.width = `${Math.max(4, Math.round((count / Math.max(nsMax, 1)) * 100))}%`;
      return h('div', { class: 'growth-ns-row' }, h('span', { class: 'growth-ns-name', title: ns }, nsLabel(ns)),
        h('div', { class: 'growth-ns-bar-wrap' }, fill), h('span', { class: 'growth-ns-count' }, String(count)));
    }));
    kindEl.replaceChildren(...Object.entries(by_kind).sort((a, b) => b[1] - a[1]).slice(0, 8)
      .map(([kind, count]) => h('span', { class: 'chip chip-sm' }, `${KIND_NAMES[kind] ?? kind} · ${count}`)));
  }

  const tid = window.setInterval(() => void refresh(), POLL_INTERVAL);
  void refresh();
  if (socket) {
    socket.onEvent((ev: MindEvent) => {
      if (ev.type === 'learned' || ev.type === 'store' || ev.type === 'skill_created') void refresh();
    });
  }
}
