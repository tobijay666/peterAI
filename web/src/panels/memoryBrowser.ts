/**
 * Memory browser: search, filter and curate what Peter remembers.
 *
 *  • Usage meter (total / limit)
 *  • Source chips: only namespaces that hold memories, with human names
 *    ("Peter", "Henna" for the knowledge collection k_henna)
 *  • Search with debounce, sort, kind filter
 *  • Per memory: expand, pin / unpin, delete (inline confirmation)
 *  • "Clear unpinned" lives behind a "More" menu and an explicit confirmation
 *  • Refreshes on "learned", "store" and "skill_created" events
 *
 * Built with h() only: memory text is user/model text and is inserted as text.
 */
import { apiFetch } from '../api/client';
import type { PeterSocket, MindEvent } from '../live/socket';
import { h, clear } from '../ui/dom';
import { icon } from '../ui/icons';
import { emptyState, errorState, skeleton } from '../ui/states';
import { toast } from '../ui/toast';

const KIND_LABELS: Record<string, string> = {
  episode: 'Conversation', semantic: 'Fact', claim: 'Researched fact', finding: 'Finding', skill_trigger: 'Skill', legacy_finding: 'Older note', task: 'Task',
};

interface MemItem {
  id: string; document: string; namespace: string; agent: string;
  importance: number; pinned: boolean; kind: string; score: number;
}
interface MemStats { total: number; limit: number; namespaces: Record<string, number>; by_kind: Record<string, number> }

let externalSearch: ((q: string) => void) | null = null;

/** Run a search from outside the panel (command palette). */
export function search(q: string): void { externalSearch?.(q); }

/** "k_wedding_henna" → "Wedding henna"; "peter" → "Peter". */
export function nsLabel(ns: string): string {
  const raw = ns.startsWith('k_') ? ns.slice(2) : ns;
  const words = raw.replace(/[_-]+/g, ' ').trim();
  return words ? words[0].toUpperCase() + words.slice(1) : ns;
}

function importanceLabel(v: number): string {
  return v >= 0.7 ? 'High importance' : v >= 0.4 ? 'Medium importance' : 'Low importance';
}

export function mount(root: HTMLElement, socket?: PeterSocket): void {
  clear(root);
  let currentNs = '__all__';
  let lastResults: MemItem[] = [];
  let debounceTimer = 0;

  // ── usage ── //
  const usageFill = h('div', { class: 'mem-usage-fill' });
  const usageLabel = h('span', { class: 'mem-usage-label' }, 'Loading…');
  const usage = h('div', { class: 'mem-usage' }, h('div', { class: 'mem-usage-bar' }, usageFill), usageLabel);

  // ── source chips (filled from stats) ── //
  const tabs = h('div', { class: 'mem-tabs', role: 'group', 'aria-label': 'Show memories from' });

  // ── controls ── //
  const queryEl = h('input', { class: 'mem-search-input', type: 'search', placeholder: 'Search memories…',
    'aria-label': 'Search memories' }) as HTMLInputElement;
  const sortEl = h('select', { class: 'mem-select', 'aria-label': 'Sort by' },
    h('option', { value: 'score' }, 'Relevance'), h('option', { value: 'importance' }, 'Importance'),
    h('option', { value: 'recent' }, 'Newest')) as HTMLSelectElement;
  const kindFiltEl = h('select', { class: 'mem-select', 'aria-label': 'Filter by kind' },
    h('option', { value: '' }, 'All kinds'),
    ...Object.entries(KIND_LABELS).map(([k, v]) => h('option', { value: k }, v))) as HTMLSelectElement;
  const searchBtn = h('button', { class: 'btn btn-sm', type: 'button', onclick: () => void doSearch() }, icon('search', 14), 'Search');

  // destructive bulk action: behind a menu and a confirmation
  const more = h('details', { class: 'mem-more' }, h('summary', { class: 'btn btn-sm btn-ghost', 'aria-label': 'More actions' }, 'More'));
  const moreBody = h('div', { class: 'mem-more-body' });
  more.appendChild(moreBody);
  function resetMore(): void {
    moreBody.replaceChildren(h('button', { class: 'btn btn-sm btn-danger', type: 'button', onclick: confirmClear }, 'Clear unpinned…'));
  }
  function confirmClear(): void {
    const where = currentNs === '__all__' ? 'every source' : nsLabel(currentNs);
    const yes = h('button', { class: 'btn btn-sm btn-danger', type: 'button', onclick: () => void clearUnpinned() }, 'Delete them');
    moreBody.replaceChildren(h('p', { class: 'mem-confirm', role: 'alert' },
      `Delete all unpinned memories in ${where}? This cannot be undone.`), yes,
      h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { resetMore(); more.open = false; } }, 'Cancel'));
    yes.focus();
  }
  resetMore();

  const controls = h('div', { class: 'mem-controls' }, queryEl, sortEl, kindFiltEl, searchBtn, more);
  const listEl = h('ul', { class: 'mem-list', 'aria-live': 'polite' });
  root.appendChild(h('div', { class: 'mem-browser' }, usage, tabs, controls, listEl));

  function setList(node: Node): void { listEl.replaceChildren(h('li', { class: 'mem-state' }, node)); }

  // ── data ── //
  async function refreshUsage(): Promise<void> {
    try {
      const res = await apiFetch('/api/memory/stats');
      if (!res.ok) return;
      const stats = await res.json() as MemStats;
      const pct = Math.min(100, (stats.total / Math.max(stats.limit, 1)) * 100);
      usageFill.style.width = `${pct}%`;
      usageFill.style.background = pct > 90 ? 'var(--danger)' : pct > 70 ? 'var(--warn)' : 'var(--success)';
      usageLabel.textContent = `${stats.total} of ${stats.limit} memories`;
      renderTabs(stats.namespaces ?? {});
    } catch { /* keep the old numbers */ }
  }

  function renderTabs(namespaces: Record<string, number>): void {
    const withData = Object.entries(namespaces).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
    if (currentNs !== '__all__' && !withData.some(([ns]) => ns === currentNs)) currentNs = '__all__';
    const chip = (ns: string, label: string, count?: number) => {
      const on = ns === currentNs;
      return h('button', { class: `chip chip-btn${on ? ' chip-on' : ''}`, type: 'button', 'aria-pressed': String(on),
        title: ns === '__all__' ? 'All sources' : ns,
        onclick: () => { currentNs = ns; renderTabs(namespaces); void doSearch(); } },
        label, count !== undefined ? h('span', { class: 'dim' }, ` ${count}`) : null);
    };
    tabs.replaceChildren(chip('__all__', 'All'), ...withData.map(([ns, n]) => chip(ns, nsLabel(ns), n)));
  }

  async function doSearch(): Promise<void> {
    const q = queryEl.value.trim();
    setList(skeleton(3));
    try {
      const nsParam = currentNs !== '__all__' ? `&ns=${encodeURIComponent(currentNs)}` : '';
      const res = await apiFetch(`/api/memory/search?q=${encodeURIComponent(q || '*')}&n=100${nsParam}`);
      if (!res.ok) throw new Error(String(res.status));
      const body = await res.json();
      lastResults = (body.results ?? []) as MemItem[];
      renderList();
    } catch {
      setList(errorState('Memory search failed.', () => void doSearch()));
    }
  }

  function filtered(): MemItem[] {
    let items = [...lastResults];
    if (currentNs !== '__all__') items = items.filter(i => i.namespace === currentNs);
    if (kindFiltEl.value) items = items.filter(i => i.kind === kindFiltEl.value);
    if (sortEl.value === 'importance') items.sort((a, b) => b.importance - a.importance);
    else if (sortEl.value === 'recent') items.reverse();   // the server returns newest last
    return items;
  }

  async function clearUnpinned(): Promise<void> {
    const nsParam = currentNs !== '__all__' ? `?namespace=${encodeURIComponent(currentNs)}` : '';
    try {
      const res = await apiFetch(`/api/memory/clear${nsParam}`, { method: 'DELETE' });
      if (!res.ok) throw new Error(String(res.status));
      const body = await res.json();
      toast(`Deleted ${body.deleted ?? 0} memories`, { kind: 'success' });
      if (!nsParam) {
        // a full reset also emptied the chat, insights and the mind: reload so nothing on
        // screen still shows what Peter has forgotten
        setTimeout(() => location.reload(), 900);
        return;
      }
      void refreshUsage(); void doSearch();
    } catch {
      toast('Could not clear memories', { kind: 'danger' });
    }
    resetMore(); more.open = false;
  }

  function renderList(): void {
    const items = filtered();
    if (!items.length) {
      setList(emptyState('No memories found', queryEl.value.trim() ? 'Try a different search.' : 'Peter has not stored anything here yet.', 'db'));
      return;
    }
    listEl.replaceChildren(...items.map(renderItem));
  }

  function renderItem(item: MemItem): HTMLElement {
    const doc = item.document ?? '';
    const long = doc.length > 140;
    const text = h('div', { class: 'mem-doc-preview' }, long ? doc.slice(0, 140) + '…' : doc);
    const pinFlag = h('span', { class: 'chip chip-sm mem-pin-flag', hidden: !item.pinned }, icon('pin', 12), 'Pinned');
    const head = h('div', { class: 'mem-item-head' },
      h('span', { class: `chip chip-sm mem-kind kind-${item.kind.replace(/[^a-z_]/gi, '')}` }, KIND_LABELS[item.kind] ?? item.kind),
      h('span', { class: 'chip chip-sm', title: item.namespace }, nsLabel(item.namespace)),
      h('span', { class: 'mem-imp' }, importanceLabel(item.importance ?? 0)), pinFlag);
    const li = h('li', { class: `mem-item${item.pinned ? ' mem-item--pinned' : ''}` }, head, text);
    if (long) {
      let open = false;
      const toggle = h('button', { class: 'btn btn-sm btn-ghost', type: 'button', 'aria-expanded': 'false', onclick: () => {
        open = !open;
        text.textContent = open ? doc : doc.slice(0, 140) + '…';
        toggle.textContent = open ? 'Show less' : 'Show more';
        toggle.setAttribute('aria-expanded', String(open));
      } }, 'Show more');
      li.appendChild(toggle);
    }
    const actions = h('div', { class: 'mem-item-actions' });
    const pin = h('button', { class: 'btn btn-sm', type: 'button', onclick: async () => {
      const res = await apiFetch('/api/memory/pin', { method: 'POST', body: JSON.stringify({ memory_id: item.id, pinned: !item.pinned }) });
      if (!res.ok) { toast('Could not change the pin', { kind: 'danger' }); return; }
      item.pinned = !item.pinned;
      li.classList.toggle('mem-item--pinned', item.pinned);
      pinFlag.hidden = !item.pinned;
      pin.textContent = item.pinned ? 'Unpin' : 'Pin';
    } }, item.pinned ? 'Unpin' : 'Pin');
    const del = h('button', { class: 'btn btn-sm btn-danger', type: 'button', onclick: () => {
      const yes = h('button', { class: 'btn btn-sm btn-danger', type: 'button', onclick: async () => {
        const res = await apiFetch(`/api/memory/${encodeURIComponent(item.id)}`, { method: 'DELETE' });
        if (res.ok) { li.remove(); void refreshUsage(); return; }
        const body = await res.json().catch(() => ({}));
        toast(String(body.detail ?? 'Delete failed (pinned memories cannot be deleted).'), { kind: 'danger' });
        actions.replaceChildren(pin, del);
      } }, 'Delete it');
      actions.replaceChildren(h('span', { class: 'mem-confirm' }, 'Delete this memory for good?'), yes,
        h('button', { class: 'btn btn-sm', type: 'button', onclick: () => actions.replaceChildren(pin, del) }, 'Cancel'));
      yes.focus();
    } }, 'Delete');
    actions.append(pin, del);
    li.appendChild(actions);
    return li;
  }

  queryEl.addEventListener('input', () => {
    window.clearTimeout(debounceTimer);
    debounceTimer = window.setTimeout(() => void doSearch(), 350);
  });
  sortEl.addEventListener('change', renderList);
  kindFiltEl.addEventListener('change', renderList);

  if (socket) {
    socket.onEvent((ev: MindEvent) => {
      if (ev.type === 'learned' || ev.type === 'store' || ev.type === 'skill_created') {
        void refreshUsage();
        if (!queryEl.value.trim()) void doSearch();   // never interrupt an active search
      }
    });
  }

  externalSearch = (q: string) => { queryEl.value = q; void doSearch(); queryEl.focus(); };
  void refreshUsage();
  void doSearch();
}
