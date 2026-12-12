/**
 * Inspector — click a node to see its usage score, collection records with
 * sources and confidence, an embedding preview, edges and curiosity items.
 */
import { apiFetch } from '../api/client';
import { h } from '../ui/dom';
import type { NodeDetail } from './types';

const hostOf = (u: string): string => { try { return new URL(u).hostname; } catch { return u; } };

function ago(ts: number | null): string {
  if (!ts) return '—';
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 90) return 'just now';
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 172800) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}

export interface InspectorActions {
  focus: (nodeId: string) => void;
  showRecords: (nodeId: string, collection: string) => void;
  removed: (nodeId: string) => void;
}

/** Built with h() only: node labels, records and sources are model/web text. */
export class Inspector {
  readonly el: HTMLDivElement;
  private current: string | null = null;

  constructor(parent: HTMLElement, private actions: InspectorActions) {
    this.el = h('div', { class: 'mind-inspector-panel', role: 'region', 'aria-label': 'Node details' });
    this.el.style.display = 'none';
    parent.appendChild(this.el);
  }

  get nodeId(): string | null { return this.current; }

  hide(): void { this.el.style.display = 'none'; this.current = null; }

  private note(text: string): void { this.el.replaceChildren(h('div', { class: 'mi-loading', role: 'status' }, text)); }

  async show(nodeId: string): Promise<void> {
    this.current = nodeId;
    this.el.style.display = 'block';
    this.note('Loading…');
    let d: NodeDetail;
    try {
      const res = await apiFetch(`/api/mind/node/${encodeURIComponent(nodeId)}`);
      if (!res.ok) { this.note('This topic no longer exists.'); return; }
      d = await res.json();
    } catch {
      this.note('Could not load this topic. Check the connection and try again.');
      return;
    }
    if (this.current !== nodeId) return;
    this.render(d);
  }

  refresh(): void { if (this.current) void this.show(this.current); }

  private render(d: NodeDetail): void {
    const pct = d.usage.percentile === null ? '—' : `${Math.round(d.usage.percentile * 100)}th pct`;
    const conf = Math.round(d.confidence * 100);
    const parts: Node[] = [];
    const close = h('button', { class: 'mi-close', type: 'button', title: 'Close', 'aria-label': 'Close inspector',
      onclick: () => this.hide() }, '×');
    parts.push(h('div', { class: 'mi-head' },
      h('div', null,
        h('div', { class: 'mi-kind' }, d.kind === 'entity' ? 'topic' : d.kind, ' · ',
          h('span', { class: `mi-tier mi-tier-${d.tier.replace(/[^a-z_-]/gi, '')}` }, d.tier), d.pinned ? ' · pinned' : ''),
        h('div', { class: 'mi-title' }, d.label)),
      close));
    const stat = (v: string, l: string) => h('div', null, h('b', null, v), h('span', null, l));
    parts.push(h('div', { class: 'mi-grid' }, stat(d.usage.score.toFixed(3), 'usage score'), stat(pct, 'percentile'),
      stat(String(d.usage.access_count), 'recalls'), stat(ago(d.usage.last_accessed), 'last used')));
    const bar = h('i');
    bar.style.width = `${Math.max(0, Math.min(100, conf))}%`;
    parts.push(h('div', { class: 'mi-conf' }, h('span', null, `confidence ${conf}%`), h('div', { class: 'mi-bar' }, bar)));
    if (d.collection) {
      const coll = d.collection;
      parts.push(h('div', { class: 'mi-coll' }, `${coll.record_count} record${coll.record_count === 1 ? '' : 's'} `,
        h('button', { class: 'mi-btn', type: 'button', onclick: () => this.actions.showRecords(d.id, coll.name) }, 'View vectors')));
    }
    if (d.aliases.length) parts.push(h('div', { class: 'mi-aliases' }, `aka ${d.aliases.join(', ')}`));
    parts.push(h('h4', null, 'Embedding preview'));
    const r0 = d.records[0];
    parts.push(r0
      ? h('div', { class: 'mi-emb' }, h('code', null, `[${r0.embedding_preview.map(x => x.toFixed(3)).join(', ')}, …]`),
          h('span', null, `${r0.embedding_dims} dims · ‖v‖ ${r0.embedding_norm}`))
      : h('div', { class: 'dim' }, 'No vectors.'));
    if (d.records.length) {
      parts.push(h('h4', null, 'Records'), h('ul', { class: 'mi-list' }, ...d.records.map(r => h('li', { class: 'mi-rec' },
        h('div', { class: 'mi-rec-text' }, r.text),
        h('div', { class: 'mi-rec-meta' }, h('span', null, `conf ${Math.round(r.confidence * 100)}%`), h('span', null, r.trust),
          r.origin_node ? h('span', null, `from ${r.origin_node}`) : null,
          ...r.sources.filter(src => /^https?:\/\//i.test(src.url)).map(src => h('a', { href: src.url, target: '_blank',
            rel: 'noopener noreferrer' }, src.title || hostOf(src.url))))))));
    }
    if (d.edges.length) {
      parts.push(h('h4', null, 'Connections'), h('ul', { class: 'mi-list mi-edges' }, ...d.edges.slice(0, 30).map(e => h('li', null,
        h('span', { class: 'mi-rel' }, e.relation.replace(/_/g, ' ')), e.direction === 'out' ? ' → ' : ' ← ',
        h('a', { href: '#', onclick: (ev: Event) => { ev.preventDefault(); this.actions.focus(e.node_id); void this.show(e.node_id); } },
          e.label)))));
    }
    if (d.curiosity.length) {
      parts.push(h('h4', null, 'Curious about'), h('ul', { class: 'mi-list' }, ...d.curiosity.map(c => h('li', null, c.question, ' ',
        h('span', { class: 'dim' }, `(${c.priority.toFixed(2)})`)))));
    }
    if (['entity', 'abstraction'].includes(d.kind)) {
      const pin = h('button', { class: 'mi-btn', type: 'button', onclick: async () => {
        await apiFetch(`/api/mind/node/${encodeURIComponent(d.id)}/pin`, { method: 'POST', body: JSON.stringify({ pinned: !d.pinned }) });
        this.refresh();
      } }, d.pinned ? 'Unpin' : 'Pin');
      const actions = h('div', { class: 'mi-actions' });
      // Forget is destructive: a second, explicit in-panel step (no native dialog)
      const forget = h('button', { class: 'mi-btn mi-danger', type: 'button', onclick: () => {
        const yes = h('button', { class: 'mi-btn mi-danger', type: 'button', onclick: async () => {
          const res = await apiFetch(`/api/mind/node/${encodeURIComponent(d.id)}`, { method: 'DELETE' });
          if (res.ok) { this.actions.removed(d.id); this.hide(); } else msg.textContent = 'Could not forget this topic.';
        } }, 'Forget it');
        const no = h('button', { class: 'mi-btn', type: 'button', onclick: () => actions.replaceChildren(pin, forget) }, 'Cancel');
        const msg = h('span', { class: 'mi-confirm', role: 'alert' },
          `Forget "${d.label}" and its ${d.collection?.record_count ?? 0} records? The last sleep snapshot can restore it.`);
        actions.replaceChildren(msg, yes, no);
        yes.focus();
      } }, 'Forget');
      actions.append(pin, forget);
      parts.push(actions);
    }
    this.el.replaceChildren(...parts);
  }
}
