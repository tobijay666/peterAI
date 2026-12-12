/** App-wide toasts (polite live region). */
import { h } from './dom';
import { icon } from './icons';

let host: HTMLElement | null = null;

function ensureHost(): HTMLElement {
  if (host && document.body.contains(host)) return host;
  host = h('div', { class: 'toasts', role: 'status', 'aria-live': 'polite' });
  document.body.appendChild(host);
  return host;
}

export interface ToastOpts { kind?: 'info' | 'success' | 'warning' | 'danger'; ms?: number; action?: { label: string; run: () => void } }

export function toast(text: string, opts: ToastOpts = {}): void {
  const kind = opts.kind ?? 'info';
  const ic = kind === 'success' ? 'check' : kind === 'danger' || kind === 'warning' ? 'alert' : 'bell';
  const el = h('div', { class: `toast toast-${kind}` }, icon(ic, 16), h('span', { class: 'toast-text' }, text));
  if (opts.action) {
    const a = opts.action;
    el.appendChild(h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { a.run(); el.remove(); } }, a.label));
  }
  const close = h('button', { class: 'ibtn ibtn-sm', type: 'button', 'aria-label': 'Dismiss', onclick: () => el.remove() }, icon('x', 14));
  el.appendChild(close);
  ensureHost().appendChild(el);
  window.setTimeout(() => el.remove(), opts.ms ?? 5000);
}
