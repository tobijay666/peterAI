/** Shared loading / empty / error states so no panel is ever blank. */
import { h } from './dom';
import { icon } from './icons';

export function skeleton(lines = 3): HTMLElement {
  const el = h('div', { class: 'skeleton', 'aria-busy': 'true', 'aria-label': 'Loading' });
  for (let i = 0; i < lines; i++) el.appendChild(h('div', { class: 'skeleton-line', style: `width:${90 - i * 15}%` }));
  return el;
}

export function emptyState(title: string, body: string, ic = 'spark'): HTMLElement {
  return h('div', { class: 'state state-empty' }, icon(ic, 22), h('div', { class: 'state-title' }, title),
    h('div', { class: 'state-body' }, body));
}

export function errorState(body: string, retry?: () => void): HTMLElement {
  return h('div', { class: 'state state-error', role: 'alert' }, icon('alert', 22),
    h('div', { class: 'state-title' }, 'Something went wrong'), h('div', { class: 'state-body' }, body),
    retry ? h('button', { class: 'btn btn-sm', type: 'button', onclick: retry }, icon('retry', 14), 'Try again') : null);
}
