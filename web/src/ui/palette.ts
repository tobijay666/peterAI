/**
 * Command palette (Ctrl+K): jump to a view, search memory, fly the mind to a
 * topic, start a sleep cycle. Keyboard-first, a real dialog element.
 */
import { h, clear } from './dom';
import { icon } from './icons';
import { app, type View } from '../lib/app';
import { apiFetch } from '../api/client';
import { toast } from './toast';

interface Cmd { label: string; hint?: string; ic: string; run: () => void }

let dialog: HTMLDialogElement | null = null;

function commands(q: string): Cmd[] {
  const views: Array<[View, string, string]> = [['chat', 'Chat', 'chat'], ['mind', 'Mind', 'mind'], ['memory', 'Memory', 'db'],
    ['insights', 'Insights', 'inbox'], ['settings', 'Settings', 'sliders']];
  const out: Cmd[] = [];
  const query = q.trim();
  if (query) {
    out.push({ label: `Ask Peter: "${query}"`, ic: 'chat', run: () => app.sendChat(query) });
    out.push({ label: `Search memory for "${query}"`, ic: 'search', run: () => app.navigate('memory', { query }) });
    out.push({ label: `Show "${query}" in the mind`, ic: 'target', run: async () => {
      app.navigate('mind');
      const m = await app.mind();
      if (!m.focus(query)) toast(`No topic matching "${query}" yet`, { kind: 'info' });
    } });
  }
  for (const [v, label, ic] of views) {
    if (!query || label.toLowerCase().includes(query.toLowerCase())) out.push({ label: `Go to ${label}`, ic, run: () => app.navigate(v) });
  }
  if (!query || 'sleep now consolidate'.includes(query.toLowerCase())) {
    out.push({ label: 'Sleep now', hint: 'Consolidate memory', ic: 'moon', run: async () => {
      const res = await apiFetch('/api/mind/sleep', { method: 'POST', body: JSON.stringify({ mode: 'active' }) });
      const b = await res.json().catch(() => ({}));
      toast(b.started ? 'Peter is going to sleep' : `Not now: ${b.reason ?? b.detail ?? 'unavailable'}`);
    } });
  }
  return out;
}

/** Close the palette if it is open (sign-out). */
export function closePalette(): void { dialog?.close(); dialog?.remove(); dialog = null; }

export function openPalette(): void {
  if (dialog?.open) return;
  dialog?.remove();
  const input = h('input', { class: 'palette-input', type: 'text', placeholder: 'Type a command or a topic…',
    'aria-label': 'Command', role: 'combobox', 'aria-expanded': 'true', 'aria-controls': 'palette-list', autocomplete: 'off' }) as HTMLInputElement;
  const list = h('ul', { class: 'palette-list', id: 'palette-list', role: 'listbox' });
  dialog = h('dialog', { class: 'palette', 'aria-label': 'Command palette' },
    h('div', { class: 'palette-head' }, icon('search', 18), input, h('span', { class: 'kbd' }, 'Esc')), list) as HTMLDialogElement;
  document.body.appendChild(dialog);
  let sel = 0;
  let cmds: Cmd[] = [];
  const close = () => { dialog?.close(); dialog?.remove(); dialog = null; };
  function render(): void {
    cmds = commands(input.value);
    sel = Math.min(sel, Math.max(0, cmds.length - 1));
    clear(list);
    cmds.forEach((c, i) => {
      const li = h('li', { class: `palette-item${i === sel ? ' sel' : ''}`, role: 'option', id: `pal-${i}`,
        'aria-selected': String(i === sel), onclick: () => { close(); c.run(); } }, icon(c.ic, 16), h('span', null, c.label),
        c.hint ? h('span', { class: 'dim' }, c.hint) : null);
      list.appendChild(li);
    });
    if (cmds.length) input.setAttribute('aria-activedescendant', `pal-${sel}`);
    else input.removeAttribute('aria-activedescendant');      // never point at an element that does not exist
  }
  input.addEventListener('input', () => { sel = 0; render(); });
  input.addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); sel = (sel + 1) % Math.max(1, cmds.length); render(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); sel = (sel - 1 + cmds.length) % Math.max(1, cmds.length); render(); }
    else if (e.key === 'Enter') { e.preventDefault(); const c = cmds[sel]; close(); c?.run(); }
  });
  dialog.addEventListener('close', () => { dialog?.remove(); dialog = null; });
  dialog.addEventListener('click', e => { if (e.target === dialog) close(); });
  render();
  dialog.showModal();
  input.focus();
}
