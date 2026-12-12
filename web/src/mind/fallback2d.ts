/**
 * 2-D mind view: used automatically when WebGL is unavailable, or by choice
 * (Settings › Mind view › Quality: 2D). Draws the same snapshot (x/z plane of
 * the server layout) on a canvas: topics, clusters, edges and labels, with
 * click-to-focus and live highlights. No animation beyond short glows.
 */
import type { PeterSocket } from '../live/socket';
import { apiFetch } from '../api/client';
import { h, clear } from '../ui/dom';
import { icon } from '../ui/icons';
import type { GraphSnapshot, GraphNode } from './types';
import type { MindController } from '../lib/app';

const KIND_COL: Record<string, string> = { entity: '#5CD6E0', abstraction: '#7C93FF', curiosity: '#E5C34B', skill: '#B39DFF' };

export function mount2d(root: HTMLElement, socket: PeterSocket, reason: string): MindController {
  clear(root);
  root.classList.add('mind-root', 'mind-2d');
  const canvas = h('canvas', { class: 'mind-canvas', role: 'img', 'aria-label': 'Two-dimensional map of Peter\'s memory topics' }) as HTMLCanvasElement;
  const note = h('div', { class: 'mind-2d-note' }, icon('layers', 14), reason);
  const tip = h('div', { class: 'mind-2d-tip', hidden: true });
  root.append(canvas, note, tip);
  const ctx = canvas.getContext('2d')!;
  let nodes: GraphNode[] = [];
  let edges: GraphSnapshot['edges'] = [];
  let view = { cx: 0, cy: 0, scale: 10 };
  let focused: string | null = null;
  const glow = new Map<string, number>();
  let active = true;

  const toScreen = (p: [number, number, number]) => [canvas.clientWidth / 2 + (p[0] - view.cx) * view.scale,
    canvas.clientHeight / 2 + (p[2] - view.cy) * view.scale] as const;

  function fit(): void {
    if (!nodes.length) return;
    const xs = nodes.map(n => n.position[0]), zs = nodes.map(n => n.position[2]);
    const minX = Math.min(...xs, 0), maxX = Math.max(...xs, 0), minZ = Math.min(...zs, 0), maxZ = Math.max(...zs, 0);
    view.cx = (minX + maxX) / 2; view.cy = (minZ + maxZ) / 2;
    view.scale = Math.min(canvas.clientWidth / (maxX - minX + 8), canvas.clientHeight / (maxZ - minZ + 8));
  }

  function draw(): void {
    const w = canvas.clientWidth, hh = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(hh * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(hh * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hh);
    const pos = new Map(nodes.map(n => [n.id, n.position] as const));
    ctx.lineWidth = 1;
    for (const e of edges) {
      const a = e.src === 'self_peter' ? [0, 0, 0] as [number, number, number] : pos.get(e.src);
      const b = pos.get(e.dst);
      if (!a || !b) continue;
      const [ax, ay] = toScreen(a), [bx, by] = toScreen(b);
      ctx.strokeStyle = 'rgba(138,145,163,0.22)';
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
    }
    const [px, py] = toScreen([0, 0, 0]);
    ctx.fillStyle = '#7C93FF'; ctx.beginPath(); ctx.arc(px, py, 8, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#A3A9B8'; ctx.font = '11px Inter, sans-serif'; ctx.textAlign = 'center'; ctx.fillText('Peter', px, py + 22);
    for (const n of nodes) {
      const [x, y] = toScreen(n.position);
      const r = (n.kind === 'abstraction' ? 7 : n.kind === 'curiosity' ? 3 : 5) * Math.max(0.6, n.style?.scale ?? 1);
      const g = glow.get(n.id) ?? 0;
      ctx.globalAlpha = Math.max(0.35, n.style?.opacity ?? 1);
      ctx.fillStyle = KIND_COL[n.kind] ?? '#A3A9B8';
      if (g > 0 || n.id === focused) { ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = 16; }
      ctx.beginPath(); ctx.arc(x, y, r + g * 4, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0; ctx.globalAlpha = 1;
      if (n.kind === 'abstraction' || n.id === focused || (n.kind === 'entity' && view.scale > 14)) {
        ctx.fillStyle = n.id === focused ? '#E8EAF0' : '#C4C9D4';
        ctx.font = `${n.kind === 'abstraction' ? 600 : 400} 12px Inter, sans-serif`;
        ctx.fillText(n.label, x, y - r - 6);
      }
    }
  }

  let raf = 0;
  function loop(): void {
    raf = 0;
    let any = false;
    for (const [id, g] of glow) { const ng = g - 0.03; if (ng <= 0) glow.delete(id); else { glow.set(id, ng); any = true; } }
    draw();
    if (any && active) raf = requestAnimationFrame(loop);
  }
  const kick = () => { if (!raf && active) raf = requestAnimationFrame(loop); };

  async function load(): Promise<void> {
    try {
      const r = await apiFetch('/api/mind/snapshot?view=graph');
      if (!r.ok) return;
      const snap = await r.json() as GraphSnapshot;
      if (!Array.isArray(snap.nodes)) return;
      nodes = snap.nodes.filter(n => ['entity', 'abstraction', 'curiosity', 'skill'].includes(n.kind));
      edges = snap.edges ?? [];
      fit(); kick();
    } catch { /* keep the last picture */ }
  }

  canvas.addEventListener('click', e => {
    const r = canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    let best: GraphNode | null = null, bd = 14;
    for (const n of nodes) { const [x, y] = toScreen(n.position); const d = Math.hypot(x - mx, y - my); if (d < bd) { bd = d; best = n; } }
    focused = best?.id ?? null;
    tip.hidden = !best;
    if (best) { tip.textContent = `${best.label} · ${best.kind === 'entity' ? 'topic' : best.kind} · ${best.record_count ?? 0} records`; }
    kick();
  });
  canvas.addEventListener('wheel', e => { e.preventDefault(); view.scale *= e.deltaY < 0 ? 1.1 : 0.9; kick(); }, { passive: false });
  const ro = new ResizeObserver(() => kick());
  ro.observe(root);

  let reloadTimer = 0;
  const offEvents = socket.onEvent(ev => {
    if (['node_spawned', 'node_pruned', 'nodes_merged', 'sleep_end', 'research_done', 'curiosity_added'].includes(ev.type)) {
      window.clearTimeout(reloadTimer); reloadTimer = window.setTimeout(() => void load(), 900);
    }
    if (ev.type === 'traverse') { for (const id of (ev['path'] as string[] | undefined) ?? []) glow.set(id, 1); kick(); }
  });
  void load();

  const match = (q: string): GraphNode | null => {
    const t = q.trim().toLowerCase();
    return nodes.find(n => n.id === q) ?? nodes.find(n => n.label.toLowerCase() === t)
      ?? nodes.find(n => n.label.toLowerCase().includes(t)) ?? null;
  };
  return {
    mode: '2d',
    focus(target: string) {
      const n = match(target); if (!n) return null;
      focused = n.id; view.cx = n.position[0]; view.cy = n.position[2]; view.scale = Math.max(view.scale, 18); glow.set(n.id, 1); kick();
      return n.id;
    },
    async replayTurn(turnId: string) {
      const r = await apiFetch(`/api/mind/turn/${encodeURIComponent(turnId)}`).catch(() => null);
      const body = r && r.ok ? await r.json() : null;
      const evs = (body?.events ?? []) as Array<Record<string, unknown>>;
      for (const ev of evs) if (ev['type'] === 'traverse') for (const id of (ev['path'] as string[]) ?? []) glow.set(id, 1);
      kick();
      return evs.length > 0;
    },
    highlight(ids: string[]) { for (const id of ids) glow.set(id, 1); kick(); },
    home() { focused = null; fit(); kick(); },
    setActive(a: boolean) { active = a; if (a) kick(); },
    dispose() {
      active = false;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      window.clearTimeout(reloadTimer);
      ro.disconnect();
      offEvents();
    },
  };
}
