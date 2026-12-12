/**
 * Labels — HTML labels for the most-used nodes plus the hovered / focused one,
 * projected from 3-D each frame. Capped so the view stays readable.
 */
import * as THREE from 'three';
import type { GraphLayer } from './graphLayer';

const MAX_LABELS = 18;
const MAX_FAR = 10;          // cluster names (abstractions) shown from any distance
const NEAR = 22;             // topic names appear once the camera is this close

export class Labels {
  private el: HTMLDivElement;
  private pool: HTMLDivElement[] = [];
  private v = new THREE.Vector3();
  hovered: string | null = null;
  focused: string | null = null;

  constructor(parent: HTMLElement) {
    this.el = document.createElement('div');
    this.el.className = 'mind-labels';
    parent.appendChild(this.el);
  }

  private label(i: number): HTMLDivElement {
    while (this.pool.length <= i) {
      const d = document.createElement('div');
      d.className = 'mind-label';
      this.el.appendChild(d);
      this.pool.push(d);
    }
    return this.pool[i];
  }

  update(layer: GraphLayer, camera: THREE.Camera, w: number, h: number): void {
    // Level of detail: abstraction (cluster) names from far away, topic names up close
    const visible = layer.allNodes().filter(n => (n.kind === 'entity' || n.kind === 'abstraction') && layer.isVisible(n.id));
    const byUse = (a: { usage_score?: number }, b: { usage_score?: number }) => (b.usage_score ?? 0) - (a.usage_score ?? 0);
    const far = visible.filter(n => n.kind === 'abstraction').sort(byUse).slice(0, MAX_FAR);
    const near = visible.filter(n => {
      if (n.kind !== 'entity') return false;
      const p = layer.getPos(n.id);
      return Boolean(p && p.distanceTo(camera.position) < NEAR);
    }).sort(byUse);
    // a small memory: every topic is named (nothing is far enough away to need hiding)
    let ids = visible.length <= 24 ? visible.map(n => n.id)
      : [...far, ...near].slice(0, MAX_LABELS).map(n => n.id);
    // nothing close and no clusters yet: fall back to the most-used topics
    if (!ids.length) ids = visible.sort(byUse).slice(0, 8).map(n => n.id);
    for (const extra of [this.hovered, this.focused]) if (extra && !ids.includes(extra)) ids.push(extra);
    let i = 0;
    for (const id of ids) {
      const pos = layer.getPos(id);
      const n = layer.getNode(id);
      if (!pos || !n) continue;
      this.v.copy(pos).project(camera);
      if (this.v.z > 1 || this.v.z < -1) continue;
      const d = this.label(i++);
      d.textContent = n.label;
      d.className = `mind-label tier-${n.tier} kind-${n.kind}${id === this.hovered || id === this.focused ? ' active' : ''}`;
      d.style.transform = `translate(${((this.v.x + 1) / 2) * w}px, ${((1 - this.v.y) / 2) * h - 16}px) translate(-50%, -100%)`;
      d.style.display = 'block';
    }
    for (; i < this.pool.length; i++) this.pool[i].style.display = 'none';
  }
}
