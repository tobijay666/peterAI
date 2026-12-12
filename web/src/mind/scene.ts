/**
 * Mind view — Peter's knowledge web in 3-D (spec Phase 5).
 *
 *  • Nodes: entity / abstraction / curiosity / skill / agent, sized, coloured and
 *    glowing by the server's usage style (high usage blooms, low usage is dull and
 *    faint, fading nodes shrink, pruned nodes dissolve into dust).
 *  • Recall: the camera flies to the matched node and a light pulse travels from
 *    Peter's core along the exact edges graph recall traversed, then on along the
 *    record-level vector links it followed into neighbouring collections.
 *  • Layout "graph" (default): the server's force-directed picture of the stored vector
 *    graph; every line is a stored edge, brighter = more similar, similar_to dashed.
 *  • Sleep: the scene dims; new nodes spawn, edges draw in, embeddings stream into
 *    abstractions, unused nodes fade and are pruned — all from live events.
 *  • Click a node to inspect it; double-click (or "View vectors") to fly into its
 *    collection's point cloud; Esc to come back.
 *
 * three.js is bundled (no CDN global); bloom uses three/examples/jsm.
 */
import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import type { PeterSocket, MindEvent } from '../live/socket';
import { apiFetch } from '../api/client';
import { CameraRig } from './camera';
import { Effects } from './effects';
import { EventPlayer } from './eventPlayer';
import { GraphLayer } from './graphLayer';
import { Inspector } from './inspector';
import { Labels } from './labels';
import { RecordsLayer } from './records';
import type { GraphEdge, GraphSnapshot, NodeStyle, VectorLink } from './types';
import { SELF_ID } from './types';
import { mount2d } from './fallback2d';
import { app, type MindController } from '../lib/app';
import { prefs, motionReduced, onPrefs } from '../lib/config';
import { h as el } from '../ui/dom';
import { icon } from '../ui/icons';

const AWAKE_BG = new THREE.Color(0x060610);
const SLEEP_BG = new THREE.Color(0x040a24);
const CURIOSITY_STYLE: NodeStyle = { tier: 'curiosity', scale: 0.35, emissive: 0.25, saturation: 0.6, opacity: 0.45 };
const SHOWN_KINDS = new Set(['entity', 'abstraction', 'curiosity', 'skill']);
const AGENT_NAMES = new Set(['researcher', 'librarian', 'qa', 'voice', 'filesystem', 'devops']);
const AGENT_HEX: Record<string, number> = {
  peter: 0x7c9eff, researcher: 0xff9f7c, librarian: 0xa8ff7c, filesystem: 0xffe07c,
  devops: 0xe07cff, qa: 0x7cefff, voice: 0xff7cca,
};

type MindState = 'awake' | 'thinking' | 'researching' | 'sleeping';

function webglAvailable(): boolean {
  try {
    const c = document.createElement('canvas');
    return Boolean(c.getContext('webgl2') || c.getContext('webgl'));
  } catch { return false; }
}

export async function mount(root: HTMLElement, socket: PeterSocket): Promise<void> {
  const quality = prefs().mindQuality;
  if (quality === '2d' || !webglAvailable()) {
    const why = quality === '2d' ? '2D view (Settings › Mind view)' : 'WebGL is unavailable here, so the mind is shown in 2D';
    app.registerMind(mount2d(root, socket, why));
    return;
  }
  try {
    await mount3d(root, socket, quality);
  } catch (err) {
    console.error('[Mind] 3-D view failed, falling back to 2D', err);
    root.textContent = '';
    app.registerMind(mount2d(root, socket, 'The 3-D view could not start, so the mind is shown in 2D'));
  }
}

async function mount3d(root: HTMLElement, socket: PeterSocket, quality: string): Promise<void> {
  root.classList.add('mind-root');
  root.replaceChildren();
  const ac = new AbortController();          // every window/document listener; aborted on dispose
  const { signal } = ac;

  // ── HUD ──────────────────────────────────────────────────── //
  const stateEl = el('span', { class: 'mind-state', 'data-state': 'awake', role: 'status' }, 'awake');
  const statsEl = el('span', { class: 'mind-hud-stats' });
  const replayChip = el('span', { class: 'mind-replay-chip', hidden: true });
  const hudLeft = el('div', { class: 'mind-hud-left' }, stateEl, statsEl, replayChip);
  const hudRight = el('div', { class: 'mind-hud-right' });
  const hud = el('div', { class: 'mind-hud' }, hudLeft, hudRight);
  const hbtn = (act: string, ic: string, label: string, text?: string) => el('button', { class: text ? 'mind-btn' : 'mind-btn mind-ibtn', type: 'button',
    'data-act': act, title: label, 'aria-label': label }, icon(ic, 15), text ? el('span', { class: 'mind-btn-text' }, text) : null);
  hudRight.append(hbtn('filters', 'filter', 'Filters'), hbtn('history', 'clock', 'Growth time-lapse'),
    hbtn('home', 'target', 'Reset view'), hbtn('sleep', 'moon', 'Run a sleep cycle now', 'Sleep now'));
  root.appendChild(hud);
  const warnEl = document.createElement('span');
  warnEl.className = 'mind-state';
  warnEl.dataset['state'] = 'warning';
  warnEl.title = 'The embedding model failed to load: vectors are random hashes, similarity is meaningless.';
  warnEl.textContent = 'embeddings degraded';
  warnEl.style.display = 'none';
  hudLeft.appendChild(warnEl);

  const toast = document.createElement('div');
  toast.className = 'mind-toast';
  root.appendChild(toast);
  const hint = document.createElement('div');
  hint.className = 'mind-hint';
  hint.textContent = 'No knowledge yet — ask Peter about something and watch it grow.';
  root.appendChild(hint);
  const lg = (cls: string, text: string) => el('span', null, el('i', { class: `lg ${cls}` }), text);
  const legend = el('div', { class: 'mind-legend' }, lg('lg-core', 'Peter'), lg('lg-entity', 'Topic'),
    lg('lg-abstraction', 'Cluster'), lg('lg-curiosity', 'Curiosity'), lg('lg-trace', 'Recall path'),
    el('span', { class: 'dim' }, 'bright = often used · faint = fading · dashed = similar meaning'));
  root.appendChild(legend);

  // ── filters ──────────────────────────────────────────────── //
  const KINDS: Array<[string, string, string]> = [['entity', 'Topics', 'lg-entity'], ['abstraction', 'Clusters', 'lg-abstraction'],
    ['curiosity', 'Curiosity questions', 'lg-curiosity'], ['skill', 'Skills', 'lg-skill']];
  const filters = el('div', { class: 'mind-filters', role: 'group', 'aria-label': 'Show in the mind', hidden: true },
    el('div', { class: 'mind-filters-title' }, 'Show'));
  for (const [kind, label, cls] of KINDS) {
    const cb = el('input', { type: 'checkbox', checked: true }) as HTMLInputElement;
    cb.addEventListener('change', () => { layer.setKindVisible(kind, cb.checked); updateStats(); });
    filters.appendChild(el('label', { class: 'mind-filter' }, cb, el('i', { class: `lg ${cls}` }), label));
  }
  root.appendChild(filters);

  // ── growth time-lapse bar ────────────────────────────────── //
  const tlPlay = el('button', { class: 'mind-btn mind-ibtn', type: 'button', 'aria-label': 'Pause time-lapse' }, icon('pause', 15));
  const tlFill = el('div', { class: 'mind-tl-fill' });
  const tlLabel = el('span', { class: 'mind-tl-label' }, 'Loading history…');
  const tlClose = el('button', { class: 'mind-btn mind-ibtn', type: 'button', 'aria-label': 'Close time-lapse' }, icon('x', 15));
  const tlBar = el('div', { class: 'mind-timelapse', hidden: true, role: 'region', 'aria-label': 'Growth time-lapse' },
    tlPlay, el('div', { class: 'mind-tl-text' }, el('b', null, 'Growth time-lapse'), tlLabel),
    el('div', { class: 'mind-tl-track', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100' }, tlFill), tlClose);
  root.appendChild(tlBar);

  // ── renderer / scene ─────────────────────────────────────── //
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  const maxRatio = quality === 'low' ? 1 : quality === 'high' ? Math.min(window.devicePixelRatio, 2) : Math.min(window.devicePixelRatio, 1.5);
  renderer.setPixelRatio(maxRatio);
  // bloom is the expensive pass: off for low quality and reduced motion
  let bloomOn = quality !== 'low' && !motionReduced();
  renderer.setSize(1, 1);
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.domElement.className = 'mind-canvas';
  root.insertBefore(renderer.domElement, hud);

  const scene = new THREE.Scene();
  const bg = AWAKE_BG.clone();
  let bgTarget = AWAKE_BG;
  scene.background = bg;
  scene.fog = new THREE.FogExp2(bg.getHex(), 0.012);

  const rig = new CameraRig(renderer.domElement);
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, rig.camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.75, 0.35, 0.95);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // Peter's core: where every recall pulse starts
  const coreMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(0x7c9eff).multiplyScalar(1.3), toneMapped: false });
  const core = new THREE.Mesh(new THREE.SphereGeometry(0.6, 32, 24), coreMat);
  scene.add(core);
  let coreFlash = 0;

  // Lines from Peter's core to each main subject ("Writing", "Investing"); the
  // topics then hang below their subject. Updated every frame so they follow nodes.
  let coreLinks: string[] = [];
  const MAX_CORE_LINKS = 64;
  const coreLinkPos = new Float32Array(MAX_CORE_LINKS * 6);
  const coreLinkGeo = new THREE.BufferGeometry();
  coreLinkGeo.setAttribute('position', new THREE.BufferAttribute(coreLinkPos, 3));
  coreLinkGeo.setDrawRange(0, 0);
  const coreLinkLines = new THREE.LineSegments(coreLinkGeo, new THREE.LineBasicMaterial({
    color: new THREE.Color(0x7c9eff).multiplyScalar(1.1), transparent: true, opacity: 0.75, toneMapped: false }));
  coreLinkLines.frustumCulled = false;
  scene.add(coreLinkLines);
  function updateCoreLinks(): void {
    let k = 0;
    for (const id of coreLinks) {
      const p = layer.getPos(id);
      if (!p || k >= MAX_CORE_LINKS) continue;
      coreLinkPos.set([0, 0, 0, p.x, p.y, p.z], k * 6);
      k++;
    }
    coreLinkGeo.setDrawRange(0, k * 2);
    (coreLinkGeo.attributes['position'] as THREE.BufferAttribute).needsUpdate = true;
  }
  const coreBase = new THREE.Color(0x7c9eff).multiplyScalar(1.3);
  const coreFlashColor = new THREE.Color();

  const layer = new GraphLayer();
  const effects = new Effects();
  const records = new RecordsLayer(root);
  scene.add(layer.root, effects.root, records.root);
  const labels = new Labels(root);
  const coreLabel = document.createElement('div');
  coreLabel.className = 'mind-label mind-core-label';
  coreLabel.textContent = 'Peter';
  root.appendChild(coreLabel);
  const coreProj = new THREE.Vector3();
  layer.onRemoved = (_id, at, color) => effects.dust(at, color);

  const inspector = new Inspector(root, {
    focus: id => { const p = layer.getPos(id); if (p) rig.focus(p); labels.focused = id; },
    showRecords: (id, coll) => void openRecords(id, coll),
    removed: id => layer.removeNode(id, true),
  });

  // ── state / HUD helpers ─────────────────────────────────── //
  let state: MindState = 'awake';
  function setState(s: MindState): void {
    state = s;
    stateEl.textContent = s;
    stateEl.dataset['state'] = s;
    if (s === 'sleeping') { bgTarget = SLEEP_BG; layer.setDim(0.6); }
    else { bgTarget = AWAKE_BG; if (!records.active) layer.setDim(1); }
  }
  let toastTimer = 0;
  function say(text: string, ms = 2600): void {
    toast.textContent = text;
    toast.classList.add('show');
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => toast.classList.remove('show'), ms);
  }
  function updateStats(): void {
    const all = layer.allNodes();
    const topics = all.filter(n => n.kind === 'entity').length;
    const abs = all.filter(n => n.kind === 'abstraction').length;
    const cur = all.filter(n => n.kind === 'curiosity').length;
    statsEl.textContent = `${topics} topics · ${abs} abstractions · ${cur} questions`;
    hint.style.display = topics + abs === 0 ? 'block' : 'none';
  }
  function flashCore(hex: number, amount = 1): void { coreFlashColor.setHex(hex).multiplyScalar(1.6); coreFlash = amount; }

  // ── data ─────────────────────────────────────────────────── //
  // "tree": connected topics as top-down tree diagrams (server-computed positions).
  // In tree mode the layout depends on the whole graph, so structural events
  // trigger a debounced re-fetch and nodes glide to their new places.
  let layoutMode = 'graph';
  // graph (force-directed vector graph), tree (flat diagrams) and cluster (3-D tree, similar
  // topics close) are laid out by the server: structural events trigger a debounced re-fetch
  // and the nodes glide to their new places
  function serverLaid(): boolean { return layoutMode === 'graph' || layoutMode === 'tree' || layoutMode === 'cluster'; }
  let firstFit = true;
  let relayoutTimer = 0;
  function scheduleRelayout(ms = 900): void {
    if (!serverLaid()) return;
    window.clearTimeout(relayoutTimer);
    relayoutTimer = window.setTimeout(() => void fetchSnapshot(), ms);
  }

  async function fetchSnapshot(): Promise<void> {
    try {
      const res = await apiFetch('/api/mind/snapshot?view=graph');
      if (!res.ok) { console.error('[Mind] snapshot failed', res.status, await res.text().catch(() => '')); return; }
      const snap = await res.json();
      if (snap.view !== 'graph' || !Array.isArray(snap.nodes)) {
        hint.textContent = 'Cognitive memory is off (config/cognition.yaml: enabled: false).';
        hint.style.display = 'block';
        return;
      }
      layer.setSnapshot(snap as GraphSnapshot);
      layoutMode = snap.layout ?? 'semantic';
      // graph: Peter's has_subject edges are in snap.edges (drawn from the core by the layer);
      // tree / cluster: the core lines come from core_links (also only stored edges)
      coreLinks = (layoutMode === 'tree' || layoutMode === 'cluster') && Array.isArray(snap.core_links) ? snap.core_links : [];
      warnEl.style.display = snap.cognition && snap.cognition.semantic_ok === false ? '' : 'none';
      // flat tree: re-frame on every change; 3-D graph / cluster: frame once, then leave the camera to the user
      if (serverLaid() && (layoutMode === 'tree' || firstFit)) {
        rig.fitTo((snap as GraphSnapshot).nodes.map(n => n.position), firstFit ? 0 : 900, layoutMode === 'tree');
        firstFit = false;
      }
      updateStats();
    } catch (err) {
      console.warn('[Mind] snapshot error', err);
    }
  }

  async function openRecords(nodeId: string, collection: string): Promise<void> {
    const center = layer.getPos(nodeId);
    if (!center) return;
    const n = await records.open(nodeId, collection, center);
    if (!n) { say('This collection has no vectors yet.'); return; }
    layer.setDim(0.25);
    rig.focus(center, 9, 900);
    say(`${n} vectors in ${collection} — hover to read, Esc to go back`, 4000);
  }
  function closeRecords(): void {
    if (!records.active) return;
    records.close();
    layer.setDim(state === 'sleeping' ? 0.6 : 1);
  }

  function nearPos(anchorId: string | null | undefined, r = 2.2): [number, number, number] {
    const a = anchorId ? layer.getPos(anchorId) : null;
    const base = a ?? new THREE.Vector3(0, 0, 0);
    const t = Math.random() * Math.PI * 2, u = Math.random() * 2 - 1, s = Math.sqrt(1 - u * u);
    const rr = a ? r : 6 + Math.random() * 4;
    return [base.x + rr * s * Math.cos(t), base.y + rr * u, base.z + rr * s * Math.sin(t)];
  }

  // ── event handling (sequenced by the player) ─────────────── //
  function onTraverse(ev: MindEvent): number {
    const path = (ev['path'] as string[] | undefined) ?? [];
    const edgeIds = (ev['edges'] as string[] | undefined) ?? [];
    if (!path.length) return 0;
    const order = new Map(path.map((id, i) => [id, i] as [string, number]));
    const viaEdge = new Set<string>();
    const hops: Array<[string, string]> = [];
    for (const eid of edgeIds) {
      const e = layer.edge(eid);
      if (!e) continue;
      const [a, b] = (order.get(e.src) ?? 99) <= (order.get(e.dst) ?? 99) ? [e.src, e.dst] : [e.dst, e.src];
      viaEdge.add(b);
      hops.push([a, b]);
    }
    const activation = (ev['activation'] as Record<string, number> | undefined) ?? {};
    const level = (id: string, fallback: number) => Math.max(0.25, Math.min(1, activation[id] ?? fallback));
    const matched = path.filter(id => !viaEdge.has(id) && layer.getPos(id));
    const origin = new THREE.Vector3(0, 0, 0);
    let first = 0;
    for (const id of matched) {
      first = Math.max(first, effects.pulse([origin, layer.getPos(id)!], 0xdff3ff, 520));
      layer.flash(id, 1);
    }
    window.setTimeout(() => {
      for (const [a, b] of hops) {
        const pa = layer.getPos(a), pb = layer.getPos(b);
        if (pa && pb) { effects.pulse([pa, pb], 0xc9b3ff, 420); layer.flash(b, level(b, 0.7)); }
      }
    }, first);
    // record-level vector links recall followed: a teal pulse from the hit's topic into the
    // neighbour collection whose record it pulled, and that neighbour flashes
    const vlinks = (ev['vector_links'] as VectorLink[] | undefined) ?? [];
    const vdelay = first + (hops.length ? 460 : 0);
    if (vlinks.length) {
      window.setTimeout(() => {
        const done = new Set<string>();
        for (const vl of vlinks) {
          const key = `${vl.from_node}>${vl.to_node}`;
          if (done.has(key)) continue;
          done.add(key);
          const pa = layer.getPos(vl.from_node), pb = layer.getPos(vl.to_node);
          if (pa && pb) { effects.pulse([pa, pb], 0x5fe3c0, 380); layer.flash(vl.to_node, 0.5 + 0.5 * vl.similarity); }
        }
      }, vdelay);
    }
    if (matched[0] && !records.active) {
      const p = layer.getPos(matched[0]);
      if (p) { rig.focus(p, 15, 800); labels.focused = matched[0]; }
    }
    flashCore(0xdff3ff, 0.8);
    return vdelay + (vlinks.length ? 420 : 0) + 200;
  }

  function handle(ev: MindEvent): number {
    switch (ev.type) {
      case 'turn_start': case 'llm_call': case 'tool_call':
        if (state === 'awake') setState('thinking');
        return 0;
      case 'turn_end':
        if (state === 'thinking') setState('awake');
        return 0;
      case 'traverse':
        return onTraverse(ev);
      case 'node_touched': {
        const id = ev['node_id'] as string;
        if (ev['style']) layer.updateStyle(id, ev['style'] as NodeStyle, {
          access_count: Number(ev['access_count'] ?? 0), usage_score: Number(ev['usage_score'] ?? 0),
          percentile: Number(ev['percentile'] ?? 0.5),
        });
        const p = layer.getPos(id);
        if (p) effects.ripple(p, rig.camera);
        if (inspector.nodeId === id) inspector.refresh();
        return 120;
      }
      case 'gap_detected': {
        setState('researching');
        const term = String(ev['term'] ?? '');
        say(`Knowledge gap: "${term}" — researching…`);
        const protoId = `gap_${term.toLowerCase().replace(/[^a-z0-9]+/g, '_')}`;
        if (!layer.getNode(protoId)) {
          layer.upsertNode({
            id: protoId,
            kind: 'entity',
            label: term,
            style: { tier: 'low', scale: 0.65, emissive: 0.8, saturation: 0.7, opacity: 0.75 },
            position: nearPos(null, 3.5),
            collection: null,
          }, true);
          updateStats();
        }
        return 200;
      }
      case 'research_step': {
        try { say(`Reading ${new URL(String(ev['url'])).hostname}…`, 1800); } catch { /* ignore */ }
        flashCore(0xff9f7c, 0.7);
        const nid = (ev['node_id'] as string | undefined) ?? (ev['topic_node_id'] as string | undefined);
        const p = nid ? layer.getPos(nid) : null;
        if (nid && p) {
          effects.pulse([new THREE.Vector3(0, 0, 0), p], 0xff9f7c, 400);
          layer.flash(nid, 0.6);
        }
        return 160;
      }
      case 'node_spawned': {
        // Only knowledge is drawn; agents (researcher, librarian…) and tasks are plumbing
        if (!SHOWN_KINDS.has(String(ev['kind'] ?? 'entity'))) return 0;
        // Helper agents (researcher, librarian…) are plumbing: never drawn, even as a topic node
        if (AGENT_NAMES.has(String(ev['label'] ?? '').trim().toLowerCase())) return 0;
        const id = ev['node_id'] as string;
        const label = String(ev['label'] ?? '');
        const protoId = `gap_${label.toLowerCase().replace(/[^a-z0-9]+/g, '_')}`;
        if (layer.getNode(protoId) && protoId !== id) {
          layer.removeNode(protoId, false);
        }
        // Tree mode: the node grows out of Peter's core, then the re-layout moves it into its tree
        const pos = serverLaid() ? [0, -2, 0] as [number, number, number]
          : (ev['position'] as [number, number, number] | null) ?? nearPos(null);
        layer.upsertNode({ id, kind: String(ev['kind'] ?? 'entity'), label,
          style: ev['style'] as NodeStyle, position: pos, collection: (ev['collection'] as string) ?? null }, true);
        updateStats();
        scheduleRelayout();
        if (state !== 'sleeping' && !serverLaid()) { const p = layer.getPos(id); if (p) rig.focus(p, 18, 700); }
        return 550;
      }
      case 'research_done': {
        const id = ev['node_id'] as string | null;
        if (id) {
          if (ev['position'] && !serverLaid()) layer.moveNode(id, ev['position'] as [number, number, number]);
          scheduleRelayout(300);
          if (ev['style']) layer.updateStyle(id, ev['style'] as NodeStyle);
          layer.flash(id, 1);
          say(`Learned ${ev['records']} facts about "${ev['topic']}"`);
        }
        if (state === 'researching') setState('awake');
        return 300;
      }
      case 'fact_stored': {
        // the topic fills fact by fact: a teal spark from Peter into the node
        const id = ev['node_id'] as string;
        const p = layer.getPos(id);
        if (p) { effects.pulse([new THREE.Vector3(0, 0, 0), p], 0x5fe3c0, 260); layer.flash(id, 0.8); }
        say(`Storing fact ${String(ev['n'] ?? '')} about "${String(ev['topic'] ?? '')}"`, 1200);
        if (inspector.nodeId === id) inspector.refresh();
        return 140;
      }
      case 'edges_reinforced': {
        // edges that carried useful activation get stronger: a gold pulse along each
        for (const eid of (ev['edges'] as string[] | undefined) ?? []) {
          const e = layer.edge(eid);
          if (!e) continue;
          const pa = e.src === SELF_ID ? new THREE.Vector3(0, 0, 0) : layer.getPos(e.src);
          const pb = e.dst === SELF_ID ? new THREE.Vector3(0, 0, 0) : layer.getPos(e.dst);
          if (pa && pb) effects.pulse([pa, pb], 0xffd966, 300);
        }
        return 200;
      }
      case 'thinking': {
        if (state === 'awake') setState('thinking');
        flashCore(0x9ab8ff, 0.35);
        return 0;
      }
      case 'edge_drawn': {
        const e: GraphEdge = { id: ev['edge_id'] as string, src: ev['src'] as string, dst: ev['dst'] as string,
          relation: ev['relation'] as string,
          weight: typeof ev['weight'] === 'number' ? ev['weight'] as number : null, primary: Boolean(ev['primary']) };
        const known = (id: string) => id === SELF_ID || Boolean(layer.getPos(id));
        if (!known(e.src) || !known(e.dst)) return 0;   // e.g. source nodes are not drawn
        layer.addEdge(e, true);
        scheduleRelayout();
        return 260;
      }
      case 'curiosity_added': {
        // A question about nothing Peter knows yet is queued without a node: nothing to draw
        if (!ev['node_id']) return 0;
        const id = ev['node_id'] as string;
        const topic = ev['topic_node_id'] as string | null;
        const pos = nearPos(topic, 2.2);
        layer.upsertNode({ id, kind: 'curiosity', label: String(ev['question'] ?? ''), style: CURIOSITY_STYLE,
          position: pos }, true);
        const edgeId = ev['edge_id'] as string | null | undefined;
        if (topic && edgeId) {   // only the stored curious_about edge, never a drawn-only line
          layer.addEdge({ id: edgeId, src: id, dst: topic, relation: 'curious_about' }, true);
          const topPos = layer.getPos(topic);
          const curPos = layer.getPos(id);
          if (topPos && curPos) effects.pulse([topPos, curPos], 0xffe07c, 320);
        }
        updateStats();
        scheduleRelayout();
        return 240;
      }
      case 'sleep_start':
        closeRecords();
        setState('sleeping');
        rig.goHome();
        say('Sleeping — consolidating memory', 3500);
        return 700;
      case 'sleep_phase':
        say(`Sleep: ${String(ev['name']).replace(/_/g, ' ')}`, 2000);
        return 350;
      case 'embedding_migrated': {
        const a = layer.getPos(ev['from_node'] as string), b = layer.getPos(ev['to_node'] as string);
        return a && b ? effects.stream(a, b, Number(ev['count'] ?? 4)) * 0.8 : 0;
      }
      case 'node_fading':
        if (ev['style']) layer.updateStyle(ev['node_id'] as string, ev['style'] as NodeStyle, { status: 'fading' });
        return 450;
      case 'node_pruned': {
        const id = ev['node_id'] as string;
        layer.flash(id, 0.6);
        layer.removeNode(id, true);
        if (inspector.nodeId === id) inspector.hide();
        window.setTimeout(updateStats, 1000);
        scheduleRelayout(1100);
        return 950;
      }
      case 'nodes_merged': {
        const gone = ev['merged'] as string;
        layer.flash(ev['keeper'] as string, 1);
        layer.removeNode(gone, true);
        if (inspector.nodeId === gone) inspector.hide();
        say(`Merged "${String(ev['merged_label'] ?? '')}" into "${String(ev['label'] ?? '')}"`);
        scheduleRelayout(900);
        return 600;
      }
      case 'layout_updated': {
        if (serverLaid()) { scheduleRelayout(); return 0; }
        for (const m of (ev['moves'] as Array<{ node_id: string; position: [number, number, number] }>) ?? []) {
          layer.moveNode(m.node_id, m.position);
        }
        return 1200;
      }
      case 'sleep_end':
        setState('awake');
        say('Awake — memory reorganised');
        window.setTimeout(() => void fetchSnapshot(), 1500);
        return 300;
      case 'store': case 'learned':
        flashCore(0x00ff88, 0.7);
        return 0;
      case 'skill_created':
        flashCore(0xffd966, 1);
        return 0;
      case 'delegate':
        flashCore(AGENT_HEX[String(ev['agent'] ?? 'peter')] ?? 0x888888, 0.8);
        return 0;
      default:
        return 0;
    }
  }

  const player = new EventPlayer(handle);
  let replaying = false;      // the growth time-lapse owns the scene; live events wait for the snapshot refresh
  let ghosting = false;       // a turn replay is showing: live events wait until it ends
  const liveBacklog: MindEvent[] = [];
  const offEvents = socket.onEvent(ev => {
    if (replaying) return;
    if (ghosting) { if (liveBacklog.length < 500) liveBacklog.push(ev); return; }
    player.push(ev);
  });

  // ── interaction ──────────────────────────────────────────── //
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  function setMouse(e: MouseEvent): void {
    const r = renderer.domElement.getBoundingClientRect();
    mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(mouse, rig.camera);
  }
  renderer.domElement.addEventListener('mousemove', e => {
    setMouse(e);
    if (records.active) {
      const r = renderer.domElement.getBoundingClientRect();
      records.hover(raycaster, e.clientX - r.left, e.clientY - r.top);
      return;
    }
    const id = layer.pick(raycaster);
    labels.hovered = id;
    renderer.domElement.style.cursor = id ? 'pointer' : '';
  });
  // A single click waits briefly so a double-click can claim the gesture
  // (otherwise the click's camera fly-to moves the node out from under the cursor).
  let clickTimer = 0;
  renderer.domElement.addEventListener('click', e => {
    setMouse(e);
    const id = layer.pick(raycaster);
    window.clearTimeout(clickTimer);
    if (!id) return;
    clickTimer = window.setTimeout(() => {
      labels.focused = id;
      const p = layer.getPos(id);
      if (p) rig.focus(p, 14, 700);
      void inspector.show(id);
    }, 260);
  });
  renderer.domElement.addEventListener('dblclick', e => {
    window.clearTimeout(clickTimer);
    setMouse(e);
    const id = layer.pick(raycaster);
    const n = id ? layer.getNode(id) : null;
    if (n?.collection) void openRecords(n.id, n.collection);
  });
  window.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || !active) return;
    if (records.active) { closeRecords(); rig.goHome(); } else inspector.hide();
  }, { signal });
  hud.querySelector('[data-act="home"]')!.addEventListener('click', () => { closeRecords(); rig.goHome(); });
  hud.querySelector('[data-act="filters"]')!.addEventListener('click', () => { filters.hidden = !filters.hidden; });
  hud.querySelector('[data-act="history"]')!.addEventListener('click', () => void runTimelapse());
  tlClose.addEventListener('click', () => stopTimelapse(true));
  tlPlay.addEventListener('click', () => {
    tlPaused = !tlPaused;
    tlPlay.replaceChildren(icon(tlPaused ? 'play' : 'pause', 15));
    tlPlay.setAttribute('aria-label', tlPaused ? 'Play time-lapse' : 'Pause time-lapse');
  });

  // ── growth time-lapse: replay structural history onto an empty mind ── //
  const STRUCTURAL = new Set(['node_spawned', 'edge_drawn', 'curiosity_added', 'research_done', 'nodes_merged',
    'node_pruned', 'node_fading', 'sleep_start', 'sleep_end']);
  let tlRun = 0;
  let tlPaused = false;
  async function runTimelapse(): Promise<void> {
    const run = ++tlRun;
    tlPaused = false;
    tlPlay.replaceChildren(icon('pause', 15));
    tlBar.hidden = false; tlFill.style.width = '0%'; tlLabel.textContent = 'Loading history…';
    let events: MindEvent[] = [];
    try {
      // filtered server-side, so the last 5000 STRUCTURAL events come back (not 5000 of anything)
      const res = await apiFetch(`/api/mind/replay?last_n=5000&types=${[...STRUCTURAL].join(',')}`);
      const body = await res.json();
      events = ((body.events ?? []) as MindEvent[]).filter(e => STRUCTURAL.has(e.type));
    } catch { /* handled below */ }
    if (run !== tlRun) return;
    if (!events.length) { tlLabel.textContent = 'No history recorded yet'; return; }
    player.stop();
    closeRecords(); inspector.hide();
    layer.clearAll(); updateStats();
    replaying = true;
    const t0 = Number(events[0].ts ?? 0), t1 = Number(events[events.length - 1].ts ?? t0);
    const fmt = (ts: number) => new Date(ts * 1000).toLocaleDateString([], { month: 'short', day: 'numeric' });
    for (let i = 0; i < events.length; i++) {
      while (tlPaused && run === tlRun) await new Promise(r => setTimeout(r, 120));
      if (run !== tlRun) return;
      const ev = events[i];
      const ms = Math.min(60, Number(handle(ev) ?? 0) * 0.12);
      tlFill.style.width = `${((i + 1) / events.length) * 100}%`;
      tlLabel.textContent = `${fmt(t0)} → ${fmt(Number(ev.ts ?? t1))}`;
      if (ms > 0) await new Promise(r => setTimeout(r, ms));
      else if (i % 8 === 0) await new Promise(r => setTimeout(r, 16));
    }
    tlLabel.textContent = `${fmt(t0)} → ${fmt(t1)} · done`;
    stopTimelapse(false);
  }
  function stopTimelapse(hide: boolean): void {
    tlRun++;
    replaying = false;
    player.resume();
    if (hide) tlBar.hidden = true;
    firstFit = true;
    void fetchSnapshot();
  }

  // ── replay one chat turn ("Show how Peter thought") ── //
  // A "ghost" replay: it only pulses and flashes nodes that exist now. It never
  // creates nodes, never changes styles and never changes the live state chip,
  // and live events wait until it has finished.
  function ghost(ev: MindEvent): number {
    switch (ev.type) {
      case 'traverse': return onTraverse(ev);
      case 'node_touched': {
        const id = ev['node_id'] as string;
        const p = layer.getPos(id);
        if (p) { effects.ripple(p, rig.camera); layer.flash(id, 0.8); }
        return 120;
      }
      case 'gap_detected': say(`Then: a knowledge gap on "${String(ev['term'] ?? '')}"`, 1800); return 300;
      case 'research_step': flashCore(0xff9f7c, 0.6); return 120;
      case 'research_done': {
        const id = ev['node_id'] as string | null;
        if (id && layer.getPos(id)) layer.flash(id, 1);
        return 200;
      }
      case 'context_injected': flashCore(0x00ff88, 0.5); return 120;
      default: return 0;
    }
  }
  let replayRun = 0;
  async function replayTurn(turnId: string): Promise<boolean> {
    let events: MindEvent[] = [];
    try {
      const res = await apiFetch(`/api/mind/turn/${encodeURIComponent(turnId)}`);
      if (res.ok) events = ((await res.json()).events ?? []) as MindEvent[];
    } catch { return false; }
    const useful = events.filter(e => ['traverse', 'node_touched', 'gap_detected', 'research_step',
      'research_done', 'context_injected'].includes(e.type));
    if (!useful.length) return false;
    const run = ++replayRun;
    ghosting = true;
    replayChip.hidden = false;
    replayChip.textContent = 'Replaying this answer';
    try {
      for (const ev of useful) {
        if (run !== replayRun || disposed) return true;
        const ms = ghost(ev);
        await new Promise(r => window.setTimeout(r, Math.max(150, ms)));
      }
      await new Promise(r => window.setTimeout(r, 600));
    } finally {
      if (run === replayRun) {
        ghosting = false;
        replayChip.hidden = true;
        for (const ev of liveBacklog.splice(0)) player.push(ev);
      }
    }
    return true;
  }
  hud.querySelector('[data-act="sleep"]')!.addEventListener('click', async () => {
    const res = await apiFetch('/api/mind/sleep', { method: 'POST', body: JSON.stringify({ mode: 'active' }) });
    const body = await res.json().catch(() => ({}));
    say(body.started ? 'Going to sleep…' : `Not now: ${body.reason ?? body.detail ?? 'unavailable'}`);
  });

  // ── frame loop ───────────────────────────────────────────── //
  let w = 1, h = 1;
  function onResize(): void {
    w = root.clientWidth; h = root.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    composer.setSize(w, h);
    bloom.setSize(w, h);
    rig.resize(w, h);
  }
  const ro = new ResizeObserver(onResize);
  ro.observe(root);
  requestAnimationFrame(onResize);

  const clock = new THREE.Clock();
  let t = 0;
  let active = true;            // false while the mind panel is off screen
  let fpsAcc = 0, fpsFrames = 0, slowSeconds = 0, degraded = false;
  function adapt(rawDt: number): void {
    if (quality !== 'adaptive' || degraded) return;
    fpsAcc += rawDt; fpsFrames++;
    if (fpsAcc < 1) return;
    const fps = fpsFrames / fpsAcc;
    fpsAcc = 0; fpsFrames = 0;
    slowSeconds = fps < 45 ? slowSeconds + 1 : 0;
    if (slowSeconds >= 3) {                 // 3 slow seconds in a row: drop to the cheap path for good
      degraded = true;
      bloomOn = false;
      renderer.setPixelRatio(1);
      onResize();
      console.info(`[Mind] adaptive quality: ${fps.toFixed(0)} fps, bloom off, pixel ratio 1`);
    }
  }
  // in-app "Reduce motion" (or the OS setting): no idle core pulse, no spin
  let still = motionReduced();
  const offPrefs = onPrefs(() => { still = motionReduced(); });
  let disposed = false;
  let rafId = 0;
  function frame(): void {
    if (disposed) return;
    rafId = requestAnimationFrame(frame);
    const rawDt = clock.getDelta();
    if (!active || document.hidden) return;     // paused: nothing on screen to draw
    adapt(rawDt);
    const dt = Math.min(0.05, rawDt);
    t += dt;
    bg.lerp(bgTarget, 1 - Math.exp(-dt * 2));
    (scene.fog as THREE.FogExp2).color.copy(bg);
    core.scale.setScalar(1 + (still ? 0 : 0.05 * Math.sin(t * 1.7)) + coreFlash * 0.3);
    coreMat.color.copy(coreBase).lerp(coreFlashColor, coreFlash);
    coreFlash = Math.max(0, coreFlash - dt * 1.5);
    if (!still && (state === 'thinking' || state === 'researching')) core.rotation.y += dt * 2;
    layer.update(dt);
    updateCoreLinks();
    effects.update(dt);
    rig.update(dt);
    labels.update(layer, rig.camera, w, h);
    coreProj.set(0, 0, 0).project(rig.camera);
    coreLabel.style.transform = `translate(${((coreProj.x + 1) / 2) * w}px, ${((1 - coreProj.y) / 2) * h + 14}px) translate(-50%, 0)`;
    if (bloomOn) composer.render(); else renderer.render(scene, rig.camera);
  }
  // Automation hook for the headless UI check: dev builds, or ?mindDebug in the URL only.
  const debugHook = import.meta.env.DEV || new URLSearchParams(window.location.search).has('mindDebug');
  if (debugHook) (window as unknown as { __peterMind?: unknown }).__peterMind = {
    layer, rig, player,
    replayTurn: (id: string) => replayTurn(id),
    state: () => state,
    screenPos(id: string): [number, number] | null {
      const p = layer.getPos(id);
      if (!p) return null;
      const v = p.clone().project(rig.camera);
      const r = renderer.domElement.getBoundingClientRect();
      return [r.left + ((v.x + 1) / 2) * r.width, r.top + ((1 - v.y) / 2) * r.height];
    },
  };

  // ── controller for the rest of the app ─────────────────── //
  const findNode = (q: string) => {
    const t = q.trim().toLowerCase();
    const all = layer.allNodes().filter(n => layer.isVisible(n.id));
    return all.find(n => n.id === q) ?? all.find(n => n.label.toLowerCase() === t)
      ?? all.find(n => n.label.toLowerCase().startsWith(t)) ?? all.find(n => n.label.toLowerCase().includes(t)) ?? null;
  };
  const controller: MindController = {
    mode: '3d',
    focus(target: string) {
      const n = findNode(target);
      if (!n) return null;
      const p = layer.getPos(n.id);
      if (p) { closeRecords(); rig.focus(p, 12, 600); labels.focused = n.id; layer.flash(n.id, 1); void inspector.show(n.id); }
      return n.id;
    },
    replayTurn,
    highlight(ids: string[]) { for (const id of ids) layer.flash(id, 0.8); },
    home() { closeRecords(); rig.goHome(); },
    setActive(a: boolean) { active = a; if (a) { clock.getDelta(); requestAnimationFrame(onResize); } },
    dispose() {
      if (disposed) return;
      disposed = true;
      tlRun++; replayRun++;
      cancelAnimationFrame(rafId);
      window.clearTimeout(relayoutTimer); window.clearTimeout(toastTimer); window.clearTimeout(clickTimer);
      ac.abort();
      ro.disconnect();
      offEvents();
      offPrefs();
      player.stop();
      try { rig.controls.dispose(); } catch { /* ignore */ }
      try { composer.dispose(); } catch { /* ignore */ }
      renderer.dispose();
      renderer.forceContextLoss();
      if (debugHook) delete (window as unknown as { __peterMind?: unknown }).__peterMind;
      root.replaceChildren();
    },
  };
  app.registerMind(controller);

  frame();
  await fetchSnapshot();
}
