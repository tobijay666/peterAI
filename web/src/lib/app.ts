/**
 * Cross-panel wiring: the chat asks the mind to replay a turn, the palette
 * asks the mind to fly somewhere, an insight asks the app to change view.
 * Panels register what they offer here instead of importing each other.
 */
export type View = 'chat' | 'mind' | 'memory' | 'insights' | 'settings';

export interface MindController {
  /** Ease the camera to a node id or the best label match; returns the node id found. */
  focus(target: string): string | null;
  /** Replay one chat turn's events in the mind ("Show how Peter thought"). */
  replayTurn(turnId: string): Promise<boolean>;
  /** Glow these nodes gently (insights). */
  highlight(nodeIds: string[]): void;
  home(): void;
  setActive(active: boolean): void;
  /** Stop rendering and release the WebGL context, listeners and timers (sign-out). */
  dispose(): void;
  readonly mode: '3d' | '2d';
}

export interface VoiceTurnHooks {
  userSaid(text: string): void;
  sentence(text: string): void;
  end(text: string, interrupted: boolean, turnId: string | null): void;
}

type Navigate = (v: View, opts?: { query?: string }) => void;

let mindResolve: (m: MindController) => void = () => {};
let mindReady: Promise<MindController>;
let mindCurrent: MindController | null = null;
function freshMind(): void {
  mindCurrent = null;
  mindReady = new Promise<MindController>(r => { mindResolve = r; });
}
freshMind();
let navigateImpl: Navigate = () => {};

export const app = {
  mind: (): Promise<MindController> => mindReady,
  /** The mind if it is already mounted (never waits). */
  mindNow: (): MindController | null => mindCurrent,
  registerMind(m: MindController): void { mindCurrent = m; mindResolve(m); },
  navigate(v: View, opts?: { query?: string }): void { navigateImpl(v, opts); },
  setNavigator(fn: Navigate): void { navigateImpl = fn; },
  /** Send a chat message as if typed (insight actions, palette). Set by the chat panel. */
  sendChat: (_text: string): void => {},
  /** Where the voice control puts its mic button in the composer. */
  micSlot: null as HTMLElement | null,
  /** Chat-side hooks the voice control calls so spoken turns appear in the conversation. */
  voiceTurn: null as VoiceTurnHooks | null,
  /** Read text aloud (set by the voice control when TTS is available); onDone runs when it stops. */
  speak: null as ((text: string, onDone?: () => void) => void) | null,
  /** Stop a read-aloud now. */
  stopSpeaking: null as (() => void) | null,
  /** The latest "while you were away" digest not yet shown (set by the shell). */
  digest: null as Digest | null,
  /** The chat panel shows a digest card through this (set while the chat is mounted). */
  digestHook: null as ((d: Digest) => void) | null,
  /**
   * Forget everything a mounted shell registered (sign-out). The next mount
   * registers a fresh mind, chat and voice; nothing points at the old ones.
   */
  reset(): void {
    freshMind();
    navigateImpl = () => {};
    app.sendChat = () => {};
    app.micSlot = null;
    app.voiceTurn = null;
    app.speak = null;
    app.stopSpeaking = null;
    app.digest = null;
    app.digestHook = null;
  },
};

export interface Digest { since: number; count: number; titles: string[]; ids: string[] }
