/**
 * WebSocket client for the live mind event stream (/ws/mind).
 *
 * - One connection per app session (shared across all panels)
 * - Reconnects with exponential backoff when the socket closes
 * - `listeners` is public so the replay panel can drive the same handlers
 */
import { getStoredToken } from '../auth/token';

export type MindEvent = {
  type:    string;
  user_id: string;
  turn_id: string;
  ts?:     number;
  [key: string]: unknown;
};

type Listener = (ev: MindEvent) => void;
export type SocketStatus = 'connecting' | 'open' | 'reconnecting' | 'closed';
type StatusListener = (s: SocketStatus) => void;

export class PeterSocket {
  /** Public so the replay panel can drive the same handlers */
  readonly listeners: Listener[] = [];

  private ws:       WebSocket | null = null;
  private _backoff: number           = 1000;
  private _closed = false;
  private _status: SocketStatus = 'connecting';
  private statusListeners: StatusListener[] = [];

  get status(): SocketStatus { return this._status; }

  /** Connection state changes (drives the topbar pill and the offline banner). */
  onStatus(fn: StatusListener): () => void {
    this.statusListeners.push(fn);
    fn(this._status);
    return () => { const i = this.statusListeners.indexOf(fn); if (i !== -1) this.statusListeners.splice(i, 1); };
  }

  private setStatus(s: SocketStatus): void {
    if (s === this._status) return;
    this._status = s;
    this.statusListeners.forEach(fn => { try { fn(s); } catch { /* ignore */ } });
  }

  /** Feed an event to every listener as if it came from the server (replays). */
  dispatch(ev: MindEvent): void {
    this.listeners.forEach(fn => { try { fn(ev); } catch { /* ignore */ } });
  }

  constructor() { this._connect(); }

  /** Register a listener; returns an unsubscribe function */
  onEvent(fn: Listener): () => void {
    this.listeners.push(fn);
    return () => {
      const i = this.listeners.indexOf(fn);
      if (i !== -1) this.listeners.splice(i, 1);
    };
  }

  private _connect(): void {
    const token = getStoredToken();
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const url   = `${proto}://${location.host}/ws/mind?token=${encodeURIComponent(token ?? '')}`;

    this.ws = new WebSocket(url);

    this.ws.onmessage = (e: MessageEvent) => {
      try {
        const ev: MindEvent = JSON.parse(e.data as string);
        if (ev.type === 'ping') return;          // keepalive — ignore
        this.dispatch(ev);
      } catch { /* malformed frame */ }
    };

    this.ws.onclose = () => {
      if (this._closed || !getStoredToken()) { this.setStatus('closed'); return; }  // signed out — stop reconnecting
      this.setStatus('reconnecting');
      setTimeout(() => {
        this._backoff = Math.min(this._backoff * 2, 30_000);
        this._connect();
      }, this._backoff);
    };

    this.ws.onopen = () => { this._backoff = 1000; this.setStatus('open'); };
  }

  close(): void { this._closed = true; this.ws?.close(); }
}
