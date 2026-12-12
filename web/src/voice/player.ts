/**
 * Gapless playback of int16 PCM chunks with an instant stop (barge-in).
 */
export class PcmPlayer {
  private ctx: AudioContext | null = null;
  private sources: AudioBufferSourceNode[] = [];
  private nextAt = 0;
  private startedAt = 0;
  onIdle: (() => void) | null = null;

  private context(): AudioContext {
    if (!this.ctx) this.ctx = new AudioContext();
    if (this.ctx.state === 'suspended') void this.ctx.resume();
    return this.ctx;
  }

  /** Must be called from a user gesture once, so browsers allow audio. */
  unlock(): void { this.context(); }

  get playing(): boolean { return this.sources.length > 0; }

  /** Milliseconds of audio actually heard since the current answer started. */
  heardMs(): number {
    if (!this.ctx || !this.startedAt) return 0;
    return Math.max(0, (this.ctx.currentTime - this.startedAt) * 1000);
  }

  enqueue(pcm: ArrayBuffer, sampleRate: number): void {
    const ctx = this.context();
    const i16 = new Int16Array(pcm);
    if (!i16.length) return;
    const buf = ctx.createBuffer(1, i16.length, sampleRate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const at = Math.max(ctx.currentTime + 0.02, this.nextAt);
    if (!this.sources.length && !this.startedAt) this.startedAt = at;
    src.start(at);
    this.nextAt = at + buf.duration;
    this.sources.push(src);
    src.onended = () => {
      this.sources = this.sources.filter(s => s !== src);
      if (!this.sources.length) { this.startedAt = 0; this.onIdle?.(); }
    };
  }

  /** Stop everything now. */
  stop(): void {
    for (const s of this.sources) { try { s.onended = null; s.stop(); } catch { /* already stopped */ } }
    this.sources = [];
    this.nextAt = 0;
    this.startedAt = 0;
  }
}

/** Float32 [-1, 1] at 16 kHz → little-endian int16 PCM. */
export function toPcm16(f32: Float32Array): ArrayBuffer {
  const out = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i++) {
    const s = Math.max(-1, Math.min(1, f32[i]));
    out[i] = s < 0 ? s * 32768 : s * 32767;
  }
  return out.buffer;
}
