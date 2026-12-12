/**
 * Pure voice-client logic (no DOM, no audio), unit-tested in web/tests/.
 */

/**
 * Push-to-talk recorder: everything said while the key is held is ONE
 * utterance, whatever the voice-activity detector thinks of the pauses.
 * A short pre-roll (frames heard just before the key went down, while the
 * microphone was already warm) keeps the first syllable.
 */
export class PttRecorder {
  private frames: Float32Array[] = [];
  private samples = 0;
  private preroll: Float32Array[] = [];
  private prerollSamples = 0;
  recording = false;

  constructor(private readonly maxSamples: number, private readonly prerollMax = 4800 /* 300 ms at 16 kHz */,
              private readonly minSamples = 4000 /* 250 ms */) {}

  start(): void {
    this.frames = [...this.preroll];
    this.samples = this.prerollSamples;
    this.preroll = []; this.prerollSamples = 0;
    this.recording = true;
  }

  /** Every microphone frame (16 kHz mono float). */
  push(frame: Float32Array): void {
    const f = frame.slice();
    if (this.recording) {
      if (this.samples + f.length > this.maxSamples) return;      // cap: the server refuses longer anyway
      this.frames.push(f); this.samples += f.length;
      return;
    }
    this.preroll.push(f); this.prerollSamples += f.length;
    while (this.prerollSamples - (this.preroll[0]?.length ?? 0) >= this.prerollMax && this.preroll.length > 1) {
      this.prerollSamples -= this.preroll.shift()!.length;
    }
  }

  /** Key released: the whole hold as one buffer, or null if it was too short to be speech. */
  stop(): Float32Array | null {
    if (!this.recording) return null;
    this.recording = false;
    const out = new Float32Array(this.samples);
    let o = 0;
    for (const f of this.frames) { out.set(f, o); o += f.length; }
    this.frames = []; this.samples = 0;
    return out.length >= this.minSamples ? out : null;
  }

  get length(): number { return this.samples; }
}

/**
 * After a barge-in, frames of the interrupted turn that were already on the
 * wire must not be shown or played. Remembers interrupted turn ids.
 */
export class TurnFilter {
  private dropped = new Set<string>();
  private current: string | null = null;

  /** A sentence/audio frame of this turn arrived: true if it should be used. */
  accept(turnId: string | null | undefined): boolean {
    const id = turnId ?? '';
    if (id && this.dropped.has(id)) return false;
    if (id) this.current = id;
    return true;
  }

  /** The user talked over Peter: drop everything else of the current turn. */
  interrupt(): string | null {
    const id = this.current;
    if (id) this.dropped.add(id);
    if (this.dropped.size > 50) this.dropped = new Set([...this.dropped].slice(-20));
    return id;
  }

  /** A turn ended normally. */
  end(turnId: string | null | undefined): void { if (turnId && this.current === turnId) this.current = null; }
}

/** Where Space push-to-talk must NOT fire: anything focusable or interactive keeps its own Space. */
export const INTERACTIVE_SELECTOR =
  'a,button,summary,select,input,textarea,label,details,video,audio,canvas,iframe,[role=button],[role=separator],' +
  '[role=switch],[role=checkbox],[role=tab],[role=menuitem],[role=option],[role=slider],[role=combobox],[tabindex],[contenteditable]';
