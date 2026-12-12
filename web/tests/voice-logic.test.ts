// Unit tests for the pure voice-client logic (Q-16 drop logic, Q-24 push-to-talk recorder).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { PttRecorder, TurnFilter, INTERACTIVE_SELECTOR } from '../src/voice/logic';

const frame = (n: number, v = 0.1) => new Float32Array(n).fill(v);

test('push-to-talk: a silent gap in the middle does not split the hold', () => {
  const r = new PttRecorder(16000 * 30);
  r.start();
  for (let i = 0; i < 20; i++) r.push(frame(512, 0.2));     // speech
  for (let i = 0; i < 40; i++) r.push(frame(512, 0));       // > 1 s of silence (the VAD would have ended the utterance)
  for (let i = 0; i < 20; i++) r.push(frame(512, 0.2));     // more speech
  const out = r.stop();
  assert.ok(out);
  assert.equal(out!.length, 80 * 512);
  assert.equal(r.stop(), null);                             // one buffer per hold
});

test('push-to-talk: a short "yes" is kept, a click is dropped', () => {
  const r = new PttRecorder(16000 * 30);
  r.start(); for (let i = 0; i < 10; i++) r.push(frame(512)); // 320 ms
  assert.ok(r.stop());
  r.start(); r.push(frame(512));                              // 32 ms
  assert.equal(r.stop(), null);
});

test('push-to-talk: pre-roll keeps the first syllable, but only ~300 ms of it', () => {
  const r = new PttRecorder(16000 * 30);
  for (let i = 0; i < 100; i++) r.push(frame(512, 0.5));     // warm mic before the key goes down
  r.start();
  for (let i = 0; i < 10; i++) r.push(frame(512, 0.2));
  const out = r.stop()!;
  const pre = out.length - 10 * 512;
  assert.ok(pre >= 4800 - 512 && pre <= 4800 + 512, `pre-roll ${pre}`);
});

test('push-to-talk: capped at the maximum utterance length', () => {
  const r = new PttRecorder(16000);
  r.start(); for (let i = 0; i < 100; i++) r.push(frame(512));
  assert.ok(r.stop()!.length <= 16000);
});

test('turn filter: frames of an interrupted turn are dropped, the next turn plays', () => {
  const f = new TurnFilter();
  assert.ok(f.accept('t1'));
  assert.equal(f.interrupt(), 't1');
  assert.equal(f.accept('t1'), false);                        // late sentence/audio of t1
  assert.ok(f.accept('t2'));
  f.end('t2');
  assert.ok(f.accept('readaloud-3'));
});

test('space push-to-talk never fires on interactive elements', () => {
  for (const tag of ['a', 'button', 'summary', 'select', 'textarea', 'canvas', '[role=separator]', '[tabindex]']) {
    assert.ok(INTERACTIVE_SELECTOR.split(',').includes(tag), tag);
  }
});
