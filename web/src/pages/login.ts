/** Sign-in / create-account page (phase W): mind-field art on the left, a plain labelled form on the right. */
import { apiFetch } from '../api/client';
import { storeToken } from '../auth/token';
import { h, clear } from '../ui/dom';
import { icon, logo } from '../ui/icons';
import { motionReduced } from '../lib/config';

/** Mount the sign-in / create-account page; returns dispose() (stops the background animation and its listener). */
export function mount(root: HTMLElement): () => void {
  clear(root);
  let mode: 'signin' | 'signup' = 'signin';
  const canvas = h('canvas', { 'aria-hidden': 'true' }) as HTMLCanvasElement;
  const name = h('input', { id: 'name', type: 'text', autocomplete: 'name', placeholder: 'What should Peter call you?', maxlength: '60' }) as HTMLInputElement;
  const email = h('input', { id: 'email', type: 'email', autocomplete: 'username', placeholder: 'you@example.com', required: true }) as HTMLInputElement;
  const password = h('input', { id: 'password', type: 'password', autocomplete: 'current-password', required: true }) as HTMLInputElement;
  const nameField = h('div', { class: 'field', hidden: true }, h('label', { for: 'name' }, 'Name'), name);
  const pwHint = h('p', { class: 'muted', hidden: true }, 'At least 8 characters.');
  const title = h('h1', null, 'Sign in');
  const subtitle = h('p', { class: 'muted' }, 'Welcome back. Peter kept learning while you were away.');
  const err = h('div', { class: 'auth-error', role: 'alert', hidden: true });
  const btn = h('button', { class: 'btn btn-primary btn-lg', type: 'submit' }, 'Sign in') as HTMLButtonElement;
  const switchText = h('span', null, 'New here?');
  const switchBtn = h('button', { class: 'btn btn-link', type: 'button' }, 'Create an account') as HTMLButtonElement;
  const switchRow = h('p', { class: 'auth-switch muted' }, switchText, ' ', switchBtn);
  const form = h('form', { class: 'auth-form', novalidate: true },
    h('div', { class: 'auth-brand' }, logo(30), 'Peter'),
    h('div', null, title, subtitle),
    nameField,
    h('div', { class: 'field' }, h('label', { for: 'email' }, 'Email'), email),
    h('div', { class: 'field' }, h('label', { for: 'password' }, 'Password'), password, pwHint),
    err, btn, switchRow,
    h('div', { class: 'auth-foot' }, icon('lock', 14), 'Your memories stay on this server.'));
  root.appendChild(h('div', { class: 'auth' },
    h('div', { class: 'auth-art' }, canvas, h('div', { class: 'auth-copy' },
      h('h2', null, 'An assistant that remembers, sleeps on it, and gets curious.'),
      h('p', null, 'Every memory is a point in Peter\'s mind. Watch it grow as you work together.'))),
    h('div', { class: 'auth-panel' }, form)));
  const stop = drawField(canvas);

  function setMode(next: 'signin' | 'signup'): void {
    mode = next;
    const up = mode === 'signup';
    document.title = up ? 'Create account · Peter' : 'Sign in · Peter';
    title.textContent = up ? 'Create your account' : 'Sign in';
    subtitle.textContent = up ? 'Peter starts with a fresh memory that is yours alone.'
                              : 'Welcome back. Peter kept learning while you were away.';
    btn.textContent = up ? 'Create account' : 'Sign in';
    nameField.hidden = !up;
    pwHint.hidden = !up;
    password.autocomplete = up ? 'new-password' : 'current-password';
    switchText.textContent = up ? 'Already have an account?' : 'New here?';
    switchBtn.textContent = up ? 'Sign in' : 'Create an account';
    err.hidden = true;
    (up ? name : email).focus();
  }
  switchBtn.addEventListener('click', () => setMode(mode === 'signin' ? 'signup' : 'signin'));
  setMode('signin');
  // Hide "Create an account" when the server has sign-up closed (ALLOW_SIGNUP=false)
  apiFetch('/api/auth/config').then(r => (r.ok ? r.json() : null)).then(cfg => {
    if (cfg && cfg.signup === false) switchRow.hidden = true;
  }).catch(() => {});

  function showError(msg: string): void { err.textContent = msg; err.hidden = false; }

  form.addEventListener('submit', async e => {
    e.preventDefault();
    err.hidden = true;
    const up = mode === 'signup';
    if (!email.value.trim() || !password.value) { showError('Enter your email and password.'); return; }
    if (up && password.value.length < 8) { showError('Use a password of at least 8 characters.'); return; }
    btn.disabled = true; btn.textContent = up ? 'Creating account…' : 'Signing in…';
    try {
      const body = up
        ? { name: name.value.trim(), email: email.value.trim(), password: password.value }
        : { email: email.value.trim(), password: password.value };
      const res = await apiFetch(up ? '/api/auth/signup' : '/api/auth/login', { method: 'POST', body: JSON.stringify(body) });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        showError(typeof data.detail === 'string' ? data.detail
          : up ? 'Could not create the account.' : 'That email and password don\'t match.');
        return;
      }
      const { access_token } = await res.json();
      storeToken(access_token);
      stop();
      window.location.hash = '#/app/chat';
    } catch {
      showError('Can\'t reach the server. Check that it is running.');
    } finally {
      btn.disabled = false; btn.textContent = mode === 'signup' ? 'Create account' : 'Sign in';
    }
  });
  return stop;
}

/** A slow, cheap 2-D node field (no WebGL on the login page). */
function drawField(c: HTMLCanvasElement): () => void {
  const ctx = c.getContext('2d');
  if (!ctx) return () => {};
  const cols = ['#5CD6E0', '#7C93FF', '#B39DFF', '#E5A84B', '#4CC38A'];
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const clusters = cols.map((col, i) => ({ col, x: 0.25 + 0.5 * rnd(), y: 0.2 + 0.55 * rnd(), r: 0.08 + 0.05 * rnd(), i }));
  const pts = clusters.flatMap(cl => Array.from({ length: 22 }, () => {
    const a = rnd() * Math.PI * 2, d = Math.sqrt(rnd()) * cl.r;
    return { cl, x: cl.x + Math.cos(a) * d, y: cl.y + Math.sin(a) * d * 0.85, s: 1.2 + rnd() * 2.2, p: rnd() * 6 };
  }));
  let raf = 0, t = 0, alive = true;
  const frame = () => {
    if (!alive) return;
    const w = c.clientWidth, hh = c.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
    if (c.width !== w * dpr) { c.width = w * dpr; c.height = hh * dpr; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hh);
    t += 0.008;
    for (const p of pts) {
      ctx.strokeStyle = p.cl.col + '22';
      ctx.beginPath(); ctx.moveTo(p.cl.x * w, p.cl.y * hh); ctx.lineTo(p.x * w, p.y * hh); ctx.stroke();
    }
    for (const p of pts) {
      const tw = 0.55 + 0.45 * Math.sin(t * 2 + p.p);
      ctx.fillStyle = p.cl.col; ctx.globalAlpha = 0.35 + 0.5 * tw;
      ctx.beginPath(); ctx.arc(p.x * w, p.y * hh, p.s, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
    for (const cl of clusters) {
      ctx.fillStyle = cl.col; ctx.shadowColor = cl.col; ctx.shadowBlur = 14;
      ctx.beginPath(); ctx.arc(cl.x * w, cl.y * hh, 5, 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0;
    }
    if (!motionReduced()) raf = requestAnimationFrame(frame);
  };
  frame();
  const onResize = () => { if (motionReduced()) frame(); };
  window.addEventListener('resize', onResize);
  return () => { alive = false; cancelAnimationFrame(raf); window.removeEventListener('resize', onResize); };
}
