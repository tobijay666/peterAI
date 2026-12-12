import '@fontsource/inter/400.css';
import '@fontsource/inter/500.css';
import '@fontsource/inter/600.css';
import '@fontsource/inter/700.css';
import '@fontsource/jetbrains-mono/400.css';
import './styles.css';
import './ui/app.css';
/**
 * Peter AI — web client entry point. Hash router so the app works without a
 * server re-writing URLs:  #/login · #/app/<view>
 */
import { getStoredToken } from './auth/token';

let mountedApp = false;
let disposeApp: (() => void) | null = null;
let disposeLogin: (() => void) | null = null;
function route(): void {
  const hash = window.location.hash || '';
  const token = getStoredToken();
  const root = document.getElementById('app')!;

  if (hash.startsWith('#/app') && !token) { window.location.hash = '#/login'; return; }
  if ((hash === '' || hash === '#/' || hash === '#/login') && token) { window.location.hash = '#/app/chat'; return; }

  if (hash.startsWith('#/app')) {
    if (mountedApp) return;            // the shell routes its own views
    mountedApp = true;
    disposeLogin?.();
    disposeLogin = null;
    import('./pages/app').then(m => {
      if (!mountedApp) return;         // signed out while the chunk loaded
      disposeApp = m.mount(root);
    }).catch(showFatal);
  } else {
    // leaving the app (sign-out, expired token): tear the old shell down completely
    mountedApp = false;
    disposeApp?.();
    disposeApp = null;
    disposeLogin?.();
    import('./pages/login').then(m => { disposeLogin = m.mount(root); }).catch(showFatal);
  }
}

function showFatal(err: unknown): void {
  console.error(err);
  const root = document.getElementById('app')!;
  root.textContent = '';
  const box = document.createElement('div');
  box.className = 'state state-error';
  box.setAttribute('role', 'alert');
  box.textContent = 'Peter could not load. Refresh the page; if it keeps happening, check that the server is running.';
  root.appendChild(box);
}

window.addEventListener('hashchange', route);
route();
