/**
 * Model output → safe HTML. markdown-it never passes raw HTML through
 * (html: false) and DOMPurify strips anything unexpected, so a model that
 * emits <script> or onerror= cannot run code in the page.
 */
import MarkdownIt from 'markdown-it';
import DOMPurify from 'dompurify';

const md = new MarkdownIt({ html: false, linkify: true, breaks: false, typographer: false });

// Links open in a new tab and never get access to window.opener
const defaultLink = md.renderer.rules.link_open ?? ((t, i, o, _e, s) => s.renderToken(t, i, o));
md.renderer.rules.link_open = (tokens, idx, options, env, self) => {
  tokens[idx].attrSet('target', '_blank');
  tokens[idx].attrSet('rel', 'noopener noreferrer');
  return defaultLink(tokens, idx, options, env, self);
};

export function renderMarkdown(text: string): DocumentFragment {
  const html = DOMPurify.sanitize(md.render(text ?? ''), {
    ALLOWED_TAGS: ['p', 'br', 'strong', 'em', 'code', 'pre', 'ul', 'ol', 'li', 'a', 'blockquote',
      'h1', 'h2', 'h3', 'h4', 'table', 'thead', 'tbody', 'tr', 'th', 'td', 'hr', 'del', 's'],
    ALLOWED_ATTR: ['href', 'target', 'rel'],
    ALLOWED_URI_REGEXP: /^(?:https?:|mailto:)/i,
  });
  const t = document.createElement('template');
  t.innerHTML = html;
  // Copy buttons on code blocks
  t.content.querySelectorAll('pre').forEach(pre => {
    const wrap = document.createElement('div');
    wrap.className = 'code-wrap';
    pre.replaceWith(wrap);
    wrap.appendChild(pre);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'code-copy';
    btn.textContent = 'Copy';
    btn.setAttribute('aria-label', 'Copy code');
    btn.addEventListener('click', () => {
      void navigator.clipboard?.writeText(pre.textContent ?? '').then(() => {
        btn.textContent = 'Copied'; setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
      });
    });
    wrap.appendChild(btn);
  });
  return t.content;
}

export interface Citation { url: string; host: string }

/** Pull the URLs out of a trailing "Sources:" block so they can be shown as chips. */
export function extractSources(text: string): { body: string; sources: Citation[] } {
  const m = /\n\s*\**sources?\**\s*:?\**\s*\n([\s\S]+)$/i.exec(text ?? '');
  const block = m ? m[1] : '';
  const urls = Array.from(new Set((block.match(/https?:\/\/[^\s)\]>]+/g) ?? []).map(u => u.replace(/[.,;]+$/, ''))));
  const sources: Citation[] = [];
  for (const url of urls) {
    try { sources.push({ url, host: new URL(url).hostname.replace(/^www\./, '') }); } catch { /* skip */ }
  }
  return { body: m && sources.length ? text.slice(0, m.index) : text, sources };
}
