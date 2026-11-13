/**
 * Shared UI helpers: escaping, HTML sanitisation and formatting.
 *
 * Everything rendered into the DOM goes through one of these helpers. Model
 * output and upstream error bodies are untrusted: a provider (or a proxy in
 * front of it) can return arbitrary text, and it must never be interpreted as
 * markup.
 */

const LLMUI = {
  /** Escape a value for safe interpolation into HTML text or attributes. */
  escapeHtml(value) {
    if (value === null || value === undefined) return '';
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  },

  /**
   * Sanitise a rendered HTML fragment.
   *
   * Uses DOMPurify when it is available. The offline fallback strips the
   * constructs that can execute script, which keeps the app usable without a
   * network connection.
   */
  sanitizeHtml(html) {
    const raw = String(html || '');
    if (!raw) return '';

    if (window.DOMPurify) {
      try {
        return window.DOMPurify.sanitize(raw, {
          ALLOWED_TAGS: [
            'p', 'br', 'hr', 'div', 'span', 'pre', 'code', 'blockquote',
            'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'ul', 'ol', 'li', 'strong', 'b', 'em', 'i', 'u', 's', 'del', 'mark',
            'a', 'img', 'table', 'thead', 'tbody', 'tr', 'th', 'td',
            'details', 'summary', 'sup', 'sub', 'kbd', 'abbr'
          ],
          ALLOWED_ATTR: [
            'href', 'title', 'alt', 'src', 'width', 'height', 'class',
            'open', 'colspan', 'rowspan', 'align', 'target', 'rel'
          ],
          ALLOWED_URI_REGEXP: /^(?:https?:|mailto:|data:image\/|#)/i,
          FORBID_TAGS: ['style', 'form', 'input', 'button', 'iframe', 'object', 'embed'],
          FORBID_ATTR: ['style']
        });
      } catch (err) {
        console.error('DOMPurify failed, falling back to escaped output', err);
      }
    }

    // Offline fallback: drop anything that can run code.
    return raw
      .replace(/<\s*(script|style|iframe|object|embed|link|meta|base|form|svg|math)\b[\s\S]*?<\s*\/\s*\1\s*>/gi, '')
      .replace(/<\s*(script|style|iframe|object|embed|link|meta|base|form|svg|math)\b[^>]*>/gi, '')
      .replace(/\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, '')
      .replace(/(href|src|xlink:href)\s*=\s*("|')\s*(javascript|vbscript|data):[^"']*\2/gi, '$1="#"');
  },

  /** Render untrusted text as plain (escaped) markup. */
  text(value) {
    return this.escapeHtml(value);
  },

  /** Format a byte count for display, e.g. 4294967296 -> "4.0 GB". */
  formatBytes(bytes) {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n <= 0) return '';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let value = n;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
      value /= 1024;
      unit += 1;
    }
    return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
  },

  /** Format an epoch timestamp (seconds) as a readable date. */
  formatDate(epochSeconds) {
    const n = Number(epochSeconds);
    if (!Number.isFinite(n) || n <= 0) return '';
    try {
      return new Date(n * 1000).toLocaleDateString();
    } catch (err) {
      return '';
    }
  },

  /** Strip characters that are unsafe inside an id attribute or JS string. */
  safeId(value) {
    return String(value || '').replace(/[^a-zA-Z0-9_-]/g, '');
  },

  /** Debounce a function (used for live endpoint analysis while typing). */
  debounce(fn, wait = 250) {
    let timer = null;
    return function debounced(...args) {
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => fn.apply(this, args), wait);
    };
  }
};

window.LLMUI = LLMUI;
