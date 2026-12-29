// Small helpers. Everything from a VOD or the LLM goes through h() as text,
// never as HTML.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === 'class') el.className = value;
    else if (key === 'style') Object.assign(el.style, value);
    else if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (key in el && key !== 'list' && key !== 'form') el[key] = value;
    else el.setAttribute(key, value === true ? '' : value);
  }
  el.append(...children.flat(Infinity).filter(c => c !== null && c !== undefined && c !== false));
  return el;
}

export function clock(seconds) {
  const t = Math.max(0, Math.floor(seconds || 0));
  const two = n => String(n).padStart(2, '0');
  const hours = Math.floor(t / 3600);
  const rest = `${two(t % 60)}`;
  return hours ? `${hours}:${two(Math.floor(t / 60) % 60)}:${rest}` : `${Math.floor(t / 60)}:${rest}`;
}

/** A length of time in words, for how long something took. */
export function took(seconds) {
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  const minutes = Math.round(seconds / 60);
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

export function when(unix) {
  const date = new Date(unix * 1000);
  const time = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return date.toDateString() === new Date().toDateString()
    ? `today at ${time}`
    : `${date.toLocaleDateString([], { day: 'numeric', month: 'short' })} at ${time}`;
}

export function size(bytes) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

export const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

let toastTimer;
/** Show a short message; `action` is an optional {label, run}. */
export function toast(message, action) {
  const box = document.getElementById('toast');
  clearTimeout(toastTimer);
  box.replaceChildren(h('span', {}, message), action ? h('button', {
    type: 'button', onclick: () => { box.hidden = true; action.run(); },
  }, action.label) : '');
  box.hidden = false;
  toastTimer = setTimeout(() => { box.hidden = true; }, action ? 8000 : 4000);
}

/** Run a button's work once at a time and show any error. */
export function act(work) {
  return async event => {
    const button = event && event.currentTarget;
    if (button && button.tagName === 'BUTTON') {
      if (button.disabled) return;
      button.disabled = true;
      button.blur();
    }
    try {
      await work(event);
    } catch (err) {
      toast(err.message);
    } finally {
      if (button && button.tagName === 'BUTTON') button.disabled = false;
    }
  };
}

/** How far the channel that's clipped by itself has got, in a sentence or two. */
export function channelProgress(channel) {
  const done = channel.total ? `${channel.done} of ${plural(channel.total, 'VOD')} clipped` : 'No VODs yet';
  const rest = [channel.failed && `${channel.failed} failed`, channel.skipped && `${channel.skipped} skipped`];
  return [done, ...rest].filter(Boolean).join(', ');
}

export function field(label, control, hint) {
  const id = control.id || (control.id = `f${Math.random().toString(36).slice(2)}`);
  return h('div', { class: 'field' }, h('label', { htmlFor: id }, label), control,
    hint && h('p', { class: 'hint' }, hint));
}

export function select(options, value, props = {}) {
  const el = h('select', props, options.map(o => {
    const [val, text] = Array.isArray(o) ? o : [o, o];
    return h('option', { value: val }, String(text));
  }));
  el.value = value;
  return el;
}

/** Download by posting a form, so the browser streams the file to disk. */
export function postDownload(url, values) {
  const form = h('form', { method: 'post', action: url, hidden: true },
    Object.entries(values).map(([name, value]) => h('input', { type: 'hidden', name, value })));
  document.body.append(form);
  form.submit();
  form.remove();
}
