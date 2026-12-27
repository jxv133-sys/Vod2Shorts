import { api } from './api.js';
import { h } from './util.js';
import * as newBatch from './views/new.js';
import * as ready from './views/ready.js';
import * as review from './views/review.js';
import * as settings from './views/settings.js';

// Each view: open(root, params) → {update(overview), close()}
const views = { new: newBatch, review, ready, settings };
const titles = { new: 'New batch', review: 'Review', ready: 'Ready', settings: 'Settings' };
const POLL_MS = 2500;

let current = null;
let latest = null;
let opening = 0;

async function show() {
  const [name, query = ''] = location.hash.slice(1).split('?');
  const key = views[name] ? name : 'new';
  const turn = ++opening;
  current?.close?.();
  current = null;
  document.title = `${titles[key]} – Vod2Shorts`;
  for (const link of document.querySelectorAll('nav a')) {
    if (link.dataset.view === key) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  const root = h('div', { class: `view view-${key}` });
  document.getElementById('view').replaceChildren(root);
  try {
    const opened = await views[key].open(root, new URLSearchParams(query));
    if (turn !== opening) { opened?.close?.(); return; } // moved on meanwhile
    current = opened;
    if (latest) current?.update?.(latest);
  } catch (err) {
    if (turn !== opening) return;
    root.replaceChildren(h('div', { class: 'empty' }, h('p', {}, err.message),
      h('button', { type: 'button', onclick: show }, 'Try again')));
  }
}

function badge(id, count) {
  const el = document.getElementById(id);
  el.hidden = !count;
  el.textContent = count;
}

export async function refresh() {
  try {
    latest = await api.overview();
    document.getElementById('offline').hidden = true;
    badge('count-review', latest.to_review);
    badge('count-ready', latest.ready);
    current?.update?.(latest);
  } catch (err) {
    document.getElementById('offline').hidden = !err.offline;
  }
}

async function poll() {
  if (!document.hidden) await refresh();
  setTimeout(poll, POLL_MS);
}

window.addEventListener('hashchange', show);
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
document.querySelector('.skip').addEventListener('click', event => {
  event.preventDefault(); // "#view" isn't one of the page's addresses
  document.getElementById('view').focus();
});
show();
poll();
