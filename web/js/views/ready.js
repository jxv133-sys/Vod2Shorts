import { api } from '../api.js';
import { act, h, plural, postDownload, toast } from '../util.js';

const REFRESH_MS = 6000;

export async function open(root) {
  let clips = [];
  let uploaded = false;
  const chosen = new Set();
  const download = h('button', { type: 'button', class: 'primary', onclick: () => {
    postDownload('/api/ready/download', { clip_ids: targets().map(c => c.clip_id).join(',') });
    toast(`Downloading ${plural(targets().length, 'folder')}`);
  } });
  const mark = h('button', { type: 'button', onclick: act(async () => {
    const ids = targets().map(c => c.clip_id);
    const back = uploaded;
    await api.markUploaded(ids, !back);
    chosen.clear();
    await load();
    toast(`${back ? 'Moved back' : 'Marked as uploaded'}: ${plural(ids.length, 'clip')}`, { label: 'Undo', run: async () => {
      try { await api.markUploaded(ids, back); await load(); } catch (err) { toast(err.message); }
    } });
  }) });
  const all = h('input', { type: 'checkbox', onchange: () => {
    chosen.clear();
    if (all.checked) finished().forEach(c => chosen.add(c.clip_id));
    draw();
  } });
  const tabs = [[false, 'Ready'], [true, 'Uploaded']].map(([value, label]) => h('button', {
    type: 'button', class: 'tab', onclick: () => { uploaded = value; chosen.clear(); draw(); } }, label));
  const grid = h('div', { class: 'shelf' });
  const bar = h('div', { class: 'toolbar' }, h('div', { class: 'tabs' }, tabs),
    h('label', { class: 'check' }, all, 'Select all'), h('div', { class: 'toolbar-end' }, mark, download));
  root.append(bar, grid);

  const listed = () => clips.filter(c => c.review === 'kept' && Boolean(c.uploaded_at) === uploaded);
  const finished = () => listed().filter(c => c.has_short);
  const targets = () => (chosen.size ? finished().filter(c => chosen.has(c.clip_id)) : finished());

  function draw() {
    const list = listed();
    for (const id of [...chosen]) if (!finished().some(c => c.clip_id === id)) chosen.delete(id);
    tabs.forEach((tab, i) => tab.setAttribute('aria-pressed', uploaded === (i === 1)));
    const count = targets().length;
    const what = chosen.size ? `${chosen.size} selected` : `all ${count}`;
    download.textContent = `Download ${what}`;
    mark.textContent = `${uploaded ? 'Move back' : 'Mark uploaded'}: ${what}`;
    download.disabled = mark.disabled = !count;
    all.checked = count > 0 && chosen.size === finished().length;
    all.indeterminate = chosen.size > 0 && !all.checked;
    if (!list.length) {
      grid.replaceChildren(h('div', { class: 'empty' }, h('p', {}, uploaded
        ? 'Nothing marked as uploaded yet.' : 'Nothing waiting. Clips you keep in Review land here.'),
      !uploaded && h('a', { class: 'button', href: '#review' }, 'Review clips')));
      return;
    }
    const focused = document.activeElement?.dataset?.focus;
    grid.replaceChildren(...list.map(card));
    if (focused) grid.querySelector(`[data-focus="${CSS.escape(focused)}"]`)?.focus();
  }

  function card(clip) {
    const box = h('input', { type: 'checkbox', checked: chosen.has(clip.clip_id), disabled: !clip.has_short,
      'data-focus': `box-${clip.clip_id}`, 'aria-label': `Select ${clip.title}`,
      onchange: () => { if (box.checked) chosen.add(clip.clip_id); else chosen.delete(clip.clip_id); draw(); } });
    const busy = ['queued', 'running'].includes(clip.short_status);
    const state = clip.has_short ? null : busy ? h('p', { class: 'dim' }, 'Making the Short…')
      : h('div', {}, h('p', { class: 'job-error' }, clip.short_error || 'The Short is missing.'),
        h('button', { type: 'button', onclick: act(async () => { await api.remake(clip.clip_id); await load(); }) }, 'Retry'));
    return h('article', { class: 'folder', 'data-chosen': chosen.has(clip.clip_id) ? '1' : null },
      h('label', { class: 'cover' }, box, h('img', { src: clip.thumbnail_url, alt: '', loading: 'lazy' })),
      h('h2', {}, clip.title),
      h('p', { class: 'dim tags' }, clip.hashtags.join(' ')),
      state,
      h('div', { class: 'folder-actions' },
        clip.has_short && h('button', { type: 'button', class: 'quiet', 'data-focus': `get-${clip.clip_id}`,
          onclick: () => postDownload('/api/ready/download', { clip_ids: clip.clip_id }) }, 'Download'),
        h('a', { class: 'button quiet', href: `#review?clip=${clip.clip_id}` }, 'Edit')));
  }

  let shown = '';
  let closed = false;
  async function load() {
    const fresh = await api.clips();
    if (closed) return;
    clips = fresh;
    const now = JSON.stringify(listed());
    if (now !== shown) { shown = now; draw(); }
  }
  await load();
  draw();
  const timer = setInterval(() => { if (!document.hidden) load().catch(() => {}); }, REFRESH_MS);
  return { close() { closed = true; clearInterval(timer); } };
}
