// What the channel clips next, with a pause.
import { api } from '../api.js';
import { act, channelProgress, h, plural, toast } from '../util.js';

// YouTube only says roughly when a video went up
const day = unix => new Date(unix * 1000).toLocaleDateString([], { day: 'numeric', month: 'short', year: 'numeric' });

export function channelQueue() {
  const title = h('h2');
  const progress = h('p', { class: 'dim' });
  const state = h('p', { class: 'up-next-state', role: 'status' });
  const note = h('p', { class: 'job-error' });
  const list = h('ol');
  const skipped = h('ul');
  const skippedBox = h('details', { class: 'fold' }, h('summary'), skipped);
  const stopNow = h('button', { type: 'button', onclick: change(() => api.pauseChannel(true)) }, 'Stop it now');
  const pause = h('button', { type: 'button', onclick: change(() => (now.paused ? api.resumeChannel() : api.pauseChannel(false))) });
  const more = h('button', { type: 'button', class: 'quiet', onclick: act(async () => { all = !all; await draw(); }) });
  const el = h('section', { class: 'up-next', 'aria-label': 'Up next', hidden: true },
    h('header', {}, h('div', {}, title, progress), h('div', { class: 'up-next-buttons' }, stopNow, pause)),
    state, note, list, more, skippedBox);
  let now = {};
  let shown = '';
  let all = false;

  function change(work) {
    return act(async () => { await update(await work()); });
  }

  const row = (video, ...buttons) => h('li', {}, h('a', { href: `https://www.youtube.com/watch?v=${video.id}`, target: '_blank', rel: 'noreferrer' }, video.title),
    h('span', { class: 'dim' }, day(video.timestamp)), h('span', { class: 'up-next-buttons' }, buttons));
  const move = (video, action, label, done) => h('button', { type: 'button', class: 'quiet', 'aria-label': `${label}: ${video.title}`,
    onclick: change(async () => { const view = await api.moveInChannel(video.id, action); toast(done); return view; }) }, label);

  async function draw() {
    const full = all ? await api.channelQueue() : { left: now.up_next, skipped: [] };
    list.replaceChildren(...full.left.map((video, i) => row(video,
      i > 0 && move(video, 'first', 'Move to top', 'Moved to the top'), move(video, 'skip', 'Skip', 'Skipped'))));
    skipped.replaceChildren(...full.skipped.map(video => row(video, move(video, 'restore', 'Put back', 'Back on the list'))));
    skippedBox.hidden = !full.skipped.length;
    skippedBox.firstChild.textContent = `${plural(full.skipped.length, 'skipped VOD')}`;
    more.hidden = !now.skipped && now.left <= now.up_next.length;
    more.textContent = all ? 'Show less' : now.left > now.up_next.length ? `Show all ${now.left}` : 'Show skipped ones';
  }

  async function update(next) {
    const text = JSON.stringify(next);
    if (text === shown) return;
    shown = text;
    now = next;
    el.hidden = !now.url;
    if (!now.url) return;
    title.replaceChildren('Up next from ', h('a', { href: '#settings' }, now.name));
    progress.textContent = channelProgress(now);
    pause.textContent = now.paused ? 'Resume' : 'Pause';
    stopNow.hidden = !now.paused || !now.running || now.stopping;
    state.textContent = now.stopping ? `Stopping “${now.running}”. It goes back to the top of the list.`
      : now.paused ? (now.running ? `Pausing when “${now.running}” is done.` : 'Paused. Links you paste still run.')
        : now.left ? '' : 'All caught up. New uploads start by themselves.';
    state.hidden = !state.textContent;
    note.textContent = now.note || '';
    note.hidden = !now.note;
    await draw();
  }

  return { el, update };
}
