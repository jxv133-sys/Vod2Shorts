import { api } from '../api.js';
import { act, h, plural, postDownload, toast, when } from '../util.js';

const REFRESH_MS = 6000;

export async function open(root) {
  let clips = [];
  let youtube = {};
  let tab = 'ready';
  const chosen = new Set();
  const upload = h('button', { type: 'button', class: 'primary', onclick: act(async () => {
    const waiting = tab === 'queue';
    const { changed, problem } = await api.queueUpload(targets().map(c => c.clip_id), !waiting);
    chosen.clear();
    await load();
    toast(problem || `${waiting ? 'Taken out of the queue' : 'Added to the upload queue'}: ${plural(changed, 'clip')}`);
  }) });
  const download = h('button', { type: 'button', onclick: () => {
    postDownload('/api/ready/download', { clip_ids: targets().map(c => c.clip_id).join(',') });
    toast(`Downloading ${plural(targets().length, 'folder')}`);
  } });
  const mark = h('button', { type: 'button', onclick: act(async () => {
    const ids = targets().map(c => c.clip_id);
    const back = tab === 'uploaded';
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
  const tabs = [['ready', 'Ready'], ['queue', 'Upload queue'], ['uploaded', 'Uploaded']].map(([value, label]) =>
    h('button', { type: 'button', class: 'tab', 'data-tab': value,
      onclick: () => { tab = value; chosen.clear(); draw(); } }, label));
  const note = h('p', { class: 'upload-note', role: 'status' });
  const grid = h('div', { class: 'shelf' });
  const bar = h('div', { class: 'toolbar' }, h('div', { class: 'tabs' }, tabs),
    h('label', { class: 'check' }, all, 'Select all'), h('div', { class: 'toolbar-end' }, mark, download, upload));
  root.append(bar, note, grid);

  const placeOf = c => (c.uploaded_at ? 'uploaded' : ['queued', 'uploading'].includes(c.upload.status) ? 'queue' : 'ready');
  const listed = () => {
    const list = clips.filter(c => c.review === 'kept' && placeOf(c) === tab);
    const turn = c => (c.upload.status === 'uploading' ? 0 : c.upload.at || Infinity);
    return tab === 'queue' ? list.sort((a, b) => (turn(a) < turn(b) ? -1 : turn(a) > turn(b) ? 1 : 0)) : list;
  };
  const finished = () => listed().filter(c => c.has_short && c.upload.status !== 'uploading');
  const targets = () => (chosen.size ? finished().filter(c => chosen.has(c.clip_id)) : finished());

  function draw() {
    const list = listed();
    for (const id of [...chosen]) if (!finished().some(c => c.clip_id === id)) chosen.delete(id);
    tabs.forEach(el => el.setAttribute('aria-pressed', el.dataset.tab === tab));
    const setUp = tab === 'ready' && !youtube.connected;
    note.replaceChildren(...(setUp ? [h('a', { href: '#settings' }, 'Connect YouTube in Settings'), ' to upload from here.']
      : tab === 'queue' && list.length ? [youtube.note || (youtube.paused ? 'Uploads are paused in Settings.'
        : youtube.connected ? '' : 'YouTube isn’t connected. Nothing goes up until it is.')] : []));
    note.hidden = !note.textContent;
    const count = targets().length;
    const what = chosen.size ? `${chosen.size} selected` : `all ${count}`;
    download.textContent = `Download ${what}`;
    upload.textContent = `${tab === 'queue' ? 'Take out' : 'Upload'} ${what}`;
    upload.classList.toggle('primary', tab !== 'queue');
    upload.hidden = tab === 'uploaded' || (tab === 'ready' && !youtube.connected);
    mark.hidden = download.hidden = tab === 'queue';
    mark.textContent = `${tab === 'uploaded' ? 'Move back' : 'Mark uploaded'}: ${what}`;
    download.disabled = mark.disabled = upload.disabled = !count;
    all.checked = count > 0 && chosen.size === finished().length;
    all.indeterminate = chosen.size > 0 && !all.checked;
    if (!list.length) {
      grid.replaceChildren(h('div', { class: 'empty' }, h('p', {}, {
        ready: 'Nothing waiting. Clips you keep in Review land here.',
        queue: 'Nothing in the upload queue. Press Upload on a clip under Ready.',
        uploaded: 'Nothing uploaded yet.' }[tab]),
      tab === 'ready' && h('a', { class: 'button', href: '#review' }, 'Review clips')));
      return;
    }
    const focused = document.activeElement?.dataset?.focus;
    grid.replaceChildren(...list.map(card));
    if (focused) grid.querySelector(`[data-focus="${CSS.escape(focused)}"]`)?.focus();
  }

  function card(clip) {
    const box = h('input', { type: 'checkbox', checked: chosen.has(clip.clip_id), disabled: !clip.has_short || clip.upload.status === 'uploading',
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
      uploadLine(clip),
      h('div', { class: 'folder-actions' },
        tab === 'ready' && youtube.connected && clip.has_short && h('button', { type: 'button', class: 'quiet',
          'data-focus': `up-${clip.clip_id}`, onclick: act(async () => {
            await api.queueUpload([clip.clip_id]);
            await load();
            const at = clips.find(c => c.clip_id === clip.clip_id)?.upload.at;
            toast(at * 1000 > Date.now() + 30000 ? `Goes up ${when(at)}` : 'Added to the upload queue');
          }) }, 'Upload'),
        clip.upload.status === 'queued' && h('button', { type: 'button', class: 'quiet', 'data-focus': `out-${clip.clip_id}`,
          onclick: act(async () => { await api.queueUpload([clip.clip_id], false); await load(); }) }, 'Take out'),
        clip.has_short && h('button', { type: 'button', class: 'quiet', 'data-focus': `get-${clip.clip_id}`,
          onclick: () => postDownload('/api/ready/download', { clip_ids: clip.clip_id }) }, 'Download'),
        h('a', { class: 'button quiet', href: `#review?clip=${clip.clip_id}` }, 'Edit')));
  }

  function uploadLine(clip) {
    const { status, at, error, url, note: extra } = clip.upload;
    if (status === 'uploading') return h('p', {}, 'Uploading…');
    if (status === 'queued') return h('p', {}, !at ? 'Waiting' : at * 1000 < Date.now() + 30000 ? 'Goes up in a moment' : `Goes up ${when(at)}`);
    if (status === 'failed') return h('p', { class: 'job-error' }, `Upload failed: ${error}`);
    return url ? h('p', {}, h('a', { href: url, target: '_blank', rel: 'noopener' }, 'Watch on YouTube'), extra && ` (${extra})`) : null;
  }

  let shown = '';
  let closed = false;
  async function load() {
    const [fresh, status] = await Promise.all([api.clips(), api.youtube().catch(() => ({}))]);
    if (closed) return;
    clips = fresh;
    youtube = status;
    const now = JSON.stringify([listed(), youtube]);
    if (now !== shown) { shown = now; draw(); }
  }
  await load();
  draw();
  const timer = setInterval(() => { if (!document.hidden) load().catch(() => {}); }, REFRESH_MS);
  return { close() { closed = true; clearInterval(timer); } };
}
