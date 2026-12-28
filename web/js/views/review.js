import { api } from '../api.js';
import { openFacecam } from '../facecam.js';
import { act, clock, field, h, plural, select, toast } from '../util.js';

const REFRESH_MS = 8000;
const SHOW = [['unreviewed', 'To review'], ['kept', 'Kept'], ['discarded', 'Discarded'], ['all', 'All clips']];

export async function open(root, params) {
  let clips = await api.clips();
  let vod = params.get('job') || '';
  let show = params.get('show') || 'unreviewed';
  let id = params.get('clip') || '';
  let position = 0; // where the current clip was in the list, once it leaves it
  let stage = null; // the clip on screen: {id, update}
  if (id) {
    const wanted = clips.find(c => c.clip_id === id);
    if (wanted) { vod = wanted.job_id; show = wanted.review; }
  }

  const vodPick = h('select', { onchange: () => { vod = vodPick.value; id = ''; position = 0; draw(); } });
  const showPick = select(SHOW, show, { onchange: () => { show = showPick.value; id = ''; position = 0; draw(); } });
  const place = h('span', { class: 'dim' });
  const strip = h('div', { class: 'timeline' });
  const body = h('div', { class: 'review-body' });
  root.append(h('div', { class: 'toolbar' }, field('VOD', vodPick), field('Show', showPick), place), strip, body);

  const listed = () => clips.filter(c => (!vod || c.job_id === vod) && (show === 'all' || c.review === show));

  function drawVods() {
    const vods = new Map(clips.map(c => [c.job_id, c.video_title]));
    if (vod && !vods.has(vod)) vod = '';
    vodPick.replaceChildren(h('option', { value: '' }, 'Every VOD'),
      ...[...vods].map(([key, title]) => h('option', { value: key }, title)));
    vodPick.value = vod;
  }

  function draw() {
    const list = listed();
    let index = list.findIndex(c => c.clip_id === id);
    if (index < 0) index = Math.min(position, list.length - 1);
    const clip = list[index];
    position = Math.max(0, index);
    id = clip?.clip_id || '';
    place.textContent = clip ? `${index + 1} of ${list.length}` : '';
    drawStrip(clip);
    if (!clip) {
      stage = null;
      body.replaceChildren(empty());
      return;
    }
    if (stage?.id === id) stage.update(clip);
    else {
      stage = clipStage(clip);
      body.replaceChildren(stage.el);
    }
  }

  function empty() {
    if (!clips.length) {
      return h('div', { class: 'empty' }, h('p', {}, 'No clips yet. They show up here when a VOD is done.'),
        h('a', { class: 'button', href: '#new' }, 'Start a batch'));
    }
    if (show === 'unreviewed') {
      return h('div', { class: 'empty' }, h('p', {}, 'Every clip here has been reviewed.'),
        h('a', { class: 'button', href: '#ready' }, 'Go to Ready'));
    }
    return h('div', { class: 'empty' }, h('p', {}, 'No clips match these filters.'));
  }

  // The VOD from start to end, with a mark for each clip at its real place
  function drawStrip(clip) {
    strip.hidden = !clip;
    if (!clip) return;
    const all = clips.filter(c => c.job_id === clip.job_id).sort((a, b) => a.start - b.start);
    const length = clip.video_duration || Math.max(...all.map(c => c.end)) * 1.02;
    strip.replaceChildren(
      h('p', { class: 'timeline-title' }, clip.video_title),
      h('div', { class: 'track' }, all.map(c => h('button', {
        type: 'button', class: 'mark', 'data-review': c.review,
        'aria-current': c.clip_id === id ? 'true' : null,
        'aria-label': `${c.title}, at ${clock(c.start)}, ${c.review}`, title: `${clock(c.start)} ${c.title}`,
        style: { left: `${c.start / length * 100}%`, width: `${(c.end - c.start) / length * 100}%` },
        onclick: () => { if (show !== 'all' && c.review !== show) { show = 'all'; showPick.value = show; } go(c.clip_id); },
      }))),
      h('div', { class: 'ends dim' }, h('span', {}, '0:00'), h('span', {}, clock(length))));
  }

  function go(clipId) { id = clipId; draw(); }

  function step(by) {
    const list = listed();
    const next = list[list.findIndex(c => c.clip_id === id) + by];
    if (next) go(next.clip_id);
  }

  function replace(clip) {
    clips = clips.map(c => (c.clip_id === clip.clip_id ? clip : c));
  }

  async function judge(verdict, clipId = id) {
    const before = clips.find(c => c.clip_id === clipId);
    if (!before || before.review === verdict) return;
    replace(await api.review(clipId, verdict));
    // While filtering, the clip leaves the list and the next one takes its place
    if (show === 'all' && clipId === id) step(1);
    draw();
    const undo = { label: 'Undo', run: async () => {
      try {
        replace(await api.review(clipId, before.review));
        if (show !== 'all') show = before.review;
        showPick.value = show;
        go(clipId);
      } catch (err) { toast(err.message); }
    } };
    if (verdict === 'discarded') toast('Discarded. Its files are deleted in an hour.', undo);
    else if (verdict === 'kept') toast('Kept. It’s in Ready.', undo);
  }

  // -- the clip on screen --------------------------------------------------------

  function clipStage(first) {
    let clip = first;
    let original = !clip.has_short;
    const video = h('video', { controls: true, playsInline: true, preload: 'metadata' });
    const which = h('button', { type: 'button', class: 'quiet', onclick: () => { original = !original; load(); } });
    const facts = h('p', { class: 'dim' });
    const why = h('p', { class: 'why' });
    const report = h('pre', { class: 'log' });
    const problem = h('p', { class: 'job-error' });
    const saved = h('span', { class: 'saved dim', role: 'status' });
    const keep = h('button', { type: 'button', class: 'keep', onclick: act(() => judge('kept', first.clip_id)) });
    const drop = h('button', { type: 'button', class: 'drop-clip', onclick: act(() => judge('discarded', first.clip_id)) });
    const inputs = {
      title: h('input', { type: 'text', maxLength: 100, class: 'title-input', required: true }),
      description: h('textarea', { rows: 5, maxLength: 4000 }),
      hashtags: h('input', { type: 'text', placeholder: '#shorts #gaming' }),
      game: h('input', { type: 'text', maxLength: 60, placeholder: 'None' }),
    };
    const shownText = { title: '', description: '', hashtags: '', game: '' };
    const textOf = c => ({ title: c.title, description: c.description, hashtags: c.hashtags.join(' '), game: c.game });

    for (const [name, input] of Object.entries(inputs)) {
      input.addEventListener('change', () => save(name));
      input.addEventListener('input', () => { saved.textContent = ''; });
      if (input.tagName === 'INPUT') {
        input.addEventListener('keydown', e => { if (e.key === 'Enter') input.blur(); });
      }
    }

    async function save(name) {
      const value = inputs[name].value;
      if (value === shownText[name]) return;
      saved.textContent = 'Saving…';
      try {
        if (name === 'game') {
          const vodClips = await api.setGame(clip.clip_id, value);
          vodClips.forEach(replace);
          clip = vodClips.find(c => c.clip_id === clip.clip_id) || clip;
          fill('hashtags', false);
        } else {
          clip = await api.editClip(clip.clip_id, { [name]: value });
          replace(clip);
        }
        shownText[name] = value;
        if (inputs[name].value === value) fill(name, true);
        saved.textContent = 'Saved';
      } catch (err) {
        saved.textContent = `Not saved: ${err.message}`;
      }
    }

    // Take over a value from the server, unless it is being typed in
    function fill(name, force) {
      const value = textOf(clip)[name];
      const input = inputs[name];
      if (!force && (document.activeElement === input || input.value !== shownText[name])) return;
      if (input.value !== value) input.value = value;
      shownText[name] = value;
    }

    function load() {
      const url = original ? clip.original_url : clip.video_url;
      if (video.getAttribute('src') !== url) video.src = url;
      video.classList.toggle('wide', original);
      which.hidden = !clip.has_short;
      which.textContent = original ? 'Show the Short' : 'Show the original';
    }

    const menu = h('details', { class: 'fold' }, h('summary', {}, 'More'),
      h('div', { class: 'menu' },
        h('a', { class: 'button quiet', 'data-short': '1' }, 'Download the Short'),
        h('a', { class: 'button quiet', href: `${first.original_url}&download=1` }, 'Download the original'),
        h('button', { type: 'button', class: 'quiet', onclick: () => openFacecam(clip, refetch) }, 'Change the facecam'),
        h('button', { type: 'button', class: 'quiet', onclick: act(async () => {
          replace(await api.remake(clip.clip_id));
          draw();
        }) }, 'Make the Short again'),
        h('button', { type: 'button', class: 'quiet danger', onclick: act(async () => {
          if (!confirm(`Delete “${clip.title}” and its files now? This can't be undone.`)) return;
          await api.deleteClip(clip.clip_id);
          clips = clips.filter(c => c.clip_id !== clip.clip_id);
          draw();
        }) }, 'Delete now')),
      h('details', { class: 'fold' }, h('summary', {}, 'Full scoring report'), report));

    function update(next) {
      const newShort = next.video_url !== clip.video_url && next.has_short;
      if (newShort && !clip.has_short) original = false;
      clip = next;
      load();
      Object.keys(inputs).forEach(name => fill(name, false));
      facts.textContent = `${Math.round(clip.duration)} s, from ${clock(clip.start)} in the VOD. Score ${Math.round(clip.score * 100)} of 100.`;
      why.textContent = clip.reason;
      why.hidden = !clip.reason;
      report.textContent = clip.report || 'No report was saved for this clip.';
      keep.textContent = clip.review === 'kept' ? 'Kept' : 'Keep';
      drop.textContent = clip.review === 'discarded' ? 'Discarded' : 'Discard';
      keep.setAttribute('aria-pressed', clip.review === 'kept');
      drop.setAttribute('aria-pressed', clip.review === 'discarded');
      const busy = ['queued', 'running'].includes(clip.short_status);
      problem.textContent = busy ? 'The Short is being made…'
        : clip.short_error ? `Making the Short failed: ${clip.short_error}` : '';
      problem.classList.toggle('busy', busy);
      problem.hidden = !problem.textContent;
      const link = menu.querySelector('[data-short]');
      link.hidden = !clip.has_short;
      link.href = `${clip.video_url}&download=1`;
    }

    const el = h('article', { class: 'clip' },
      h('div', { class: 'player' }, video, which),
      h('div', { class: 'clip-side' },
        h('div', { class: 'verdict' }, keep, drop,
          h('button', { type: 'button', class: 'quiet', onclick: () => step(-1), 'aria-label': 'Previous clip' }, '‹'),
          h('button', { type: 'button', class: 'quiet', onclick: () => step(1), 'aria-label': 'Next clip' }, '›')),
        problem,
        field('Title', inputs.title), field('Description', inputs.description),
        field('Hashtags', inputs.hashtags),
        field('Game', inputs.game, 'Its hashtag goes on every clip from this VOD that isn’t uploaded yet.'), saved,
        why, facts, menu,
        h('p', { class: 'keys dim' }, h('kbd', {}, 'K'), ' keep ', h('kbd', {}, 'D'), ' discard ',
          h('kbd', {}, '←'), ' ', h('kbd', {}, '→'), ' move ', h('kbd', {}, 'Space'), ' play')));
    update(clip);
    return { id: first.clip_id, el, update, video };
  }

  function onKey(event) {
    if (event.ctrlKey || event.metaKey || event.altKey || document.querySelector('dialog[open]')) return;
    const typing = event.target.closest('input, textarea, select');
    const pressing = event.target.closest('button, a, summary, video');
    if (typing || (pressing && event.key === ' ')) return;
    const key = event.key.toLowerCase();
    if (event.repeat && (key === 'k' || key === 'd')) return;
    const work = {
      k: act(() => judge('kept')), d: act(() => judge('discarded')),
      arrowright: () => step(1), arrowleft: () => step(-1),
      ' ': () => { const v = stage?.video; if (v) { if (v.paused) v.play(); else v.pause(); } },
    }[key];
    if (!work || (event.target.closest('video') && key.startsWith('arrow'))) return;
    event.preventDefault();
    work();
  }

  let fetching = false;
  let closed = false;
  async function refetch() {
    if (fetching) return;
    fetching = true;
    try {
      const fresh = await api.clips();
      if (closed) return;
      clips = fresh;
      drawVods();
      draw();
    } catch { /* the banner at the top says so */ } finally {
      fetching = false;
    }
  }

  document.addEventListener('keydown', onKey);
  const timer = setInterval(() => { if (!document.hidden) refetch(); }, REFRESH_MS);
  drawVods();
  draw();
  let known = null;
  return {
    update(overview) {
      const total = overview.jobs.reduce((n, j) => n + j.clips, 0);
      if (known !== null && known !== total) refetch(); // a VOD just finished
      known = total;
    },
    close() {
      closed = true;
      document.removeEventListener('keydown', onKey);
      clearInterval(timer);
    },
  };
}
