// The cards under the New batch bar: one per VOD, grouped by batch.
import { api } from '../api.js';
import { act, clock, h, plural, toast, took, when } from '../util.js';

const STAGES = ['Download', 'Audio', 'Transcribe', 'Score', 'Pick', 'Cut', 'Edit', 'Finish'];
const SHOWN_BATCHES = 10;
const ACTIVE = ['queued', 'running'];
const WHY = {
  weak: 'Too weak',
  overlap: 'Same bit as a better clip',
  repeat: 'Says the same as a better clip',
  extra: 'Good, but there were enough better ones',
};

export function batchList(root) {
  const cards = new Map(); // job id → card, so that open panels survive updates
  let showAll = false;
  let last = null;

  function update(overview) {
    last = overview;
    const groups = new Map();
    for (const job of overview.jobs) {
      const key = job.batch_id || job.job_id;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(job);
    }
    // What's running first, then what's waiting, then the newest
    const turn = jobs => (jobs.some(j => j.status === 'running') ? 0 : jobs.some(j => j.status === 'queued') ? 1 : 2);
    const all = [...groups.values()].reverse().sort((a, b) => turn(a) - turn(b));
    const shown = showAll ? all : all.filter((jobs, i) => i < SHOWN_BATCHES || turn(jobs) < 2);
    const live = new Set(shown.flat().map(j => j.job_id));
    for (const [id, card] of cards) {
      if (!live.has(id)) { card.close(); cards.delete(id); }
    }
    draw(shown, all.length > shown.length);
  }

  // Reuse the elements already on the page: replacing them would drop focus
  function draw(groups, more) {
    const old = new Map([...root.querySelectorAll('.batch')].map(el => [el.dataset.key, el]));
    const next = groups.map(jobs => {
      const key = jobs[0].batch_id || jobs[0].job_id;
      const el = old.get(key) || h('article', { class: 'batch' },
        h('header', {}, h('h2'), h('span', { class: 'dim' }),
          h('button', { type: 'button', class: 'quiet', onclick: act(async () => {
            const { cancelled } = await api.cancelBatch(key);
            toast(`Cancelling ${plural(cancelled, 'VOD')}`);
          }) }, 'Cancel batch')),
        h('div', { class: 'jobs' }));
      el.dataset.key = key;
      el.toggleAttribute('data-single', jobs.length === 1);
      const [title, state, button] = el.firstChild.children;
      const from = { discord: ' from Discord', channel: ' from your channel' }[jobs[0].source] || '';
      title.textContent = `${jobs.length > 1 ? `${jobs.length} VODs, started` : 'Started'} ${when(jobs[0].created_at)}${from}`;
      state.textContent = jobs.length > 1 ? tally(jobs) : '';
      button.hidden = !jobs[0].batch_id || jobs.filter(j => ACTIVE.includes(j.status) && !j.cancelling).length < 2;
      place(el.lastChild, jobs.map(job => {
        if (!cards.has(job.job_id)) cards.set(job.job_id, jobCard());
        cards.get(job.job_id).update(job);
        return cards.get(job.job_id).el;
      }));
      return el;
    });
    if (!next.length) {
      next.push(h('p', { class: 'empty' }, 'Nothing here yet. Paste a link above to clip your first VOD.'));
    } else if (more) {
      next.push(root.querySelector('.older') || h('button', { type: 'button', class: 'older',
        onclick: () => { showAll = true; update(last); } }, 'Show older batches'));
    }
    place(root, next);
  }

  return { update, close: () => cards.forEach(card => card.close()) };
}

function tally(jobs) {
  const count = status => jobs.filter(j => j.status === status).length;
  return [['done', 'done'], ['running', 'running'], ['queued', 'waiting'], ['failed', 'failed'], ['cancelled', 'cancelled']]
    .filter(([status]) => count(status)).map(([status, word]) => `${count(status)} ${word}`).join(', ');
}

/** Make `children` the exact contents of `parent`, moving as little as possible. */
function place(parent, children) {
  children.forEach((child, i) => {
    if (parent.children[i] !== child) parent.insertBefore(child, parent.children[i] || null);
  });
  while (parent.children.length > children.length) parent.lastChild.remove();
}

/** What a running job is doing right now, with numbers where there are any. */
function doing(job) {
  if (!job.progress) return 'Starting';
  const { what, done, total, fraction } = job.running;
  const share = `${Math.round(fraction * 100)}%`;
  switch (job.progress.stage) {
    case 0: return job.progress.stage_name.startsWith('Download failed') ? job.progress.stage_name : `Downloading, ${share}`;
    case 1: return 'Getting the audio';
    case 2: return `Writing down what's said, ${share}`;
    case 3: return total ? `Finding the best moments, ${done} of ${total} scored` : 'Finding the best moments';
    case 4:
      if (what === 'look') return `Looking at the picture of ${done} of ${total} moments`;
      if (what === 'write') return 'Writing titles and captions';
      return total ? `Picking clips, ${done} of ${total} moments checked` : 'Picking clips';
    case 5: return 'Cutting the clips';
    case 6: return total ? `Editing clip ${Math.min(done + 1, total)} of ${total}` : 'Editing the clips';
    default: return 'Finishing up';
  }
}

function headline(job) {
  if (job.cancelling) return 'Cancelling';
  const { total } = job.moments;
  switch (job.status) {
    case 'queued': return job.queue_position > 1 ? `Waiting, number ${job.queue_position} in line` : 'Up next';
    case 'running': return doing(job);
    case 'done': return [`${job.clips ? plural(job.clips, 'clip') : 'No clips left'}${total ? ` from ${plural(total, 'moment')}` : ''}`,
      job.elapsed && `took ${took(job.elapsed)}`].filter(Boolean).join(', ');
    case 'cancelled': return 'Cancelled';
    case 'expired': return 'The clips expired and were deleted';
    default: return job.error || 'Failed';
  }
}

function timing(job) {
  if (job.status !== 'running' || job.cancelling) return '';
  const { left, waiting } = job.running;
  return [`${took(job.elapsed)} so far${left === null ? '' : left < 60 ? ', almost done' : `, about ${took(left)} left`}`,
    waiting].filter(Boolean).join('. ');
}

function found(job) {
  const { checked, kept, dropped } = job.moments;
  return job.status === 'running' && checked ? `${kept} good so far, ${dropped} dropped` : '';
}

/** A link to a moment in the VOD, or just its time for an uploaded file. */
function moment(job, seconds) {
  const text = clock(seconds);
  let url;
  try { url = new URL(job.source_url); } catch { return h('span', {}, text); }
  const s = Math.floor(seconds);
  const site = url.hostname.replace(/^(www|m)\./, '');
  if (site === 'twitch.tv') url.searchParams.set('t', `${Math.floor(s / 3600)}h${Math.floor(s / 60) % 60}m${s % 60}s`);
  else if (site === 'youtu.be' || site === 'youtube.com') url.searchParams.set('t', `${s}s`);
  else return h('span', {}, text);
  return h('a', { href: url.href, target: '_blank', rel: 'noreferrer', title: 'Watch this moment' }, text);
}

function jobCard() {
  let job = null;
  let source = null; // the live log
  let open = '';     // which panel
  let stamp = '';    // what the open panel was drawn from
  const drawn = {};

  const cover = h('img', { class: 'job-cover', alt: '', loading: 'lazy', onerror: () => { cover.hidden = true; el.dataset.plain = ''; } });
  const name = h('h3', { class: 'job-name' });
  const meta = h('p', { class: 'job-meta dim' });
  const actions = h('div', { class: 'job-actions' });
  const now = h('p', { class: 'job-now' });
  const bar = h('div', { class: 'progress', role: 'progressbar', 'aria-label': 'This step' }, h('span'));
  const stages = h('ol', { class: 'stages', 'aria-label': 'Steps' }, STAGES.map(s => h('li', {}, s)));
  const time = h('p', { class: 'dim' });
  const good = h('p', { class: 'dim' });
  const notes = h('ul', { class: 'notes' });
  const best = h('div', { class: 'best' });
  const panel = h('div', { class: 'job-panel', hidden: true });
  const tab = (key, label) => h('button', { type: 'button', class: 'quiet', 'aria-expanded': 'false',
    onclick: () => show(open === key ? '' : key) }, label);
  const tabs = { dropped: tab('dropped', ''), times: tab('times', 'Time per step'), log: tab('log', 'Log') };
  const el = h('div', { class: 'job' }, cover, h('div', { class: 'job-main' },
    h('div', { class: 'job-top' }, h('div', {}, name, meta), actions),
    now, bar, stages, time, good, notes, best,
    h('div', { class: 'job-more' }, Object.values(tabs))), panel);

  // -- panels -------------------------------------------------------------------

  function show(key) {
    stopLog();
    open = key;
    stamp = '';
    panel.hidden = !key;
    panel.replaceChildren();
    for (const [name_, button] of Object.entries(tabs)) button.setAttribute('aria-expanded', String(name_ === key));
    if (key === 'log') openLog();
    else drawPanel();
  }

  async function drawPanel() {
    if (open === 'times') drawTimes();
    if (open !== 'dropped' || stamp === String(job.moments.dropped)) return;
    stamp = String(job.moments.dropped);
    try {
      const list = (await api.moments(job.job_id)).filter(m => WHY[m.result]);
      if (open !== 'dropped') return;
      const at = panel.firstChild?.scrollTop || 0;
      panel.replaceChildren(h('ul', { class: 'dropped', tabIndex: 0 }, list.map(m => h('li', {},
        moment(job, m.start),
        h('span', { class: 'ratings' }, h('strong', {}, WHY[m.result]), m.better != null && [' at ', moment(job, m.better)], m.hook === null ? '' : h('span', { class: 'dim' },
          `. Opening ${m.hook}, makes sense alone ${m.standalone}, payoff ${m.payoff}, ending ${m.ending} (out of 10)`)),
        m.reason && h('p', {}, m.reason)))));
      panel.firstChild.scrollTop = at;
    } catch (err) {
      stamp = '';
      panel.replaceChildren(h('p', { class: 'dim' }, err.message));
    }
  }

  function drawTimes() {
    const longest = Math.max(...job.steps.map(s => s.seconds), 1);
    panel.replaceChildren(h('div', { class: 'times' }, job.steps.flatMap(s => [
      h('span', {}, STAGES[s.stage]), h('i', { style: { width: `${s.seconds / longest * 100}%` } }),
      h('span', {}, took(s.seconds))])));
  }

  async function openLog() {
    const log = h('pre', { class: 'log', tabIndex: 0, 'aria-label': 'Log' });
    panel.replaceChildren(log);
    if (ACTIVE.includes(job.status)) {
      source = new EventSource(`/api/jobs/${job.job_id}/log-stream`);
      source.onopen = () => { log.textContent = ''; }; // the server replays the log
      source.onmessage = event => {
        const data = JSON.parse(event.data);
        if (data.type === 'done') stopLog();
        if (data.type !== 'log') return;
        const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
        log.append(`${data.line}\n`);
        if (atEnd) log.scrollTop = log.scrollHeight;
      };
      return;
    }
    try {
      log.textContent = (await api.log(job.job_id)).join('\n') || 'No log was kept for this VOD.';
    } catch (err) {
      log.textContent = err.message;
    }
  }

  function stopLog() {
    source?.close();
    source = null;
  }

  // -- the card -------------------------------------------------------------------

  const button = (label, work, cls = 'quiet') => h('button', { type: 'button', class: cls, onclick: act(work) }, label);

  function buttons() {
    const again = async () => { await api.runAgain(job.job_id); toast('Started again'); };
    if (ACTIVE.includes(job.status)) return job.cancelling ? [] : [button('Cancel', () => api.cancelJob(job.job_id))];
    const out = [];
    if (!job.clips) out.push(button('Remove', () => api.removeJob(job.job_id)));
    if (['failed', 'cancelled'].includes(job.status)) out.push(button('Retry', again, ''));
    else out.push(button('Run again', again));
    if (job.to_review) out.push(h('a', { class: 'button primary', href: `#review?job=${job.job_id}` }, `Review ${job.to_review}`));
    return out;
  }

  // Redraw a part only when what it shows has changed, which keeps focus and scrolling
  function part(key, value, draw) {
    const text = JSON.stringify(value);
    if (drawn[key] !== text) { drawn[key] = text; draw(); }
  }

  function text(node, value) {
    if (node.textContent !== value) node.textContent = value;
    node.hidden = !value;
  }

  function update(next) {
    const before = job?.status;
    job = next;
    el.dataset.status = job.status;
    const running = job.status === 'running';
    part('name', [job.name, job.source_url], () => name.replaceChildren(/^https?:\/\//.test(job.source_url || '')
      ? h('a', { href: job.source_url, target: '_blank', rel: 'noreferrer' }, job.name) : job.name));
    text(meta, [job.length && clock(job.length), job.game].filter(Boolean).join(', '));
    part('cover', job.cover_url, () => {
      cover.hidden = !job.cover_url;
      el.toggleAttribute('data-plain', !job.cover_url);
      if (job.cover_url) cover.src = job.cover_url;
    });
    text(now, headline(job));
    const pct = running ? Math.round(job.running.fraction * 100) : 0;
    bar.hidden = !pct;
    bar.setAttribute('aria-valuenow', pct);
    bar.firstChild.style.width = `${pct}%`;
    stages.hidden = !running && !(job.status === 'failed' && job.steps.length);
    const at = job.steps.at(-1)?.stage ?? -1;
    [...stages.children].forEach((li, i) => {
      li.className = i < at ? 'done' : i === at ? 'now' : '';
      if (i === at) li.setAttribute('aria-current', 'step'); else li.removeAttribute('aria-current');
    });
    text(time, timing(job));
    text(good, found(job));
    part('notes', job.notes, () => {
      notes.replaceChildren(...job.notes.map(n => h('li', {}, n)));
      notes.hidden = !job.notes.length;
    });
    part('best', job.best, () => {
      best.replaceChildren(...job.best.map(c => h('a', { href: `#review?clip=${c.clip_id}`, title: `${c.title || 'Clip'}. Score ${(Math.min(1, c.score) * 10).toFixed(1)} out of 10`, 'data-review': c.review },
        h('img', { src: c.thumbnail_url, alt: c.title || 'Clip', loading: 'lazy',
          onerror: event => event.target.classList.add('missing') }),
        h('span', { class: 'dim' }, `${(Math.min(1, c.score) * 10).toFixed(1)}, ${Math.round(c.duration)} s`))));
      best.hidden = !job.best.length;
    });
    part('actions', [job.status, job.cancelling, job.to_review, job.clips], () => actions.replaceChildren(...buttons()));
    const { dropped } = job.moments;
    text(tabs.dropped, dropped ? `Why ${dropped} ${dropped === 1 ? 'was' : 'were'} dropped` : '');
    tabs.times.hidden = !job.steps.length;
    tabs.log.hidden = job.status === 'queued';
    if (open === 'log') { if (before !== job.status && running && !source) openLog(); } else if (open) drawPanel();
  }

  return { el, update, close: stopLog };
}
