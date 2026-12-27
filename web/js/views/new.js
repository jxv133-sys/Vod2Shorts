import { api } from '../api.js';
import { batchExtras } from '../options.js';
import { act, clock, field, h, plural, select, size, toast, when } from '../util.js';

const MAX_LINKS = 25;
const STAGES = ['Download', 'Audio', 'Transcribe', 'Score', 'Pick', 'Cut', 'Edit', 'Finish'];
const SHOWN_BATCHES = 10;
const ACTIVE = ['queued', 'running'];

export async function open(root) {
  const [{ settings, choices }, cached] = await Promise.all([api.settings(), api.cache()]);
  const batches = h('section', { class: 'batches', 'aria-label': 'Batches' });
  root.append(starter(settings, choices, cached), batches);
  const list = batchList(batches);
  return { update: list.update, close: list.close };
}

function countLinks(text) {
  return new Set(text.split(/\s+/).filter(Boolean)).size;
}

function starter(settings, choices, cached) {
  let files = [];
  const links = h('textarea', {
    rows: 6, spellcheck: false, autocomplete: 'off', oninput: refreshButton,
    placeholder: 'https://www.youtube.com/watch?v=…\nhttps://www.twitch.tv/videos/…',
  });
  const options = {
    top_n: h('input', { type: 'number', min: 1, max: 20, value: settings.top_n }),
    download_quality: select(choices.download_quality.map(q => [q, `${q}p`]), settings.download_quality),
    edit_style: select([['off', 'Captions only'], ['clean', 'Clean'], ['hype', 'Hype']], settings.edit_style),
    llm_enabled: select([['true', 'On'], ['false', 'Off']], String(settings.llm_enabled)),
  };
  const picks = cached.slice().reverse().map(vod => {
    const box = h('input', { type: 'checkbox', value: vod.key, onchange: refreshButton });
    return { box, row: h('label', { class: 'pick' }, box, h('span', {}, vod.title),
      h('span', { class: 'dim' }, size(vod.size_bytes))) };
  });
  const fileInput = h('input', {
    type: 'file', multiple: true, accept: 'video/*,.mkv', class: 'visually-hidden', id: 'files',
    onchange: () => { addFiles(fileInput.files); fileInput.value = ''; },
  });
  const fileList = h('ul', { class: 'files' });
  const problems = h('ul', { class: 'problems', role: 'alert' });
  const start = h('button', { type: 'button', class: 'primary', onclick: act(run) });

  function addFiles(added) {
    files.push(...added);
    showFiles();
  }

  function showFiles() {
    fileList.replaceChildren(...files.map(file => h('li', {}, file.name,
      h('span', { class: 'dim' }, size(file.size)),
      h('button', { type: 'button', class: 'quiet', onclick: () => {
        files = files.filter(f => f !== file);
        showFiles();
      } }, 'Remove'))));
    refreshButton();
  }

  const chosen = () => picks.filter(p => p.box.checked).map(p => p.box.value);

  function refreshButton() {
    const linked = countLinks(links.value) + chosen().length;
    const total = linked + files.length;
    start.textContent = total ? `Clip ${plural(total, 'VOD')}` : 'Clip VODs';
    start.disabled = !total || linked > MAX_LINKS;
    start.title = linked > MAX_LINKS ? `The most in one batch is ${MAX_LINKS}` : '';
    limit.hidden = linked <= MAX_LINKS;
  }

  async function run() {
    problems.replaceChildren();
    const values = Object.fromEntries(Object.entries(options).map(([k, el]) => [k, el.value]));
    const { extras, output_dir } = batchExtras();
    const failed = [];
    let started = 0;
    if (links.value.trim() || chosen().length) {
      try {
        const result = await api.startBatch({
          links: links.value, cached: chosen(), options: values, extras, output_dir,
        });
        started += result.jobs.length;
        failed.push(...result.errors);
        // Leave only what didn't start, ready to be corrected
        links.value = result.errors.map(e => e.link).filter(l => !picks.some(p => p.box.value === l)).join('\n');
        for (const pick of picks) pick.box.checked = false;
      } catch (err) {
        failed.push(...(err.details?.length ? err.details : [{ link: '', error: err.message }]));
      }
    }
    // Several files from one go show up as one batch
    const batch = files.length > 1 ? { batch_id: Array.from(crypto.getRandomValues(new Uint8Array(16)),
      b => b.toString(16).padStart(2, '0')).join('') } : {};
    for (const file of [...files]) {
      try {
        await api.upload(file, { ...extras, ...values, output_dir, ...batch }, pct => {
          start.textContent = `Uploading ${file.name} ${pct}%`;
        });
        files = files.filter(f => f !== file);
        started += 1;
      } catch (err) {
        failed.push({ link: file.name, error: err.message });
      }
    }
    problems.replaceChildren(...failed.map(e => h('li', {},
      e.link && h('strong', {}, `${e.link} `), e.error)));
    if (started) toast(`Started ${plural(started, 'VOD')}`);
    showFiles();
    // act() turns the button back on; settle its real state after that
    setTimeout(refreshButton);
  }

  const limit = h('p', { class: 'hint warn', hidden: true }, `The most in one batch is ${MAX_LINKS}.`);
  const drop = h('label', { class: 'drop', htmlFor: 'files' }, 'Add video files, or drop them here');
  const box = h('section', { class: 'starter', 'aria-label': 'Start a batch' },
    h('div', { class: 'starter-main' },
      h('h1', {}, 'Paste your VODs'),
      field('Links, one per line', links), limit,
      picks.length > 0 && h('details', { class: 'fold' },
        h('summary', {}, `Use a downloaded VOD (${picks.length})`),
        h('div', { class: 'picks' }, picks.map(p => p.row))),
      fileInput, drop, fileList),
    h('div', { class: 'starter-side' },
      field('Clips per VOD', options.top_n),
      field('Video quality', options.download_quality),
      field('Editing', options.edit_style),
      field('LLM judging', options.llm_enabled,
        settings.llm_enabled || options.llm_enabled.value === 'true'
          ? '' : 'Picks better clips and writes the titles. Needs Ollama.'),
      start, h('a', { class: 'dim', href: '#settings' }, 'Change the defaults')),
    problems);
  box.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
  box.addEventListener('dragleave', () => drop.classList.remove('over'));
  box.addEventListener('drop', e => {
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    drop.classList.remove('over');
    addFiles(e.dataTransfer.files);
  });
  refreshButton();
  return box;
}

// -- running and finished batches ------------------------------------------------

function batchList(root) {
  const rows = new Map(); // job id → row, so an open log survives updates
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
    const all = [...groups.values()].reverse();
    const shown = showAll ? all : all.filter((jobs, i) =>
      i < SHOWN_BATCHES || jobs.some(j => ACTIVE.includes(j.status)));
    const live = new Set(shown.flat().map(j => j.job_id));
    for (const [id, row] of rows) {
      if (!live.has(id)) { row.close(); rows.delete(id); }
    }
    const blocks = shown.map(jobs => {
      const active = jobs.filter(j => ACTIVE.includes(j.status) && !j.cancelling);
      const from = { discord: 'From Discord', upload: 'Uploaded' }[jobs[0].source] || 'Started';
      return { key: jobs[0].batch_id || jobs[0].job_id,
        head: [`${jobs.length > 1 ? `${jobs.length} VODs, s` : 'S'}tarted ${when(jobs[0].created_at)}`,
          from === 'Started' ? '' : from],
        cancel: jobs.length > 1 && active.length > 1 && jobs[0].batch_id,
        jobs };
    });
    sync(root, blocks);
  }

  // Reuse the elements already on the page: replacing them would drop focus
  function sync(parent, blocks) {
    const old = new Map([...parent.querySelectorAll('.batch')].map(el => [el.dataset.key, el]));
    const next = blocks.map(block => {
      const el = old.get(block.key) || h('article', { class: 'batch' },
        h('header', {}, h('h2'), h('span', { class: 'dim' }),
          h('button', { type: 'button', class: 'quiet', onclick: act(async () => {
            const { cancelled } = await api.cancelBatch(block.key);
            toast(`Cancelling ${plural(cancelled, 'VOD')}`);
          }) }, 'Cancel batch')),
        h('div', { class: 'jobs' }));
      el.dataset.key = block.key;
      const [title, from, button] = el.firstChild.children;
      title.textContent = block.head[0];
      from.textContent = block.head[1];
      button.hidden = !block.cancel;
      place(el.lastChild, block.jobs.map(job => {
        if (!rows.has(job.job_id)) rows.set(job.job_id, jobRow());
        rows.get(job.job_id).update(job);
        return rows.get(job.job_id).el;
      }));
      return el;
    });
    const more = last.jobs.length && blocks.length < new Set(last.jobs.map(j => j.batch_id || j.job_id)).size;
    if (!next.length) {
      next.push(h('p', { class: 'empty' }, 'No batches yet. Paste a few links above and start one.'));
    } else if (more) {
      next.push(parent.querySelector('.older') || h('button', { type: 'button', class: 'older',
        onclick: () => { showAll = true; update(last); } }, 'Show older batches'));
    }
    place(parent, next);
  }

  return { update, close: () => rows.forEach(row => row.close()) };
}

/** Make `children` the exact contents of `parent`, moving as little as possible. */
function place(parent, children) {
  children.forEach((child, i) => {
    if (parent.children[i] !== child) parent.insertBefore(child, parent.children[i] || null);
  });
  while (parent.children.length > children.length) parent.lastChild.remove();
}

function statusText(job) {
  if (job.cancelling) return 'Cancelling…';
  switch (job.status) {
    case 'queued': return job.queue_position > 1 ? `Waiting, number ${job.queue_position} in line` : 'Up next';
    case 'running': return job.progress ? `${job.progress.stage_name} ${job.progress.percentage}%` : 'Starting…';
    case 'done': return job.clips ? plural(job.clips, 'clip') : 'No clips found';
    case 'cancelled': return 'Cancelled';
    case 'expired': return 'Clips expired';
    default: return 'Failed';
  }
}

function jobRow() {
  let job = null;
  let source = null;
  const name = h('span', { class: 'job-name' });
  const status = h('span', { class: 'job-status' });
  const bar = h('div', { class: 'progress', role: 'progressbar', 'aria-label': 'Progress' }, h('span'));
  const actions = h('div', { class: 'job-actions' });
  const error = h('p', { class: 'job-error' });
  const stages = h('ol', { class: 'stages' }, STAGES.map(s => h('li', {}, s)));
  const log = h('pre', { class: 'log', tabIndex: 0, 'aria-label': 'Log' });
  const link = h('a', { class: 'dim', target: '_blank', rel: 'noreferrer' });
  const details = h('details', { class: 'job-details', ontoggle: () => (details.open ? openLog() : stopLog()) },
    h('summary', {}, name, status), stages, link, log);
  const el = h('div', { class: 'job' }, details, actions, bar, error);
  let actionKey = '';

  function addLine(text) {
    const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
    log.append(`${text}\n`);
    if (atEnd) log.scrollTop = log.scrollHeight;
  }

  async function openLog() {
    stopLog();
    log.textContent = '';
    if (ACTIVE.includes(job.status)) {
      source = new EventSource(`/api/jobs/${job.job_id}/log-stream`);
      source.onopen = () => { log.textContent = ''; }; // the server replays the log
      source.onmessage = event => {
        const data = JSON.parse(event.data);
        if (data.type === 'log') addLine(data.line);
        else if (data.type === 'done') stopLog();
      };
      return;
    }
    try {
      const { log_lines } = await api.job(job.job_id);
      log.textContent = log_lines.filter(l => l !== '__DONE__').join('\n')
        || 'The log is only kept until the server restarts.';
    } catch (err) {
      log.textContent = err.message;
    }
  }

  function stopLog() {
    source?.close();
    source = null;
  }

  const button = (label, work, cls = 'quiet') => h('button', { type: 'button', class: cls, onclick: act(work) }, label);

  function buttons() {
    const active = ACTIVE.includes(job.status);
    const again = async () => { await api.runAgain(job.job_id); toast('Started again'); };
    if (active) return job.cancelling ? [] : [button('Cancel', () => api.cancelJob(job.job_id))];
    const out = [];
    if (job.to_review) out.push(h('a', { class: 'button', href: `#review?job=${job.job_id}` }, `Review ${job.to_review}`));
    if (['failed', 'cancelled'].includes(job.status)) out.push(button('Retry', again, ''));
    else out.push(button('Run again', again));
    if (!job.clips) out.push(button('Remove', () => api.removeJob(job.job_id)));
    return out;
  }

  function update(next) {
    const before = job?.status;
    job = next;
    name.textContent = job.name;
    status.textContent = statusText(job);
    el.dataset.status = job.status;
    const running = job.status === 'running';
    bar.hidden = !running;
    const pct = job.progress?.percentage || 0;
    bar.setAttribute('aria-valuenow', pct);
    bar.firstChild.style.width = `${pct}%`;
    [...stages.children].forEach((li, i) => {
      const at = job.status === 'done' ? STAGES.length : job.progress ? job.progress.stage : -1;
      li.className = i < at ? 'done' : i === at && running ? 'now' : '';
    });
    error.textContent = job.status === 'failed' ? job.error : '';
    error.hidden = !error.textContent;
    link.hidden = !/^https?:\/\//.test(job.source_url || '');
    if (!link.hidden) { link.href = job.source_url; link.textContent = job.source_url; }
    const took = job.finished_at && job.status === 'done' ? `Took ${clock(job.finished_at - job.created_at)}` : '';
    status.title = took;
    const key = [job.status, job.cancelling, job.to_review, job.clips].join();
    if (key !== actionKey) { actionKey = key; actions.replaceChildren(...buttons()); }
    if (details.open && before === 'queued' && running && !source) openLog();
  }

  return { el, update, close: stopLog };
}
