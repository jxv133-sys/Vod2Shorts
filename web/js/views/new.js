import { api } from '../api.js';
import { batchExtras } from '../options.js';
import { act, channelProgress, field, h, plural, select, size, toast } from '../util.js';
import { batchList } from './jobs.js';

const MAX_LINKS = 25;

export async function open(root) {
  const [{ settings, choices }, cached] = await Promise.all([api.settings(), api.cache()]);
  const batches = h('section', { class: 'batches', 'aria-label': 'Batches' });
  const channel = h('div', { class: 'channel-line', hidden: true });
  root.append(starter(settings, choices, cached), channel, batches);
  const list = batchList(batches);
  let shown;
  return { close: list.close, update(overview) {
    list.update(overview);
    const now = overview.channel;
    if (JSON.stringify(now) === shown) return;
    shown = JSON.stringify(now);
    channel.hidden = !now.url;
    if (now.url) {
      channel.replaceChildren(
        h('p', {}, 'Clipping ', h('a', { href: '#settings' }, now.name), `. ${channelProgress(now)}`),
        now.note ? h('p', { class: 'job-error' }, now.note) : '');
    }
  } };
}

function countLinks(text) {
  return new Set(text.split(/\s+/).filter(Boolean)).size;
}

function starter(settings, choices, cached) {
  let files = [];
  const links = h('textarea', {
    rows: 1, spellcheck: false, autocomplete: 'off', oninput: refreshButton,
    'aria-label': 'Links to VODs, one per line',
    placeholder: 'Paste YouTube or Twitch links, one per line',
  });
  const EDITING = [['off', 'Captions only'], ['clean', 'Clean'], ['hype', 'Hype']];
  const options = {
    top_n: h('input', { type: 'number', min: 1, max: 20, value: settings.top_n }),
    download_quality: select(choices.download_quality.map(q => [q, `${q}p`]), settings.download_quality),
    edit_style: select(EDITING, settings.edit_style),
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
  const summary = h('p', { class: 'dim starter-summary' });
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
    // Grows with what's pasted
    links.rows = Math.min(8, Math.max(1, links.value.split('\n').length));
    const picked = chosen().length;
    summary.textContent = [`${plural(Number(options.top_n.value) || 0, 'clip')} per VOD`,
      `${options.download_quality.value}p`,
      `${EDITING.find(([key]) => key === options.edit_style.value)?.[1]} editing`,
      `LLM ${options.llm_enabled.value === 'true' ? 'on' : 'off'}`,
      picked && `${plural(picked, 'downloaded VOD')} chosen`].filter(Boolean).join(', ');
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
  const panel = h('div', { class: 'options', id: 'options', hidden: true },
    h('div', { class: 'option-fields' },
      field('Clips per VOD', options.top_n),
      field('Video quality', options.download_quality),
      field('Editing', options.edit_style),
      field('LLM judging', options.llm_enabled)),
    h('div', { class: 'option-sources' },
      picks.length > 0 && h('div', {}, h('h2', {}, 'Already downloaded'),
        h('div', { class: 'picks' }, picks.map(p => p.row))),
      h('div', {}, h('h2', {}, 'From this device'), fileInput, drop)),
    h('a', { class: 'dim', href: '#settings' }, 'Change the defaults'));
  const toggle = h('button', { type: 'button', 'aria-expanded': 'false', 'aria-controls': 'options',
    onclick: () => {
      panel.hidden = !panel.hidden;
      toggle.setAttribute('aria-expanded', String(!panel.hidden));
    } }, 'Options');
  for (const el of Object.values(options)) el.addEventListener('input', refreshButton);
  const box = h('section', { class: 'starter', 'aria-label': 'Start a batch' },
    h('div', { class: 'starter-bar' }, links, toggle, start), summary, limit, panel, fileList, problems);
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
