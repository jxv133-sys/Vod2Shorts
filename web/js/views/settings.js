import { api } from '../api.js';
import { EXTRAS, clearExtras, loadExtras, saveExtra } from '../options.js';
import { act, channelProgress, field, h, plural, select, toast } from '../util.js';

const LABELS = {
  top_n: 'Clips per VOD', whisper_model: 'Transcription model', language: 'Spoken language',
  llm_enabled: 'LLM judging', llm_model: 'LLM model',
  vision_model: 'Model that looks at frames', download_quality: 'Video quality',
  edit_style: 'Editing', idle_hands: 'Share the PC with Idle Hands',
  whisper_on_pc: 'Transcribe on the PC', cache_days: 'Days to keep VODs and unreviewed Discord clips',
  uploads_per_day: 'Uploads per day', upload_hours: 'Upload hours', time_zone: 'Time zone',
  upload_privacy: 'Who can see uploads', uploads_paused: 'Pause uploads',
};
const HINTS = {
  vision_model: 'Only used when the LLM model can’t see pictures itself. Empty turns it off.',
  whisper_model: 'Bigger is slower and more accurate.',
  language: '“auto”, or a 2-letter code like en.',
  edit_style: 'Clean adds cuts, a cold open and zooms. Hype also adds shake and a boom.',
  idle_hands: 'Jobs use the PC’s GPU only when Idle Hands gives them a turn.',
  whisper_on_pc: 'Uses the PC’s NVIDIA card through Idle Hands. The first job sets Whisper up there, which takes a while.',
  uploads_per_day: 'The most in one day. They go up evenly spread over the upload hours.',
  upload_hours: 'From and to, on a 24-hour clock, like 10-22.',
  time_zone: 'Like Europe/London. Empty is UTC.',
  upload_privacy: 'Used for clips that go up from now on.',
  llm_enabled: 'The LLM picks between clips, sets the cuts and writes the text.',
};
const NAMES = { true: 'On', false: 'Off', off: 'Captions only', clean: 'Clean', hype: 'Hype',
  public: 'Everyone', unlisted: 'People with the link', private: 'Only you' };
const UPLOADS = ['uploads_per_day', 'upload_hours', 'time_zone', 'upload_privacy', 'uploads_paused'];
const LIMITS = { top_n: [1, 20], uploads_per_day: [1, 24], cache_days: [1, 60] };

export async function open(root) {
  const { settings, choices, endpoints } = await api.settings();
  const models = h('datalist', { id: 'models' });
  const modelNote = h('p', { class: 'hint' });

  const byKey = {};
  const setting = key => {
    const value = settings[key];
    let input;
    if (choices[key]) {
      input = select(choices[key].map(c => [c, key === 'download_quality' ? `${c}p` : NAMES[c] || c]), String(value));
    } else if (LIMITS[key]) {
      input = h('input', { type: 'number', min: LIMITS[key][0], max: LIMITS[key][1], value });
    } else {
      input = h('input', { type: 'text', value, spellcheck: false, list: ['llm_model', 'vision_model'].includes(key) ? 'models' : null });
    }
    let good = input.value;
    input.addEventListener('change', async () => {
      try {
        const saved = await api.saveSettings({ [key]: input.value });
        good = input.value = String(saved.settings[key]);
        toast(`Saved: ${LABELS[key]}`);
      } catch (err) {
        input.value = good;
        toast(err.message.replace(key, LABELS[key]));
      }
    });
    byKey[key] = input;
    const el = field(LABELS[key], input, HINTS[key]);
    if (key === 'llm_model') el.append(models, modelNote);
    return el;
  };
  const known = Object.keys(LABELS).filter(key => key in settings);
  const inputs = known.filter(key => !UPLOADS.includes(key)).map(setting);
  const uploads = known.filter(key => UPLOADS.includes(key)).map(setting);
  const youtube = youtubeBox(async () => {
    // Connecting fills in the time zone if there was none
    byKey.time_zone.value = (await api.settings()).settings.time_zone;
  });

  const channel = channelBox(await api.channel());

  root.append(
    h('section', {}, h('h1', {}, 'Settings'),
      h('p', { class: 'dim' }, 'Used by new batches here and by the Discord bot.'),
      h('div', { class: 'fields' }, inputs),
      h('p', {}, 'Ollama address: ', h('code', {}, endpoints.ollama || 'not set'), ' ',
        h('span', { class: 'dim' }, 'Change it with OLLAMA_HOST in the server’s .env file.')),
      h('p', {}, 'Transcription: ', endpoints.whisper ? h('code', {}, endpoints.whisper) : 'on the server’s own CPU', ' ',
        h('span', { class: 'dim' }, 'Turn on “Transcribe on the PC”, or set WHISPER_URL in .env, to use a graphics card.')),
      h('p', {}, 'Idle Hands: ', endpoints.idle_hands ? h('code', {}, endpoints.idle_hands) : 'not set', ' ',
        h('span', { class: 'dim' }, 'Set IDLE_HANDS_ADDRESS and IDLE_HANDS_KEY in .env to share the PC.'))),
    channel.el,
    h('section', { class: 'youtube' }, h('h2', {}, 'YouTube uploads'), youtube.el, h('div', { class: 'fields' }, uploads)),
    advanced());

  api.models().then(({ models: found, error }) => {
    models.replaceChildren(...found.map(name => h('option', { value: name })));
    modelNote.textContent = error ? 'Can’t reach Ollama to list its models.'
      : found.length ? `On that server: ${found.join(', ')}` : 'That server has no models yet.';
  }).catch(() => {});
  return { close: youtube.close, update: overview => channel.update(overview.channel) };
}

/** The channel whose videos are clipped without anyone pasting links. */
function channelBox(state) {
  const link = h('input', { type: 'text', value: state.url, placeholder: 'https://www.youtube.com/@name', spellcheck: false });
  const months = h('input', { type: 'number', min: 0, max: 60, value: state.months ?? 10 });
  const status = h('div', { class: 'channel-status', role: 'status' });
  const stop = h('button', { type: 'button', onclick: act(async () => {
    update(await api.stopChannel());
    toast('Stopped. A VOD that’s being clipped now still finishes.');
  }) }, 'Stop');
  const deleteOld = h('input', { type: 'checkbox' });
  const again = h('details', { class: 'fold' }, h('summary', {}, 'Clip everything again'),
    h('p', { class: 'dim' }, 'Starts over with every VOD of the channel. Downloaded VODs are kept and used again.'),
    h('label', { class: 'check' }, deleteOld, 'Also delete the old clips, except ones I kept or uploaded'),
    h('button', { type: 'button', onclick: act(async () => {
      if (deleteOld.checked && !confirm('Delete the old clips that weren’t kept or uploaded? This can’t be undone.')) return;
      const { deleted, ...now } = await api.channelAgain(deleteOld.checked);
      update(now);
      toast(deleteOld.checked ? `Starting over. ${plural(deleted, 'old clip')} deleted.` : 'Starting over');
      deleteOld.checked = false;
      again.open = false;
    }) }, 'Clip everything again'));
  const save = h('button', { type: 'submit', class: 'primary' });
  let shown;
  function update(now) {
    if (!now || JSON.stringify(now) === shown) return;
    shown = JSON.stringify(now);
    stop.hidden = again.hidden = !now.url;
    save.textContent = now.url ? 'Save' : 'Clip this channel';
    status.replaceChildren(...now.url ? [
      h('p', {}, 'Clipping ', h('a', { href: now.url, target: '_blank', rel: 'noreferrer' }, now.name), `${now.paused ? ' (paused)' : ''}. ${channelProgress(now)}. `,
        h('a', { href: '#new' }, 'See what’s up next')),
      now.note && h('p', { class: 'job-error' }, now.note)].filter(Boolean) : []);
  }
  const start = act(async () => {
    save.textContent = 'Reading the channel…';
    try {
      const now = await api.setChannel(link.value, months.value);
      link.value = now.url;
      shown = '';
      update(now);
      toast(`Clipping ${now.name}`);
    } catch (err) {
      save.textContent = stop.hidden ? 'Clip this channel' : 'Save';
      throw err;
    }
  });
  save.addEventListener('click', event => { event.preventDefault(); start.call(save, event); });
  update(state);
  return { update, el: h('section', { class: 'youtube' }, h('h2', {}, 'Clip a channel'),
    h('p', { class: 'dim' }, 'New uploads and past videos are clipped with the settings above, one at a time. '
      + 'New uploads go before past ones, and links you paste go before both.'),
    status,
    h('form', {}, h('div', { class: 'fields' }, field('YouTube channel', link),
      field('Months of past videos', months, '0 clips new uploads only.')),
    h('div', { class: 'channel-buttons' }, save, stop)), again) };
}

/** Signing in to YouTube: shows Google's code and waits for it to be entered. */
function youtubeBox(connected) {
  const el = h('div', { class: 'connect', role: 'status' });
  let timer;
  let closed = false;
  const connect = label => h('button', { type: 'button', class: 'primary', onclick: act(async () => {
    draw(await api.connectYoutube());
    await connected();
  }) }, label);

  function draw(state) {
    if (closed) return;
    clearTimeout(timer);
    const problem = (state.problem || state.note) && h('p', { class: 'job-error' }, state.problem || state.note);
    if (!state.set_up) {
      el.replaceChildren(h('p', {}, 'Set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET in the server’s .env file first. '
        + 'The README shows how to get them from Google.'));
    } else if (state.code) {
      el.replaceChildren(h('p', {}, 'Open ', h('a', { href: state.code_url, target: '_blank', rel: 'noopener' },
        state.code_url.replace(/^https:\/\/(www\.)?/, '')), ' on any device, enter this code, and pick your channel:'),
      h('p', { class: 'code' }, state.code), h('p', { class: 'dim' }, 'Waiting for you to allow it…'));
      timer = setTimeout(check, 3000);
    } else if (state.connected) {
      el.replaceChildren(h('p', {}, 'Connected to ', h('strong', {}, state.channel || 'your channel'), '.'), problem || '',
        h('button', { type: 'button', onclick: act(async () => draw(await api.disconnectYoutube())) }, 'Disconnect'));
    } else {
      el.replaceChildren(h('p', {}, 'Connect your channel to upload clips from Ready and Discord.'), problem || '',
        connect('Connect YouTube'));
    }
  }
  async function check() {
    try { draw(await api.youtube()); } catch { if (!closed) timer = setTimeout(check, 6000); }
  }
  check();
  return { el, close() { closed = true; clearTimeout(timer); } };
}

function advanced() {
  const section = h('details', { class: 'fold advanced' }, h('summary', {}, 'Advanced'));
  const box = h('div');
  section.append(box);
  function draw() {
    const now = loadExtras();
    box.replaceChildren(
      h('p', { class: 'dim' }, 'Used by batches started from this browser, not by the Discord bot.'),
      h('div', { class: 'fields' }, EXTRAS.map(extra => control(extra, now[extra.name]))),
      h('button', { type: 'button', onclick: act(async () => { clearExtras(); draw(); toast('Back to the defaults'); }) },
        'Reset advanced settings'));
  }
  draw();
  return section;
}

function control(extra, saved) {
  const value = saved ?? extra.value ?? '';
  if (extra.type === 'checkbox') {
    const box = h('input', { type: 'checkbox', checked: value,
      onchange: () => saveExtra(extra.name, box.checked === extra.value ? '' : box.checked) });
    return h('label', { class: 'check' }, box, extra.label);
  }
  if (extra.type === 'select') {
    const pick = select(extra.options, value, { onchange: () => saveExtra(extra.name, pick.value) });
    return field(extra.label, pick, extra.hint);
  }
  const input = h('input', { type: extra.type, min: extra.min, max: extra.max, step: extra.step,
    placeholder: extra.placeholder || '', spellcheck: false });
  input.value = value;
  if (extra.type !== 'range') {
    input.addEventListener('change', () => {
      if (!input.reportValidity()) { input.value = loadExtras()[extra.name] ?? ''; return; }
      saveExtra(extra.name, input.value.trim());
    });
    return field(extra.label, input, extra.hint);
  }
  const shown = h('output', {}, String(value));
  input.addEventListener('input', () => { shown.textContent = input.value; });
  input.addEventListener('change', () => saveExtra(extra.name, Number(input.value) === extra.value ? '' : Number(input.value)));
  const el = field(extra.label, input, extra.hint);
  el.querySelector('label').append(' ', shown);
  return el;
}
