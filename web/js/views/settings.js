import { api } from '../api.js';
import { EXTRAS, clearExtras, loadExtras, saveExtra } from '../options.js';
import { act, field, h, select, toast } from '../util.js';

const LABELS = {
  top_n: 'Clips per VOD', whisper_model: 'Transcription model', language: 'Spoken language',
  llm_enabled: 'LLM judging', llm_model: 'LLM model', download_quality: 'Video quality',
  edit_style: 'Editing', idle_hands: 'Share the PC with Idle Hands',
  whisper_on_pc: 'Transcribe on the PC', cache_days: 'Days to keep VODs and unreviewed Discord clips',
};
const HINTS = {
  whisper_model: 'Bigger is slower and more accurate.',
  language: '“auto”, or a 2-letter code like en.',
  edit_style: 'Clean adds cuts, a cold open and zooms. Hype also adds shake and a boom.',
  idle_hands: 'Jobs use the PC’s GPU only when Idle Hands gives them a turn.',
  whisper_on_pc: 'Uses the PC’s NVIDIA card through Idle Hands. The first job sets Whisper up there, which takes a while.',
  llm_enabled: 'The LLM picks between clips, sets the cuts and writes the text.',
};
const NAMES = { true: 'On', false: 'Off', off: 'Captions only', clean: 'Clean', hype: 'Hype' };
const LIMITS = { top_n: [1, 20], cache_days: [1, 60] };

export async function open(root) {
  const { settings, choices, endpoints } = await api.settings();
  const models = h('datalist', { id: 'models' });
  const modelNote = h('p', { class: 'hint' });

  const inputs = Object.keys(LABELS).filter(key => key in settings).map(key => {
    const value = settings[key];
    let input;
    if (choices[key]) {
      input = select(choices[key].map(c => [c, key === 'download_quality' ? `${c}p` : NAMES[c] || c]), String(value));
    } else if (LIMITS[key]) {
      input = h('input', { type: 'number', min: LIMITS[key][0], max: LIMITS[key][1], value });
    } else {
      input = h('input', { type: 'text', value, spellcheck: false, list: key === 'llm_model' ? 'models' : null });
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
    const el = field(LABELS[key], input, HINTS[key]);
    if (key === 'llm_model') el.append(models, modelNote);
    return el;
  });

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
    advanced());

  api.models().then(({ models: found, error }) => {
    models.replaceChildren(...found.map(name => h('option', { value: name })));
    modelNote.textContent = error ? 'Can’t reach Ollama to list its models.'
      : found.length ? `On that server: ${found.join(', ')}` : 'That server has no models yet.';
  }).catch(() => {});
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
