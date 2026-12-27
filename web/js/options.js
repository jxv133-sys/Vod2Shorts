// Fine-tuning that isn't a saved setting: kept in this browser and sent with
// every batch started from it. Empty means the server's default.

const KEY = 'vod2shorts.extras';

const NUMBER = { type: 'number' };
export const EXTRAS = [
  { name: 'keywords', label: 'Keywords', type: 'text', placeholder: 'crazy, watch this, insane',
    hint: 'Words that make a moment score higher, separated by commas.' },
  { name: 'genre', label: 'Genre', type: 'select',
    options: [['', 'Detect'], ['gaming', 'Gaming'], ['podcast', 'Podcast'], ['comedy', 'Comedy']] },
  { name: 'platform', label: 'Clip length rule', type: 'select',
    options: [['', 'Use the lengths below'], ['shorts', 'YouTube Shorts (10–60 s)'],
      ['tiktok', 'TikTok (7–60 s)'], ['reels', 'Instagram Reels (5–90 s)']] },
  { name: 'min_clip_duration', label: 'Shortest clip (seconds)', ...NUMBER, min: 5, max: 120, step: 1, placeholder: '15' },
  { name: 'max_clip_duration', label: 'Longest clip (seconds)', ...NUMBER, min: 10, max: 300, step: 1, placeholder: '45' },
  { name: 'text_weight', label: 'Speech weight', type: 'range', min: 0, max: 1, step: 0.05, value: 0.5,
    hint: 'How much what is said counts. Only used without the LLM.' },
  { name: 'audio_weight', label: 'Loudness weight', type: 'range', min: 0, max: 1, step: 0.05, value: 0.5,
    hint: 'How much loud moments count. Only used without the LLM.' },
  { name: 'reaction_weight', label: 'Reaction words weight', type: 'range', min: 0, max: 10, step: 0.5, value: 3,
    hint: 'Bonus for words like “wow” and “no way”.' },
  { name: 'llm_audio_spike_percentage', label: 'LLM picks kept for loud moments', type: 'range', min: 0, max: 1, step: 0.05, value: 0.2 },
  { name: 'llm_audio_gate', label: 'Lower the LLM score of quiet moments', type: 'checkbox', value: true },
  { name: 'repetition_penalty_threshold', label: 'Repetition limit', type: 'range', min: 0, max: 1, step: 0.05, value: 0.4,
    hint: 'Speech with a smaller share of different words than this scores lower.' },
  { name: 'repetition_penalty_multiplier', label: 'Repetition penalty', type: 'range', min: 0, max: 1, step: 0.05, value: 0.5 },
  { name: 'burn_subtitles', label: 'Burn subtitles into the original clips too', type: 'checkbox', value: false },
  { name: 'subtitle_style', label: 'Subtitle style on originals', type: 'select',
    options: [['', 'Bubble'], ['popup', 'Popup'], ['highlight', 'Highlight'], ['karaoke', 'Karaoke']] },
  { name: 'trim_silence', label: 'Trim silence from the original clips', type: 'checkbox', value: false },
  { name: 'output_dir', label: 'Output folder on the server', type: 'text', placeholder: 'Default folder' },
];

export function loadExtras() {
  try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; }
}

export function saveExtra(name, value) {
  const all = loadExtras();
  if (value === '' || value === undefined) delete all[name];
  else all[name] = value;
  localStorage.setItem(KEY, JSON.stringify(all));
}

export function clearExtras() { localStorage.removeItem(KEY); }

/** `{extras, output_dir}` for a batch. */
export function batchExtras() {
  const { output_dir = '', ...extras } = loadExtras();
  return { extras, output_dir };
}
