import { api } from './api.js';
import { act, h, toast } from './util.js';

const START = { x: 0.72, y: 0.68, width: 0.26, height: 0.29 };
const MIN = 0.04;
const clamp = (v, low, high) => Math.min(high, Math.max(low, v));

/** Let the person mark the facecam on the original clip, then remake the Short. */
export async function openFacecam(clip, done) {
  let box = null;
  const frame = h('div', { class: 'cam-box', tabIndex: 0, role: 'group',
    'aria-label': 'Facecam. Arrow keys move it, Shift with arrow keys resizes it.' },
  h('span', { class: 'cam-corner' }));
  const video = h('video', { src: clip.original_url, muted: true, playsInline: true, preload: 'auto' });
  // The player's own controls would cover the corners, where facecams usually are
  const seek = h('input', { type: 'range', min: 0, max: 1000, value: 0, 'aria-label': 'Position in the clip',
    oninput: () => { if (video.duration) video.currentTime = seek.value / 1000 * video.duration; } });
  const has = h('input', { type: 'checkbox', onchange: () => { box = has.checked ? box || { ...START } : box; draw(); } });
  const whole = h('input', { type: 'checkbox' });
  const note = h('p', { class: 'dim', role: 'status' }, 'Looking for the facecam…');
  const picture = h('div', { class: 'cam-picture' }, video, frame);
  const dialog = h('dialog', { class: 'cam', onclose: () => dialog.remove() },
    h('h2', {}, 'Where is the facecam?'),
    h('p', { class: 'dim' }, 'Drag the box over the camera. Drag its corner to resize it.'),
    picture, seek, note,
    h('label', { class: 'check' }, has, 'This clip has a facecam'),
    h('label', { class: 'check' }, whole, 'Use this for every clip from the VOD'),
    h('div', { class: 'dialog-buttons' },
      h('button', { type: 'button', class: 'primary', onclick: act(async () => {
        await api.remake(clip.clip_id, { facecam: has.checked ? box : null, whole_vod: whole.checked });
        dialog.close();
        toast('Making the Short again');
        done();
      }) }, 'Make the Short again'),
      h('button', { type: 'button', class: 'quiet', onclick: () => dialog.close() }, 'Cancel')));

  function draw() {
    frame.hidden = !has.checked || !box;
    if (!box) return;
    Object.assign(frame.style, { left: `${box.x * 100}%`, top: `${box.y * 100}%`,
      width: `${box.width * 100}%`, height: `${box.height * 100}%` });
  }

  function change(from, dx, dy, resize) {
    box = resize
      ? { ...from, width: clamp(from.width + dx, MIN, 1 - from.x), height: clamp(from.height + dy, MIN, 1 - from.y) }
      : { ...from, x: clamp(from.x + dx, 0, 1 - from.width), y: clamp(from.y + dy, 0, 1 - from.height) };
    draw();
  }

  frame.addEventListener('pointerdown', event => {
    event.preventDefault();
    frame.focus();
    frame.setPointerCapture(event.pointerId);
    const from = { ...box };
    const resize = event.target !== frame;
    const area = picture.getBoundingClientRect();
    const move = e => change(from, (e.clientX - event.clientX) / area.width,
      (e.clientY - event.clientY) / area.height, resize);
    const stop = () => {
      frame.removeEventListener('pointermove', move);
      frame.removeEventListener('pointerup', stop);
      frame.removeEventListener('pointercancel', stop);
    };
    frame.addEventListener('pointermove', move);
    frame.addEventListener('pointerup', stop);
    frame.addEventListener('pointercancel', stop);
  });
  frame.addEventListener('keydown', event => {
    const [dx, dy] = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key] || [];
    if (dx === undefined) return;
    event.preventDefault();
    change(box, dx * 0.005, dy * 0.005, event.shiftKey);
  });

  document.body.append(dialog);
  draw();
  dialog.showModal();
  try {
    const { facecam, detected } = await api.facecam(clip.clip_id);
    if (box) return; // already placed by hand while detection ran
    box = facecam || { ...START };
    has.checked = Boolean(facecam);
    note.textContent = !detected ? 'This is the box you set earlier.'
      : facecam ? 'Found one automatically. Adjust it if it’s off.' : 'No facecam found automatically.';
  } catch (err) {
    box = box || { ...START };
    note.textContent = err.message;
  }
  draw();
}
