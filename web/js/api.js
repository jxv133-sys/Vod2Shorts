async function call(method, path, body) {
  let response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    const err = new Error("Can't reach the server. Is it running?");
    err.offline = true;
    throw err;
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const err = new Error(data.error || `The server answered with an error (${response.status})`);
    err.status = response.status;
    err.details = data.errors;
    throw err;
  }
  return data;
}

const id = encodeURIComponent;

export const api = {
  overview: () => call('GET', '/overview'),
  startBatch: body => call('POST', '/batches', body),
  cancelBatch: batch => call('POST', `/batches/${id(batch)}/cancel`),
  moments: async job => (await call('GET', `/jobs/${id(job)}/moments`)).moments,
  log: async job => (await call('GET', `/jobs/${id(job)}/log`)).lines,
  cancelJob: job => call('POST', `/jobs/${id(job)}/cancel`),
  runAgain: job => call('POST', `/jobs/${id(job)}/again`),
  removeJob: job => call('DELETE', `/jobs/${id(job)}`),
  clips: async () => (await call('GET', '/clips')).clips,
  editClip: (clip, changes) => call('PATCH', `/clips/${id(clip)}`, changes),
  setGame: async (clip, game) => (await call('POST', `/clips/${id(clip)}/game`, { game })).clips,
  review: (clip, review) => call('POST', `/clips/${id(clip)}/review`, { review }),
  remake: (clip, body = {}) => call('POST', `/clips/${id(clip)}/remake`, body),
  facecam: clip => call('GET', `/clips/${id(clip)}/facecam`),
  deleteClip: clip => call('DELETE', `/clips/${id(clip)}`),
  markUploaded: (clips, uploaded) => call('POST', '/clips/uploaded', { clip_ids: clips, uploaded }),
  queueUpload: (clips, upload = true) => call('POST', '/clips/upload', { clip_ids: clips, upload }),
  youtube: () => call('GET', '/youtube'),
  connectYoutube: () => call('POST', '/youtube/connect', { time_zone: Intl.DateTimeFormat().resolvedOptions().timeZone }),
  disconnectYoutube: () => call('POST', '/youtube/disconnect', {}),
  settings: () => call('GET', '/settings'),
  saveSettings: changes => call('PATCH', '/settings', changes),
  channel: () => call('GET', '/channel'),
  setChannel: (url, months) => call('PUT', '/channel', { url, months }),
  channelAgain: deleteOld => call('POST', '/channel/again', { delete_old: deleteOld }),
  pauseChannel: now => call('POST', '/channel/pause', { now }),
  resumeChannel: () => call('POST', '/channel/resume', {}),
  channelQueue: () => call('GET', '/channel/queue'),
  moveInChannel: (id, action) => call('POST', `/channel/queue/${encodeURIComponent(id)}`, { action }),
  stopChannel: () => call('DELETE', '/channel'),
  cache: async () => (await call('GET', '/cache')).entries,
  models: () => call('GET', '/ollama/models'),

  /** Upload one video as a job; `progress` gets 0–100. */
  upload(file, fields, progress) {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append('video', file);
      for (const [name, value] of Object.entries(fields)) form.append(name, value);
      const request = new XMLHttpRequest();
      request.open('POST', '/api/jobs');
      request.upload.onprogress = e => e.lengthComputable && progress(Math.round(e.loaded / e.total * 100));
      request.onerror = () => reject(new Error(`Uploading ${file.name} failed`));
      request.onload = () => {
        let data = {};
        try { data = JSON.parse(request.responseText); } catch { /* not JSON */ }
        if (request.status < 300) resolve(data);
        else reject(new Error(data.error || `Uploading ${file.name} failed (${request.status})`));
      };
      request.send(form);
    });
  },
};
