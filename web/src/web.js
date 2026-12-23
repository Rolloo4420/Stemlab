/* StemLab in the browser. app/static/app.js is used unchanged: this file answers its /api/... requests from
   two kinds of workers (SCNet separation, and Python for everything else). Nothing is uploaded anywhere. */
'use strict';
(function () {
  const BASE = new URL('.', document.currentScript.src).href;
  const CFG = window.STEMLAB_WEB;                     // written by build.py
  const realFetch = window.fetch.bind(window);
  const SR = 44100, CHUNK = 11 * SR, FADE = Math.floor(CHUNK / 10), SOURCES = 4;
  const LOSSY = /\.(mp3|ogg|m4a|aac)$/i;
  const jobs = new Map();                             // id -> {pub, stems: Map(name -> Blob), original: File, ...}
  const queue = [];
  let active = null;

  /* ---------------- status line (first load downloads the engine) */
  const status = (text) => {
    let el = document.getElementById('webStatus');
    const host = document.getElementById('uploadCard');
    if (!el && host) { el = document.createElement('div'); el.id = 'webStatus'; el.className = 'note'; el.setAttribute('role', 'status'); host.append(el); }
    if (el) { el.textContent = text || ''; el.hidden = !text; }
  };
  const supported = typeof WebAssembly === 'object' && typeof Worker === 'function' && typeof BigInt === 'function' && !!(window.AudioContext || window.webkitAudioContext) && !!window.crypto;

  /* ---------------- Python worker */
  let pyw = null, pyReady = null, pySeq = 0;
  const pending = new Map();
  function startPython() {
    pyw = new Worker(BASE + 'pyworker.js', { type: 'module' });
    pyw.onmessage = (e) => {
      const m = e.data;
      if (m.event) return onPyEvent(m);
      const p = pending.get(m.id); if (!p) return;
      pending.delete(m.id);
      if (m.error) p.reject(new Error(m.error)); else p.resolve(m.result);
    };
    pyw.onerror = (e) => { killPython(new Error('The analysis engine stopped (most likely out of memory). ' + (e.message || ''))); };
    pyReady = callRaw({ op: 'init', base: BASE, packages: CFG.packages });
    pyReady.catch(() => { pyReady = null; });
  }
  function callRaw(msg, transfer) {
    const id = ++pySeq;
    return new Promise((resolve, reject) => { pending.set(id, { resolve, reject }); pyw.postMessage({ ...msg, id }, transfer || []); });
  }
  async function call(msg, transfer) {
    if (!pyw || !pyReady) startPython();
    await pyReady;
    return callRaw(msg, transfer);
  }
  function killPython(reason) {
    if (pyw) pyw.terminate();
    pyw = null; pyReady = null;
    pending.forEach((p) => p.reject(reason)); pending.clear();
    jobs.forEach((j) => { if (j !== active) j.gone = true; });       // its files lived in that worker
  }
  function onPyEvent(m) {
    const d = m.data, j = jobs.get(d.id);
    if (!j) return;
    if (m.event === 'stems') {
      for (const [name, bytes] of Object.entries(m.files)) j.stems.set(name, new Blob([bytes], { type: 'audio/wav' }));
    } else if (m.event === 'state' && j.pub.status !== 'cancelled') {
      j.pub = d; j.pub.eta_s = eta(j);
    }
  }

  /* ---------------- separation workers */
  let modelBytes = null;
  async function sha256(buf) { return [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map((b) => b.toString(16).padStart(2, '0')).join(''); }
  async function model(report) {
    if (modelBytes) return modelBytes;
    const url = BASE + CFG.model.file + '?v=' + CFG.model.sha256.slice(0, 12);
    let cache = null;
    try { cache = await caches.open('stemlab-model'); } catch (e) { /* private window */ }
    let res = cache && await cache.match(url), buf;
    if (!res) {
      res = await realFetch(url);
      if (!res.ok) throw new Error('Could not download the AI model (HTTP ' + res.status + '). Check the connection and press Retry.');
      const total = CFG.model.size, out = new Uint8Array(total), reader = res.body.getReader();
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (got + value.length > total) throw new Error('The downloaded AI model is damaged. Reload the page.');
        out.set(value, got); got += value.length;
        report(`downloading the AI model, first visit only (${got >> 20} of ${total >> 20} MB)`);
      }
      buf = out.buffer;
      if (got !== total || await sha256(buf) !== CFG.model.sha256) throw new Error('The downloaded AI model is damaged. Reload the page.');
      if (cache) { try { await cache.put(url, new Response(buf.slice(0))); } catch (e) { /* storage full */ } }
    } else {
      buf = await res.arrayBuffer();
      if (await sha256(buf) !== CFG.model.sha256) { await cache.delete(url); return model(report); }
    }
    modelBytes = buf;
    return buf;
  }
  function workerCount(chunks) {
    const q = +new URLSearchParams(location.search).get('workers');
    if (q) return Math.min(q, chunks);
    const cores = navigator.hardwareConcurrency || 4, mem = navigator.deviceMemory;    // Firefox / Safari: no deviceMemory
    const cap = mem && mem < 8 ? 2 : (mem >= 8 && cores >= 12 ? 4 : 3);
    return Math.max(1, Math.min(cap, cores - 1, chunks));
  }
  /* the chunking and crossfade of app/scnet.py */
  function chunkStarts(n) {
    if (n <= CHUNK) return [0];
    const out = [];
    for (let a = 0; a < n - CHUNK; a += CHUNK - FADE) out.push(a);
    out.push(n - CHUNK);
    return out;
  }
  function chunkWindow(start, length, n) {
    const w = new Float32Array(length).fill(1), f = Math.min(FADE, length);
    for (let i = 0; i < f; i++) {
      const r = Math.fround((i + 1) / (f + 1));
      if (start > 0) w[i] *= r;
      if (start + length < n) w[length - 1 - i] *= r;
    }
    return w;
  }
  async function separate(j, L, R) {
    const n = L.length;
    const out = [...Array(SOURCES)].map(() => [new Float32Array(n), new Float32Array(n)]);
    let sum = 0, sq = 0, silent = true;
    for (let i = 0; i < n; i++) { const v = (L[i] + R[i]) / 2; sum += v; if (L[i] || R[i]) silent = false; }
    const mu = sum / n;
    for (let i = 0; i < n; i++) { const v = (L[i] + R[i]) / 2 - mu; sq += v * v; }
    const sd = Math.sqrt(sq / n);
    if (sd < 1e-7 || silent) return out;
    const starts = chunkStarts(n), length = Math.min(n, CHUNK), count = workerCount(starts.length);
    const weight = new Float32Array(n);
    for (const a of starts) { const w = chunkWindow(a, length, n); for (let i = 0; i < length; i++) weight[a + i] += w[i]; }
    const bytes = await model((t) => stage(j, 0.01, 'Separating: ' + t));
    stage(j, 0.014, 'Separating: loading SCNet');
    const workers = [];
    j.stopSep = null;
    try {
      await new Promise((resolve, reject) => {
        j.stopSep = () => reject(new Error('cancelled'));
        let next = 0, done = 0;
        const feed = (w) => {
          if (next >= starts.length) return;
          const id = next++, a = starts[id], x = new Float32Array(2 * CHUNK);
          for (let i = 0; i < length; i++) { x[i] = (L[a + i] - mu) / sd; x[CHUNK + i] = (R[a + i] - mu) / sd; }
          w.postMessage({ op: 'chunk', id, x }, [x.buffer]);
        };
        for (let k = 0; k < count; k++) {
          const w = new Worker(BASE + 'sepworker.js');
          workers.push(w);
          w.onerror = (e) => reject(new Error('Ran out of memory while separating. Close other tabs and apps, then press Retry. ' + (e.message || '')));
          w.onmessage = (e) => {
            const m = e.data;
            if (m.op === 'error') return reject(new Error(m.message));
            if (m.op === 'chunk') {
              const a = starts[m.id], win = chunkWindow(a, length, n);
              for (let s = 0; s < SOURCES; s++) for (let c = 0; c < 2; c++) {
                const src = m.y.subarray((s * 2 + c) * CHUNK, (s * 2 + c) * CHUNK + length), dst = out[s][c];
                for (let i = 0; i < length; i++) dst[a + i] += src[i] * (win[i] * sd);
              }
              done++;
              const p = done / starts.length;
              stage(j, 0.7 * (0.02 + 0.63 * p), `Separating (SCNet) ${Math.floor(100 * p)}%`);
              if (done === starts.length) return resolve();
            }
            feed(w);
          };
          w.postMessage({ op: 'init', base: BASE, model: bytes });
        }
      });
    } finally { workers.forEach((w) => w.terminate()); j.stopSep = null; }
    for (const s of out) for (const ch of s) for (let i = 0; i < n; i++) ch[i] /= weight[i];
    return out;
  }

  /* ---------------- jobs */
  const speed = () => +(localStorage.getItem('stemlab.web.speed') || 0.8);     // seconds of work per second of audio
  function eta(j) {
    if (!['queued', 'running'].includes(j.pub.status) || !j.pub.duration) return null;
    const total = j.pub.duration * speed() + 4;
    return Math.max(1, Math.round(total * (1 - (j.pub.progress || 0))));
  }
  function stage(j, progress, text) {
    if (j.pub.status === 'cancelled') return;
    Object.assign(j.pub, { progress: Math.round(progress * 1000) / 1000, stage: text });
    j.pub.eta_s = eta(j);
  }
  async function decode(file) {
    const Ctx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const ctx = new Ctx(2, 2, SR);
    let buf;
    try { buf = await ctx.decodeAudioData(await file.arrayBuffer()); }
    catch (e) { throw new Error(`This browser cannot decode ${file.name}. Convert it to WAV or FLAC and try again.`); }
    return floatWav([...Array(Math.min(2, buf.numberOfChannels))].map((_, c) => buf.getChannelData(c)), buf.sampleRate);
  }
  function floatWav(chans, rate) {
    const n = chans[0].length, c = chans.length, out = new ArrayBuffer(44 + n * c * 4), v = new DataView(out);
    const tag = (at, s) => [...s].forEach((ch, i) => v.setUint8(at + i, ch.charCodeAt(0)));
    tag(0, 'RIFF'); v.setUint32(4, out.byteLength - 8, true); tag(8, 'WAVE'); tag(12, 'fmt '); v.setUint32(16, 16, true);
    v.setUint16(20, 3, true); v.setUint16(22, c, true); v.setUint32(24, rate, true); v.setUint32(28, rate * c * 4, true);
    v.setUint16(32, c * 4, true); v.setUint16(34, 32, true); tag(36, 'data'); v.setUint32(40, n * c * 4, true);
    const data = new Float32Array(out, 44);
    for (let k = 0; k < c; k++) for (let i = 0; i < n; i++) data[i * c + k] = chans[k][i];
    return out;
  }
  async function addJob(file, fields) {
    const lossy = LOSSY.test(file.name);
    const data = lossy ? await decode(file) : await file.arrayBuffer();
    const r = await call({ op: 'request', method: 'POST', url: '/api/jobs', body: JSON.stringify(fields), upload: { name: file.name, data, lossy } }, [data]);
    if (r.status >= 400) throw new Error(JSON.parse(r.text).detail);
    const pub = JSON.parse(r.text).jobs[0];
    pub.has_original = true;
    const j = { pub, stems: new Map(), file, lossy, engine: fields.engine, sent: Date.now() };
    jobs.set(pub.id, j);
    return j;
  }
  async function pump() {
    if (active) return;
    const j = queue.shift();
    if (!j) return;
    active = j;
    const t0 = performance.now(), times = {};
    let mark = t0;
    const lap = (k) => { const t = performance.now(); times[k] = (t - mark) / 1000; mark = t; };
    try {
      if (j.pub.status !== 'queued') return;
      Object.assign(j.pub, { status: 'running' });
      stage(j, 0, 'Loading');
      for (const [id, old] of jobs) if (old !== j && !['queued', 'running'].includes(old.pub.status)) {     // memory: keep one finished song
        jobs.delete(id);
        if (!old.gone) await call({ op: 'request', method: 'DELETE', url: '/api/jobs/' + id });
      }
      let sources = null;
      const mix = await call({ op: 'load', job: j.pub.id });
      j.pub.duration = mix.L.length / SR;
      lap('load_s');
      if (j.engine !== 'quick') sources = await separate(j, mix.L, mix.R);
      mix.L = mix.R = null;
      lap('separate_s');
      if (j.pub.status === 'cancelled') return;
      const transfer = sources ? sources.flatMap((s) => [s[0].buffer, s[1].buffer]) : [];
      const pub = await call({ op: 'run', job: j.pub.id, sources }, transfer);
      lap('python_s');
      j.pub = pub;
      times.total_s = (performance.now() - t0) / 1000;
      window.STEMLAB_TIMES = times;
      if (pub.status === 'done' && j.engine !== 'quick') localStorage.setItem('stemlab.web.speed', (times.total_s / pub.duration).toFixed(3));
    } catch (e) {
      if (j.pub.status !== 'cancelled') {
        console.error(e);
        Object.assign(j.pub, { status: 'error', stage: 'Failed', error: friendly(e.message), eta_s: null });
      }
    } finally {
      active = null;
      pump();
    }
  }
  function friendly(msg) {
    if (/memory|allocation|Array buffer|OOM/i.test(msg)) return 'Ran out of memory. Close other tabs and apps, reload the page and try a shorter file.';
    return msg.split('\n').filter(Boolean).pop() || 'Something went wrong.';
  }
  function cancel(j) {
    if (!['queued', 'running'].includes(j.pub.status)) return reply(409, { detail: 'Job is not running' });
    j.pub.status = 'cancelled'; j.pub.stage = 'Cancelled'; j.pub.eta_s = null; j.pub.stems_ready = false; j.stems.clear();
    j.cancelledHere = true;
    if (j.stopSep) j.stopSep();
    else if (j === active) killPython(new Error('cancelled'));          // Python cannot be interrupted: restart it
    return reply(200, { ok: true, status: 'cancelled' });
  }

  /* ---------------- the /api routes */
  const reply = (status, obj) => new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } });
  const blobReply = (blob, name) => new Response(blob, { status: 200, headers: { 'content-type': blob.type || 'application/octet-stream', 'x-filename': encodeURIComponent(name || 'download') } });
  async function api(url, opts) {
    const u = new URL(url, location.href), path = u.pathname.slice(u.pathname.indexOf('/api/'));
    const method = (opts.method || 'GET').toUpperCase();
    if (path === '/api/engines') return reply(200, { demucs: true, quick: true, device: 'cpu', label: 'CPU', platform: /Mac/.test(navigator.platform) ? 'mac' : /Win/.test(navigator.platform) ? 'win' : 'other', low_memory: true, desktop: false, neural: { package: true }, basic_pitch: false, export_dir: '' });
    if (path === '/api/estimate') {
      const d = +u.searchParams.get('duration') || 210;
      return reply(200, { seconds: { standard: d * speed() + 4, fast: d * speed() + 4, quick: d * 0.35 + 4 }, device: 'cpu', measured: !!localStorage.getItem('stemlab.web.speed') });
    }
    if (path === '/api/jobs' && method === 'POST') {
      try {
        if (!supported) throw new Error('This browser is too old for StemLab. Use a current Firefox, Chrome or Safari.');
        const fd = opts.body, fields = { engine: fd.get('engine') || 'demucs', quality: 'fast' }, added = [];
        status('Preparing the engine (the first visit downloads about ' + CFG.firstVisitMB + ' MB)…');
        for (const f of fd.getAll('files')) added.push(await addJob(f, fields));
        status('');
        queue.push(...added); setTimeout(pump, 0);
        return reply(200, { jobs: added.map((j) => j.pub) });
      } catch (e) { status(''); return reply(400, { detail: friendly(e.message) }); }
    }
    if (path === '/api/jobs' && method === 'GET') return reply(200, [...jobs.values()].map((j) => j.pub).reverse().map(({ report, stems_info, ...p }) => p));
    const m = path.match(/^\/api\/jobs\/([0-9a-f]{12})(\/.*)?$/);
    const j = m && jobs.get(m[1]);
    if (!j) return reply(404, { detail: 'Unknown job' });
    const rest = m[2] || '';
    const running = j === active || j.pub.status === 'queued';
    if (rest === '/cancel') return cancel(j);
    if (rest === '/original.wav') return blobReply(j.lossy ? new Blob([await decode(j.file)], { type: 'audio/wav' }) : j.file, j.file.name);
    let s = rest.match(/^\/stems\/(\w+)\.wav$/);
    if (s && j.stems.has(s[1])) return blobReply(j.stems.get(s[1]), `${j.pub.name}_${s[1]}.wav`);
    if (!rest && method === 'GET' && (running || j.gone || j.cancelledHere || j.pub.status === 'error')) return reply(200, j.pub);
    if (j.gone) return reply(409, { detail: 'This song is no longer in memory. Drop the file again.' });
    if (rest === '/retry') {
      j.cancelledHere = false;
    } else if (running && rest) return reply(409, { detail: 'Please wait until the analysis has finished.' });
    try {
      const r = await call({ op: 'request', method, url: path + u.search, body: typeof opts.body === 'string' ? opts.body : '' });
      if (r.data) return blobReply(new Blob([r.data], { type: r.type }), r.filename);
      const body = JSON.parse(r.text);
      if (r.status < 400) {
        if (rest === '/retry') { j.pub = body; j.pub.has_original = true; j.stems.clear(); queue.push(j); setTimeout(pump, 0); }
        else if (!rest && method === 'GET') j.pub = body;
        else if (!rest && method === 'DELETE') jobs.delete(m[1]);
      }
      return reply(r.status, body);
    } catch (e) {
      if (rest === '/retry' && /Unknown job/.test(e.message)) return reply(404, { detail: 'Drop the file again.' });
      return reply(500, { detail: friendly(e.message) });
    }
  }
  window.fetch = (input, opts) => (typeof input === 'string' && input.startsWith('/api/') ? api(input, opts || {}) : realFetch(input, opts));

  /* download links (<a href="/api/...">): build the file here and save it */
  async function download(href) {
    const r = await api(href, {});
    if (!r.ok) { alert((await r.json()).detail); return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(await r.blob());
    a.download = decodeURIComponent(r.headers.get('x-filename'));
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }
  document.addEventListener('click', (e) => {
    const a = e.target.closest && e.target.closest('a[href^="/api/"]');
    if (a) { e.preventDefault(); download(a.getAttribute('href')); }
  }, true);

  window.addEventListener('beforeunload', (e) => { if (active) { e.preventDefault(); e.returnValue = ''; } });
  document.addEventListener('DOMContentLoaded', () => {
    if (!supported) status('This browser is too old for StemLab. Use a current Firefox, Chrome or Safari.');
    else startPython();                                 // warm up while the user picks a file
  });
})();
