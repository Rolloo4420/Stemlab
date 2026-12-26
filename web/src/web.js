/* StemLab in the browser. app/static/app.js is used unchanged: this file answers its /api/... requests from
   two kinds of workers (SCNet separation, and Python for everything else). Nothing is uploaded anywhere. */
'use strict';
(function () {
  const BASE = new URL('.', document.currentScript.src).href;
  const CFG = window.STEMLAB_WEB;                     // written by build.py
  const realFetch = window.fetch.bind(window);
  const SR = 44100, CHUNK = 11 * SR, FADE = Math.floor(CHUNK / 10), SOURCES = 4;
  const LOSSY = /\.(mp3|ogg|m4a|aac)$/i;
  const sink = new MessageChannel().port1;
  const release = (a) => { try { if (a.buffer.transfer) a.buffer.transfer(0); else sink.postMessage(null, [a.buffer]); } catch (e) { /* not ours */ } };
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
  const SIMD = [0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11];
  const supported = typeof WebAssembly === 'object' && WebAssembly.validate(new Uint8Array(SIMD)) && typeof Worker === 'function' && typeof BigInt === 'function' && !!(window.AudioContext || window.webkitAudioContext) && !!window.crypto;

  /* ---------------- Python worker */
  let pyw = null, pyReady = null, pySeq = 0, pyGen = 0, pyHeld = null;     // pyHeld: the finished job whose files are in the worker
  const pending = new Map();
  function startPython() {
    pyGen++; pyHeld = null;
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
    pyw = null; pyReady = null; pyHeld = null;
    pending.forEach((p) => p.reject(reason)); pending.clear();
  }
  /* Finished jobs live in the page (Blobs). Python gets one back when it is asked to do something with it. */
  async function hydrate(j) {
    if (!j.saved || (pyHeld === j && j.gen === pyGen)) return;
    await call({ op: 'restore', job: j.pub.id, files: j.saved });    // the small files; audio is lent per request
    pyHeld = j; j.gen = pyGen;
  }
  async function keep(j) { j.saved = await call({ op: 'dump', job: j.pub.id }); persist(j); }
  function onPyEvent(m) {
    const d = m.data, j = jobs.get(d.id);
    if (!j || j.pub.status === 'cancelled') return;
    if (m.event === 'stage') return stage(j, Math.max(j.pub.progress || 0, d.progress), d.text);
    // stems are offered to the player only once Python has finished and freed its memory (a 5 min song needs both)
    const progress = Math.max(j.pub.progress || 0, 0.45 + 0.55 * ((d.progress || 0) - 0.45) / 0.55);    // never backwards
    j.pub = { ...d, progress: Math.min(1, progress), status: 'running', stems_ready: false, stems_info: undefined, has_original: true, eta_s: null };
    if (d.stage === 'Loading') j.pub.stage = 'Writing stems';       // the split was already made: nothing to load
    j.pub.eta_s = eta(j);
  }

  /* ---------------- the disk storage (store.js): one folder per open page; folders of closed pages are removed */
  const SESSION = Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  const storage = () => navigator.storage.getDirectory().then((r) => r.getDirectoryHandle('stemlab', { create: true }));
  async function discard(jobId) {
    try { await (await (await storage()).getDirectoryHandle(SESSION)).removeEntry(jobId, { recursive: true }); } catch (e) { /* none */ }
  }
  async function cleanStorage() {
    try {
      if (!navigator.locks) return;                       // cannot tell whether another tab is using a folder
      navigator.locks.request('stemlab-' + SESSION, () => new Promise(() => {}));       // held as long as the page lives
      const root = await storage(), live = new Set((await navigator.locks.query()).held.map((l) => l.name));
      const names = [];
      for await (const name of root.keys()) names.push(name);
      for (const name of names) if (name !== SESSION && !live.has('stemlab-' + name)) await root.removeEntry(name, { recursive: true });
    } catch (e) { /* private window */ }
  }

  /* ---------------- separation workers */
  async function sha256(buf) { return [...new Uint8Array(await crypto.subtle.digest('SHA-256', buf))].map((b) => b.toString(16).padStart(2, '0')).join(''); }
  /* A model file, in one piece or several: downloaded once (kept in the browser's cache), checked against its SHA-256. */
  async function fetchModel(spec, report) {
    const parts = spec.parts || [{ file: spec.file, size: spec.size, sha256: spec.sha256 }];
    let cache = null;
    try { cache = await caches.open('stemlab-model'); } catch (e) { /* private window */ }
    const out = new Uint8Array(spec.size), damaged = 'The downloaded AI model is damaged. Reload the page.';
    let done = 0;
    for (const part of parts) {
      const url = BASE + part.file + '?v=' + part.sha256.slice(0, 12), into = out.subarray(done, done + part.size);
      const hit = cache && await cache.match(url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        if (buf.byteLength === part.size && await sha256(buf) === part.sha256) { into.set(new Uint8Array(buf)); done += part.size; release(new Uint8Array(buf)); continue; }
        await cache.delete(url);
      }
      const res = await realFetch(url);
      if (!res.ok) throw new Error('Could not download the AI model (HTTP ' + res.status + '). Check the connection and press Retry.');
      const reader = res.body.getReader();
      let got = 0;
      for (;;) {
        const { done: end, value } = await reader.read();
        if (end) break;
        if (got + value.length > part.size) throw new Error(damaged);
        into.set(value, got); got += value.length;
        report(`downloading the AI model, first time only (${(done + got) >> 20} of ${spec.size >> 20} MB)`);
      }
      if (got !== part.size) throw new Error(damaged);
      const copy = out.slice(done, done + part.size);
      if (await sha256(copy) !== part.sha256) throw new Error(damaged);
      if (cache) { try { await cache.put(url, new Response(copy)); } catch (e) { /* storage full */ } }
      done += part.size;
    }
    return out.buffer;
  }
  let modelBytes = null;                               // the standard model stays in memory, the large one does not
  const model = async (report, high) => (high ? fetchModel(CFG.models.high, report) : (modelBytes = modelBytes || await fetchModel(CFG.model, report)));
  /* Several chunks at once, each in its own copy of the model, beat more threads on one chunk. A copy takes about 0.6 GB
     while it runs, so normally two. Threads inside a copy need the service worker's headers (shared memory). */
  const power = () => localStorage.getItem('stemlab.web.power') || 'normal';
  const cores = () => navigator.hardwareConcurrency || 4;
  function plan(high) {
    const q = new URLSearchParams(location.search), n = cores(), iso = self.crossOriginIsolated, mode = power();
    if (high) return { workers: 1, threads: +q.get('threads') || (iso && mode !== 'low' ? Math.min(4, n) : 1), overlap: mode !== 'low' };     // one copy takes 1.5 GB
    const small = navigator.deviceMemory && navigator.deviceMemory <= 4;      // only Chromium says
    let workers, threads;
    if (mode === 'low' || small) {
      workers = 1;
      threads = iso ? Math.min(2, n) : 1;
    } else if (iso) {
      workers = n < 4 ? 1 : mode === 'fast' && n >= 8 ? 4 : 2;
      threads = n >= 8 ? (mode === 'fast' ? 2 : 3) : Math.min(2, n);
    } else {                                                                  // one core per copy
      workers = n < 4 ? 1 : mode === 'fast' && n >= 8 ? 4 : 2;
      threads = 1;
    }
    /* The DSP split runs beside the network unless the least memory is asked for. */
    const overlap = q.has('overlap') ? q.get('overlap') !== '0' : mode !== 'low';
    return { workers: +q.get('workers') || workers, threads: +q.get('threads') || threads, overlap };
  }
  /* The chunks and crossfade of app/scnet.py, one start at a time: `fade` can get shorter while the song runs. */
  function nextStart(prev, n, fade) {
    if (prev === null) return 0;
    if (prev >= n - CHUNK) return null;
    return Math.min(prev + CHUNK - fade, n - CHUNK);
  }
  const chunkCount = (n, fade) => (n <= CHUNK ? 1 : Math.ceil((n - CHUNK) / (CHUNK - fade)) + 1);
  function chunkWindow(start, length, n, fade) {
    const w = new Float32Array(length).fill(1), f = Math.min(fade, length);
    for (let i = 0; i < f; i++) {
      const r = Math.fround((i + 1) / (f + 1));
      if (start > 0) w[i] *= r;
      if (start + length < n) w[length - 1 - i] *= r;
    }
    return w;
  }
  /* A result within TIME_LIMIT seconds where the computer can. After the first chunks the finish time is measured; a song
     that would not make it gets the fastest settings for what is left (less overlap between chunks: measured as close to
     the large model as the normal overlap), and the page says so, with the time it will take. The song is never cut. */
  const TIME_LIMIT = 180, FAST_FADE = Math.floor(CHUNK / 44);                  // 1.1 s -> 0.25 s
  const timeLimit = () => +new URLSearchParams(location.search).get('limit') || TIME_LIMIT;
  const perAudioSecond = () => +(localStorage.getItem('stemlab.web.after') || 0.1);      // work left after the network
  const clock = (s) => { const t = Math.round(s / 5) * 5; return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`; };
  /* A long signal kept in pieces, so that the stretches already used can be given back one by one. */
  const PIECE = 10 * SR;
  function pieces(n) {
    const list = [];
    const each = (from, to, f) => {
      for (let at = from; at < to;) {
        const k = Math.floor(at / PIECE), start = k * PIECE, end = Math.min(to, start + PIECE);
        if (!list[k]) list[k] = new Float32Array(Math.min(PIECE, n - start));
        f(list[k], at - start, end - at, at);
        at = end;
      }
    };
    return {
      add(at, src, gain) { each(at, at + src.length, (p, o, len, t) => { for (let i = 0; i < len; i++) p[o + i] += src[t - at + i] * gain[t - at + i]; }); },
      divide(from, to, by) { each(from, to, (p, o, len, t) => { for (let i = 0; i < len; i++) p[o + i] /= by[t + i]; }); },
      copy(from, to, into, at) { each(from, to, (p, o, len, t) => into.set(p.subarray(o, o + len), at + t - from)); },
      free(before) { for (let k = 0; k < list.length && (k + 1) * PIECE <= before; k++) if (list[k]) { release(list[k]); list[k] = null; } },
    };
  }

  /* While the network runs, Python (idle until then) makes the first look at tempo / key and splits the finished
     stretches into pads, chords, melody, ...: app/separation.py's own blocks, with the results kept here as Blobs. */
  async function dspSplit(j, n, sources, early) {
    const blocks = await call({ op: 'plan', session: SESSION, job: j.pub.id, length: n });
    const jobs = [];
    let next = 0, failed = null;
    const first = early ? call({ op: 'first', job: j.pub.id })
      .then((info) => { if (j.pub.status === 'running') Object.assign(j.pub, info); }).catch(() => {}) : null;   // a head start
    return {
      feed(final) {
        while (next < blocks.length && blocks[next][1] <= final) {
          const [from, to, a, end] = blocks[next++];
          const [bass, other] = sources.map((both) => {
            const x = new Float32Array(2 * (to - from));
            both.forEach((track, c) => { track.copy(from, to, x, c * (to - from)); track.free(next < blocks.length ? blocks[next][0] : n); });
            return x;
          });
          jobs.push(call({ op: 'block', bass, other, from: a - from, to: end - from }, [bass.buffer, other.buffer])
            .catch((e) => { failed = failed || e; }));
        }
      },
      async finish(progress) {
        let done = 0;
        await Promise.all(jobs.map((p) => p.then(() => progress(++done / jobs.length))));
        await first;
        if (failed) throw failed;
      },
    };
  }
  async function separate(j, L, R, only) {          // only: the second attempt, one copy on one core
    const n = L.length;
    let sum = 0, sq = 0, silent = true;
    for (let i = 0; i < n; i++) { const v = (L[i] + R[i]) / 2; sum += v; if (L[i] || R[i]) silent = false; }
    const mu = sum / n;
    for (let i = 0; i < n; i++) { const v = (L[i] + R[i]) / 2 - mu; sq += v * v; }
    const sd = Math.sqrt(sq / n);
    const whole = () => [new Float32Array(n), new Float32Array(n)];
    if (sd < 1e-7 || silent) return { sources: [whole(), whole(), whole(), whole()], split: false };
    /* drums and vocals are stems; bass and "other" are only needed until the DSP split has read them */
    const stems = { 0: whole(), 3: whole() }, rest = [1, 2].map(() => [pieces(n), pieces(n)]);
    const high = j.quality === 'high', length = Math.min(n, CHUNK), p = plan(high), count = Math.min(only || p.workers, chunkCount(n, FADE));
    const starts = [], fades = [], weight = new Float32Array(n);
    let fade = FADE;
    let bytes = await model((t) => stage(j, 0.01, 'Separating: ' + t), high);
    stage(j, 0.014, high ? 'Separating: loading SCNet large' : 'Separating: loading SCNet');
    const split = await dspSplit(j, n, rest, p.overlap);
    const arrived = [];
    let prefix = 0, final = 0;          // chunks added in a row, and the samples that no later chunk will change
    const upcoming = () => nextStart(starts.length ? starts[starts.length - 1] : null, n, fade);
    const advance = () => {
      while (arrived[prefix]) prefix++;
      const later = upcoming();                            // never earlier than with the normal overlap
      const upTo = prefix < starts.length ? starts[prefix] : later === null ? n : Math.min(n - CHUNK, starts[prefix - 1] + CHUNK - FADE);
      if (upTo <= final) return;
      for (const s of Object.values(stems)) for (const ch of s) for (let i = final; i < upTo; i++) ch[i] /= weight[i];
      for (const s of rest) for (const track of s) track.divide(final, upTo, weight);
      final = upTo;
      if (p.overlap) split.feed(final);
    };
    const workers = [];
    j.stopSep = null;
    try {
      await new Promise((resolve, reject) => {
        j.stopSep = () => reject(new Error('cancelled'));
        let done = 0, mark = null;
        const total = () => (starts.length ? starts.length + (upcoming() === null ? 0 : Math.ceil((n - CHUNK - starts[starts.length - 1]) / (CHUNK - fade))) : chunkCount(n, fade));
        const feed = (w) => {
          const a = upcoming();
          if (a === null) return;
          const id = starts.push(a) - 1, x = new Float32Array(2 * CHUNK);
          fades[id] = fade;
          for (let i = 0; i < length; i++) { x[i] = (L[a + i] - mu) / sd; x[CHUNK + i] = (R[a + i] - mu) / sd; }
          w.postMessage({ op: 'chunk', id, x }, [x.buffer]);
        };
        const spawn = (onmessage) => {
          const w = new Worker(BASE + 'sepworker.js');
          workers.push(w);
          w.onerror = (e) => reject(new Error('Ran out of memory while separating. Close other tabs and apps, then press Retry. ' + (e.message || '')));
          w.onmessage = (e) => (e.data.op === 'error' ? reject(new Error(e.data.message)) : onmessage(e.data, w));
          return w;
        };
        const post = spawn((m) => {                     // inverse STFT and overlap-add
          const a = starts[m.id], window_ = chunkWindow(a, length, n, fades[m.id]);
          for (let i = 0; i < length; i++) weight[a + i] += window_[i];
          const gain = window_.map((w) => w * sd);
          release(window_);
          for (let s = 0; s < SOURCES; s++) for (let c = 0; c < 2; c++) {
            const src = m.y.subarray((s * 2 + c) * CHUNK, (s * 2 + c) * CHUNK + length);
            if (stems[s]) { const dst = stems[s][c]; for (let i = 0; i < length; i++) dst[a + i] += src[i] * gain[i]; }
            else rest[s - 1][c].add(a, src, gain);
          }
          release(m.y); release(gain);
          arrived[m.id] = true;
          advance();
          done++;
          if (done === starts.length && upcoming() === null) return resolve();
          predict();
          const q = done / total();
          stage(j, Math.max(j.pub.progress, 0.02 + 0.43 * q), `Separating (${high ? 'SCNet large' : 'SCNet'}) ${Math.floor(100 * q)}%` + (j.how.faster ? `. Faster settings are on to save time: about ${clock(j.finishS)} in total` : ''));
        });
        /* the measured pace, from the end of the first round of chunks */
        const predict = () => {
          const now = (performance.now() - j.t0) / 1000;
          if (!mark) { if (done >= count) mark = { done, now }; return; }
          if (done < mark.done + 2 * count) return;                     // two rounds: one is too noisy
          const each = (now - mark.now) / (done - mark.done);
          j.finishS = now + each * (total() - done) + perAudioSecond() * n / SR + 3;
          if (high || j.how.faster || j.finishS <= timeLimit() - 5 || total() - done < 2 * count) return;     // High was asked for as it is
          j.how.faster = true;
          fade = FAST_FADE;
          /* without shared memory each copy has one core: one more copy where cores are free (about 0.6 GB) */
          if (!only && !self.crossOriginIsolated && count < cores() && !(navigator.deviceMemory <= 4) && power() !== 'low') start(1);
          j.finishS = now + each * (total() - done) + perAudioSecond() * n / SR + 3;
        };
        const start = (threads) => {
          const w = spawn((m) => {
            if (m.op === 'ready') Object.assign(j.how, { kernel: m.kernel, threads: Math.max(m.threads, j.how.threads || 0), workers: workers.length - 1 });
            if (m.op === 'raw') post.postMessage({ op: 'istft', id: m.id, raw: m.raw }, [m.raw.buffer]);
            feed(w);
          });
          w.postMessage({ op: 'init', base: BASE, model: bytes, threads });
          if (high && workers.length > 1) { release(new Uint8Array(bytes)); bytes = null; }     // the large model: one worker
        };
        j.how = { cores: cores() };
        for (let k = 0; k < count; k++) start(only ? 1 : p.threads);
      });
    } finally { workers.forEach((w) => w.terminate()); j.stopSep = null; }
    stage(j, 0.45, 'Splitting pads / chords / melody');
    split.feed(n);                                         // everything, when it was not done beside the network
    await split.finish((q) => stage(j, 0.45 + 0.1 * q, 'Splitting pads / chords / melody'));
    return { sources: [stems[0], null, null, stems[3]], split: true };
  }

  /* ---------------- jobs */
  /* seconds of work per second of audio: measured on the last song, before that a guess from the cores */
  const speed = () => +(localStorage.getItem('stemlab.web.speed') || (cores() >= 8 ? 0.4 : cores() >= 4 ? 0.6 : 1.4));
  /* High quality: SCNet large and Basic Pitch. Measured: 2.8 s per second of audio on 4 cores, most of it the network,
     which without shared memory has a single core. */
  const highSpeed = () => +(localStorage.getItem('stemlab.web.high') || (!self.crossOriginIsolated ? 7.5 : cores() >= 8 ? 1.7 : cores() >= 4 ? 2.8 : 5));
  function highNote() {
    const sel = document.getElementById('quality'), host = document.getElementById('estNote'), engine = document.getElementById('engine');
    if (!sel || !host) return;
    let el = document.getElementById('webHigh');
    if (!el) { el = document.createElement('div'); el.id = 'webHigh'; el.className = 'note'; el.setAttribute('role', 'status'); host.before(el); }
    el.hidden = sel.value !== 'high' || engine.value !== 'demucs';
    if (el.hidden) return;
    const files = typeof S !== 'undefined' ? S.files : [];
    Promise.all(files.map((f) => fileDuration(f))).then((d) => {
      const known = d.reduce((a, b) => a + b, 0), seconds = (known || 210) * highSpeed() + 30;
      el.textContent = `High quality downloads a ${Math.round(CFG.models.high.size / 1e6)} MB model the first time and needs about 2 GB more memory than Fast. On this computer ${known ? 'it' : 'a 3.5 minute song'} will take about ${Math.max(1, Math.round(seconds / 60))} minute${seconds < 90 ? '' : 's'}${localStorage.getItem('stemlab.web.high') ? '' : ' (a first guess)'}.`
        + (self.crossOriginIsolated ? '' : ' This window allows only one processor core, so it is several times slower.');
    });
  }
  function eta(j) {
    if (!['queued', 'running'].includes(j.pub.status) || !j.pub.duration) return null;
    if (j.finishS) return Math.max(1, Math.round(j.finishS - (performance.now() - j.t0) / 1000));
    const total = j.pub.duration * (j.quality === 'high' ? highSpeed() : speed()) + 4;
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
  /* Apple Lossless in an .m4a: the browser decodes it like a lossy file, but it is not one. Its depth and sample rate are in
     the decoder settings: a box "alac" (36 bytes: version 0, then the settings) inside the sample entry "alac". */
  async function alac(file) {
    if (!/\.m4a$/i.test(file.name)) return null;
    const b = new Uint8Array(await file.arrayBuffer()), v = new DataView(b.buffer);
    for (let at = 4; at + 32 <= b.length; at++) {
      if (b[at] !== 0x61 || v.getUint32(at) !== 0x616c6163 || v.getUint32(at - 4) !== 36 || v.getUint32(at + 4)) continue;
      const bits = b[at + 13], rate = v.getUint32(at + 28);
      if ([16, 20, 24, 32].includes(bits) && rate >= 8000 && rate <= 384000) return { bits: bits > 16 ? 24 : 16, rate };
    }
    return null;
  }
  async function addJob(file, fields, jobId) {        // fields.notes: 'bp' = Basic Pitch
    const lossy = LOSSY.test(file.name);
    const data = lossy ? await decode(file) : await file.arrayBuffer();
    const r = await call({ op: 'request', method: 'POST', url: '/api/jobs', body: JSON.stringify(fields), upload: { name: file.name, data, lossy, size: file.size, alac: await alac(file) }, jobId }, [data]);
    if (r.status >= 400) throw new Error(JSON.parse(r.text).detail);
    const pub = JSON.parse(r.text).jobs[0];
    pub.has_original = true;
    const j = { pub, stems: new Map(), file, lossy, engine: fields.engine, quality: fields.quality, notes: fields.notes, sent: Date.now() };
    jobs.set(pub.id, j);
    return j;
  }
  /* ---------------- saved songs (library.js) */
  const lib = window.STEMLAB_LIBRARY;
  const note = (text, kind) => { if (typeof toast === 'function') toast(text, kind || 'warn'); else console.warn(text); };
  let openLibrary;                                         // called once it is clear that the page stays (see isolate)
  const libReady = new Promise((ok) => { openLibrary = ok; }).then(() => lib.open()).then((found) => {
    for (const { meta, stems, saved, original } of found) {
      const written = {};
      for (const [sid, blob] of stems) written[sid] = { name: meta.stems[sid], blob };
      jobs.set(meta.id, { pub: meta.pub, stems, saved, file: original, lossy: meta.lossy, engine: meta.engine, written, hasOriginal: true, persisted: true });
    }
    showStorage();
  });
  function showStorage() {
    const host = document.getElementById('recentCard');
    if (!host) return;
    let el = document.getElementById('webStorage');
    if (!el) {
      el = document.createElement('div'); el.id = 'webStorage'; el.className = 'note';
      el.append(document.createElement('span'), ' ');
      const sel = document.createElement('select'); sel.id = 'webLimit'; sel.setAttribute('aria-label', 'Storage for saved songs');
      for (const gb of [1, 3, 6, 12]) sel.add(new Option(`keep up to ${gb} GB`, gb));
      sel.value = String(lib.limit() / 1e9);
      sel.addEventListener('change', () => { localStorage.setItem('stemlab.web.limit', sel.value); makeRoom(0, []).then(showStorage); });
      el.append(sel); host.append(el);
    }
    el.querySelector('select').hidden = !lib.ok;
    el.querySelector('span').textContent = lib.ok
      ? `Songs are saved in this browser: ${(lib.total() / 1e9).toFixed(2)} GB used. When full, the oldest is removed.`
      : 'This window cannot save songs (a private window?): they are gone when the tab is closed.';
  }
  const openSong = () => (typeof S !== 'undefined' && S.jobId) || '';
  async function makeRoom(need, keepIds) {
    let gone = await lib.surplus(need, [...keepIds, openSong()]);
    if (!gone.length) return;
    for (const [id] of gone) { await lib.remove(id); jobs.delete(id); }
    note(`Storage for saved songs is full: removed ${gone.map((g) => '"' + g[1] + '"').join(', ')} (the oldest).`);
    if (typeof loadRecent === 'function') loadRecent();
  }
  function persist(j) {                                    // in order, one save of a song at a time
    if (!lib.ok || j.pub.status !== 'done') return;
    lib.saving++;
    j.saving = (j.saving || Promise.resolve()).then(async () => {
      if (!jobs.has(j.pub.id)) return;                     // deleted meanwhile
      try {
        await lib.save(j);
        j.persisted = true;
        await makeRoom(0, [j.pub.id]);
      } catch (e) {
        await lib.remove(j.pub.id);
        j.persisted = false; j.written = {}; j.hasOriginal = false;
        note(`"${j.file.name}" could not be saved for later (${e.message}). Export what you need before closing the tab.`);
      }
      showStorage();
    }).finally(() => { lib.saving--; });
  }
  /* memory: finished songs stay (playable, exportable) while together they are short; the oldest go first */
  const KEEP_SECONDS = 9 * 60;
  async function evict(next) {
    const done = [...jobs.values()].filter((o) => o !== next && !o.persisted && !['queued', 'running'].includes(o.pub.status));
    const forget = (old) => { jobs.delete(old.pub.id); discard(old.pub.id); };
    let total = next.pub.duration + done.reduce((t, o) => t + (o.pub.duration || 0), 0);
    for (const old of done) {
      if (total <= KEEP_SECONDS) break;
      total -= old.pub.duration || 0;
      forget(old);
    }
  }
  async function pump() {
    if (active || drumBusy) return;
    const j = queue.shift();
    if (!j) return;
    active = j;
    const t0 = performance.now(), times = {};
    j.t0 = t0; j.finishS = null; j.how = {};
    let mark = t0;
    const lap = (k) => { const t = performance.now(); times[k] = (t - mark) / 1000; mark = t; };
    try {
      if (j.pub.status !== 'queued') return;
      Object.assign(j.pub, { status: 'running' });
      stage(j, 0, 'Loading');
      let sep = { sources: null, split: false };
      const mix = await call({ op: 'load', job: j.pub.id });
      j.pub.duration = mix.L.length / SR;
      await evict(j);
      lap('load_s');
      if (j.engine !== 'quick') {
        try { sep = await separate(j, mix.L, mix.R); }
        catch (e) {             // several copies may not fit, or a browser may refuse the threads: once more with neither
          if (j.pub.status === 'cancelled' || /download|damaged/.test(e.message)) throw e;
          console.warn('separation failed, trying again on one core: ' + e.message);
          sep = await separate(j, mix.L, mix.R, 1);
        }
      }
      release(mix.L); release(mix.R);
      mix.L = mix.R = null;
      lap('separate_s');
      if (j.pub.status === 'cancelled') return;
      let sources = null;
      const transfer = [];
      if (sep.sources) {
        const [drums, bass, other, vocals] = sep.sources;
        sources = sep.split ? { drums, vocals } : { drums, bass, other, vocals };
        for (const both of Object.values(sources)) transfer.push(both[0].buffer, both[1].buffer);
        sep.sources = null;
      }
      const after = performance.now();
      if (j.how.faster) {                                     // said once the network is done: the estimate is good by now
        const total = (after - t0) / 1000 + perAudioSecond() * j.pub.duration;
        const why = total > timeLimit() ? `This song needs about ${clock(total)} on this computer, more than ${clock(timeLimit())}` : `To finish this song within ${clock(timeLimit())}`;
        j.pub.warnings = [...(j.pub.warnings || []), `${why}: the last part was separated with less overlap between chunks.`];
      }
      await libReady;
      if (lib.ok) { lib.lock(j.pub.id); await makeRoom(j.pub.duration * 44100 * 4 * 10, [j.pub.id]); }
      const { pub, stems, inSong } = await call({ op: 'run', better: j.notes === 'bp', library: lib.ok, session: SESSION, job: j.pub.id, sources, split: sep.split, seconds: j.pub.duration, warnings: j.pub.warnings || [] }, transfer)
        .catch((e) => { if (j.pub.status !== 'cancelled') killPython(e); throw e; });   // Python errors are caught inside: this is a crash
      lap('python_s');
      if (pub.status === 'done' && j.engine !== 'quick' && j.notes !== 'bp' && pub.duration > 60) localStorage.setItem('stemlab.web.after', ((performance.now() - after) / 1000 / pub.duration).toFixed(3));
      if (pub.status === 'done') {
        stage(j, 0.99, 'Finishing');
        for (const [name, blob] of Object.entries(stems)) j.stems.set(name, blob);
        j.written = {}; j.hasOriginal = false;
        for (const [sid, name] of Object.entries(inSong)) j.written[sid] = { name, blob: stems[sid] };
        j.saved = await call({ op: 'dump', job: j.pub.id });
        const fresh = queue.length === 0;
        if (fresh) { killPython(new Error('restart')); startPython(); }       // gives the analysis memory back
      }
      pub.has_original = true;
      j.pub = pub;
      if (pub.status === 'done') persist(j); else lib.remove(j.pub.id);
      times.total_s = (performance.now() - t0) / 1000;
      window.STEMLAB_TIMES = { ...times, ...j.how };
      if (pub.status === 'done' && j.engine !== 'quick') {
        if (j.quality === 'high') localStorage.setItem('stemlab.web.high', (times.total_s / pub.duration).toFixed(3));
        else if (j.notes !== 'bp') localStorage.setItem('stemlab.web.speed', (times.total_s / pub.duration).toFixed(3));
      }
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
    if (/LibsndfileError|Format not recognised/.test(msg)) return 'This file could not be read as audio. Try converting it to WAV or FLAC.';
    if (/memory|allocation|Array buffer|OOM/i.test(msg)) return 'Ran out of memory. Close other tabs and apps, reload the page and try a shorter file.';
    return msg.split('\n').filter(Boolean).pop() || 'Something went wrong.';
  }
  function cancel(j) {
    if (!['queued', 'running'].includes(j.pub.status)) return reply(409, { detail: 'Job is not running' });
    j.pub.status = 'cancelled'; j.pub.stage = 'Cancelled'; j.pub.eta_s = null; j.pub.stems_ready = false; j.stems.clear();
    if (j.stopSep) j.stopSep();
    if (j === active) killPython(new Error('cancelled'));               // Python cannot be interrupted: restart it
    return reply(200, { ok: true, status: 'cancelled' });
  }

  /* ---------------- the AI drum split (drumsplit.js, drumworker.js) */
  let drumBusy = null;                                    // the job being split
  /* The network needs about 1.7 GB. For that long the page lets go of its decoded playback audio (1.3 GB for a 5 minute
     song; it is decoded again from the stems afterwards) and the Python worker is stopped. */
  function unloadAudio(j) {
    if (typeof S !== 'object' || S.jobId !== j.pub.id || S.loadingStems) return [];
    if (S.playing) S.offset = pos();
    S.playing = false; stopSources(); setPlayLabel(false);
    const ids = Object.keys(S.buffers).filter((id) => id !== 'original');
    for (const id of ids) delete S.buffers[id];
    S.sources = {};
    $('playBtn').disabled = true; $('loadText').textContent = 'Playback is paused while the drums are split';
    return ids;
  }
  async function reloadAudio(j, ids) {
    if (!ids.length) return;
    for (const id of ids) {
      if (S.jobId !== j.pub.id) return;
      try { S.buffers[id] = await decodeStem(j.pub.id, { id }); } catch (e) { console.error(e); }
    }
    if (S.jobId !== j.pub.id) return;
    $('playBtn').disabled = false; $('loadText').textContent = '';
    applyGains(); drawAllWaves();
  }
  /* seconds per second of audio: measured on the last split, before that a guess (one 10 s chunk per 7.5 s of song) */
  const drumSpeed = () => +(localStorage.getItem('stemlab.web.drum') || (!self.crossOriginIsolated ? 4 : cores() >= 8 ? 0.8 : cores() >= 4 ? 1.3 : 2.5));
  async function startDrums(j) {
    const minutes = Math.max(1, Math.round((j.pub.duration * drumSpeed() + 10) / 60));
    const text = `Kick, snare, toms and cymbals (with the hi-hat) by the DrumSep model. It downloads ${Math.round(CFG.models.drumsep.size / 1e6)} MB the first time, needs about 1.7 GB of memory (playback pauses meanwhile), and takes about ${minutes} minute${minutes > 1 ? 's' : ''} for this song on this computer${localStorage.getItem('stemlab.web.drum') ? '' : ' (a first guess)'}.`;
    const ok = typeof confirmDialog === 'function' ? await confirmDialog('Split the drums with AI?', text, 'Split') : window.confirm(text);
    if (!ok) return reply(200, { status: 'cancelled' });
    if (drumBusy || active) return reply(409, { detail: 'Please wait until the current work has finished.' });
    drumBusy = j;
    const st = j.drum = { status: 'running', progress: 0, stage: 'Loading the drum model', method: null, warnings: [] };
    let stopped = false, run = null;
    j.stopDrums = () => { stopped = true; if (run) run.stop(); };
    (async () => {
      const t0 = performance.now();
      const unloaded = unloadAudio(j), PARTS = ['kick', 'snare', 'hats', 'toms', 'cymbals'];
      if (pyw && !active) killPython(new Error('restart'));
      try {
        const bytes = await fetchModel(CFG.models.drumsep, (t) => { st.stage = 'Drum model: ' + t; });
        if (stopped) throw new Error('cancelled');
        const channels = await readStem(j.stems.get('drums'));
        const threads = power() === 'low' ? 1 : Math.min(4, cores());
        run = window.STEMLAB_DRUMS(channels, bytes, threads, (q, left) => {
          st.progress = 0.02 + 0.93 * q;
          st.stage = 'Splitting the drums (AI)' + (left ? `, about ${clock(left)} left` : '');
        });
        const res = await run.done;
        if (!pyw) startPython();
        st.progress = 0.96; st.stage = 'Writing the drum parts';
        await hydrate(j);
        const r = await call({ op: 'parts', job: j.pub.id, session: SESSION, part: 'drums', method: 'model', ids: res.ids, blobs: res.blobs, length: res.length, peak: res.peak });
        if (!jobs.has(j.pub.id)) return;
        for (const sid of ['kick', 'snare', 'hats', 'toms', 'cymbals']) j.stems.delete(sid);     // the band split's parts
        for (const [sid, blob] of Object.entries(r.added)) j.stems.set(sid, blob);
        await refresh(j);
        localStorage.setItem('stemlab.web.drum', ((performance.now() - t0) / 1000 / j.pub.duration).toFixed(3));
        await reloadAudio(j, unloaded.filter((id) => !PARTS.includes(id)));     // the parts are loaded by the app itself
        Object.assign(st, { status: 'done', progress: 1, stage: 'Done', method: 'model' });
      } catch (e) {
        if (!pyw) startPython();
        await reloadAudio(j, unloaded);
        if (stopped) Object.assign(st, { status: 'cancelled', stage: 'Cancelled' });
        else { console.error(e); Object.assign(st, { status: 'error', stage: 'Failed', error: friendly(e.message) }); }
      } finally { drumBusy = null; j.stopDrums = null; pump(); }
    })();
    return reply(200, st);
  }
  /* a stem as [left, right] floats */
  async function readStem(blob) {
    const Ctx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const buf = await new Ctx(2, 2, SR).decodeAudioData(await blob.arrayBuffer());
    return [buf.getChannelData(0), buf.getChannelData(Math.min(1, buf.numberOfChannels - 1))];
  }
  /* the page's copy of the job after Python changed it */
  async function refresh(j) {
    const p = JSON.parse((await call({ op: 'request', method: 'GET', url: '/api/jobs/' + j.pub.id })).text);
    p.has_original = true;
    j.pub = p;
    await keep(j);
  }

  /* ---------------- the /api routes */
  const reply = (status, obj) => new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } });
  /* `file`: the Blob itself, so that a download does not copy it (an export can be hundreds of MB) */
  const blobReply = (blob, name) => Object.assign(new Response(blob, { status: 200, headers: { 'content-type': blob.type || 'application/octet-stream', 'x-filename': encodeURIComponent(name || 'download') } }), { file: blob });
  const PY_LIMIT_MB = 600;       // Python's memory only grows: above this the worker is replaced after the request
  async function api(url, opts) {
    const u = new URL(url, location.href), path = u.pathname.slice(u.pathname.indexOf('/api/'));
    const method = (opts.method || 'GET').toUpperCase();
    if (path === '/api/engines') return reply(200, { demucs: true, quick: true, device: 'cpu', label: 'CPU', platform: /Mac/.test(navigator.platform) ? 'mac' : /Win/.test(navigator.platform) ? 'win' : 'other', low_memory: true, desktop: false, neural: { package: true }, basic_pitch: false, export_dir: 'the folder you choose' });
    if (path === '/api/estimate') {
      const d = +u.searchParams.get('duration') || 210;
      return reply(200, { seconds: { standard: d * speed() + 4, fast: d * speed() + 4, high: d * highSpeed() + 30, quick: d * 0.35 + 4 }, device: 'cpu', measured: !!localStorage.getItem('stemlab.web.speed') });
    }
    await libReady;                                                  // the saved songs come first
    if (path === '/api/jobs' && method === 'POST') {
      try {
        if (!supported) throw new Error('This browser is too old for StemLab. Use a current Firefox or Chrome, or Safari 16.4 or newer.');
        const fd = opts.body, engine = fd.get('engine') || 'demucs', high = engine === 'demucs' && fd.get('quality') === 'high';
        const fields = { engine, quality: high ? 'high' : 'fast', notes: high ? 'bp' : notesMode() }, added = [];     // High: Basic Pitch too, as in the desktop app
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
    s = rest.match(/^\/stems\/(\w+)\/download$/);
    const own = ((j.pub.stems_info || {}).audio_format) || {};                  // a WAV at 44.1 kHz is the stored file itself
    if (s && j.stems.has(s[1]) && (own.container || 'wav') === 'wav' && (own.rate || SR) === SR) return blobReply(j.stems.get(s[1]), `${j.pub.name}_${s[1]}.wav`);
    if (!rest && method === 'GET') return reply(200, j.pub);          // the page's copy is kept up to date
    if (!rest && method === 'DELETE') {
      if (running || drumBusy === j) return reply(409, { detail: 'Job is running' });
      jobs.delete(m[1]);
      discard(m[1]);
      await (j.saving || null);
      await lib.remove(m[1]);
      showStorage();
      return reply(200, { ok: true });
    }
    if (rest === '/retry') {                          // the upload is still here: run it again
      if (running || !['error', 'cancelled'].includes(j.pub.status)) return reply(409, { detail: 'Only a failed or cancelled job can be retried' });
      try {
        const n = await addJob(j.file, { engine: j.engine, quality: 'fast', notes: j.notes }, j.pub.id);
        queue.push(n); setTimeout(pump, 0);
        return reply(200, n.pub);
      } catch (e) { return reply(500, { detail: friendly(e.message) }); }
    }
    if (!j.saved) return reply(409, { detail: 'Please wait until the analysis has finished.' });
    if (rest === '/split/drums' && method === 'POST' && u.searchParams.get('method') === 'model') {
      if (drumBusy === j) return reply(200, j.drum);
      if (drumBusy || active) return reply(409, { detail: 'Please wait until the current work has finished.' });
      return startDrums(j);
    }
    if (rest === '/split/drums' && method === 'GET' && j.drum) return reply(200, j.drum);
    if (rest === '/split/drums/cancel' && j.stopDrums) { j.stopDrums(); return reply(200, { ok: true }); }
    if (active) return reply(409, { detail: 'Please wait until the song that is being analysed has finished.' });
    try {
      let into = null;                                  // the folder is asked for first, while the click still counts
      if (rest === '/export-to-folder') {
        try { into = await window.showDirectoryPicker({ id: 'stemlab-export', mode: 'readwrite' }); }
        catch (e) { return reply(400, { detail: e.name === 'AbortError' ? 'No folder was chosen.' : 'This browser did not allow the folder (' + e.message + '). Use Download ZIP.' }); }
      }
      await hydrate(j);
      const r = await call({ op: 'request', method, url: path + u.search, body: typeof opts.body === 'string' ? opts.body : '',
        session: SESSION, job: j.pub.id, stems: Object.fromEntries(j.stems) });
      for (const [sid, blob] of Object.entries(r.added)) j.stems.set(sid, blob);
      console.debug(`request ${method} ${path.split('/').pop()}: Python heap ${r.heapMB} MB`);
      const trim = () => {                       // the next request starts a new one; warmed up later, when memory has settled
        if (r.heapMB <= PY_LIMIT_MB || active) return;
        killPython(new Error('restart'));
        setTimeout(() => { if (!pyw) startPython(); }, 20000);
      };
      if (r.folder) {
        const folder = await into.getDirectoryHandle(r.folder, { create: true });
        for (const e of r.entries) {
          const w = await (await folder.getFileHandle(e.name, { create: true })).createWritable();
          await w.write(e.blob); await w.close();
        }
        trim();
        return reply(200, { ok: true, folder: `${into.name}/${r.folder}`, files: r.files, revealed: true });
      }
      if (r.blob || r.data) {
        const file = r.blob || new Blob([r.data], { type: r.type });
        if (r.data) release(r.data);
        trim();
        return blobReply(file, r.filename);
      }
      const body = JSON.parse(r.text);
      if (r.status < 400) {
        if (rest.startsWith('/split/')) body.warnings = [];          // the page's own note says which split this is
        if (method === 'POST' && (rest === '/settings' || rest.startsWith('/split/'))) await refresh(j);     // remember what changed
      }
      trim();
      return reply(r.status, body);
    } catch (e) { return reply(500, { detail: friendly(e.message) }); }
  }
  window.fetch = (input, opts) => (typeof input === 'string' && input.startsWith('/api/') ? api(input, opts || {}) : realFetch(input, opts));

  /* download links (<a href="/api/...">): build the file here and save it */
  async function download(href) {
    console.debug('download ' + href);
    const r = await api(href, {});
    if (!r.ok) { alert((await r.json()).detail); return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(r.file || await r.blob());
    a.download = decodeURIComponent(r.headers.get('x-filename'));
    console.debug('saving ' + a.download);
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }
  document.addEventListener('click', (e) => {
    const a = e.target.closest && e.target.closest('a[href^="/api/"]');
    if (a) { e.preventDefault(); download(a.getAttribute('href')); }
  }, true);

  /* the service worker takes effect from the next load: reload once, before anything has been chosen */
  async function isolate() {
    if (self.crossOriginIsolated || !window.isSecureContext || !navigator.serviceWorker || sessionStorage.getItem('stemlab.web.isolated')) return false;
    try {
      await navigator.serviceWorker.register(BASE + 'sw.js');
      await navigator.serviceWorker.ready;
      sessionStorage.setItem('stemlab.web.isolated', '1');
      const input = document.getElementById('fileInput');
      if (input && input.files.length) return false;
      location.reload();
      return true;
    } catch (e) { return false; }                        // private window etc.: works without, just with more memory
  }
  function powerChoice() {
    const host = document.querySelector('#uploadCard .controls'), before = host && host.querySelector('.spacer');
    if (!before) return;
    const label = document.createElement('label'); label.className = 'field'; label.innerHTML = '<span class="lbl">Computer use</span>';
    const sel = document.createElement('select'); sel.id = 'webPower';
    for (const [v, t] of [['normal', 'Normal'], ['low', 'Light: slower, least memory'], ['fast', 'Maximum: needs 16 GB']]) sel.add(new Option(t, v));
    sel.value = power();
    sel.addEventListener('change', () => localStorage.setItem('stemlab.web.power', sel.value));
    label.append(sel); host.insertBefore(label, before);
  }
  const notesMode = () => localStorage.getItem('stemlab.web.notes') || 'fast';
  function notesChoice() {
    const host = document.querySelector('#uploadCard .controls'), before = host && host.querySelector('.spacer');
    if (!before) return;
    const label = document.createElement('label'); label.className = 'field'; label.innerHTML = '<span class="lbl">Notes &amp; MIDI</span>';
    const sel = document.createElement('select'); sel.id = 'webNotes';
    for (const [v, t] of [['fast', 'Standard'], ['bp', 'Better (Basic Pitch): slower']]) sel.add(new Option(t, v));
    sel.value = notesMode();
    sel.title = 'Better uses the Basic Pitch model, as the desktop app does in High mode. It adds about a minute to a 5 minute song.';
    sel.addEventListener('change', () => localStorage.setItem('stemlab.web.notes', sel.value));
    label.append(sel); host.insertBefore(label, before);
  }
  window.addEventListener('beforeunload', (e) => { if (active || drumBusy || lib.saving) { e.preventDefault(); e.returnValue = ''; } });
  document.addEventListener('DOMContentLoaded', async () => {
    if (!supported) openLibrary();
    if (!supported) return status('This browser is too old for StemLab. Use a current Firefox or Chrome, or Safari 16.4 or newer.');
    if (window.showDirectoryPicker) document.documentElement.classList.add('can-folder');     // Chrome and Edge
    powerChoice();
    notesChoice();
    for (const id of ['quality', 'engine']) document.getElementById(id).addEventListener('change', highNote);
    new MutationObserver(highNote).observe(document.getElementById('queue'), { childList: true });
    cleanStorage();
    libReady.then(showStorage);
    const reloading = await isolate();
    if (reloading) return;                                    // a reload would cut the storage worker off while it loads
    openLibrary();
    startPython();                                            // warm up while the user picks a file
  });
})();
