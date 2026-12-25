/* Python (Pyodide) worker: runs the desktop app's own analysis and export code (app/*.py). One call at a time. */
'use strict';
let py = null, bridge = null, base = '';       // a module worker: Pyodide 314 does not run in a classic one
/* free a large buffer now rather than whenever the garbage collector gets to it */
const sink = new MessageChannel().port1;
const release = (a) => { try { if (a.buffer.transfer) a.buffer.transfer(0); else sink.postMessage(null, [a.buffer]); } catch (e) { /* not ours */ } };

/* ---- the running job: the separation's results (still in the page's arrays, or the DSP split's files) and its stems */
let held = null;            // { drums: [L, R], vocals: [L, R], bass, other } as given by the page
let split = null;           // the DSP split made during the separation: { job, files: {sid: [left, right]}, peak }
let outputs = null;         // stem id -> scratch file that receives the WAV
const stemData = (sid, c) => (held[sid] ? held[sid][c] : new Float32Array(split.files[sid][c].read()));
const stemLength = (sid) => (held[sid] ? held[sid][0].length : split.samples);

/* The WAV as soundfile writes it: 16 bit with TPDF dither (digital silence stays silent), or 24 bit. */
function wav(data, channels, bits) {
  const n = data.length / channels, bytes = bits / 8, size = n * channels * bytes, out = new ArrayBuffer(44 + size + (size & 1));
  const v = new DataView(out), tag = (at, s) => { for (let i = 0; i < 4; i++) v.setUint8(at + i, s.charCodeAt(i)); };
  tag(0, 'RIFF'); v.setUint32(4, out.byteLength - 8, true); tag(8, 'WAVE'); tag(12, 'fmt '); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, channels, true); v.setUint32(24, 44100, true); v.setUint32(28, 44100 * channels * bytes, true);
  v.setUint16(32, channels * bytes, true); v.setUint16(34, bits, true); tag(36, 'data'); v.setUint32(40, size, true);
  if (bits === 16) {
    const pcm = new Int16Array(out, 44, n * channels);
    let seed = (Math.random() * 4294967296) | 1;      // one xorshift step per sample, its two halves make the TPDF
    for (let c = 0; c < channels; c++) {
      for (let i = 0, from = c * n, at = c; i < n; i++, at += channels) {
        let x = data[from + i];
        if (x === 0 || x !== x) continue;
        if (x > 1) x = 1; else if (x < -1) x = -1;
        seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
        const y = ((x * 32768 + ((seed & 0xffff) - (seed >>> 16)) / 65536 + 32768.5) | 0) - 32768;     // rounded
        pcm[at] = y > 32767 ? 32767 : y;
      }
    }
  } else {
    const pcm = new Uint8Array(out, 44);
    for (let c = 0; c < channels; c++) {
      for (let i = 0, at = c * 3; i < n; i++, at += channels * 3) {
        const y = Math.min(8388607, Math.round(Math.max(-1, Math.min(1, data[c * n + i])) * 8388608));
        pcm[at] = y; pcm[at + 1] = y >> 8; pcm[at + 2] = y >> 16;
      }
    }
  }
  return new Uint8Array(out);
}

const STEMS = ['drums', 'bass', 'midbass', 'pad', 'chords', 'melody', 'vocals', 'sfx'];
async function dropSplit() {
  if (split) for (const pair of Object.values(split.files)) for (const f of pair) await f.remove();
  split = null;
}

/* ---- exports and splits: the page's stems (Blobs) are lent to Python one at a time (py/webmain.py) */
let have = {}, loaded = null, zip = null;     // zip: { entries, refs, scratch, used }
const fileReader = () => new FileReaderSync();
self.hasStem = (sid) => !!have[sid];
self.loadStem = (sid, path) => {
  py.FS.writeFile(path, new Uint8Array(fileReader().readAsArrayBuffer(have[sid])), { canOwn: true });
  loaded.add(path);
};
self.stemInfo = (sid) => {                    // [bytes, sample rate, frames] from the WAV header
  const v = new DataView(fileReader().readAsArrayBuffer(have[sid].slice(0, 512)));
  let at = 12, rate = 44100, align = 4;
  while (at + 8 <= v.byteLength) {
    const id = String.fromCharCode(v.getUint8(at), v.getUint8(at + 1), v.getUint8(at + 2), v.getUint8(at + 3)), size = v.getUint32(at + 4, true);
    if (id === 'fmt ') { rate = v.getUint32(at + 12, true); align = v.getUint16(at + 20, true); }
    if (id === 'data') return py.toPy([have[sid].size, rate, Math.floor(size / align)]);
    at += 8 + size + (size & 1);
  }
  throw new Error('damaged stem file');
};
self.refStem = (key, sid) => { zip.refs[key] = have[sid]; };
self.refFile = (key, path) => {               // an exported file leaves Python for the disk (or a Blob)
  const data = py.FS.readFile(path), file = zip.scratch[zip.used++];
  if (file) { file.append(data); zip.refs[key] = file; } else zip.refs[key] = new Blob([data]);
  release(data);
};
self.zipRef = (name, key) => zip.entries.push({ name, ref: key });
self.zipFile = (name, path) => zip.entries.push({ name, blob: new Blob([py.FS.readFile(path)]) });
self.zipText = (name, text) => zip.entries.push({ name, blob: new Blob([text]) });
let exports_ = 0;
async function prepareZip(m, count) {
  zip = { entries: [], refs: {}, scratch: [], used: 0 };
  const dir = await self.openStore(m.session, 'export' + (++exports_), count * 60e6);
  for (let i = 0; i < count && dir; i++) zip.scratch.push(await self.scratchFile(dir, i + '.bin'));
  try {                                       // the export before the last one is no longer being saved
    const root = await (await (await navigator.storage.getDirectory()).getDirectoryHandle('stemlab')).getDirectoryHandle(m.session);
    await root.removeEntry('export' + (exports_ - 2), { recursive: true });
  } catch (e) { /* none */ }
}
async function finishZip(loose) {                // loose: the entries themselves, for "Export to folder"
  const refs = {};
  for (const [key, f] of Object.entries(zip.refs)) refs[key] = f.blob && f.append ? await f.blob() : f;
  for (const f of zip.scratch.slice(zip.used)) await f.remove();
  const entries = zip.entries.map((e) => ({ name: e.name, blob: e.blob || refs[e.ref] }));
  return loose ? entries : self.makeZip(entries);
}
self.writeMp3 = (path, data, channels, kbps) => {      // data: the channels one after another
  const n = data.length / channels;
  py.FS.writeFile(path, self.encodeMp3([...Array(channels).keys()].map((c) => data.subarray(c * n, (c + 1) * n)), kbps), { canOwn: true });
};
/* "Split drums" / "Split vocals": the parts collect here (float, two files each), then become WAVs */
const PARTS = { drums: ['kick', 'snare', 'hats'], vocals: ['lead', 'backing'] };
let parts = null;                             // sid -> { raw: [left, right], wav }
async function prepareParts(m, ids) {
  const dir = await self.openStore(m.session, m.job, 700e6), stamp = Date.now().toString(36);
  parts = {};
  for (const sid of ids) {
    parts[sid] = { raw: [await self.scratchFile(dir, `${sid}.l`), await self.scratchFile(dir, `${sid}.r`)], wav: await self.scratchFile(dir, `${sid}_${stamp}.wav`), made: false };
  }
}
self.partAppend = (sid, data) => {
  const n = data.length / 2;
  for (let c = 0; c < 2; c++) parts[sid].raw[c].append(new Uint8Array(data.buffer, data.byteOffset + c * n * 4, n * 4));
};
self.partRead = (sid, c) => new Float32Array(parts[sid].raw[c].read());
self.writePart = (sid, data, channels, bits) => { parts[sid].wav.append(wav(data, channels, bits)); parts[sid].made = true; };
async function takeParts(added) {
  for (const [sid, p] of Object.entries(parts || {})) {
    for (const f of p.raw) await f.remove();
    if (p.made) added[sid] = await p.wav.blob(); else await p.wav.remove();
  }
  parts = null;
}
/* the audio a request left in Python: new files (split parts) go to the page, and all are removed */
async function takeAudio(m, added) {
  const files = JSON.parse(bridge.audio_files(m.job));
  for (const [sid, path] of Object.entries(files)) {
    if (!loaded.has(path)) {
      const data = py.FS.readFile(path), dir = await self.openStore(m.session, m.job, data.length);
      const file = dir && await self.scratchFile(dir, `part_${sid}_${Date.now().toString(36)}.wav`);
      if (file) { file.append(data); added[sid] = await file.blob(); } else added[sid] = new Blob([data]);
    }
    py.FS.unlink(path);
  }
}

async function init(m) {
  await import(m.base + 'store.js');
  await import(m.base + 'zip.js');
  await import(m.base + 'vocoder.js');
  await import(m.base + 'mp3.js');
  base = m.base;
  const { loadPyodide } = await import(m.base + 'vendor/pyodide/pyodide.mjs');
  py = await loadPyodide({ indexURL: m.base + 'vendor/pyodide/' });
  await py.loadPackage(m.packages.map((p) => (p.endsWith('.whl') ? m.base + 'vendor/wheels/' + p : p)), { messageCallback: () => {} });
  const zip = await (await fetch(m.base + 'py.zip')).arrayBuffer();
  py.unpackArchive(zip, 'zip', { extractDir: '/site' });
  self.emit = (kind, json) => postMessage({ event: kind, data: JSON.parse(json) });
  self.stemData = stemData;
  self.stemLength = stemLength;
  self.writeStem = (sid, data, channels, bits) => { outputs[sid].append(wav(data, channels, bits)); };
  py.runPython("import sys; sys.path.insert(0, '/site')");
  bridge = py.pyimport('webmain');
}

/* Basic Pitch (app/models/basic_pitch) through onnxruntime-web: the windows come from app/bpitch.py */
let notesModel = null;
async function betterNotes(job) {
  const say = (progress, text) => postMessage({ event: 'stage', data: { id: job, progress, text } });
  try {
    if (!notesModel) {
      say(0.7, 'Notes: loading Basic Pitch');
      const ort = await import(base + 'vendor/ort/ort.wasm.min.mjs');
      ort.env.wasm.wasmPaths = base + 'vendor/ort/';
      ort.env.wasm.numThreads = 1;
      const bytes = await (await fetch(base + 'model/basic_pitch/nmp.onnx')).arrayBuffer();
      notesModel = { ort, session: await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] }) };
    }
    const { ort, session } = notesModel, stems = JSON.parse(bridge.notes_plan());
    for (let s = 0; s < stems.length; s++) {
      const count = bridge.notes_windows(stems[s]);
      for (let i = 0; i < count; i++) {
        say(0.7 + 0.15 * (s + i / count) / stems.length, `Listening for notes (Basic Pitch) ${Math.floor(100 * (s + i / count) / stems.length)}%`);
        const proxy = bridge.notes_batch(i), buf = proxy.getBuffer('f32');
        const x = new ort.Tensor('float32', buf.data.slice(buf.offset, buf.offset + buf.shape[0] * buf.shape[1]), [buf.shape[0], buf.shape[1], 1]);
        buf.release(); proxy.destroy();
        const out = await session.run({ 'serving_default_input_2:0': x });
        bridge.notes_result(i, out['StatefulPartitionedCall:1'].data, out['StatefulPartitionedCall:2'].data);
      }
    }
  } catch (e) {                     // the analysis then warns and uses the standard method, as the desktop app does
    console.warn('Basic Pitch could not run: ' + e.message);
  }
  return bridge.notes_finish(job);
}

const ops = {
  init,
  dump(m) {                                   // the job's files, as Blobs
    const out = {};
    for (const [name, path] of Object.entries(JSON.parse(bridge.dump(m.job)))) out[name] = new Blob([py.FS.readFile(path)]);
    return out;
  },
  async restore(m) {
    bridge.forget(m.job);
    for (const [rel, blob] of Object.entries(m.files)) {
      const path = `/work/jobs/${m.job}/${rel}`;
      py.FS.mkdirTree(path.slice(0, path.lastIndexOf('/')));
      py.FS.writeFile(path, new Uint8Array(await blob.arrayBuffer()));
    }
  },
  async request(m) {
    if (m.upload) py.FS.writeFile('/tmp/upload', new Uint8Array(m.upload.data));
    have = m.stems || {}; loaded = new Set(); zip = null;
    if (/\/export(-als|-to-folder)?(\?|$)/.test(m.url)) {
      const query = (new URLSearchParams(m.url.split('?')[1] || '').get('stems') || '').split(',').filter(Boolean);
      await prepareZip(m, query.length || (m.body && (JSON.parse(m.body).stems || []).length) || STEMS.length);
    }
    if (/fmt=mp3|\.mp3(\?|$)|\/download$/.test(m.url) || /"fmt":"mp3"/.test(m.body || '')) await self.loadMp3(base);
    const added = {};
    const split = m.method === 'POST' && m.url.match(/\/split\/(drums|vocals)(\?|$)/);
    if (split) await prepareParts(m, PARTS[split[1]]);
    let r;
    try {
      r = JSON.parse(bridge.request(m.method, m.url, m.body || '', m.upload ? m.upload.name : '', !!(m.upload && m.upload.lossy), m.jobId || '', m.upload ? m.upload.size : 0, JSON.stringify((m.upload && m.upload.alac) || null)));
      if (r.zip) r.blob = await finishZip();
      if (r.folder) r.entries = await finishZip(true);
      if (r.file) { r.data = py.FS.readFile(r.file); bridge.cleanup(r.file); }
    } finally {
      await takeParts(added);
      if (m.job) await takeAudio(m, added);
      if (zip && !(r && (r.zip || r.folder))) for (const f of zip.scratch) await f.remove();
      have = {}; zip = null;
    }
    r.added = added;
    r.heapMB = Math.round(py._module.HEAPU8.length / 1048576);
    return r;
  },
  load(m) {                                   // decode in Python (same code as the desktop app) and hand the mix to JS
    const proxy = bridge.load(m.job);
    const buf = proxy.getBuffer('f32');
    const n = buf.shape[1], L = buf.data.slice(buf.offset, buf.offset + n), R = buf.data.slice(buf.offset + n, buf.offset + 2 * n);
    buf.release(); proxy.destroy();
    return { L, R };
  },
  async plan(m) {                             // a new job's DSP split: where its pieces go
    await dropSplit();
    const dir = await self.openStore(m.session, m.job, m.length * 8 * 8 * 2);
    split = { job: m.job, dir, files: {}, peak: 0, samples: m.length };
    return JSON.parse(bridge.dsp_plan(m.length));
  },
  first(m) { return JSON.parse(bridge.first_look(m.job)); },          // while the separation runs: tempo, key, energy
  async block(m) {                            // one block of the DSP split
    const res = bridge.dsp_block(m.bass, m.other, m.from, m.to);
    release(m.bass); release(m.other);
    for (const sid of res) {
      const proxy = res.get(sid), buf = proxy.getBuffer('f32'), n = buf.shape[1];
      if (!split.files[sid]) split.files[sid] = [await self.scratchFile(split.dir, sid + '.l'), await self.scratchFile(split.dir, sid + '.r')];
      for (let c = 0; c < 2; c++) {
        const a = buf.data.slice(buf.offset + c * n, buf.offset + (c + 1) * n);
        for (let i = 0; i < n; i++) { const v = Math.abs(a[i]); if (v > split.peak) split.peak = v; }
        split.files[sid][c].append(new Uint8Array(a.buffer));
        release(a);
      }
      buf.release(); proxy.destroy();
    }
    res.destroy();
  },
  async parts(m) {                            // parts the page made itself (the AI drum split): WAVs and rows for them
    have = {}; loaded = new Set();
    await prepareParts(m, m.ids);
    const added = {};
    try {
      const reader = new FileReaderSync();
      for (const sid of m.ids) {
        for (let c = 0; c < 2; c++) parts[sid].raw[c].append(new Uint8Array(reader.readAsArrayBuffer(m.blobs[sid][c])));
      }
      bridge.finish_parts(m.job, m.part, m.method, JSON.stringify(m.ids), m.length, m.peak);
    } finally { await takeParts(added); }
    return { added };
  },
  async run(m) {                              // the separation's results go into Python, then the desktop job runs
    held = m.sources || null;
    const dir = await self.openStore(m.library ? null : m.session, m.job, m.seconds * 44100 * 6 * 8);
    outputs = {};
    for (const sid of STEMS) outputs[sid] = await self.scratchFile(dir, sid + '.wav');
    if (held) {
      for (const s of ['drums', 'bass', 'other', 'vocals']) {
        if (!held[s]) continue;                                       // bass / other: the DSP split has used them
        const n = held[s][0].length, proxy = bridge.source(s, n), buf = proxy.getBuffer('f32');
        buf.data.set(held[s][0], buf.offset);
        buf.data.set(held[s][1], buf.offset + n);
        buf.release(); proxy.destroy();
        held[s].forEach(release); delete held[s];
      }
      if (m.split) bridge.precomputed(split.peak);
    }
    let pub = JSON.parse(bridge.run(m.job, JSON.stringify(m.warnings || []), !!m.better));
    if (pub.status === 'notes') pub = JSON.parse(await betterNotes(m.job));
    const stems = {}, inSong = {};              // inSong: the stems that are in the saved song's folder already
    for (const sid of STEMS) {
      if (pub.status === 'done' && m.library && dir && outputs[sid].onDisk()) inSong[sid] = sid + '.wav';
      if (pub.status === 'done') stems[sid] = await outputs[sid].blob();
      else await outputs[sid].remove();
    }
    await dropSplit();
    held = outputs = null;
    pub.wasm_mb = Math.round(py._module.HEAPU8.length / 1048576);
    return { pub, stems, inSong };
  },
};

let queue = Promise.resolve();               // one call at a time, also when one has to wait for the disk
onmessage = (e) => { queue = queue.then(() => handle(e.data)); };
async function handle(m) {
  try {
    const result = await ops[m.op](m);
    const transfer = [];
    if (result && result.data) transfer.push(result.data.buffer);
    if (result && result.L) transfer.push(result.L.buffer, result.R.buffer);
    postMessage({ id: m.id, result: result || null }, transfer);
  } catch (err) {
    postMessage({ id: m.id, error: String((err && err.message) || err).slice(-1500) });
  }
}
