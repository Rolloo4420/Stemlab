'use strict';
/* StemLab front-end (vanilla JS, no dependencies, works offline). */
const $ = (id) => document.getElementById(id);
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const k in (attrs || {})) {
    if (k === 'class') e.className = attrs[k];
    else if (k === 'text') e.textContent = attrs[k];
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), attrs[k]);
    else e.setAttribute(k, attrs[k]);
  }
  for (const c of kids.flat()) if (c != null) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  return e;
}
const fmtTime = (s) => { s = Math.max(0, s || 0); return Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0'); };
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const REDUCED = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const stemColor = (id) => cssVar('--stem-' + id) || '#888';
const keyColor = (id) => cssVar('--key-' + id) || '#58c1ff';
const raf2 = (fn) => requestAnimationFrame(() => requestAnimationFrame(fn));

const S = {
  files: [], jobId: null, info: null, report: null, poll: null, stemsRendered: false,
  ctx: null, buffers: {}, gains: {}, sources: {}, playing: false, offset: 0, duration: 0,
  rate: 1, anchorCtx: 0, anchorPos: 0,
  loop: { a: null, b: null, on: false }, snap: true,
  metro: { on: false, gain: null, timer: null, k: 0, ctxNext: 0 },
  naming: localStorage.getItem('stemlab.naming') || 'sharps',
  ui: {}, overlayStem: null, overlayPiano: null, scalePiano: null, lastChord: null, ovShift: 0,
  platform: 'other', exportDir: '', prevStatus: null, rendered: {},
  view: { z: 1, start: 0 }, ab: 'stems', origBuf: null, origFor: null,
};
const FOLDER_APP = { mac: 'Finder', win: 'File Explorer', other: 'your file manager' };
const DEVICE_LABEL = { cuda: 'GPU (CUDA)', mps: 'Apple Silicon GPU (MPS)', cpu: 'CPU' };
const STEM_HELP = {
  drums: 'Kicks, snares, hats and percussion — from the AI drums stem. “Split drums” shows kick / snare / hats (and toms / cymbals with the DrumSep model) as their own rows.',
  bass: 'The complete bassline — sub and its upper harmonics. The part to replicate with an 808 or sub synth.',
  midbass: 'Low-mid content of the other instruments (~80–320 Hz): reese layers, low plucks, warm synth bodies.',
  pad: 'Long, sustained notes and texture above ~320 Hz: pads, strings, held chords.',
  chords: 'Short or rhythmic chord hits above ~320 Hz: stabs, plucked or strummed chords. Approximate (found by counting notes sounding at once).',
  melody: 'The remaining single-line harmonic content: leads, arps, plucks.',
  guitar: 'Guitar, from the AI 6-stem model (only shown when the track has one).',
  piano: 'Piano / keys, from the AI 6-stem model (only shown when the track has one).',
  vocals: 'Voice, from the AI vocals stem. “Split vocals” makes Lead and Backing rows.',
  sfx: 'Percussive / noisy leftovers: risers, impacts, FX. Notes here are approximate.',
};

/* ---------------------------------------------------------------- tooltips (17) */
const tip = $('tip'), tipText = tip.firstElementChild;
let tipFor = null;
function showTip(el) {
  tipFor = el; tipText.textContent = el.dataset.tip;
  const r = el.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
  let y = r.top - th - 8; if (y < 8) y = r.bottom + 8;
  tip.style.left = clamp(r.left + r.width / 2 - tw / 2, 8, innerWidth - tw - 8) + 'px';
  tip.style.top = y + 'px';
  tip.dataset.show = 'true';
}
function hideTip() { tipFor = null; tip.dataset.show = 'false'; }
document.addEventListener('pointerover', (e) => { const el = e.target.closest && e.target.closest('[data-tip]'); if (el && el !== tipFor && e.pointerType !== 'touch') showTip(el); else if (!el && tipFor) hideTip(); });
document.addEventListener('focusin', (e) => { const el = e.target.closest && e.target.closest('[data-tip]'); if (el) showTip(el); });
document.addEventListener('focusout', hideTip);
document.addEventListener('pointerdown', hideTip);
window.addEventListener('scroll', hideTip, { passive: true });

/* ---------------------------------------------------------------- toasts (22) */
function toast(msg, kind, action) {
  const t = h('div', { class: 't-toast glass ' + (kind || ''), role: kind === 'err' ? 'alert' : 'status' }, h('span', { class: 'tmsg', text: msg }));
  const dismiss = () => { t.classList.remove('is-open'); setTimeout(() => t.remove(), 360); };
  if (action) t.append(h('button', { class: 'btn sm', text: action.label, onclick: () => { action.fn(); dismiss(); } }));
  $('toasts').append(t);
  raf2(() => t.classList.add('is-open'));
  setTimeout(dismiss, kind === 'err' ? 8000 : 5500);
  return dismiss;
}

/* ---------------------------------------------------------------- modals (06) */
const modalFocus = {};
function modalOpen(id) { return $(id).classList.contains('is-open'); }
function openModal(id) {
  const m = $(id); if (modalOpen(id)) return;
  modalFocus[id] = document.activeElement;
  m.hidden = false; void m.offsetWidth;
  requestAnimationFrame(() => { m.classList.add('is-open'); const f = m.querySelector('.modal button, .modal input, .modal select'); if (f) f.focus({ preventScroll: true }); });
}
function closeModal(id) {
  const m = $(id); if (!modalOpen(id)) return;
  m.classList.remove('is-open');
  setTimeout(() => { if (!m.classList.contains('is-open')) m.hidden = true; }, 170);
  const f = modalFocus[id]; if (f && f.focus) f.focus({ preventScroll: true });
}
function topModal() { return ['confirmDlg', 'exportDlg', 'overlay'].find(modalOpen) || null; }
document.addEventListener('keydown', (e) => {
  const m = topModal(); if (!m || e.key !== 'Tab') return;
  const f = Array.from($(m).querySelectorAll('button:not([disabled]), input:not([disabled]), select, a[href]')).filter((x) => x.offsetParent !== null);
  if (!f.length) return;
  const first = f[0], last = f[f.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
});
function confirmDialog(title, text, yes) {
  return new Promise((res) => {
    $('cfTitle').textContent = title; $('cfText').textContent = text; $('cfYes').textContent = yes || 'Delete';
    let done = false;
    const fin = (v) => { if (done) return; done = true; $('cfYes').onclick = $('cfNo').onclick = null; closeModal('confirmDlg'); res(v); };
    $('cfYes').onclick = () => fin(true); $('cfNo').onclick = () => fin(false);
    S.cfCancel = () => fin(false);
    openModal('confirmDlg');
  });
}

/* ---------------------------------------------------------------- segmented control = tabs sliding (16) */
function makeSeg(el, options, value, onchange) {
  el.textContent = ''; el.classList.add('seg');
  const pill = h('span', { class: 'seg-pill' }); el.append(pill);
  const btns = {};
  const api = {
    value,
    set(v, fire) { this.value = v; for (const k in btns) btns[k].setAttribute('aria-selected', String(k === v)); place(); if (fire && onchange) onchange(v); },
  };
  function place() { const b = btns[api.value]; if (!b || !b.offsetWidth) return; pill.style.width = b.offsetWidth + 'px'; pill.style.transform = `translateX(${b.offsetLeft}px)`; }
  options.forEach(([v, label, title]) => {
    const b = h('button', { class: 'seg-tab', type: 'button', role: 'tab', text: label, onclick: () => api.set(v, true) });
    if (title) b.setAttribute('data-tip', title);
    btns[v] = b; el.append(b);
  });
  api.set(value, false);
  new ResizeObserver(() => { el.classList.add('noanim'); place(); requestAnimationFrame(() => el.classList.remove('noanim')); }).observe(el);
  return api;
}

/* ---------------------------------------------------------------- number pop-in (02) / subtle change (36) */
function popIn(el, text) {
  text = String(text);
  const prev = el.dataset.v || '';
  if (prev === text) return;
  el.dataset.v = text;
  el.textContent = '';
  const g = h('span', { class: 't-digit-group', 'aria-label': text });
  let same = !!prev, n = 0;
  Array.from(text).forEach((ch, i) => {
    if (same && prev[i] === ch) { g.append(h('span', { class: 't-digit', 'data-same': '', 'aria-hidden': 'true', text: ch })); return; }
    same = false;
    const slot = h('span', { class: 't-digit-slot', style: `--digit-i:${Math.min(n++, 6)}` },
      h('span', { class: 't-digit-old', 'aria-hidden': 'true', text: prev[i] || '–' }), h('span', { class: 't-digit', 'aria-hidden': 'true', text: ch }));
    g.append(slot);
  });
  el.append(g); void g.offsetWidth; g.classList.add('is-animating');
}
function subtleSet(el, text, dir) {
  text = String(text);
  const prev = el.dataset.v;
  if (prev === text) return;
  el.dataset.v = text;
  if (prev == null || REDUCED) { el.textContent = text; return; }
  const wrap = h('span', { class: 't-subtle-number', style: '--subtle-dir:' + (dir || 1) });
  const n = Math.max(prev.length, text.length);
  let run = '';
  const flush = () => { if (run) { wrap.append(run); run = ''; } };
  for (let i = 0; i < n; i++) {
    if (prev[i] === text[i]) run += text[i] || '';
    else { flush(); wrap.append(h('span', { class: 't-subtle-slot' }, h('span', { class: 't-subtle-old', 'aria-hidden': 'true', text: prev[i] || '' }), h('span', { class: 't-subtle-new', text: text[i] || '' }))); }
  }
  flush();
  el.textContent = ''; el.append(wrap); void wrap.offsetWidth; wrap.classList.add('is-animating');
  clearTimeout(el._t); el._t = setTimeout(() => { if (el.dataset.v === text) el.textContent = text; }, 520);
}

/* ---------------------------------------------------------------- theme */
function setTheme(t, save) {
  document.documentElement.setAttribute('data-theme', t);
  if (save) { try { localStorage.setItem('stemlab.theme', t); } catch (e) { /* ignore */ } }
  requestAnimationFrame(() => { drawAllWaves(); });
}
$('themeBtn').addEventListener('click', () => setTheme(document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light', true));

/* ---------------------------------------------------------------- naming (sharps / flats / Camelot) */
const FLAT = { 'C#': 'Db', 'D#': 'Eb', 'F#': 'Gb', 'G#': 'Ab', 'A#': 'Bb' };
function nn(str) { return S.naming === 'flats' ? String(str).replace(/[A-G]#/g, (m) => FLAT[m]) : String(str); }
function fmtKey(name, camelot) {            // "A minor" -> "A minor" | "Bb minor" | "8A"
  if (!name) return '—';
  return S.naming === 'camelot' && camelot ? camelot : nn(name);
}
function applyNaming() {
  Piano.setNaming(S.naming === 'flats');
  S.lastChord = null;
  if (S.info) { renderTempoKey(true); renderChords(true); S.report && S.report.stems.forEach((st) => { if (!st.pending) fillStem(st, true); }); }
  renderRecent(); updateExportKey(); updateChordLive(pos());
  if (S.overlayStem) setOverlayPiano();
}
Piano.setNaming(S.naming === 'flats');
makeSeg($('namingSeg'), [['sharps', 'C♯', 'Sharps (C#)'], ['flats', 'D♭', 'Flats (Db)'], ['camelot', '8A', 'Camelot wheel (8A)']], S.naming, (v) => {
  S.naming = v; localStorage.setItem('stemlab.naming', v); applyNaming();
});

/* ---------------------------------------------------------------- upload / queue */
const EXTS = ['.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac', '.aif', '.aiff'];
const queueRows = new Map();
function setFiles(list) {
  const ok = [], bad = [];
  Array.from(list).forEach((f) => (EXTS.some((e) => f.name.toLowerCase().endsWith(e)) ? ok : bad).push(f));
  S.files = ok;
  $('errorBox').hidden = !bad.length;
  if (bad.length) $('errorBox').textContent = 'Unsupported file type skipped: ' + bad.map((f) => f.name).join(', ');
  if (ok.length) { $('drop').classList.add('accepted'); setTimeout(() => $('drop').classList.remove('accepted'), 1200); }
  renderQueue();
}
function closeRow(el) { el.dataset.state = 'closed'; setTimeout(() => el.remove(), 480); }
function openRow(el, flash) { raf2(() => { el.dataset.state = 'open'; if (flash) el.setAttribute('data-new', ''); }); }
function renderQueue() {
  const ul = $('queue');
  for (const [f, el] of queueRows) if (!S.files.includes(f)) { closeRow(el); queueRows.delete(f); }
  S.files.forEach((f) => {
    if (queueRows.has(f)) return;
    const li = h('li', { class: 't-row', 'data-state': 'closed' }, h('div', { class: 't-row-clip' }, h('div', { class: 't-row-inner' },
      h('b', { class: 'rname', text: f.name }), h('span', { class: 'sub num', text: (f.size / 1048576).toFixed(1) + ' MB' }),
      h('button', { class: 'link', text: '✕', title: 'Remove', 'aria-label': 'Remove ' + f.name, onclick: () => { S.files = S.files.filter((x) => x !== f); renderQueue(); } }))));
    queueRows.set(f, li); ul.append(li); openRow(li, true);
  });
  $('startBtn').disabled = !S.files.length;
  updateEstimates();
  setBtnLabel($('startBtn'), S.files.length > 1 ? `Split & analyze ${S.files.length} files` : 'Split & analyze');
}
function setBtnLabel(btn, text) { btn.querySelector('.t-loading-btn-label').textContent = text; }
const drop = $('drop');
drop.addEventListener('click', (e) => { if (e.target.id !== 'browseBtn') $('fileInput').click(); });
$('browseBtn').addEventListener('click', (e) => { e.stopPropagation(); $('fileInput').click(); });
$('fileInput').addEventListener('change', (e) => { setFiles(e.target.files); e.target.value = ''; });
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.setAttribute('data-drag-over', ''); }));
drop.addEventListener('dragleave', (e) => { if (!e.relatedTarget || !drop.contains(e.relatedTarget)) drop.removeAttribute('data-drag-over'); });
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.removeAttribute('data-drag-over'); if (e.dataTransfer.files.length) setFiles(e.dataTransfer.files); });
['dragover', 'drop'].forEach((ev) => window.addEventListener(ev, (e) => { if (!drop.contains(e.target)) e.preventDefault(); }));
drop.addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && e.target === drop) { e.preventDefault(); $('fileInput').click(); } });

/* "estimated time" hints next to each option: audio length x this computer's measured speed (GET /api/estimate) */
function fmtEst(sec) { return sec < 90 ? '~' + Math.max(5, Math.round(sec / 5) * 5) + ' s' : '~' + Math.round(sec / 60) + ' min'; }
const estDur = new WeakMap();
function fileDuration(f) {
  if (estDur.has(f)) return estDur.get(f);
  const p = new Promise((res) => {
    const a = new Audio(), u = URL.createObjectURL(f);
    const done = (d) => { URL.revokeObjectURL(u); res(d); };
    a.preload = 'metadata'; a.onloadedmetadata = () => done(isFinite(a.duration) ? a.duration : 0); a.onerror = () => done(0); a.src = u;
    setTimeout(() => done(0), 4000);
  });
  estDur.set(f, p); return p;
}
let estSeq = 0;
async function updateEstimates() {
  const seq = ++estSeq;
  let total = 0;
  for (const f of S.files) total += await fileDuration(f);
  const ref = total > 0 ? total : 210;
  let j; try { j = await (await fetch('/api/estimate?duration=' + ref)).json(); } catch (e) { return; }
  if (seq !== estSeq) return;
  const suffix = total > 0 ? '' : ' per 3.5-min song';
  document.querySelectorAll('#engine option, #quality option').forEach((o) => {
    if (!o.dataset.base) o.dataset.base = o.textContent.replace(/ · ~.*$/, '');
    const k = o.dataset.est, sec = j.seconds[k];
    o.textContent = sec ? `${o.dataset.base} · ${fmtEst(sec)}${suffix}` : o.dataset.base;
  });
  $('estNote').textContent = j.measured ? 'Times are estimates from how fast this computer ran your earlier jobs.' : 'Times are first guesses; they sharpen after your first job on this computer.';
}
function syncEngineUi() {
  const dem = $('engine').value === 'demucs';
  $('quality').hidden = !dem; $('qualityLbl').hidden = !dem;
}
$('engine').addEventListener('change', syncEngineUi);
function updateDeviceChip(job) {
  const chip = $('deviceChip');
  if (job && job.engine_used === 'demucs' && job.device) chip.textContent = 'Ran on ' + (DEVICE_LABEL[job.device] || job.device);
  else if (S.engineDevice) chip.textContent = 'Device: ' + (DEVICE_LABEL[S.engineDevice] || S.engineDevice);
  chip.hidden = !chip.textContent;
}
fetch('/api/engines').then((r) => r.json()).then((j) => {
  S.platform = (new URLSearchParams(location.search).get('platform')) || j.platform || 'other'; S.lowMem = !!j.low_memory; S.desktop = !!j.desktop; document.documentElement.classList.toggle('desktop', S.desktop); S.exportDir = j.export_dir || ''; S.engineDevice = j.device;
  updateDeviceChip(null);
  if (!j.demucs) {
    $('engine').value = 'quick';
    $('engineNote').textContent = 'The AI engine (PyTorch) is not installed/importable here — only the Quick engine is available.';
  } else {
    $('engineNote').textContent = S.desktop
      ? 'The Fast AI model is included, so it works without internet. High downloads about 169 MB the first time. If anything fails StemLab falls back to a simpler engine, with a warning.'
      : 'Everything runs in this browser: your audio is never uploaded. The first visit downloads about ' + window.STEMLAB_WEB.firstVisitMB + ' MB.';
  }
  if (j.neural && !j.neural.package) {
    $('engineNote').textContent += ' The AI drum model and AI lead / backing split need the optional audio-separator package (setup installs it); without it StemLab uses a simpler split, with a warning.';
  }
  $('revealBtn').textContent = S.platform === 'mac' ? 'Open in Finder' : S.platform === 'win' ? 'Open in Explorer' : 'Open folder';
  syncEngineUi();
}).catch(syncEngineUi);

/* button loading (40): spinner only appears if the wait is longer than 300 ms, then holds >= 500 ms */
function btnLoading(btn) {
  let shown = 0, timer = setTimeout(() => { shown = Date.now(); btn.dataset.state = 'loading'; }, 300);
  btn.setAttribute('aria-busy', 'true');
  return (ok) => {
    clearTimeout(timer);
    const finish = () => { btn.removeAttribute('aria-busy'); btn.dataset.state = ok ? 'done' : 'idle'; if (ok) setTimeout(() => { btn.dataset.state = 'idle'; }, 900); };
    const left = shown ? Math.max(0, 500 - (Date.now() - shown)) : 0;
    setTimeout(finish, left);
  };
}
$('startBtn').addEventListener('click', async () => {
  if (!S.files.length) return;
  stopPlayback();
  $('errorBox').hidden = true; $('warnings').textContent = '';
  const fin = btnLoading($('startBtn'));
  $('startBtn').disabled = true;
  const fd = new FormData();
  S.files.forEach((f) => fd.append('files', f));
  fd.append('engine', $('engine').value); fd.append('quality', $('quality').value);
  try {
    const r = await fetch('/api/jobs', { method: 'POST', body: fd });
    if (!r.ok) { let m = await r.text(); try { m = JSON.parse(m).detail || m; } catch (e) { /* plain text */ } throw new Error(m); }
    const { jobs } = await r.json();
    S.files = []; renderQueue(); fin(true);
    toast(jobs.length > 1 ? `${jobs.length} files queued` : 'Uploaded — splitting started', 'ok');
    watchJob(jobs[0].id);
    loadRecent();
  } catch (e) { fin(false); showError('Upload failed: ' + e.message); toast('Upload failed: ' + e.message, 'err'); $('startBtn').disabled = !S.files.length; }
});

function showError(msg, retryId) {
  const box = $('errorBox'); box.hidden = false; box.textContent = msg;
  if (retryId) box.append(' ', h('button', { class: 'btn sm', type: 'button', id: 'retryBtn', text: 'Retry', title: 'Run this track again in Fast mode', onclick: () => retryJob(retryId) }));
}
async function retryJob(id) {
  try {
    const r = await fetch(`/api/jobs/${id}/retry`, { method: 'POST' });
    if (!r.ok) { let m = await r.text(); try { m = JSON.parse(m).detail || m; } catch (e) { /* plain */ } throw new Error(m); }
    $('errorBox').hidden = true; S.jobId = null; watchJob(id); loadRecent();
  } catch (e) { showError('Could not retry: ' + e.message); }
}
function showWarnings(list) {
  const box = $('warnings'); box.textContent = '';
  (list || []).forEach((w) => box.append(h('div', { class: 'warn', text: '⚠ ' + w })));
}

/* ---------------------------------------------------------------- job watching (progressive results) */
const HERO = ['tileScale', 'tileBpm', 'tileKey', 'tileCam', 'tileEnergy', 'tileChord'];
function reveal(id) { $(id).classList.add('is-revealed'); const sk = $(id).querySelector('.t-skel-skeleton'); if (sk) setTimeout(() => sk.classList.remove('is-pulsing'), 500); }
function resetResults() {
  stopChord(); S.lastAudition = null; $('chordKeysLbl').hidden = true; $('scalePiano').textContent = '';
  S.info = null; S.report = null; S.stemsRendered = false; S.loadingStems = false; S.buffers = {}; S.ui = {}; S.loop = { a: null, b: null, on: false };
  S.rendered = {}; S.offset = 0; S.prevStatus = null; $('stems').textContent = ''; $('origRow').textContent = ''; S.origBuf = null; S.origFor = null; S.hasOrig = null; S.duration = 0;
  S.view = { z: 1, start: 0 }; S.ab = 'stems'; if (S.abSeg) S.abSeg.set('stems'); $('zoomScroll').hidden = true; $('zoomVal').textContent = '1×'; $('results').hidden = true; $('transport').hidden = true;
  $('emptyState').hidden = false;
  HERO.forEach((id) => { $(id).classList.remove('is-revealed'); $(id).querySelector('.t-skel-skeleton').classList.add('is-pulsing'); });
  ['scaleBig', 'bpmBig', 'keyBig', 'camBig', 'energyBig'].forEach((id) => { $(id).dataset.v = ''; $(id).textContent = '—'; });
  $('chordBig').dataset.v = ''; $('chordBig').textContent = '—';
  $('playBtn').disabled = true; $('exportBtn').disabled = true; updateLoopUi();
}
function setProgress(p) {
  const f = $('progressFill'), v = clamp(p, 0, 1);
  f.style.setProperty('--value', v);
  $('progressTrack').setAttribute('aria-valuenow', String(Math.round(v * 100)));
  $('progressPct').textContent = Math.round(v * 100) + '%';
}
function etaText(j) {
  const s = j.eta_s;
  if (s == null) return '';
  const m = Math.round(s / 60), pre = j.status === 'queued' ? 'waiting · about ' : 'about ';
  if (s < 45) return (j.status === 'queued' ? 'waiting · ' : '') + 'less than a minute left';
  if (m < 60) return pre + m + ' min left';
  return pre + Math.floor(m / 60) + ' h ' + String(m % 60).padStart(2, '0') + ' min left';
}
async function cancelJob(id) {
  if (!id) return;
  $('cancelBtn').disabled = true; $('stageText').textContent = 'Cancelling…';
  try { await fetch(`/api/jobs/${id}/cancel`, { method: 'POST' }); } catch (e) { toast('Could not cancel: ' + e.message, 'err'); }
  setTimeout(() => { $('cancelBtn').disabled = false; }, 1500);
  loadRecent();
}
$('cancelBtn').addEventListener('click', () => cancelJob(S.jobId));
function watchJob(id) {
  if (S.jobId !== id) { stopPlayback(); resetResults(); }
  S.jobId = id;
  clearInterval(S.poll);
  $('progressBox').hidden = false; $('errorBox').hidden = true; $('etaText').textContent = ''; $('cancelBtn').hidden = false; $('cancelBtn').disabled = false;
  const f = $('progressFill'); f.classList.add('is-reset'); setProgress(0); void f.offsetWidth; f.classList.remove('is-reset');
  let busy = false;
  const tick = async () => {
    if (busy) return;
    busy = true;
    let j;
    try { const r = await fetch('/api/jobs/' + id); if (!r.ok) return; j = await r.json(); } catch (e) { return; } finally { busy = false; }
    if (S.jobId !== id) return;
    setProgress(j.progress || 0);
    $('stageText').textContent = j.stage + (j.engine_used && j.engine_used !== j.engine ? ' (engine used: ' + j.engine_used + ')' : '');
    const live = j.status === 'queued' || j.status === 'running';
    $('etaText').textContent = live ? etaText(j) : '';
    $('cancelBtn').hidden = !live;
    if (S.hasOrig !== !!j.has_original) { S.hasOrig = !!j.has_original; if (!S.hasOrig && S.ab === 'orig') leaveOriginal(); if (S.ctx) applyGains(); else syncAB(); }
    if (j.has_original && j.duration && !S.origFor && !S.stemsRendered) startOriginal(j);
    showWarnings(j.warnings);
    updateDeviceChip(j);
    if (j.stems_info && !S.stemsRendered) showStems(j);
    if (j.report) { S.report = j.report; updateAnalysis(); }
    if (j.status === 'done' || j.status === 'error' || j.status === 'cancelled') {
      clearInterval(S.poll); $('progressBox').hidden = j.status === 'done' || j.status === 'cancelled';
      if (j.status === 'cancelled') { stopPlayback(); resetResults(); S.jobId = null; toast('Cancelled — ' + (j.filename || j.name), 'ok'); }
      if (j.status === 'error') { showError('Job failed: ' + (j.error || 'unknown error'), id); toast('Job failed: ' + (j.error || 'unknown error'), 'err'); }
      else if (S.prevStatus && S.prevStatus !== 'done') toast('Done — ' + (j.filename || j.name) + ' is ready', 'ok', { label: 'Open in ' + FOLDER_APP[S.platform], fn: revealStems });
      loadRecent();
    }
    S.prevStatus = j.status;
  };
  S.poll = setInterval(tick, 1000); tick();
}

let recentList = [];
async function loadRecent() {
  try { recentList = await (await fetch('/api/jobs')).json(); renderRecent(); } catch (e) { /* ignore */ }
  if (recentList.some((j) => j.status === 'queued' || j.status === 'running')) { clearTimeout(loadRecent.t); loadRecent.t = setTimeout(loadRecent, 3000); }
}
function fmtDate(t) {
  if (!t) return '';
  const d = new Date(t * 1000);
  return d.toLocaleDateString(undefined, { day: 'numeric', month: 'short' }) + ' ' + d.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
}
/* recent jobs: keyed rows so only new / removed rows animate (48) */
const recentRows = new Map();
let recentFirst = true;
function fillRecentRow(row, j) {
  const inner = row.querySelector('.t-row-inner'); inner.textContent = '';
  const st = j.status === 'running' ? `${j.stage} ${Math.round((j.progress || 0) * 100)}%` : j.status === 'done' ? 'done' : j.status;
  inner.onclick = () => openJob(j);
  row.classList.toggle('cur', j.id === S.jobId);
  inner.append(...[
    h('b', { class: 'rname', text: j.filename || j.name, title: j.filename || j.name }),
    h('span', { class: 'sub num', text: fmtDate(j.created) }),
    j.bpm ? h('span', { class: 'chip num', text: j.bpm + ' BPM' }) : null,
    j.key ? h('span', { class: 'chip', text: fmtKey(j.key, j.camelot) }) : null,
    j.camelot && S.naming !== 'camelot' ? h('span', { class: 'chip cam num', text: j.camelot }) : null,
    j.energy ? h('span', { class: 'chip num', text: 'Energy ' + j.energy + '/10' }) : null,
    h('span', { class: 'st num st-' + j.status, text: st }),
    (j.status === 'running' || j.status === 'queued') ? h('button', { class: 'link', text: 'Cancel', title: 'Stop this job', onclick: (e) => { e.stopPropagation(); cancelJob(j.id); } }) : null,
    j.status === 'error' ? h('button', { class: 'link retry', text: 'Retry', title: 'Run this track again in Fast mode', onclick: (e) => { e.stopPropagation(); retryJob(j.id); } }) : null,
    h('button', { class: 'link del', text: '✕', title: 'Delete job', 'aria-label': 'Delete ' + (j.filename || j.name), onclick: (e) => { e.stopPropagation(); deleteJob(j); } }),
  ].filter(Boolean));
}
function renderRecent() {
  const list = $('recentList'), ids = new Set(recentList.map((j) => j.id));
  for (const [id, row] of recentRows) if (!ids.has(id)) { closeRow(row); recentRows.delete(id); }
  recentList.forEach((j, i) => {
    let row = recentRows.get(j.id);
    if (!row) {
      row = h('div', { class: 't-row', 'data-state': recentFirst ? 'open' : 'closed' }, h('div', { class: 't-row-clip' }, h('div', { class: 't-row-inner' })));
      recentRows.set(j.id, row);
      if (!recentFirst) openRow(row, true);
    }
    fillRecentRow(row, j);
    const ordered = Array.from(list.children).filter((c) => [...recentRows.values()].includes(c));
    if (ordered[i] !== row) list.insertBefore(row, ordered[i] || null);
  });
  recentFirst = false;
  $('recentCard').hidden = !recentList.length;
}
async function deleteJob(j) {
  if (j.status === 'running' || j.status === 'queued') { toast('This job is still running — wait until it finishes.', 'err'); return; }
  if (!(await confirmDialog('Delete this job?', `"${j.filename || j.name}" and its stems will be removed from this computer. Files you already exported are not touched.`, 'Delete'))) return;
  const r = await fetch('/api/jobs/' + j.id, { method: 'DELETE' });
  if (!r.ok) { let m = await r.text(); try { m = JSON.parse(m).detail || m; } catch (e) { /* plain */ } toast('Could not delete: ' + m, 'err'); return; }
  if (S.jobId === j.id) { clearInterval(S.poll); $('progressBox').hidden = true; stopPlayback(); resetResults(); S.jobId = null; }
  loadRecent();
}
function openJob(j) {
  if (j.status === 'error') { showError('Job ' + (j.filename || j.name) + ' failed: ' + (j.error || 'unknown error'), j.id); return; }
  watchJob(j.id); renderRecent();
}
async function revealStems() {
  if (!S.jobId) return;
  try {
    const r = await fetch(`/api/jobs/${S.jobId}/reveal`, { method: 'POST' });
    if (!r.ok) { let m = await r.text(); try { m = JSON.parse(m).detail || m; } catch (e) { /* plain */ } throw new Error(m); }
  } catch (e) { toast('Could not open the folder: ' + e.message, 'err'); }
}
$('revealBtn').addEventListener('click', revealStems);

/* ---------------------------------------------------------------- results: stems first, analysis fills in */
function showStems(job) {
  S.info = job.stems_info; S.duration = S.info.duration; S.stemsRendered = true; S.rendered = {};
  $('results').hidden = false; $('emptyState').hidden = true; $('transport').hidden = false;
  $('timeTot').textContent = fmtTime(S.duration); $('timeCur').textContent = '0:00'; $('timeCur').dataset.v = '0:00';
  renderStems(S.info);
  bindTimeline($('chordStrip'), (t) => {                 // a click (not a drag) while paused also sounds the chord
    const segs = S.report && S.report.chords && S.report.chords.segments;
    if (segs && !S.playing) auditionChord(segs.find((sg) => t >= sg.start && t < sg.end));
  });
  loadAudio(S.info);
  buildExportList();
  document.querySelector(`input[name=exFmt][value=${songFormat().own}]`).checked = true;     // a choice by hand lasts for that song
  $('exportBtn').disabled = false;
  const q = new URLSearchParams(location.search);       // ?open=1 expands notes, ?overlay=melody enlarges a piano
  if (q.get('open')) document.querySelectorAll('.stem .acc-btn').forEach((b) => { if (!b.classList.contains('acc-open')) b.click(); });
  if (!q.get('open') && !S.origFor) $('results').scrollIntoView({ behavior: REDUCED ? 'auto' : 'smooth' });
}

function updateAnalysis() {
  const rep = S.report;
  const fresh = (k, v) => { if (!v) return false; const sig = JSON.stringify(v); if (S.rendered[k] === sig) return false; S.rendered[k] = sig; return true; };
  if (rep.tempo && !S.info) { $('results').hidden = false; $('emptyState').hidden = true; }
  if (fresh('tempo', rep.tempo)) { renderTempoKey(); updateLoopUi(); }
  if (fresh('scale', rep.scale)) renderScale();
  if (fresh('key', rep.key)) { renderTempoKey(); updateExportKey(); }
  if (fresh('energy', rep.energy)) renderTempoKey();
  if (!S.info) return;
  if (fresh('chords', rep.chords)) renderChords();
  rep.stems.forEach((st) => {
    if (!st.pending && !S.rendered['s_' + st.id]) { S.rendered['s_' + st.id] = true; fillStem(st); }
  });
  const q = new URLSearchParams(location.search);
  if (q.get('overlay') && !S.overlayStem && S.rendered['s_' + q.get('overlay')] && S.ui[q.get('overlay')].piano) openOverlay(q.get('overlay'));
}

function grid() { return S.report && S.report.tempo && S.report.tempo.grid; }
function barTimes() {
  const g = grid(); if (!g) return [];
  const out = [], bpb = g.beats_per_bar || 4;
  for (let k = g.downbeat || 0; g.t0 + k * g.period < S.duration; k += bpb) out.push(g.t0 + k * g.period);
  return out;
}

function renderTempoKey(force) {
  const rep = S.report; if (!rep) return;
  if (rep.tempo) {
    const T = rep.tempo, det = T.detected || { bpm: T.bpm };
    popIn($('bpmBig'), T.bpm);
    const chips = $('bpmChips'); chips.textContent = '';
    [['½×', 0.5, T.half], ['2×', 2, T.double]].forEach(([l, sc, v]) => {
      const on = (T.scale || 1) === sc;
      chips.append(h('button', { class: 'chip btnlike num', type: 'button', 'aria-pressed': String(on),
        title: on ? 'Back to the detected tempo (' + det.bpm + ' BPM)' : 'Use ' + v + ' BPM as the working tempo: grid, click, MIDI tempo and export names follow it',
        onclick: () => saveSettings({ tempo_scale: on ? 1 : sc }, on ? 'Working tempo back to the detected ' + det.bpm + ' BPM' : 'Working tempo is now ' + v + ' BPM — grid, click, MIDI tempo and export names follow it') }, l + ' ', h('b', { text: v })));
    });
    chips.append(h('span', { class: 'chip', title: 'Where the tempo was measured from', text: T.source }));
    $('tempoNote').textContent = (T.scale || 1) !== 1 ? `Working tempo ${T.bpm} BPM (detected ${det.bpm}). Grid, click, MIDI and export names use it.` : '';
    if (document.activeElement !== $('nudgeMs')) $('nudgeMs').value = T.nudge_ms || 0;
    reveal('tileBpm');
  }
  if (rep.energy) {
    const e = rep.energy, box = $('energyBox'); box.textContent = '';
    for (let i = 1; i <= 10; i++) box.append(h('i', { class: i <= e.level ? 'on' : '' }));
    box.setAttribute('data-tip', `Energy ${e.level}/10 · loudness ${e.loudness_db} dBFS · ${e.onset_density} onsets/s · brightness ${e.centroid_hz} Hz`);
    popIn($('energyBig'), e.level + '/10');
    reveal('tileEnergy');
  }
  renderScale();
  const k = rep.key; if (!k) return;
  popIn($('keyBig'), nn(k.name));
  const alts = (k.candidates || []).filter((c) => c.name !== k.name).slice(0, 2).map((c) => nn(c.name));
  const ks = $('keySub'); ks.textContent = ''; ks.classList.toggle('unsure', !!k.uncertain);
  if (k.user_set) ks.append(h('span', { class: 'chip keyset', text: 'set by you' }), ` detected ${nn(k.auto_name || '—')}`);
  else if (k.uncertain) ks.append(h('span', { class: 'chip notsure', id: 'keyNotSure', title: 'Another key is almost as likely (often the relative major/minor). Pick the right one from the menu if you know it.', text: 'not sure' }), ` · or ${alts.slice(0, 1).join(', ') || nn(k.relative)}`);
  else ks.textContent = `relative ${nn(k.relative)} · alt ${nn(k.runner_up)}`;
  if (Math.abs(k.tuning_cents || 0) >= 10) ks.append(h('div', { id: 'keyTuning', text: `Tuning ${k.tuning_cents > 0 ? '+' : ''}${Math.round(k.tuning_cents)} cents` }));
  $('confBar').style.width = Math.round(k.confidence * 100) + '%';
  $('confBar').classList.toggle('low', !!k.uncertain);
  $('confText').textContent = k.user_set ? 'your choice' : Math.round(k.confidence * 100) + '% confidence';
  $('keyChange').textContent = k.uncertain ? 'Pick key ▾' : 'Change ▾';
  $('keyChange').classList.toggle('attn', !!k.uncertain);
  reveal('tileKey');
  popIn($('camBig'), k.camelot);
  $('camSub').textContent = 'Camelot wheel position of ' + nn(k.name);
  reveal('tileCam');
  const sc = rep.scale, spcs = sc ? sc.pcs : (k.scale_pcs || []);
  $('scaleNotes').textContent = (sc ? sc.notes : (k.scale_notes || [])).map(nn).join('  ');
  if (sc && sc.parent_key && !['major', 'minor'].includes(sc.scale)) $('camSub').textContent = `Camelot of ${nn(sc.parent_key.name)} — the key whose notes ${nn(sc.name)} uses` + (sc.parent_key.exact ? '' : ' (closest)');
  const cc = $('compatChips'); cc.textContent = '';
  (k.compatible || []).forEach((c) => cc.append(h('span', { class: 'chip', title: c.relation }, h('b', { class: 'num', text: c.camelot }), ' ' + nn(c.name))));
  drawScalePiano();
}

/* key menu: pick the key yourself (saved per job); everything key-dependent follows */
const KEY_TONICS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
function buildKeyMenu() {
  const k = S.report && S.report.key; if (!k) return;
  const m = $('keyMenu'); m.textContent = '';
  const pick = (v) => { closeKeyMenu(); saveSettings({ key: v }, v === 'auto' ? 'Key back to the detected one' : 'Key set to ' + nn(v) + ' — colouring, Camelot, compatible keys and export names follow it'); };
  const auto = k.user_set ? k.auto_name : k.name;
  m.append(h('button', { type: 'button', class: 'km-auto' + (k.user_set ? '' : ' on'), onclick: () => pick('auto') }, 'Auto-detected: ', h('b', { text: nn(auto || '—') })));
  if ((k.candidates || []).length) {
    m.append(h('div', { class: 'km-h', text: 'Most likely' }));
    const row = h('div', { class: 'km-row' });
    k.candidates.slice(0, 3).forEach((c) => row.append(h('button', { type: 'button', class: 'km-c' + (c.name === k.name ? ' on' : ''), onclick: () => pick(c.name), text: nn(c.name) })));
    m.append(row);
  }
  ['major', 'minor'].forEach((mode) => {
    m.append(h('div', { class: 'km-h', text: mode === 'major' ? 'Major' : 'Minor' }));
    const g = h('div', { class: 'km-grid' });
    KEY_TONICS.forEach((t) => g.append(h('button', { type: 'button', 'data-key': t + ' ' + mode, class: 'km-k' + (k.name === t + ' ' + mode ? ' on' : ''), onclick: () => pick(t + ' ' + mode), text: nn(t) })));
    m.append(g);
  });
}
function closeKeyMenu() { $('keyMenu').hidden = true; $('keyChange').setAttribute('aria-expanded', 'false'); }
$('keyChange').addEventListener('click', (e) => {
  e.stopPropagation();
  const m = $('keyMenu');
  if (!m.hidden) { closeKeyMenu(); return; }
  closeScaleMenu(); buildKeyMenu(); m.hidden = false; $('keyChange').setAttribute('aria-expanded', 'true');
});
document.addEventListener('click', (e) => { if (!$('keyMenu').hidden && !$('keyMenu').contains(e.target)) closeKeyMenu(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('keyMenu').hidden) { closeKeyMenu(); $('keyChange').focus(); } });


/* ---------------------------------------------------------------- scale tile (very top of the results) */
const SCALE_OPTS = [['major', 'major'], ['minor', 'natural minor'], ['harmonic', 'harmonic minor'], ['melodic', 'melodic minor'], ['dorian', 'Dorian'], ['phrygian', 'Phrygian'],
  ['lydian', 'Lydian'], ['mixolydian', 'Mixolydian'], ['locrian', 'Locrian'], ['majpent', 'major pentatonic'], ['minpent', 'minor pentatonic'], ['blues', 'blues']];
function renderScale() {
  const sc = S.report && S.report.scale; if (!sc) return;
  popIn($('scaleBig'), nn(sc.name));
  const b = $('scaleBadge'), conf = sc.user_set ? 'Set by you' : sc.confidence;
  b.className = 'conf-badge ' + (sc.user_set ? 'you' : conf === 'Confirmed' ? 'confirmed' : conf === 'Likely' ? 'likely' : 'notsure');
  b.textContent = (conf === 'Confirmed' ? '✓ ' : conf === 'Not sure' ? '⚠ ' : '') + conf + (sc.user_set ? '' : ` · ${sc.fit}% fit`);
  b.title = sc.user_set ? `You chose this scale. The track's notes fit it ${sc.fit}%.` + (sc.auto_name ? ` Detected: ${nn(sc.auto_name)}.` : '')
    : `${sc.fit}% of the played notes (by length and loudness, bass overtones removed) are inside this scale. ` +
      (conf === 'Confirmed' ? 'The notes that tell it apart from the runner-up are clearly played.' : conf === 'Likely' ? 'Probably right, but a close rival exists.' : 'Several scales fit about equally well — check by ear or pick one.');
  const chips = $('scaleChips'); chips.textContent = '';
  (sc.notes || []).forEach((n, i) => chips.append(h('span', { class: 'nchip' + (i === 0 ? ' root' : ''), title: i === 0 ? 'Home note (tonic)' : 'Scale note' }, nn(n))));
  const d = $('scaleDecide'); d.textContent = '';
  if (!sc.user_set && sc.confidence !== 'Confirmed' && sc.deciding_text) d.append('Deciding notes: ', h('b', { text: nn(sc.deciding_text) }));
  else if (sc.user_set && sc.deciding_text) d.append(nn(sc.deciding_text));
  const sf = $('scaleSafe'); sf.textContent = '';
  if ((sc.safe_notes || []).length) sf.append('Safe notes: ', h('b', { text: sc.safe_notes.map(nn).join('  ') }), ` — clearly used and fit every likely scale`);
  const sub = $('scaleSub'); sub.textContent = '';
  const parts = [`Home note ${nn(sc.tonic)} carries ${sc.tonic_share}% of the note energy`];
  if (sc.parent_key && !['major', 'minor'].includes(sc.scale)) parts.push(`same notes as ${nn(sc.parent_key.name)}`);
  if (sc.user_set && sc.auto_name) parts.push(`detected: ${nn(sc.auto_name)}`);
  else if (sc.from_key) parts.push('follows the key you chose');
  else if ((sc.runner_ups || [])[0]) parts.push(`runner-up ${nn(sc.runner_ups[0].name)} (${sc.runner_ups[0].fit}%)`);
  sub.textContent = parts.join(' · ');
  $('scalePick').textContent = !sc.user_set && sc.confidence !== 'Confirmed' ? 'Pick scale ▾' : 'Change scale ▾';
  $('scalePick').classList.toggle('attn', !sc.user_set && sc.confidence === 'Not sure');
  reveal('tileScale');
}
function buildScaleMenu() {
  const sc = S.report && S.report.scale; if (!sc) return;
  const m = $('scaleMenu'); m.textContent = '';
  const pick = (v) => { closeScaleMenu(); saveSettings({ scale: v }, v === 'auto' ? 'Scale back to the detected one' : 'Scale set to ' + nn(v) + ' — note colours, scale piano and export names follow it'); };
  const auto = sc.user_set ? sc.auto_name : sc.name;
  m.append(h('button', { type: 'button', class: 'km-auto' + (sc.user_set ? '' : ' on'), onclick: () => pick('auto') }, 'Auto-detected: ', h('b', { text: nn(auto || '—') })));
  const cands = (sc.candidates || []).slice(0, 4);
  if (cands.length) {
    m.append(h('div', { class: 'km-h', text: 'Most likely' }));
    const row = h('div', { class: 'km-row' });
    cands.forEach((c) => row.append(h('button', { type: 'button', class: 'km-c' + (c.name === sc.name ? ' on' : ''), onclick: () => pick(c.name), text: `${nn(c.name)} · ${c.fit}%` })));
    m.append(row);
  }
  m.append(h('div', { class: 'km-h', text: 'Or choose: home note, then scale' }));
  let tonic = sc.tonic;
  const g = h('div', { class: 'km-grid' });
  const sg = h('div', { class: 'sm-scales' });
  const mark = () => { g.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.t === tonic)); sg.querySelectorAll('button').forEach((b) => { b.textContent = nn(tonic) + ' ' + b.dataset.n; b.classList.toggle('on', tonic === sc.tonic && b.dataset.n === sc.scale_name); }); };
  KEY_TONICS.forEach((t) => g.append(h('button', { type: 'button', 'data-t': t, class: 'km-k', onclick: (e) => { e.stopPropagation(); tonic = t; mark(); }, text: nn(t) })));
  SCALE_OPTS.forEach(([id, name]) => sg.append(h('button', { type: 'button', 'data-n': name, 'data-scale': id, onclick: () => pick(tonic + ' ' + name) })));
  m.append(g, sg); mark();
}
function closeScaleMenu() { $('scaleMenu').hidden = true; $('scalePick').setAttribute('aria-expanded', 'false'); }
$('scalePick').addEventListener('click', (e) => {
  e.stopPropagation();
  const m = $('scaleMenu');
  if (!m.hidden) { closeScaleMenu(); return; }
  closeKeyMenu(); buildScaleMenu(); m.hidden = false; $('scalePick').setAttribute('aria-expanded', 'true');
});
document.addEventListener('click', (e) => { if (!$('scaleMenu').hidden && !$('scaleMenu').contains(e.target)) closeScaleMenu(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !$('scaleMenu').hidden) { closeScaleMenu(); $('scalePick').focus(); } });
$('scaleHelpBtn').addEventListener('click', () => { const hp = $('scaleHelp'); hp.hidden = !hp.hidden; $('scaleHelpBtn').setAttribute('aria-expanded', String(!hp.hidden)); });

/* working tempo (1/2x, 2x) and grid nudge: saved per job, applied by the server to grid / chords / exports */
async function saveSettings(body, msg) {
  if (!S.jobId) return;
  try {
    const r = await fetch(`/api/jobs/${S.jobId}/settings`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!r.ok) { let m = await r.text(); try { m = JSON.parse(m).detail || m; } catch (e) { /* plain */ } throw new Error(m); }
    const j = await r.json();
    if (S.report) {
      S.report.tempo = j.tempo; if (j.chords) S.report.chords = j.chords; S.report.settings = j.settings;
      if (j.scale !== undefined && j.scale) S.report.scale = j.scale;
      if (j.key) {
        S.report.key = j.key;
        (S.report.stems || []).forEach((st) => { if (j.in_key && j.in_key[st.id] && st.used_notes) { st.in_key = j.in_key[st.id]; if (!st.pending && S.rendered['s_' + st.id]) fillStem(st, true); } });
      }
      renderTempoKey(); renderChords(); updateLoopUi(); metroStart(); updateExportDest(); updateExportKey(); loadRecent();
    }
    if (msg) toast(msg, 'ok');
  } catch (e) { toast('Could not save the setting: ' + e.message, 'err'); }
}
function nudgeBy(d) {
  const el = $('nudgeMs'); el.value = clamp(Math.round(+el.value || 0) + d, -500, 500);
  clearTimeout(nudgeBy.t); nudgeBy.t = setTimeout(() => saveSettings({ grid_nudge_ms: +el.value }), 250);
}
$('nudgeDown').addEventListener('click', () => nudgeBy(-1));
$('nudgeUp').addEventListener('click', () => nudgeBy(1));
$('nudgeMs').addEventListener('change', () => nudgeBy(0));

/* ---------------------------------------------------------------- chords */
function chordColor(name) {
  if (name === 'N') return 'var(--surface-3)';
  const root = nn_root(name);
  return `hsl(${(root * 30 + 200) % 360} 55% ${/m(?!aj)/.test(name.slice(1)) ? 32 : 38}%)`;
}
function nn_root(name) { const m = /^[A-G]#?/.exec(name)[0]; return ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'].indexOf(m); }
function renderChords() {
  const ch = S.report && S.report.chords; if (!ch) return;
  if (!$('chordHelpBtn')) {
    const pn = h('div', { class: 'help-legend', id: 'chordHelp', hidden: '' }, h('div', { text: 'Chord blocks follow the bars; numbers on top are bar numbers.' }),
      h('div', { text: 'Pause, then click a chord to hear it and see its keys on the Scale notes keyboard.' }));
    const bt = helpButton(pn, 'What the chord strip shows'); bt.id = 'chordHelpBtn';
    $('chordProg').after(bt, pn);
  }
  $('chordProg').textContent = ch.progression ? nn(ch.progression) : 'no clear chords';
  const strip = $('chordStrip'); strip.textContent = '';
  const D = S.duration;
  const bt = barTimes();
  const barPx = bt.length > 1 ? ((bt[1] - bt[0]) / viewSpan()) * (strip.clientWidth || 900) : 999;
  const every = [1, 2, 4, 8, 16, 32, 64].find((k) => k * barPx >= 30) || 64;      // a number only where 30+ px are free
  bt.forEach((t, i) => {
    if (vpct(t) >= -1 && vpct(t) <= 101) strip.append(h('div', { class: 'barline', style: `left:${vpct(t)}%` }, i % every === 0 ? h('span', { text: i + 1 }) : null));
  });
  ch.segments.forEach((sg) => {
    if (vpct(sg.end) < -1 || vpct(sg.start) > 101) return;
    strip.append(h('div', { class: 'cblock' + (sg.chord === 'N' ? ' none' : ''), title: `${nn(sg.chord)}  ${fmtTime(sg.start)}–${fmtTime(sg.end)}`,
      style: `left:${vpct(sg.start)}%;width:${((sg.end - sg.start) / viewSpan()) * 100}%;background:${chordColor(sg.chord)}` },
    h('span', { text: sg.chord === 'N' ? '' : nn(sg.chord) })));
  });
  strip.append(h('div', { class: 'region' }), h('div', { class: 'playhead' }));
  const a = $('chordMidi');
  if (ch.midi) { a.hidden = false; a.href = `/api/jobs/${S.jobId}/midi/chord_progression.mid`; }
  $('chordNote').textContent = 'Pause, then click a chord to hear it. Blocks follow the beat grid; bar numbers on top.';
  reveal('tileChord');
  updateRegions(); updateChordLive(pos());
}
function chordAt(t) {
  const segs = S.report && S.report.chords && S.report.chords.segments; if (!segs) return null;
  for (let i = 0; i < segs.length; i++) if (t >= segs[i].start && t < segs[i].end) return i;
  return segs.length ? segs.length - 1 : null;
}
function updateChordLive(t) {
  const i = chordAt(t);
  if (i === S.lastChord) return;
  const dir = i != null && S.lastChord != null && i < S.lastChord ? -1 : 1;
  S.lastChord = i;
  const segs = S.report && S.report.chords && S.report.chords.segments;
  if (i == null || !segs) { subtleSet($('chordBig'), '—'); $('chordNext').textContent = ''; return; }
  const sg = segs[i], nx = segs[i + 1];
  const big = $('chordBig'); subtleSet(big, sg.chord === 'N' ? '—' : nn(sg.chord), dir);
  big.style.color = sg.chord === 'N' ? '' : chordColor(sg.chord).replace(/ \d+%\)$/, document.documentElement.getAttribute('data-theme') === 'light' ? ' 30%)' : ' 68%)');
  $('chordNext').textContent = nx ? 'next: ' + (nx.chord === 'N' ? '—' : nn(nx.chord)) : 'last chord';
}

/* ---------------------------------------------------------------- hear a chord (only while paused; its own output, never in the mix or exports) */
const CHORD_SOUNDS = ['piano', 'pad', 'pluck'];
S.chordSound = (() => { try { const v = localStorage.getItem('stemlab.chordsound'); return CHORD_SOUNDS.includes(v) ? v : 'piano'; } catch (e) { return 'piano'; } })();
S.chordVol = (() => { try { const v = parseFloat(localStorage.getItem('stemlab.chordvol')); return v >= 0 && v <= 1 ? v : 0.6; } catch (e) { return 0.6; } })();
function chordPcs(seg) {                                  // pitch classes, root first, then upwards
  const root = nn_root(seg.chord), third = /^[A-G]#?m(?!aj)/.test(seg.chord) ? 3 : 4;
  const pcs = seg.pcs && seg.pcs.length ? seg.pcs : [root, root + third, root + 7].map((p) => p % 12);
  return [...new Set([root, ...pcs])].sort((a, b) => (a - root + 12) % 12 - (b - root + 12) % 12);
}
function chordContext() {
  let ctx = S.ctx && S.ctx.state !== 'closed' ? S.ctx : S.chordCtx;
  if (!ctx) ctx = S.chordCtx = new (window.AudioContext || window.webkitAudioContext)();
  ctx.resume();
  return ctx;
}
function stopChord() {
  const c = S.chordNow; S.chordNow = null;
  if (!c || c.ctx.state === 'closed') return;
  const t = c.ctx.currentTime, g = c.out.gain;
  g.cancelScheduledValues(t); g.setValueAtTime(g.value, t); g.linearRampToValueAtTime(0, t + 0.03);
  c.oscs.forEach((o) => { try { o.stop(t + 0.035); } catch (e) { /* already stopped */ } });
}
function playNote(c, midi, sound) {
  const ctx = c.ctx, t = ctx.currentTime + 0.01, f = 440 * Math.pow(2, (midi - 69) / 12), peak = 0.18;
  const env = ctx.createGain(); env.gain.setValueAtTime(0, t);
  let into = env, end;
  const osc = (type, cents, level) => {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = type; o.frequency.value = f; o.detune.value = cents; g.gain.value = level;
    o.connect(g); g.connect(into); c.oscs.push(o);
    return o;
  };
  const filter = () => { const lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.connect(env); into = lp; return lp; };
  let oscs;
  if (sound === 'pad') {
    filter().frequency.value = 1400;
    oscs = [osc('sawtooth', -7, 0.5), osc('sawtooth', 7, 0.5)];
    env.gain.linearRampToValueAtTime(peak, t + 0.25); env.gain.setValueAtTime(peak, t + 1.85); env.gain.linearRampToValueAtTime(0, t + 2.45);
    end = t + 2.5;
  } else if (sound === 'pluck') {
    const lp = filter();
    lp.frequency.setValueAtTime(3000, t); lp.frequency.exponentialRampToValueAtTime(400, t + 0.35);
    oscs = [osc('sawtooth', 0, 1)];
    env.gain.linearRampToValueAtTime(peak, t + 0.005); env.gain.exponentialRampToValueAtTime(0.001, t + 0.5);
    end = t + 0.55;
  } else {
    oscs = [osc('sine', -3, 0.7), osc('triangle', 3, 0.3)];
    env.gain.linearRampToValueAtTime(peak, t + 0.005); env.gain.exponentialRampToValueAtTime(0.001, t + 1.8);
    end = t + 1.85;
  }
  env.connect(c.out);
  oscs.forEach((o) => { o.start(t); o.stop(end); });
}
function auditionChord(seg) {
  if (S.playing || !seg || seg.chord === 'N') return;
  const ctx = chordContext(), pcs = chordPcs(seg), root = pcs[0];
  const voicing = [48 + root];
  pcs.slice(1).forEach((p) => { const prev = voicing[voicing.length - 1]; voicing.push(prev + (p - prev % 12 + 12) % 12); });
  const notes = S.chordSound === 'pluck' ? voicing : [36 + root, ...voicing];          // piano and pad get a soft bass root
  stopChord();
  const out = ctx.createGain(); out.gain.value = S.chordVol; out.connect(ctx.destination);
  const c = S.chordNow = { ctx, out, oscs: [] };
  notes.forEach((m) => playNote(c, m, S.chordSound));
  S.chordPlays = (S.chordPlays || 0) + 1;
  S.chordVoicing = notes;
  S.lastAudition = seg;
  showChordKeys(seg, voicing);
}
function hslHex(h, s, l) {
  const a = s * Math.min(l, 1 - l);
  const f = (n) => { const k = (n + h / 30) % 12; return Math.round(255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))).toString(16).padStart(2, '0'); };
  return '#' + f(0) + f(8) + f(4);
}
function showChordKeys(seg, voicing) {
  const shown = voicing.filter((m) => m >= 48 && m <= 71), weights = {};
  shown.forEach((m) => { weights[m] = 1; });
  const box = $('scalePiano'); box.textContent = '';
  Piano.create(box, { from: 48, to: 71, mode: 'exact', midiWeights: weights, color: hslHex((nn_root(seg.chord) * 30 + 200) % 360, 0.55, 0.6), labels: 'used', height: 64, showScale: false, live: shown });
  const lbl = $('chordKeysLbl'); lbl.textContent = '';
  lbl.append('Chord ', h('b', { text: nn(seg.chord) }), ' · ' + chordPcs(seg).map((p) => nn(KEY_TONICS[p])).join(' '));
  lbl.hidden = false;
}
function drawScalePiano() {                               // the normal scale keyboard (also puts it back after a chord)
  $('chordKeysLbl').hidden = true;
  const box = $('scalePiano'); box.textContent = '';
  const rep = S.report, k = rep && rep.key; if (!k) return;
  const sc = rep.scale, spcs = sc ? sc.pcs : (k.scale_pcs || []);
  const pw = {}; spcs.forEach((p, i) => { pw[p] = i === 0 ? 1 : 0.6; });
  Piano.create(box, { from: 48, to: 71, mode: 'pc', pcWeights: pw, color: keyColor('melody'), labels: 'used', height: 64, showScale: false });
}
function clearChord() {
  stopChord(); S.lastAudition = null;
  if (!$('chordKeysLbl').hidden) drawScalePiano();
}
makeSeg($('chordSoundSeg'), [['piano', 'Piano'], ['pad', 'Pad'], ['pluck', 'Pluck']], S.chordSound, (v) => {
  S.chordSound = v;
  try { localStorage.setItem('stemlab.chordsound', v); } catch (e) { /* ignore */ }
  if (!$('chordKeysLbl').hidden) auditionChord(S.lastAudition);       // hear the shown chord in the new sound
});
$('chordVol').value = S.chordVol;
$('chordVol').addEventListener('input', (e) => {
  S.chordVol = +e.target.value;
  if (S.chordNow) S.chordNow.out.gain.value = S.chordVol;
  try { localStorage.setItem('stemlab.chordvol', String(S.chordVol)); } catch (e2) { /* ignore */ }
});

/* ---------------------------------------------------------------- stem rows */
const CHEVRON = () => h('span', { class: 't-acc-chevron', 'aria-hidden': 'true' }, (() => {
  const d = document.createElement('span'); d.innerHTML = '<svg viewBox="0 0 16 16"><path d="M4 6.5L8 10.5L12 6.5"/></svg>'; return d.firstChild;
})());
function makeAcc(content) {     // accordion (21): grid-template-rows 0fr -> 1fr
  const acc = h('div', { class: 't-acc', 'data-open': 'false' }, h('div', { class: 't-acc-panel' }, h('div', { class: 't-acc-panel-inner' }, content)));
  return acc;
}
function accButton(label, acc, onopen) {
  const btn = h('button', { class: 'btn sm acc-btn', type: 'button', 'aria-expanded': 'false' }, label, CHEVRON());
  btn.addEventListener('click', () => {
    const open = acc.dataset.open !== 'true';
    acc.dataset.open = String(open); btn.classList.toggle('acc-open', open); btn.setAttribute('aria-expanded', String(open));
    if (open && onopen) onopen();
    setTimeout(drawAllWaves, 280);
  });
  return btn;
}
function dragName(index, label, track) { return `${String(index).padStart(2, '0')} ${label} - ${track}`.replace(/[\\/:*?"<>|]/g, '_') + '.wav'; }
function dragHandle(url, fname, tip) {
  const el = h('span', { class: 'draghandle', draggable: 'true', title: tip, 'aria-label': 'Drag ' + fname + ' out as a WAV file', text: '⠿' });
  el.addEventListener('dragstart', (e) => {
    e.dataTransfer.effectAllowed = 'copy';
    e.dataTransfer.setData('DownloadURL', `audio/wav:${fname}:${new URL(url, location.href).href}`);   // Chrome / Edge: saves the file where it is dropped
    e.dataTransfer.setData('text/uri-list', new URL(url, location.href).href);
  });
  return el;
}
/* the song's own format: what exports start with and what the download buttons give (jobs made before: WAV) */
function songFormat() {
  const f = (S.info && S.info.audio_format) || { bits: 24, channels: 2 };
  const own = f.container || 'wav', rate = (fmt) => (fmt !== 'mp3' && own !== 'mp3' && f.rate) || 44100;
  const avg = f.kbps || (f.bytes && f.frames ? f.bytes * 8 * f.rate / f.frames / 1000 : 256);
  const kbps = [256, 224, 192, 160, 128, 112, 96, 80, 64, 56, 48, 40].find((r) => r <= avg + 0.1) || 32;       // app/audiofmt.py mp3_kbps
  return { ...f, own, kbps, rate };
}
function downloadButton(sid, what) {
  const f = songFormat(), name = f.own.toUpperCase();
  return h('a', { class: 'btn sm stem-dl', href: `/api/jobs/${S.jobId}/stems/${sid}/download`, download: '', text: name,
    title: `Download this ${what} as ${name}` + (f.own === 'mp3' ? ` (${f.kbps} kbps), like your song` : `, ${f.bits}-bit at ${f.rate(f.own) / 1000} kHz, like your song`) });
}
function renderStems(info) {
  const box = $('stems'); box.textContent = '';
  info.stems.forEach((st) => {
    const quiet = !!(st.quiet || st.empty);
    const ui = S.ui[st.id] = { mute: false, solo: false, vol: 1, mode: 'pc', piano: null, events: [], lastLive: '', peaks: st.peaks, stemId: st.id, label: st.label, seg: null, kids: null, split: false };
    const row = h('div', { class: 'stem panel', 'data-stem': st.id, style: '--c:var(--stem-' + st.id + ')' });
    const canvas = h('canvas');
    const playhead = h('div', { class: 'playhead' });
    const region = h('div', { class: 'region' });
    const wave = h('div', { class: 'wave tl', title: 'Click = seek · drag = set loop region' }, canvas, region, playhead);
    bindTimeline(wave);
    ui.canvas = canvas;

    const { muteB, soloB, vol } = muteSoloVol(st, ui);
    const dl = downloadButton(st.id, 'stem');
    const trackName = ((recentList.find((j) => j.id === S.jobId) || {}).name) || 'track';
    const fname = dragName(st.index, st.label, trackName);
    const handle = dragHandle(`/api/jobs/${S.jobId}/stems/${st.id}.wav`, fname, 'Drag this stem out of the browser into Finder / Explorer / the desktop, or try dropping it onto an Ableton track. It is the full-length original stem (no start offset, no transpose) - use Export for those. Dropping straight into Ableton may not work in every browser.');
    const ctrls = h('div', { class: 'ctrls' }, S.desktop ? null : handle, muteB, soloB, vol, dl);
    ui.ctrls = ctrls;

    const lvl = clamp((st.rms_db + 60) / 60, 0, 1);
    const name = h('div', { class: 'stem-name', 'data-tip': STEM_HELP[st.id] || '' },
      h('span', { class: 'dot' }), h('span', { class: 'nm', text: st.index + '. ' + st.label }),
      quiet ? h('span', { class: 'chip quiet', text: 'quiet', title: 'There is very little of this in the track (under -45 dBFS or 1% of the mix).' }) : null,
      st.sub_heavy ? h('span', { class: 'tagsub', text: 'Sub-heavy · use headphones or enable Sub monitor', title: 'Over 80% of this stem is below 120 Hz — laptop speakers can barely reproduce it.' }) : null);
    const level = h('div', { class: 'level num', 'data-tip': 'Average level of this stem (RMS, dBFS). Closer to 0 = louder.' },
      h('div', { class: 'level-bar' }, h('i', { style: `width:${Math.round(lvl * 100)}%` })), h('span', { text: st.rms_db + ' dBFS' }));

    ui.summary = h('div', { class: 'summary' });
    if (st.id === 'drums') ui.summary.append(h('span', { class: 'sub', text: 'Unpitched · analyzing hits…' }));
    else ui.summary.append(h('span', { class: 'sk-chip' }), h('span', { class: 'sk-chip' }), h('span', { class: 'sk-chip' }));
    ui.body = h('div', { class: 'notes-body' });
    const notesAcc = makeAcc(ui.body);
    const notesBtn = accButton('Notes', notesAcc, () => { if (ui.piano) ui.piano.update({}); });
    ui.notesBtn = notesBtn;
    ctrls.append(notesBtn);

    row.append(h('div', { class: 'stem-head' }, name, level, h('span', { class: 'spacer' }), ctrls), wave, ui.summary, notesAcc);
    if (st.id === 'drums' || st.id === 'vocals') addSplitControls(st, ui, row, ctrls);
    box.append(row);
  });
  requestAnimationFrame(drawAllWaves);
}

function muteSoloVol(st, ui) {
  const muteB = h('button', { class: 'btn sm mute', text: 'M', title: 'Mute', 'aria-label': 'Mute ' + st.label, onclick: (e) => { ui.mute = !ui.mute; muteB.classList.toggle('on', ui.mute); leaveOriginal(); applyGains(); if (e.detail > 0) e.currentTarget.blur(); } });
  const soloB = h('button', { class: 'btn sm solo', text: 'S', title: 'Solo: hear only this track. Click another S to switch; Ctrl+click (Cmd+click on Mac) adds tracks to the solo.', 'aria-label': 'Solo ' + st.label, onclick: (e) => { toggleSolo(st.id, e.ctrlKey || e.metaKey); if (e.detail > 0) e.currentTarget.blur(); } });
  const vol = h('input', { type: 'range', min: 0, max: 1.5, step: 0.01, value: 1, title: 'Volume', 'aria-label': st.label + ' volume', oninput: (e) => { ui.vol = +e.target.value; applyGains(); } });
  return { muteB, soloB, vol };
}

/* Nested parts: drums -> kick / snare / ... (made during separation), vocals -> lead / backing (made on demand).
   Each part is a full row (M / S / volume / WAV / drag). While the parts are shown they REPLACE the parent in playback
   (parent + parts would double); the parent's M / S / volume still act on all of its parts. */
function addSplitControls(st, ui, row, ctrls) {
  const isDrums = st.id === 'drums';
  const kidsOf = () => (S.info.sub_stems || []).filter((x) => x.parent === st.id);
  let kidsBox = null, note = null, prog = null;
  const btn = h('button', { class: 'btn sm split-btn', type: 'button', text: isDrums ? 'Split drums' : 'Split vocals', 'aria-expanded': 'false',
    title: isDrums ? 'Show kick / snare / hats (and toms / cymbals with the DrumSep model) as separate rows' : 'Split into Lead and Backing vocals: an approximate centre / sides split.' });
  ctrls.append(btn);
  ui.splitBtn = btn;
  const cancelB = h('button', { class: 'btn sm', type: 'button', text: 'Cancel', hidden: '', onclick: async () => { cancelB.disabled = true; try { await fetch(`/api/jobs/${S.jobId}/split/${st.id}/cancel`, { method: 'POST' }); } catch (e) { /* ignore */ } } });
  ctrls.append(cancelB);
  const setLabel = () => { btn.textContent = ui.split ? 'Hide parts' : btn.dataset.base; btn.setAttribute('aria-expanded', String(ui.split)); };
  btn.dataset.base = btn.textContent;
  const render = async () => {
    const kids = kidsOf();
    if (!kidsBox) { kidsBox = h('div', { class: 'kids' }); row.append(kidsBox); }
    kidsBox.textContent = '';
    note = h('div', { class: 'sub note-small kids-note' });
    const method = isDrums ? S.info.sub_method : S.info.vocal_split_method;
    note.textContent = isDrums
      ? (method === 'model' ? 'Separated from the drums stem by the DrumSep AI model (kick, snare, toms, and cymbals including the hi-hat). While these rows are shown they play instead of the Drums row above.'
        : 'Split from the drums stem by frequency band (kick < 150 Hz, snare 150 Hz–6.5 kHz, hats/perc above); nothing is removed, the three add up to Drums. While these rows are shown they play instead of the Drums row above.')
      : (method === 'model' ? 'Lead / backing from the karaoke AI model (Mel-Band RoFormer). Lead + Backing = Vocals. While these rows are shown they play instead of the Vocals row above.'
        : 'APPROXIMATE split: lead = what is centred in the stereo image, backing = what is wide (the browser version has no AI karaoke model). Lead + Backing = Vocals. Sources panned centre will blur together.');
    kidsBox.append(note);
    if (isDrums && method !== 'model') kidsBox.append(h('button', { class: 'btn sm', type: 'button', id: 'aiDrumsBtn', text: 'Use the AI drum model (slow)', title: 'DrumSep: kick, snare, toms, cymbals (with the hi-hat). Downloads about 170 MB the first time; you see how long it will take before it starts.', onclick: () => ui.startSplit('model') }));
    ui.kids = kids.map((k) => k.id);
    kids.forEach((sb) => kidsBox.append(buildKidRow(sb, st)));
    requestAnimationFrame(drawAllWaves);
    await loadKids(kids);
  };
  const show = async () => { ui.split = true; setLabel(); await render(); applyGains(); if (S.playing) restartAt(pos()); };
  const hide = () => {
    ui.split = false; setLabel();
    (ui.kids || []).forEach((id) => { if (S.ui[id]) { S.ui[id].solo = false; S.ui[id].mute = false; } });
    if (kidsBox) { kidsBox.remove(); kidsBox = null; }
    (ui.kids || []).forEach((id) => { delete S.ui[id]; delete S.gains[id]; delete S.buffers[id]; });
    ui.kids = null; applyGains(); if (S.playing) restartAt(pos());
  };
  const part = st.id;
  const startSplit = async (method) => {
    btn.disabled = true; cancelB.hidden = false; cancelB.disabled = false;
    prog = h('div', { class: 'sub note-small kids-note', text: 'Starting the split…' }); row.append(prog);
    try {
      let r = await (await fetch(`/api/jobs/${S.jobId}/split/${part}${method ? '?method=' + method : ''}`, { method: 'POST' })).json();
      while (r.status === 'running') {
        prog.textContent = `${r.stage || 'Splitting'} · ${Math.round((r.progress || 0) * 100)}%`;
        await new Promise((res) => setTimeout(res, 900));
        r = await (await fetch(`/api/jobs/${S.jobId}/split/${part}`)).json();
      }
      if (r.status === 'done') {
        const j = await (await fetch(`/api/jobs/${S.jobId}`)).json();
        if (ui.split) hide();                               // replacing band parts with the AI model's parts
        S.info.sub_stems = (j.stems_info && j.stems_info.sub_stems) || r.parts || [];
        S.info[isDrums ? 'sub_method' : 'vocal_split_method'] = r.method;
        (r.warnings || []).forEach((w) => toast(w, 'warn'));
        buildExportList();
        await show();
      } else if (r.status === 'cancelled') toast('Split cancelled', 'info');
      else toast('Split failed: ' + (r.error || r.status), 'err');
    } catch (e) { toast('Split failed: ' + e.message, 'err'); }
    if (prog) { prog.remove(); prog = null; }
    cancelB.hidden = true; btn.disabled = false; setLabel();
  };
  ui.startSplit = startSplit;
  btn.addEventListener('click', () => {
    if (ui.split) hide();
    else if (kidsOf().length) show();
    else startSplit();
  });
  setLabel();
}
function buildKidRow(sb, parent) {
  const pui = S.ui[parent.id];
  const ui = S.ui[sb.id] = { mute: false, solo: false, vol: 1, events: [], peaks: sb.peaks || null, stemId: sb.id, label: sb.label, colorId: parent.id, parent: parent.id, sub: true };
  const canvas = h('canvas'), playhead = h('div', { class: 'playhead' }), region = h('div', { class: 'region' });
  const wave = h('div', { class: 'wave tl small', title: 'Click = seek · drag = set loop region' }, canvas, region, playhead);
  bindTimeline(wave);
  ui.canvas = canvas;
  const { muteB, soloB, vol } = muteSoloVol(sb, ui);
  const url = `/api/jobs/${S.jobId}/stems/${sb.id}.wav`;
  const trackName = ((recentList.find((j) => j.id === S.jobId) || {}).name) || 'track';
  const ctrls = h('div', { class: 'ctrls' }, S.desktop ? null : dragHandle(url, dragName(parent.index, parent.label + ' ' + sb.label, trackName), 'Drag this part out as a WAV file'), muteB, soloB, vol,
    downloadButton(sb.id, 'part'));
  const name = h('div', { class: 'stem-name' }, h('span', { class: 'dot' }), h('span', { class: 'nm', text: sb.label }));
  const level = h('div', { class: 'level num' }, h('div', { class: 'level-bar' }, h('i', { style: `width:${Math.round(clamp((sb.rms_db + 60) / 60, 0, 1) * 100)}%` })), h('span', { text: sb.rms_db + ' dBFS' }));
  return h('div', { class: 'stem kid', 'data-stem': sb.id, style: '--c:var(--stem-' + parent.id + ')' }, h('div', { class: 'stem-head' }, name, level, h('span', { class: 'spacer' }), ctrls), wave);
}
async function loadKids(kids) {
  const jobId = S.jobId;
  await Promise.all(kids.map(async (sb) => {
    try {
      const buf = await decodeStem(jobId, sb);
      if (jobId !== S.jobId || !S.ui[sb.id]) return;
      S.buffers[sb.id] = buf;
      const g = S.ctx.createGain(); g.connect(S.master); S.gains[sb.id] = g;
    } catch (e) { toast('Could not decode ' + sb.label + ': ' + e.message, 'err'); }
  }));
  drawAllWaves();
}

function fillStem(st, force) {
  const ui = S.ui[st.id]; if (!ui) return;
  ui.events = st.events || [];
  ui.summary.textContent = ''; ui.body.textContent = '';
  if (ui.legend) { ui.legend.remove(); ui.legend = null; }
  const summary = ui.summary, body = ui.body;
  if (st.kind === 'drums') {
    const kp = st.kick_pitch;
    summary.append(h('span', { class: 'sub num', text: 'Unpitched · ' + (st.hits || 0) + ' hits · ' + (st.density || 0) + ' hits/s' +
      (kp ? ' · kick tuned ≈ ' + nn(kp.note) + ' (' + kp.hz + ' Hz)' : ' · kick tuning not measurable') }));
    body.style.gridTemplateColumns = '1fr';
    body.append(h('div', { class: 'kv', text: 'Drums are unpitched, so there is no piano view. The kick tuning is read from the tonal tail of the kick (100–250 ms after the hit) to help match an 808/sub bass. The Quick engine drops that tail, so it usually cannot be measured there; the AI engine keeps it.' }));
    return;
  }
  if (st.quiet || st.empty) { summary.append(h('span', { class: 'sub', text: 'Quiet in this track — no notes detected.' })); return; }
  const used = st.used_notes || [];
  if (!used.length) summary.append(h('span', { class: 'sub', text: 'No clear pitched notes detected.' }));
  else {
    summary.append(h('span', { class: 'sub', text: 'Notes' }));
    const lg = h('div', { class: 'help-legend', id: 'lg_' + st.id, hidden: '' });
    LEGEND_LINES.forEach((t) => lg.append(h('div', { text: t })));
    summary.after(lg); ui.legend = lg;
    summary.append(helpButton(lg, 'What the note chips and bars mean'));
  }
  used.forEach((u) => {
    const inKey = st.in_key && st.in_key[u.note];
    summary.append(h('span', { class: 'notechip ' + (inKey ? 'in' : 'out'), title: (inKey ? 'in key' : 'outside key') + ' · weight ' + u.weight },
      nn(u.note), h('i', {}, h('em', { style: 'width:' + Math.round(u.weight * 100) + '%' }))));
  });
  const left = h('div', { class: 'notes-left' });
  if (st.stem_key) left.append(h('div', { class: 'kv' }, 'Best key for this stem alone: ', h('b', { text: fmtKey(st.stem_key.name, st.stem_key.camelot) }), ' (' + st.stem_key.camelot + ', ' + Math.round(st.stem_key.confidence * 100) + '% confidence)'));
  if (st.note_caveat) left.append(h('div', { class: 'kv', text: st.note_caveat }));
  left.append(h('div', { class: 'kv' }, 'Exact notes: ', h('b', { class: 'num', text: (st.notes || []).map((n) => nn(n.note)).join(' ') || '—' })));
  if (st.midi && !ui.ctrls.querySelector('.midi-dl')) {
    ui.ctrls.insertBefore(h('a', { class: 'btn sm midi-dl', href: `/api/jobs/${S.jobId}/midi/${st.id}.mid`, download: '', text: 'MIDI', title: 'Download the detected notes as a MIDI file' }), ui.notesBtn);
  }
  const right = h('div', { class: 'notes-right' });
  const pianoBox = h('div');
  const segEl = h('div', { 'aria-label': 'Piano view' });
  ui.outside = h('span', { class: 'sub' });
  right.append(h('div', { class: 'pianobar' }, segEl, h('button', { class: 'btn sm', text: '⤢ Enlarge', onclick: () => openOverlay(st.id) }), ui.outside), pianoBox);
  body.append(left, right);
  ui.seg = makeSeg(segEl, [['pc', 'Pitch classes', 'Same note in any octave lights the same key'], ['exact', 'Exact octaves', 'Show the exact octave of each note']], ui.mode, (v) => { ui.mode = v; configurePiano(st, ui); });
  segEl.classList.add('small');
  ui.pianoBox = pianoBox;
  ui.piano = Piano.create(pianoBox, pianoOptions(st, ui, false));
  ui.outside.textContent = ui.rangeOutside ? `+${ui.rangeOutside} note(s) outside this view — Enlarge to see all` : '';
}

const LEGEND_LINES = [
  'Note chips: the notes this stem plays.',
  'Bar in each chip: how much the note is used — longer = played more often or for longer.',
  "Green = in the track's key · Amber = outside the key.",
  'Piano: used notes are solid colour; the small bar on a key = how much it is used (long = a lot). Amber corner = outside the key. During playback a yellow ring marks the notes sounding now.',
  'Use it to replicate the part on your own synth, or download the MIDI.',
];
/* small "?" button that toggles an inline help panel; aria-expanded, Esc closes */
function helpButton(panel, label) {
  const b = h('button', { class: 'help-btn', type: 'button', text: '?', 'aria-label': label, 'aria-expanded': 'false', 'aria-controls': panel.id });
  const set = (open) => { panel.hidden = !open; b.setAttribute('aria-expanded', String(open)); };
  b.addEventListener('click', () => set(panel.hidden));
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || panel.hidden) return;
    if (!panel.isConnected) return;
    set(false); if (panel.contains(document.activeElement) || document.activeElement === b) b.focus();
  });
  return b;
}

function pianoOptions(st, ui, big, rangeMode) {
  const pcw = {}; (st.used_notes || []).forEach((u) => { pcw[u.pc] = u.weight; });
  const mw = {}; (st.notes || []).forEach((n) => { mw[n.midi] = n.weight; });
  const midis = (st.notes || []).map((n) => n.midi);
  // mini pianos: used range padded to whole octaves, at most 3; enlarged overlay: whole used range (or all 88 keys)
  let r = big ? Piano.rangeFor(midis, 3, 0, mw) : (ui.mode === 'pc' ? Piano.rangeFor(midis, 2, 2, mw) : Piano.rangeFor(midis, 2, 3, mw));
  if (!big && ui.mode === 'pc') r.outside = 0;
  if (big && rangeMode === '88') r = { from: 21, to: 108, outside: 0 };
  if (big && rangeMode !== '88' && S.ovShift) {
    const d = clamp(S.ovShift * 12, -r.from, 127 - r.to);
    r = { from: r.from + d, to: r.to + d, outside: 0 };
  }
  if (!big) ui.rangeOutside = r.outside;
  const outPcs = (st.used_notes || []).filter((u) => st.in_key && st.in_key[u.note] === false).map((u) => u.pc);
  return { from: r.from, to: r.to, mode: ui.mode, outPcs, pcWeights: pcw, midiWeights: mw, color: keyColor(st.id),
    labels: 'used', height: big ? 150 : 64, live: [] };
}
function configurePiano(st, ui) {
  ui.piano.update(pianoOptions(st, ui, false));
  ui.lastLive = '';
  if (S.overlayStem === st.id) setOverlayPiano();
}

/* ---------------------------------------------------------------- overlay (enlarged piano, modal) */
function stemById(id) { return S.report.stems.find((s) => s.id === id); }
let ovModeSeg = null, ovRangeSeg = null;
function openOverlay(id) {
  S.overlayStem = id; S.ovShift = 0;
  const ui = S.ui[id];
  ovModeSeg = makeSeg($('ovModeSeg'), [['pc', 'Pitch classes'], ['exact', 'Exact octaves']], ui.mode, (v) => { ui.mode = v; if (ui.seg) ui.seg.set(v, false); configurePiano(stemById(id), ui); });
  ovRangeSeg = makeSeg($('ovRangeSeg'), [['auto', 'Used range'], ['88', 'Full 88 keys']], 'auto', () => { S.ovShift = 0; setOverlayPiano(); });
  setOverlayPiano();
  openModal('overlay');
}
function setOverlayPiano() {
  const st = stemById(S.overlayStem), ui = S.ui[S.overlayStem];
  $('ovTitle').textContent = st.label + ' — notes: ' + ((st.used_notes || []).map((u) => nn(u.note)).join(', ') || 'none');
  $('ovInfo').textContent = 'Only used keys are coloured (longer bar on the key = used more; amber corner = outside the key). Yellow ring = sounding right now at the playhead.' + (S.ovShift ? ` View shifted ${S.ovShift > 0 ? '+' : ''}${S.ovShift} octave(s).` : '');
  const opts = pianoOptions(st, ui, true, ovRangeSeg ? ovRangeSeg.value : 'auto');
  opts.labels = 'all';
  $('ovPiano').textContent = '';
  S.overlayPiano = Piano.create($('ovPiano'), opts);
  ui.lastLive = '';
}
function closeOverlay() { closeModal('overlay'); S.overlayStem = null; S.overlayPiano = null; setTimeout(() => { if (!S.overlayStem) $('ovPiano').textContent = ''; }, 200); }
$('ovClose').addEventListener('click', closeOverlay);
$('overlay').addEventListener('click', (e) => { if (e.target.id === 'overlay') closeOverlay(); });
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    const m = topModal();
    if (m === 'confirmDlg' && S.cfCancel) S.cfCancel();
    else if (m === 'overlay') closeOverlay();
    else if (m === 'exportDlg') closeExport();
  } else if (modalOpen('overlay') && (e.key === 'ArrowLeft' || e.key === 'ArrowRight') && !['INPUT', 'SELECT'].includes(document.activeElement.tagName)) {
    e.preventDefault(); S.ovShift = clamp(S.ovShift + (e.key === 'ArrowRight' ? 1 : -1), -6, 6); setOverlayPiano();
  }
});

/* ---------------------------------------------------------------- waveforms */
/* zoom: one shared view {z, start} for every waveform row, the ruler and the chord strip. Waveforms are drawn from the decoded
   audio through a min/max pyramid (block = 128 samples), so they stay sharp at any zoom. */
const MAXZ = 64, PYR = 128;
function viewSpan() { return (S.duration || 1) / S.view.z; }
function vpct(t) { return ((t - S.view.start) / viewSpan()) * 100; }
function pyramid(buf) {
  if (buf._pyr) return buf._pyr;
  const n = buf.length, nb = Math.ceil(n / PYR), mn = new Float32Array(nb), mx = new Float32Array(nb);
  const chs = []; for (let c = 0; c < buf.numberOfChannels; c++) chs.push(buf.getChannelData(c));
  let glob = 0.001;
  for (let b = 0; b < nb; b++) {
    let lo = 0, hi = 0; const e = Math.min(n, (b + 1) * PYR);
    for (const d of chs) for (let i = b * PYR; i < e; i++) { const v = d[i]; if (v < lo) lo = v; else if (v > hi) hi = v; }
    mn[b] = lo; mx[b] = hi; glob = Math.max(glob, -lo, hi);
  }
  return (buf._pyr = { mn, mx, glob, chs });
}
function waveBuffer(ui) { return ui.isOrig ? S.origBuf : S.buffers[ui.stemId]; }
function drawWave(ui) {
  const c = ui.canvas, dpr = window.devicePixelRatio || 1;
  if (!c) return;
  const w = Math.round(c.clientWidth * dpr), hgt = Math.round(c.clientHeight * dpr);
  if (!w) return;
  c.width = w; c.height = hgt;
  const g = c.getContext('2d'); g.clearRect(0, 0, w, hgt);
  const dur = S.duration || 1, t0 = ui.noZoom ? 0 : S.view.start, span = ui.noZoom ? dur : viewSpan();
  g.fillStyle = stemColor(ui.isOrig ? 'original' : (ui.colorId || ui.stemId));
  const mid = hgt / 2, amp = mid - 2, buf = ui.noZoom ? null : waveBuffer(ui);
  if (buf) {
    const P = pyramid(buf), sr = buf.sampleRate, spp = (span * sr) / w, norm = 1 / P.glob;
    for (let x = 0; x < w; x++) {
      const i0 = Math.max(0, Math.floor((t0 * sr) + x * spp)), i1 = Math.min(buf.length, Math.max(i0 + 1, Math.floor((t0 * sr) + (x + 1) * spp)));
      if (i0 >= buf.length) break;
      let lo = 0, hi = 0;
      if (spp >= PYR * 2) { for (let b = Math.floor(i0 / PYR); b <= Math.floor((i1 - 1) / PYR); b++) { if (P.mn[b] < lo) lo = P.mn[b]; if (P.mx[b] > hi) hi = P.mx[b]; } }
      else for (const d of P.chs) for (let i = i0; i < i1; i++) { const v = d[i]; if (v < lo) lo = v; else if (v > hi) hi = v; }
      const y1 = mid - hi * norm * amp, y2 = mid - lo * norm * amp;
      g.fillRect(x, y1, 1, Math.max(1, y2 - y1));
    }
  } else if (ui.peaks && ui.peaks.length) {                      // before the audio has loaded: the stored coarse peaks
    const peaks = ui.peaks, n = peaks.length;
    let mx = 0.001; peaks.forEach((p) => { mx = Math.max(mx, Math.abs(p[0]), Math.abs(p[1])); });
    for (let x = 0; x < w; x++) {
      const t = t0 + (x / w) * span; if (t > dur) break;
      const p = peaks[Math.min(n - 1, Math.max(0, Math.floor((t / dur) * n)))];
      const y1 = mid - (p[1] / mx) * amp, y2 = mid - (p[0] / mx) * amp;
      g.fillRect(x, y1, 1, Math.max(1, y2 - y1));
    }
  }
  if (!ui.noZoom && S.view.z > 1.5) {                          // bar lines when zoomed in
    g.fillStyle = 'rgba(255,255,255,.14)';
    barTimes().forEach((t) => { if (t >= t0 && t <= t0 + span) g.fillRect(Math.round(((t - t0) / span) * w), 0, Math.max(1, Math.round(dpr)), hgt); });
  }
}
function drawAllWaves() { Object.values(S.ui).forEach(drawWave); drawRuler(); }
/* ruler: bar numbers (or seconds before the grid is known), thinned out so labels stay readable */
function drawRuler() {
  const c = $('rulerCanvas'); if (!c) return;
  const dpr = window.devicePixelRatio || 1, w = Math.round(c.clientWidth * dpr), hgt = Math.round(c.clientHeight * dpr);
  if (!w) return;
  c.width = w; c.height = hgt;
  const g = c.getContext('2d'); g.clearRect(0, 0, w, hgt);
  const t0 = S.view.start, span = viewSpan(), muted = cssVar('--text-2') || '#999', line = cssVar('--line-strong') || '#555';
  g.font = `${Math.round(11 * dpr)}px system-ui, sans-serif`; g.textBaseline = 'top'; g.fillStyle = muted;
  const px = (t) => Math.round(((t - t0) / span) * w);
  const bars = barTimes();
  let items;
  if (bars.length) {
    const every = [1, 2, 4, 8, 16, 32, 64].find((k) => (k * (bars[1] - bars[0]) / span) * w >= 54 * dpr) || 64;
    items = bars.map((t, i) => [t, i + 1, i % every === 0]);
  } else {
    const step = [1, 2, 5, 10, 15, 30, 60, 120].find((k) => (k / span) * w >= 64 * dpr) || 120;
    items = []; for (let t = 0; t <= S.duration; t += step) items.push([t, fmtTime(t), true]);
  }
  const gr = grid();
  if (gr && ((gr.period / span) * w) >= 14 * dpr) {                  // beat ticks once there is room
    g.fillStyle = line;
    for (let k = Math.max(0, Math.floor((t0 - gr.t0) / gr.period)); gr.t0 + k * gr.period <= t0 + span; k++) { const tt = gr.t0 + k * gr.period; if (tt >= t0) g.fillRect(px(tt), Math.round(17 * dpr), Math.max(1, Math.round(dpr)), hgt); }
  }
  items.forEach(([t, label, show]) => {
    if (t < t0 - 0.001 || t > t0 + span) return;
    g.fillStyle = line; g.fillRect(px(t), show ? Math.round(10 * dpr) : Math.round(15 * dpr), Math.max(1, Math.round(dpr)), hgt);
    if (show) { g.fillStyle = muted; g.fillText(String(label), px(t) + 3 * dpr, 0); }
  });
}
let viewQueued = false;
function applyView() {
  if (viewQueued) return;
  viewQueued = true;
  requestAnimationFrame(() => {
    viewQueued = false;
    const v = S.view, dur = S.duration || 1;
    v.z = clamp(v.z, 1, MAXZ); v.start = clamp(v.start, 0, Math.max(0, dur - dur / v.z));
    drawAllWaves(); updateRegions(); updatePlayheads(pos());
    if (S.report && S.report.chords) renderChords();
    $('zoomVal').textContent = (v.z < 10 ? Math.round(v.z * 10) / 10 : Math.round(v.z)) + '×';
    const sc = $('zoomScroll'); sc.hidden = v.z <= 1.001;
    sc.value = String(Math.round((v.start / Math.max(0.001, dur - dur / v.z)) * 1000));
    $('zoomOut').disabled = v.z <= 1.001; $('zoomIn').disabled = v.z >= MAXZ;
  });
}
function zoomTo(z, anchorT, frac) {              // keep the time `anchorT` at horizontal fraction `frac` of the view
  const v = S.view, nz = clamp(z, 1, MAXZ);
  v.z = nz; v.start = anchorT - frac * viewSpan();
  applyView();
}
function zoomBy(f) {
  const t = pos(), inView = t >= S.view.start && t <= S.view.start + viewSpan();
  const frac = inView ? (t - S.view.start) / viewSpan() : 0.5, at = inView ? t : S.view.start + viewSpan() / 2;
  zoomTo(S.view.z * f, at, frac);
}
$('zoomIn').addEventListener('click', () => zoomBy(2));
$('zoomOut').addEventListener('click', () => zoomBy(0.5));
$('zoomFit').addEventListener('click', () => { S.view = { z: 1, start: 0 }; applyView(); });
$('zoomScroll').addEventListener('input', (e) => { S.view.start = (+e.target.value / 1000) * Math.max(0, S.duration - S.duration / S.view.z); applyView(); });
document.addEventListener('wheel', (e) => {
  const el = e.target.closest && e.target.closest('.wave:not(.small), .chord-strip, .ruler');
  if (!el || !S.duration) return;
  if (e.ctrlKey || e.metaKey) {                         // pinch / Ctrl|⌘ + wheel = zoom around the pointer
    e.preventDefault();
    const r = el.getBoundingClientRect(), frac = clamp((e.clientX - r.left) / r.width, 0, 1);
    zoomTo(S.view.z * Math.exp(-e.deltaY * 0.004), S.view.start + frac * viewSpan(), frac);
  } else if (S.view.z > 1 && (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY))) {   // Shift + wheel / sideways swipe = pan
    e.preventDefault();
    S.view.start += ((e.deltaX || e.deltaY) / 600) * viewSpan(); applyView();
  }
}, { passive: false });
window.addEventListener('resize', () => requestAnimationFrame(drawAllWaves));
/* ---------------------------------------------------------------- loop region (drag on any waveform / chord strip) */
function snapBars(t, mode) {
  const bars = barTimes(); if (!bars.length) return t;
  let best = bars[0];
  bars.forEach((b) => { if (Math.abs(b - t) < Math.abs(best - t)) best = b; });
  return best;
}
function setLoop(a, b) {
  if (b < a) [a, b] = [b, a];
  if (S.snap && barTimes().length) {
    a = snapBars(a); b = snapBars(b);
    if (b - a < 0.1) { const g = grid(); b = a + g.period * (g.beats_per_bar || 4); }
  }
  a = clamp(a, 0, S.duration); b = clamp(b, 0, S.duration);
  if (b - a < 0.15) return false;
  S.loop = { a, b, on: true };
  updateLoopUi();
  return true;
}
function updateLoopUi() {
  const L = S.loop, has = L.a != null;
  $('loopBtn').disabled = !has; $('loopBtn').classList.toggle('on', has && L.on);
  $('loopClear').hidden = !has;
  $('loopText').hidden = !has;
  if (has) $('loopText').textContent = `A ${fmtTime(L.a)} – B ${fmtTime(L.b)}`;
  $('metroBtn').disabled = !grid();
  updateRegions();
  if (S.playing) restartAt(pos());
  metroStart();
}
function updateRegions() {
  const L = S.loop, has = L.a != null && S.duration;
  document.querySelectorAll('.region').forEach((r) => {
    r.style.display = has ? 'block' : 'none';
    if (has) { r.style.left = vpct(L.a) + '%'; r.style.width = ((L.b - L.a) / viewSpan()) * 100 + '%'; r.classList.toggle('off', !L.on); }
  });
}
$('loopBtn').addEventListener('click', () => { S.loop.on = !S.loop.on; updateLoopUi(); });
$('loopClear').addEventListener('click', () => { S.loop = { a: null, b: null, on: false }; updateLoopUi(); });

function bindTimeline(el, onClick) {
  if (el.dataset.bound) return;                           // the chord strip stays in the page from song to song
  el.dataset.bound = '1';
  el.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || !S.duration) return;
    const r = el.getBoundingClientRect(), x0 = e.clientX;
    const tAt = (x) => S.view.start + clamp((x - r.left) / r.width, 0, 1) * viewSpan();
    let dragging = false;
    el.setPointerCapture(e.pointerId);
    const draft = (ev) => {
      const a = Math.min(tAt(x0), tAt(ev.clientX)), b = Math.max(tAt(x0), tAt(ev.clientX));
      document.querySelectorAll('.region').forEach((rg) => { rg.style.display = 'block'; rg.classList.remove('off'); rg.style.left = vpct(a) + '%'; rg.style.width = ((b - a) / viewSpan()) * 100 + '%'; });
    };
    const move = (ev) => { if (!dragging && Math.abs(ev.clientX - x0) > 5) dragging = true; if (dragging) draft(ev); };
    const up = (ev) => {
      el.removeEventListener('pointermove', move); el.removeEventListener('pointerup', up); el.removeEventListener('pointercancel', up);
      if (!dragging) {
        seek(tAt(ev.clientX));
        if (onClick && ev.type === 'pointerup') onClick(tAt(ev.clientX));
      }
      else if (!setLoop(tAt(x0), tAt(ev.clientX))) updateRegions();
    };
    el.addEventListener('pointermove', move); el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
  });
}


/* toggle switches (27) */
function setSwitch(btn, on) { btn.dataset.on = String(on); btn.setAttribute('aria-checked', String(on)); }
$('snapBtn').addEventListener('click', () => { S.snap = !S.snap; setSwitch($('snapBtn'), S.snap); });
setSwitch($('snapBtn'), true); setSwitch($('metroBtn'), false);
/* ---------------------------------------------------------------- Sub monitor (playback only, never exported) */
const SUB_STEMS = ['bass', 'midbass'];
function softCurve(k) {
  const n = 2048, c = new Float32Array(n);
  for (let i = 0; i < n; i++) { const x = (i / (n - 1)) * 2 - 1; c[i] = Math.tanh(k * x) / Math.tanh(k); }
  return c;
}
function buildSubMonitor() {
  // bass/midbass gain -> bandpass(<150Hz) -> soft saturation -> highpass(~200Hz) -> wet gain -> master
  const ctx = S.ctx, bus = ctx.createGain(), lp = ctx.createBiquadFilter(), sh = ctx.createWaveShaper();
  const hp = ctx.createBiquadFilter(), wet = ctx.createGain();
  lp.type = 'lowpass'; lp.frequency.value = 150; lp.Q.value = 0.7;
  sh.curve = softCurve(4); sh.oversample = '4x';
  hp.type = 'highpass'; hp.frequency.value = 200; hp.Q.value = 0.7;
  wet.gain.value = 0;
  bus.connect(lp); lp.connect(sh); sh.connect(hp); hp.connect(wet); wet.connect(S.master);
  for (const id in S.subTaps) S.subTaps[id].connect(bus);
  S.subMon = { wet };
  applySubMonitor();
}
function applySubMonitor() { if (S.subMon) S.subMon.wet.gain.value = S.subOn ? 0.5 : 0; }
$('subBtn').addEventListener('click', () => {
  S.subOn = !S.subOn; setSwitch($('subBtn'), S.subOn);
  try { localStorage.setItem('stemlab.submonitor', S.subOn ? '1' : '0'); } catch (e) { /* ignore */ }
  applySubMonitor();
});
S.subOn = (() => { try { return localStorage.getItem('stemlab.submonitor') === '1'; } catch (e) { return false; } })();
setSwitch($('subBtn'), S.subOn);
/* ---------------------------------------------------------------- audio engine (Web Audio, synced stems) */
function initCtx() {
  if (S.ctx) { try { S.ctx.close(); } catch (e) { /* ignore */ } }
  S.ctx = new (window.AudioContext || window.webkitAudioContext)();
  S.gains = {}; S.sources = {}; S.buffers = {}; S.subTaps = {}; S.subMon = null;
  S.master = S.ctx.createGain(); S.master.connect(S.ctx.destination);                 // everything audible but the metronome
  S.analyser = S.ctx.createAnalyser();
  S.analyser.fftSize = 8192; S.analyser.smoothingTimeConstant = 0.75; S.analyser.minDecibels = -90; S.analyser.maxDecibels = -10;
  S.master.connect(S.analyser);
  S.metro.gain = S.ctx.createGain(); S.metro.gain.gain.value = +$('metroVol').value; S.metro.gain.connect(S.ctx.destination);
}
function attachOriginal() {
  if (!S.origBuf || !S.ctx || S.ctx.state === 'closed') return;
  const g = S.ctx.createGain(); g.connect(S.master);
  S.gains.original = g; S.buffers.original = S.origBuf;
  if (!S.ui.original) S.ui.original = { isOrig: true, stemId: 'original', mute: false, solo: false, vol: 1, events: [], canvas: document.querySelector('#origRow canvas:not(#rulerCanvas)') };
  applyGains(); requestAnimationFrame(drawAllWaves);
}
/* Playback decodes the stem WAVs themselves (they come from this computer), so what you hear is exactly the file: no MP3
   step. 3 decoded at a time, 2 on 8 GB machines. Quiet stems are decoded last, in the background, after Play is already
   enabled; their row shows the stored peaks until then. */
async function decodeStem(jobId, st) {
  const r = await fetch(`/api/jobs/${jobId}/stems/${st.id}.wav`);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return S.ctx.decodeAudioData(await r.arrayBuffer());
}
async function loadAudio(info) {
  if (S.playing) S.offset = pos();
  S.playing = false; setPlayLabel(false);
  initCtx(); attachOriginal();
  S.loadingStems = true;
  const jobId = S.jobId;
  let n = 0;
  $('playBtn').disabled = true;
  const todo = info.stems.filter((st) => !(st.quiet || st.empty)), late = info.stems.filter((st) => st.quiet || st.empty);   // quiet stems load last
  const t0 = performance.now();
  const one = async (st) => {
    try {
      const buf = await decodeStem(jobId, st);
      if (jobId !== S.jobId) return;
      S.buffers[st.id] = buf;
      const g = S.ctx.createGain(); S.gains[st.id] = g;
      g.connect(S.master);
      if (SUB_STEMS.includes(st.id)) S.subTaps[st.id] = g;
    } catch (e) { $('loadText').textContent = 'Could not decode ' + st.label + ': ' + e.message; toast('Could not decode ' + st.label + ': ' + e.message, 'err'); }
    n++; if (jobId === S.jobId && S.loadingStems) $('loadText').textContent = `Loading audio ${n}/${todo.length}…`;
  };
  $('loadText').textContent = `Loading audio 0/${todo.length}…`;
  const queue = todo.slice();
  await Promise.all((S.lowMem ? [0, 1] : [0, 1, 2]).map(async () => { while (queue.length && jobId === S.jobId) await one(queue.shift()); }));
  if (jobId !== S.jobId) return;
  S.loadMs = Math.round(performance.now() - t0);
  S.loadingStems = false;
  $('loadText').textContent = '';
  $('playBtn').disabled = false;
  buildSubMonitor();
  applyGains();
  drawAllWaves();
  for (const st of late) {                                   // silent stems: still available (mute/solo/waveform), but never in the way
    if (jobId !== S.jobId) return;
    await one(st);
    if (jobId === S.jobId) { $('loadText').textContent = ''; applyGains(); drawAllWaves(); if (S.playing) restartAt(pos()); }   // join the running playback
  }
  S.stemsAllLoaded = true;
}
/* the Original row: the uploaded track, playable as soon as the upload is in (before any separation) */
function renderOrigRow() {
  const box = $('origRow'); box.textContent = '';
  const canvas = h('canvas'), playhead = h('div', { class: 'playhead' }), region = h('div', { class: 'region' });
  const wave = h('div', { class: 'wave tl', title: 'Click = seek · drag = set loop region' }, canvas, region, playhead);
  bindTimeline(wave);
  const ruler = h('div', { class: 'ruler tl', title: 'Bar numbers · click = seek · drag = set loop region' }, h('canvas', { id: 'rulerCanvas' }));
  bindTimeline(ruler);
  const abBtn = h('button', { class: 'btn sm', type: 'button', id: 'abBtn', text: 'Hear original', title: 'Switch between the original track and the stems mix (A)', onclick: () => S.abSeg.set(S.ab === 'orig' ? 'stems' : 'orig', true) });
  const spectrum = buildSpectrum();
  const head = h('div', { class: 'stem-head' }, h('div', { class: 'stem-name', 'data-tip': 'The track you uploaded, unprocessed. Use it to compare the stems mix against the source.' },
    h('span', { class: 'dot' }), h('span', { class: 'nm', text: 'Original mix' })), h('span', { class: 'spacer' }), h('span', { class: 'sub', id: 'abNow' }), spectrum.btn, abBtn);
  box.append(h('div', { class: 'stem panel orig', 'data-stem': 'original', style: '--c:var(--stem-original)' }, head, ruler, wave, spectrum.strip));
  S.ui.original = { isOrig: true, stemId: 'original', mute: false, solo: false, vol: 1, events: [], canvas };
  syncAB();
  requestAnimationFrame(drawAllWaves);
}
function syncAB() {
  const hasStems = Object.keys(S.buffers).some((k) => k !== 'original') || S.stemsRendered;
  const orig = (S.ab === 'orig' && S.hasOrig !== false) || !hasStems;
  const tabO = $('abSeg').querySelector('.seg-tab:nth-of-type(2)');
  if (tabO) { const no = S.hasOrig === false; tabO.disabled = no; tabO.setAttribute('aria-disabled', String(no)); tabO.title = no ? 'Not available for tracks split before v1.1 — split again' : ''; if (no) tabO.setAttribute('data-tip', 'Not available for tracks split before v1.1 — split again'); }
  const el = document.querySelector('#origRow .stem'); if (el) el.classList.toggle('active', orig);
  const now = $('abNow'); if (now) now.textContent = hasStems ? (orig ? 'playing: original' : 'playing: stems mix') : 'stems are still being made — playing the original';
  const b = $('abBtn'); if (b) b.textContent = orig && hasStems ? 'Hear stems mix' : 'Hear original';
  $('abSeg').toggleAttribute('data-off', !hasStems);
  updateSpectrumLabel();
}
async function startOriginal(j) {
  if (S.origFor === j.id) return;
  S.origFor = j.id; S.duration = j.duration;
  $('results').hidden = false; $('emptyState').hidden = true; $('transport').hidden = false;
  $('timeTot').textContent = fmtTime(S.duration);
  renderOrigRow();
  if (!S.ctx || S.ctx.state === 'closed') initCtx();
  $('loadText').textContent = 'Loading the original…';
  try {
    const buf = await (await fetch(`/api/jobs/${j.id}/original.wav`)).arrayBuffer();
    const dec = await S.ctx.decodeAudioData(buf);
    if (S.origFor !== j.id) return;
    S.origBuf = dec;
    attachOriginal();
    if (!S.loadingStems) { $('playBtn').disabled = false; $('loadText').textContent = ''; }
    syncAB();
  } catch (e) { $('loadText').textContent = ''; toast('Could not load the original: ' + e.message, 'err'); }
}
/* Solo is exclusive (like most DAWs); Ctrl/Cmd+click adds to the solo set. Touching M/S leaves the "Original" A/B mode. */
function leaveOriginal() { if (S.ab === 'orig') { S.ab = 'stems'; if (S.abSeg) S.abSeg.set('stems'); } }
function toggleSolo(id, additive) {
  const u = S.ui[id]; if (!u) return;
  const was = u.solo;
  if (!additive) for (const k in S.ui) if (k !== 'original' && S.ui[k].solo) S.ui[k].solo = false;
  u.solo = !was;
  if (u.kids && u.solo) u.kids.forEach((k) => { if (S.ui[k]) S.ui[k].solo = false; });     // a parent solo already covers its parts
  for (const k in S.ui) { const row = document.querySelector(`#stems .stem[data-stem="${k}"] .btn.solo`); if (row) row.classList.toggle('on', !!S.ui[k].solo); }
  leaveOriginal(); applyGains();
}
/* Parts (kick, lead ...) replace their parent while shown; the parent's M / S / volume still act on them. */
function partsActive(u) { return !!(u && u.kids && u.split && u.kids.length && u.kids.every((k) => S.buffers[k])); }
function playsAsPart(u) { return !!(u && u.parent && partsActive(S.ui[u.parent])); }
function effSolo(u) { return !!(u.solo || (playsAsPart(u) && S.ui[u.parent].solo)); }
function applyGains() {
  const list = Object.entries(S.ui).filter(([id]) => id !== 'original');
  const anySolo = list.some(([, u]) => (!u.parent || playsAsPart(u)) && effSolo(u));
  const hasStems = Object.keys(S.gains).some((k) => k !== 'original');
  const orig = (S.ab === 'orig' && S.hasOrig !== false) || !hasStems;
  for (const id in S.gains) {
    if (id === 'original') { S.gains[id].gain.value = orig ? 1 : 0; continue; }
    const u = S.ui[id];
    if (!u) { S.gains[id].gain.value = 0; continue; }
    const part = playsAsPart(u), par = part ? S.ui[u.parent] : null;
    const audible = (u.parent ? part : !partsActive(u));              // hidden parts and a split parent are silent (their parts carry the sound)
    const on = !orig && audible && !u.mute && !(par && par.mute) && (!anySolo || effSolo(u));
    S.gains[id].gain.value = on ? u.vol * (par ? par.vol : 1) : 0;
  }
  syncAB();
}
function wrapPos(u) {
  const L = S.loop;
  if (L.on && L.a != null && u >= L.b) return L.a + ((u - L.a) % (L.b - L.a));
  return u;
}
function pos() { return S.playing && S.ctx ? wrapPos(S.anchorPos + (S.ctx.currentTime - S.anchorCtx) * S.rate) : S.offset; }
function startAt(off) {
  clearChord();                                          // a chord never sounds over the song
  off = Math.max(0, off);                              // pos() is a little early just after a start: start() refuses a negative offset
  stopSources();
  const ids = Object.keys(S.buffers);
  if (!ids.length) return;
  const when = S.ctx.currentTime + 0.05, L = S.loop;
  ids.forEach((id) => {
    const u = S.ui[id];
    if (u && (u.parent ? !playsAsPart(u) : partsActive(u))) return;       // only what is audible is scheduled
    const src = S.ctx.createBufferSource();
    src.buffer = S.buffers[id]; src.playbackRate.value = S.rate;
    if (L.on && L.a != null) { src.loop = true; src.loopStart = L.a; src.loopEnd = L.b; }
    src.connect(S.gains[id]); src.start(when, off);
    S.sources[id] = src;
  });
  S.anchorCtx = when; S.anchorPos = off; S.playing = true;
  setPlayLabel(true);
  metroStart();
}
function restartAt(t) { if (S.playing) startAt(t); }
function stopSources() {
  Object.values(S.sources).forEach((s) => { try { s.stop(); } catch (e) { /* ignore */ } });
  S.sources = {}; metroStop();
}
function setPlayLabel(p) { $('playBtn').querySelector('.ico').textContent = p ? '❚❚' : '▶'; $('playLbl').textContent = p ? 'Pause' : 'Play'; }
async function togglePlay() {
  if (!S.ctx || $('playBtn').disabled) return;
  await S.ctx.resume();
  if (S.playing) { S.offset = pos(); S.playing = false; stopSources(); setPlayLabel(false); }
  else {
    let off = S.offset >= S.duration - 0.05 ? 0 : S.offset;
    const L = S.loop;
    if (L.on && L.a != null && (off < L.a || off >= L.b)) off = L.a;     // a loop is active and the playhead is outside it
    startAt(off);
  }
}
function stopPlayback() {
  S.playing = false; stopSources(); S.offset = S.loop.on && S.loop.a != null ? S.loop.a : 0; setPlayLabel(false);
  updatePlayheads(S.offset);
}
function seek(t) {
  S.offset = clamp(t, 0, Math.max(0, S.duration - 0.05));
  if (S.playing) startAt(S.offset); else updatePlayheads(S.offset);
}
$('playBtn').addEventListener('click', togglePlay);
$('stopBtn').addEventListener('click', stopPlayback);
/* Space = play / pause. It must not re-trigger a button the mouse just clicked (e.g. Solo): buttons are blurred after a
   mouse click, and Space is ignored only for keyboard-focused controls that need it (text/number fields, selects, links,
   buttons reached by keyboard) */
document.addEventListener('click', (e) => {
  const b = e.target.closest && e.target.closest('button');
  if (b && e.detail > 0 && !b.closest('.modal')) b.blur();       // detail > 0: a real mouse click, not Enter/Space on the keyboard
});
function spaceIsMine(el) {
  if (!el || el === document.body) return true;
  const tag = el.tagName;
  if (tag === 'INPUT') return el.type === 'range';
  if (['SELECT', 'TEXTAREA', 'A'].includes(tag)) return false;
  if (tag === 'BUTTON') return !el.matches(':focus-visible');
  return true;
}
function spaceToggle() {
  togglePlay();
}
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !topModal() && S.ctx && spaceIsMine(document.activeElement)) { e.preventDefault(); spaceToggle(); }
});
document.addEventListener('keyup', (e) => {            // a focused control must not "click" on the Space key-up either
  if (e.code === 'Space' && !topModal() && S.ctx && spaceIsMine(document.activeElement)) e.preventDefault();
});

/* speed (playbackRate: pitch follows) */
$('speed').addEventListener('input', (e) => {
  const r = +e.target.value / 100;
  $('speedVal').textContent = e.target.value + '%';
  if (S.playing) { S.anchorPos = pos(); S.anchorCtx = S.ctx.currentTime; Object.values(S.sources).forEach((s) => { s.playbackRate.value = r; }); }
  S.rate = r;
  metroStart();
});
$('speedVal').addEventListener('dblclick', () => { $('speed').value = 100; $('speed').dispatchEvent(new Event('input')); });

/* metronome: click scheduled ahead on the detected beat grid, follows speed and loop */
function beatTime(k) { const g = grid(); return g.t0 + k * g.period; }
function metroStop() { clearInterval(S.metro.timer); S.metro.timer = null; }
function metroStart() {
  metroStop();
  const g = grid();
  if (!S.metro.on || !S.playing || !g || !S.ctx) return;
  const p = pos(), L = S.loop, now = S.ctx.currentTime;
  let k = Math.ceil((p - g.t0) / g.period - 1e-6);
  let T = beatTime(k), ctxT;
  if (L.on && L.a != null && T >= L.b) {                  // next beat lies after the loop end: it is the first one after A
    k = Math.ceil((L.a - g.t0) / g.period - 1e-6);
    ctxT = now + ((L.b - p) + (beatTime(k) - L.a)) / S.rate;
  } else ctxT = now + (T - p) / S.rate;
  S.metro.k = k; S.metro.ctxNext = ctxT;
  S.metro.timer = setInterval(metroTick, 25);
  metroTick();
}
function metroTick() {
  const g = grid(), m = S.metro;
  if (!g || !S.playing) return;
  const bpb = g.beats_per_bar || 4, L = S.loop;
  while (m.ctxNext < S.ctx.currentTime + 0.15) {
    const accent = ((m.k - (g.downbeat || 0)) % bpb + bpb) % bpb === 0;
    if (m.ctxNext >= S.ctx.currentTime - 0.02) click(m.ctxNext, accent);
    const T = beatTime(m.k), T2 = beatTime(m.k + 1);
    if (L.on && L.a != null && T2 >= L.b) {
      m.k = Math.ceil((L.a - g.t0) / g.period - 1e-6);
      m.ctxNext += ((L.b - T) + (beatTime(m.k) - L.a)) / S.rate;
    } else { m.k += 1; m.ctxNext += (T2 - T) / S.rate; }
  }
}
function click(when, accent) {
  const o = S.ctx.createOscillator(), e = S.ctx.createGain();
  o.type = 'sine'; o.frequency.value = accent ? 1500 : 1000;
  e.gain.setValueAtTime(0.0001, when);
  e.gain.exponentialRampToValueAtTime(accent ? 1 : 0.7, when + 0.002);
  e.gain.exponentialRampToValueAtTime(0.0001, when + 0.05);
  o.connect(e); e.connect(S.metro.gain);
  o.start(when); o.stop(when + 0.06);
}
$('metroBtn').addEventListener('click', () => {
  S.metro.on = !S.metro.on; setSwitch($('metroBtn'), S.metro.on);
  if (S.metro.on) metroStart(); else metroStop();
});
$('metroVol').addEventListener('input', (e) => { if (S.metro.gain) S.metro.gain.gain.value = +e.target.value; });

/* ---------------------------------------------------------------- spectrum analyser (Original mix row)
   A side tap on the master bus, so it shows what is heard: solo / mute / volume / A-B are already in the signal.
   The metronome bypasses the bus. */
const SPEC = { bands: 120, fmin: 20, fmax: 20000, floor: -90, ceil: -10, fall: 60, peakFall: 12 };   // dB, dB per second
S.spec = {
  on: (() => { try { return localStorage.getItem('stemlab.spectrum') !== '0'; } catch (e) { return true; } })(),
  canvas: null, data: null, analyser: null, lo: new Float32Array(SPEC.bands), hi: new Float32Array(SPEC.bands),
  level: new Float32Array(SPEC.bands).fill(SPEC.floor), peak: new Float32Array(SPEC.bands).fill(SPEC.floor),
  colors: null, dirty: true, active: false, last: 0,
};
const specResize = window.ResizeObserver ? new ResizeObserver(() => { S.spec.dirty = true; }) : null;
new MutationObserver(() => { S.spec.colors = null; S.spec.dirty = true; }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
function buildSpectrum() {                                   // returns { btn, strip } for renderOrigRow()
  const sp = S.spec, canvas = h('canvas', { role: 'img', 'aria-label': 'Spectrum of what is playing, 20 Hz to 20 kHz' });
  const strip = h('div', { class: 'spectrum', id: 'spectrum' }, canvas, h('span', { class: 'spectrum-label', id: 'spectrumLabel' }));
  const btn = h('button', { class: 'btn sm', type: 'button', id: 'spectrumBtn', text: 'Spectrum', title: 'Show or hide the spectrum analyser', onclick: () => {
    sp.on = !sp.on;
    try { localStorage.setItem('stemlab.spectrum', sp.on ? '1' : '0'); } catch (e) { /* ignore */ }
    show();
  } });
  const show = () => {
    strip.hidden = !sp.on; btn.classList.toggle('on', sp.on); btn.setAttribute('aria-pressed', String(sp.on));
    sp.level.fill(SPEC.floor); sp.peak.fill(SPEC.floor); sp.active = false; sp.dirty = true;
  };
  sp.canvas = canvas;
  if (specResize) { specResize.disconnect(); specResize.observe(canvas); }
  show();
  return { btn, strip };
}
function updateSpectrumLabel() {
  const el = $('spectrumLabel'); if (!el) return;
  const hasStems = Object.keys(S.gains || {}).some((k) => k !== 'original');
  let text = 'Original';
  if (hasStems && !(S.ab === 'orig' && S.hasOrig !== false)) {
    const solo = Object.values(S.ui).filter((u) => !u.isOrig && u.solo && (!u.parent || playsAsPart(u))).map((u) => u.label);
    text = solo.length ? 'Solo: ' + solo.join(' + ') : 'Stems mix';
  }
  el.textContent = text;
}
function specBands(an) {                                      // FFT bin range of each log-spaced band
  const sp = S.spec, perHz = an.fftSize / an.context.sampleRate, ratio = SPEC.fmax / SPEC.fmin;
  sp.analyser = an; sp.data = new Float32Array(an.frequencyBinCount);
  for (let i = 0; i < SPEC.bands; i++) {
    sp.lo[i] = SPEC.fmin * Math.pow(ratio, i / SPEC.bands) * perHz;
    sp.hi[i] = SPEC.fmin * Math.pow(ratio, (i + 1) / SPEC.bands) * perHz;
  }
}
function specValue(i) {
  const sp = S.spec, d = sp.data, top = d.length - 1, at = (k) => Math.max(SPEC.floor, d[Math.min(k, top)]);
  const a = Math.ceil(sp.lo[i]), b = Math.floor(sp.hi[i]);
  if (b <= a) {                                               // band narrower than the FFT bins (bass): interpolate
    const x = Math.sqrt(sp.lo[i] * sp.hi[i]), k = Math.floor(x);
    return at(k) + (at(k + 1) - at(k)) * (x - k);
  }
  let max = SPEC.floor;
  for (let k = a; k <= b; k++) max = Math.max(max, at(k));
  return max;
}
function drawSpectrum(now) {
  const sp = S.spec, cv = sp.canvas, dt = clamp((now - sp.last) / 1000, 0, 0.1);
  sp.last = now;
  if (!sp.on || !cv || !cv.isConnected) return;
  const an = S.analyser, live = !!(S.playing && an && S.ctx.state === 'running');
  if (!live && !sp.active && !sp.dirty) return;              // idle: nothing moves, nothing to redraw
  const w = cv.clientWidth, ht = cv.clientHeight;
  if (!w || !ht) return;
  if (live) { if (sp.analyser !== an) specBands(an); an.getFloatFrequencyData(sp.data); }
  let active = false;
  for (let i = 0; i < SPEC.bands; i++) {
    sp.level[i] = Math.max(live ? specValue(i) : SPEC.floor, sp.level[i] - SPEC.fall * dt);
    sp.peak[i] = Math.max(sp.level[i], sp.peak[i] - SPEC.peakFall * dt);
    if (sp.peak[i] > SPEC.floor) active = true;
  }
  sp.active = active; sp.dirty = false;

  const dpr = window.devicePixelRatio || 1, pw = Math.round(w * dpr), ph = Math.round(ht * dpr);
  if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
  const c = cv.getContext('2d');
  c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, ht);
  const col = sp.colors || (sp.colors = { fill: stemColor('original'), line: cssVar('--text'), grid: cssVar('--line'), text: cssVar('--text-2'), font: cssVar('--fs-xs') + ' ' + cssVar('--font') });

  const marks = [[100, '100'], [1000, '1k'], [10000, '10k']].map(([f, label]) => [Math.round(w * Math.log(f / SPEC.fmin) / Math.log(SPEC.fmax / SPEC.fmin)), label]);
  c.fillStyle = col.grid;
  marks.forEach(([x]) => c.fillRect(x, 0, 1, ht));

  if (active) {
    const trace = (vals) => {
      const y = (db) => ht - clamp((db - SPEC.floor) / (SPEC.ceil - SPEC.floor), 0, 1) * (ht - 2);
      c.beginPath(); c.moveTo(0, y(vals[0]));
      for (let i = 0; i < SPEC.bands; i++) c.lineTo((i + 0.5) / SPEC.bands * w, y(vals[i]));
      c.lineTo(w, y(vals[SPEC.bands - 1]));
    };
    c.lineJoin = 'round'; c.lineWidth = 1;
    trace(sp.level); c.lineTo(w, ht); c.lineTo(0, ht); c.closePath();
    c.globalAlpha = 0.4; c.fillStyle = col.fill; c.fill();
    c.globalAlpha = 0.85; c.strokeStyle = col.line; trace(sp.level); c.stroke();
    c.globalAlpha = 0.8; c.strokeStyle = col.fill; trace(sp.peak); c.stroke();
    c.globalAlpha = 1;
  }
  c.font = col.font; c.textBaseline = 'bottom'; c.textAlign = 'left'; c.fillStyle = col.text;   // on top, so the curve never hides them
  marks.forEach(([x, label]) => c.fillText(label, x + 4, ht - 2));
}

/* ---------------------------------------------------------------- live display */
function liveNotes(events, t) {
  const out = [];
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    if (e[0] > t) break;               // events are sorted by start time
    if (e[1] > t) out.push(e[2]);
  }
  return out;
}
function updatePlayheads(t) {
  const pct = S.duration ? vpct(t) : 0, vis = pct >= -0.2 && pct <= 100.2;
  document.querySelectorAll('.playhead').forEach((p) => { p.style.left = pct + '%'; p.style.display = vis ? '' : 'none'; });
  subtleSet($('timeCur'), fmtTime(t), 1);
  updateChordLive(t);
  for (const id in S.ui) {                                   // live keys: notes sounding at the playhead
    const u = S.ui[id];
    if (!u.piano || !u.events.length) continue;
    const live = liveNotes(u.events, t).sort((a, b) => a - b);
    const key = live.join(',');
    if (key !== u.lastLive) {
      u.lastLive = key;
      u.piano.setLive(u.mode === 'pc' ? [...new Set(live)] : live);
      if (S.overlayStem === id && S.overlayPiano) S.overlayPiano.setLive(live);
    }
  }
}
function frame(now) {
  drawSpectrum(now);
  if (S.info || S.origFor) {
    const t = pos();
    if (S.playing && t >= S.duration) stopPlayback();
    else {
      if (S.playing && S.view.z > 1.001 && (t < S.view.start || t > S.view.start + viewSpan() * 0.97)) { S.view.start = t - viewSpan() * 0.05; applyView(); }   // follow the playhead when zoomed
      updatePlayheads(clamp(t, 0, S.duration));
    }
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);


/* ---------------------------------------------------------------- export dialog */
function buildExportList() {
  const box = $('exStems'); box.textContent = '';
  S.info.stems.filter((st) => !st.empty).forEach((st) => {
    box.append(h('label', { class: 'chk' }, h('input', { type: 'checkbox', 'data-stem': st.id, checked: '' }), ' ' + st.index + '. ' + st.label));
    (S.info.sub_stems || []).filter((sb) => sb.parent === st.id).forEach((sb) =>
      box.append(h('label', { class: 'chk sub-chk' }, h('input', { type: 'checkbox', 'data-stem': sb.id }), ' ↳ ' + sb.label)));
  });
}
function exStemIds() { return Array.from($('exStems').querySelectorAll('input:checked')).map((i) => i.dataset.stem); }
function updateExportKey() {
  const n = +$('exTr').value || 0, k = S.report && S.report.key;
  if (!k || !k.tonic) { $('exKey').textContent = ''; return; }
  const pcs = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
  const t = pcs[(pcs.indexOf(k.tonic) + n + 120) % 12];
  $('exKey').textContent = n ? `Key ${nn(k.name)} → ${nn(t + ' ' + k.mode)} (stems except drums, MIDI, chords and report key are shifted)` : 'Original key: ' + nn(k.name);
}
function exportSample() {
  const rep = S.report || {}, bpm = rep.tempo && Math.round(rep.tempo.bpm), k = rep.key;
  const n = +$('exTr').value || 0, pcs = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
  const key = k && k.tonic ? nn(pcs[(pcs.indexOf(k.tonic) + n + 120) % 12]) + (k.mode === 'minor' ? 'm' : '') : '';
  const track = (recentList.find((j) => j.id === S.jobId) || {}).name || 'Track';
  return ['01 Drums', track, bpm ? bpm + 'bpm' : null, key || null].filter(Boolean).join(' - ') + '.' + document.querySelector('input[name=exFmt]:checked').value;
}
/* Format choices and the size line. An option larger than the upload says so: a bigger file never sounds better. */
function updateExportSize() {
  const f = songFormat(), n = exStemIds().length, dur = S.duration || 0, fmt = document.querySelector('input[name=exFmt]:checked').value;
  const shape = (out) => `${f.bits}-bit ${f.channels === 1 ? 'mono' : 'stereo'}, ${f.rate(out) / 1000} kHz`;
  const bytes = (out) => (out === 'mp3' ? dur * f.kbps * 125 : dur * f.rate(out) * f.channels * f.bits / 8);       // FLAC: at most
  const mb = (b) => (b < 1e7 ? (b / 1e6).toFixed(1) : Math.round(b / 1e6)) + ' MB';
  const file = (recentList.find((j) => j.id === S.jobId) || {}).filename || '';
  const song = /\.\w+$/.test(file) ? file.split('.').pop().toUpperCase() : 'song';           // "your MP3", "your M4A" ...
  const bigger = (out) => !!f.bytes && dur > 0 && bytes(out) > f.bytes * 1.01;
  $('exFmtWav').textContent = f.own !== 'wav' ? `WAV (bigger than your ${song}, no better quality)`
    : bigger('wav') ? `WAV (${shape('wav')}), bigger than your song` : `WAV, same quality as your song (${shape('wav')})`;
  $('exFmtFlac').textContent = f.own === 'flac' ? `FLAC, same as your song (${shape('flac')})`
    : f.own === 'mp3' ? `FLAC (bigger than your ${song}, no better quality)` : 'FLAC, same sound, smaller file';
  $('exFmtMp3').textContent = `MP3 · ${f.kbps} kbps` + (f.own === 'mp3' ? ', same as your song' : ', smaller, some quality lost');
  $('exRate').textContent = fmt !== 'mp3' && f.rate(fmt) > 44100
    ? `Stems are separated at 44.1 kHz, so this ${f.rate(fmt) / 1000} kHz file has nothing above 22 kHz.` : '';
  const each = bytes(fmt);
  $('exSize').textContent = !n || !dur ? '' : (fmt === 'flac' ? `Each stem under ${mb(each)}, usually far less` : `Each stem about ${mb(each)}, ${mb(each * n)} for ${n}`) + (f.bytes ? ` · your song: ${mb(f.bytes)}` : '');
}
function updateExportDest() {
  updateExportSize();
  const track = (recentList.find((j) => j.id === S.jobId) || {}).name || '<track>';
  const d = $('exDest'); d.textContent = '';
  d.append('Export to folder writes into ', h('code', { text: `${S.exportDir || '~/Music/StemLab'}/${track}/` }), ' (files like ', h('code', { text: exportSample() }),
    `), ready to drag into Ableton. ` + ($('exStart').checked ? 'Every stem and MIDI file starts on the first downbeat, so dropping them at bar 1 lines them up with the grid.' : 'All stems keep the original timeline (full length from 0:00).'));
}
function openExport() { openModal('exportDlg'); updateExportKey(); updateExportDest(); }
function closeExport() { closeModal('exportDlg'); }
$('exportBtn').addEventListener('click', openExport);
$('exClose').addEventListener('click', closeExport);
$('exportDlg').addEventListener('click', (e) => { if (e.target.id === 'exportDlg') closeExport(); });
$('exAll').addEventListener('click', () => $('exStems').querySelectorAll('input').forEach((i) => { i.checked = !i.parentElement.classList.contains('sub-chk') && !(S.info.stems.find((x) => x.id === i.dataset.stem) || {}).empty; }));
$('exNone').addEventListener('click', () => $('exStems').querySelectorAll('input').forEach((i) => { i.checked = false; }));
['exAll', 'exNone'].forEach((id) => $(id).addEventListener('click', updateExportSize));
$('exStems').addEventListener('change', updateExportSize);
const setTr = (v) => { $('exTr').value = clamp(Math.round(+v || 0), -12, 12); updateExportKey(); updateExportDest(); };
$('exDown').addEventListener('click', () => setTr(+$('exTr').value - 1));
$('exUp').addEventListener('click', () => setTr(+$('exTr').value + 1));
$('exTr').addEventListener('input', () => setTr($('exTr').value));
document.querySelectorAll('input[name=exFmt]').forEach((r) => r.addEventListener('change', updateExportDest));
$('exQuant').addEventListener('change', () => { $('exQStr').disabled = $('exQuant').value === 'off'; });
$('exQStr').addEventListener('input', () => { $('exQStrVal').textContent = $('exQStr').value + '%'; });
$('exStart').addEventListener('change', updateExportDest);
function exOptions() {
  const ids = exStemIds();
  if (!ids.length) { $('exNote').textContent = 'Select at least one stem.'; return null; }
  $('exNote').textContent = '';
  return { stems: ids, fmt: document.querySelector('input[name=exFmt]:checked').value, midi: $('exMidi').checked, report: $('exReport').checked, transpose: +$('exTr').value || 0,
    start_downbeat: $('exStart').checked, quantize: $('exQuant').value, quant_strength: +$('exQStr').value };
}
$('exZip').addEventListener('click', () => {
  const o = exOptions(); if (!o) return;
  const qs = new URLSearchParams({ stems: o.stems.join(','), fmt: o.fmt, midi: o.midi ? 1 : 0, report: o.report ? 1 : 0, transpose: o.transpose,
    start_downbeat: o.start_downbeat ? 1 : 0, quantize: o.quantize, quant_strength: o.quant_strength });
  $('exNote').textContent = (o.transpose || o.fmt === 'mp3') ? 'Preparing… (transposing / encoding can take a while)' : 'Preparing…';
  const a = h('a', { href: `/api/jobs/${S.jobId}/export?` + qs.toString(), download: '' });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => { $('exNote').textContent = ''; }, 4000);
});
$('exGo').addEventListener('click', async () => {
  const o = exOptions(); if (!o) return;
  const btn = $('exGo'), fin = btnLoading(btn); btn.disabled = true;
  $('exNote').textContent = (o.transpose || o.fmt === 'mp3') ? 'Transposing / encoding — this can take a while…' : '';
  try {
    const r = await fetch(`/api/jobs/${S.jobId}/export-to-folder`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...o, reveal: true }) });
    if (!r.ok) { let m = await r.text(); try { m = JSON.parse(m).detail || m; } catch (e) { /* plain */ } throw new Error(m); }
    const j = await r.json();
    fin(true); $('exNote').textContent = '';
    closeExport();
    toast(`Exported ${j.files.length} files to ${j.folder}`, 'ok', { label: 'Open in ' + FOLDER_APP[S.platform], fn: async () => {
      await fetch(`/api/jobs/${S.jobId}/reveal-export`, { method: 'POST' }).catch(() => {});
    } });
    S.lastExport = j.folder;
    if (!j.revealed) toast('Could not open ' + FOLDER_APP[S.platform] + ' automatically — the files are in ' + j.folder, 'err');
  } catch (e) { fin(false); $('exNote').textContent = ''; toast('Export failed: ' + e.message, 'err'); }
  finally { btn.disabled = false; }
});

/* A/B: stems mix <-> original (the original row appears right after upload) */
S.abSeg = makeSeg($('abSeg'), [['stems', 'Stems mix', 'The separated stems with your mute / solo / volume'], ['orig', 'Original', 'The uploaded track, unprocessed (A)']], 'stems', (v) => { S.ab = v; applyGains(); });
document.addEventListener('keydown', (e) => {
  if (e.key.toLowerCase() === 'a' && !e.ctrlKey && !e.metaKey && !e.altKey && !topModal() && S.origBuf && !['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) {
    e.preventDefault(); if (S.hasOrig === false) return; S.abSeg.set(S.ab === 'orig' ? 'stems' : 'orig', true);
  }
});
$('exAls').addEventListener('click', () => {
  const o = exOptions(); if (!o) return;
  const qs = new URLSearchParams({ stems: o.stems.join(','), midi: o.midi ? 1 : 0, transpose: o.transpose, start_downbeat: o.start_downbeat ? 1 : 0, quantize: o.quantize, quant_strength: o.quant_strength });
  $('exNote').textContent = 'Building the experimental Ableton project…';
  const a = h('a', { href: `/api/jobs/${S.jobId}/export-als?` + qs.toString(), download: '' });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => { $('exNote').textContent = 'Experimental: not yet tested in Ableton Live. If Live complains, use the WAV + MIDI files.'; }, 1500);
});

/* ---------------------------------------------------------------- boot */
loadRecent();
{ const jid = new URLSearchParams(location.search).get('job'); if (jid) watchJob(jid); }
