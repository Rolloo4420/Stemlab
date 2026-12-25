/* Drop a file into the built page, wait for the analysis, check the results, try splits and exports.
   usage: node web/test/e2e.js song.wav OUTDIR [--browser=chromium|firefox|webkit|msedge] [--quick] [--no-extras] [--private] [--no-sw]
          [--like-source: the song's own format is preselected and what is downloaded matches its header (WAV, FLAC or MP3 upload)]
          [--notes=bp: Basic Pitch notes] [--high: High quality] [--ai-drums: the DrumSep split, cancelled once and then run] [--heavy: also every stem transposed] [--no-storage: the page is refused disk storage, as in a private window]
          [--workers=N] [--threads=N] [--overlap=0|1]        (needs playwright)
   A normal browser profile is used (disk storage, cache on disk); --private behaves like a private window.
   Exit code 1 when something that should work did not. */
const fs = require('fs'), path = require('path'), zlib = require('zlib'), playwright = require('playwright'), serve = require('./serve');
/* the number of samples a gapless player gets from an MP3, from its LAME "Info" frame */
function mp3Samples(b) {
  const at = b.indexOf('Info');
  if (at < 0 || at > 40) throw new Error('MP3 without its Info frame');
  const frames = b.readUInt32BE(at + 8), delays = at + 120 + 21, delay = (b[delays] << 4) | (b[delays + 1] >> 4), padding = ((b[delays + 1] & 15) << 8) | b[delays + 2];
  return frames * 1152 - delay - padding;
}
/* what the header of a WAV, FLAC or MP3 file says: { type, rate, channels, frames, bits | kbps, size } */
function audioInfo(b) {
  if (b.toString('latin1', 0, 4) === 'RIFF') {
    const info = { type: 'wav', size: b.length };
    for (let at = 12; at + 8 <= b.length;) {
      const id = b.toString('latin1', at, at + 4), size = b.readUInt32LE(at + 4);
      if (id === 'fmt ') Object.assign(info, { channels: b.readUInt16LE(at + 10), rate: b.readUInt32LE(at + 12), bits: b.readUInt16LE(at + 22) });
      if (id === 'data') info.frames = size / (info.channels * info.bits / 8);
      at += 8 + size + (size & 1);
    }
    return info;
  }
  if (b.toString('latin1', 0, 4) === 'fLaC') {
    const o = 8;                                        // STREAMINFO
    return { type: 'flac', size: b.length, rate: (b[o + 10] << 12) | (b[o + 11] << 4) | (b[o + 12] >> 4), channels: ((b[o + 12] >> 1) & 7) + 1,
      bits: (((b[o + 12] & 1) << 4) | (b[o + 13] >> 4)) + 1, frames: (b[o + 13] & 15) * 2 ** 32 + b.readUInt32BE(o + 14) };
  }
  const at = b.toString('latin1', 0, 3) === 'ID3' ? 10 + ((b[6] << 21) | (b[7] << 14) | (b[8] << 7) | b[9]) : 0;
  const RATES = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
  const first = Math.floor(144000 * RATES[b[at + 2] >> 4] / 44100) + ((b[at + 2] >> 1) & 1);        // the Info frame
  return { type: 'mp3', size: b.length, rate: [44100, 48000, 32000][(b[at + 2] >> 2) & 3], channels: b[at + 3] >> 6 === 3 ? 1 : 2,
    kbps: RATES[b[at + first + 2] >> 4], frames: mp3Samples(b.subarray(at)) };
}
/* every entry of a stored zip against its checksum -> [names] or an error */
function readZip(file) {
  const b = fs.readFileSync(file);
  const end = b.length - 22;
  if (b.readUInt32LE(end) !== 0x06054b50) throw new Error('not a zip: ' + file);
  let at = b.readUInt32LE(end + 16);
  const names = [];
  for (let i = 0; i < b.readUInt16LE(end + 10); i++) {
    const method = b.readUInt16LE(at + 10), crc = b.readUInt32LE(at + 16), size = b.readUInt32LE(at + 20), n = b.readUInt16LE(at + 28);
    const local = b.readUInt32LE(at + 42), name = b.toString('utf8', at + 46, at + 46 + n);
    const from = local + 30 + b.readUInt16LE(local + 26) + b.readUInt16LE(local + 28);
    if (method !== 0) throw new Error('unexpected compression in ' + file);
    if (zlib.crc32 && zlib.crc32(b.subarray(from, from + size)) !== crc) throw new Error(`bad checksum: ${name} in ${file}`);
    names.push(name);
    (names.files = names.files || {})[name] = b.subarray(from, from + size);
    if (/\.mp3$/.test(name)) names.mp3 = [...(names.mp3 || []), mp3Samples(b.subarray(from, from + size))];
    at += 46 + n + b.readUInt16LE(at + 30) + b.readUInt16LE(at + 32);
  }
  return names;
}
const [song, out, ...flags] = process.argv.slice(2);
const which = (flags.find((f) => f.startsWith('--browser=')) || '--browser=chromium').split('=')[1];
(async () => {
  fs.mkdirSync(out, { recursive: true });
  const server = await serve(0);
  const options = { viewport: { width: 1360, height: 950 }, acceptDownloads: true };
  if (flags.includes('--no-sw')) options.serviceWorkers = 'block';          // as in a Firefox private window: no shared memory
  const profile = flags.includes('--private') ? null : fs.mkdtempSync(path.join(require('os').tmpdir(), 'stemlab-profile-'));
  const type = playwright[which === 'msedge' ? 'chromium' : which], channel = which === 'msedge' ? { channel: 'msedge' } : {};
  const browser = profile ? await type.launchPersistentContext(profile, { ...options, ...channel }) : await type.launch(channel);
  const page = await browser.newPage(profile ? {} : options);
  const problems = [];
  /* the folder dialog cannot be driven: where the browser has it, hand out a folder of its private storage instead */
  await page.addInitScript(() => {
    const storage = navigator.storage.getDirectory.bind(navigator.storage);      // kept: --no-storage takes it away
    if (window.showDirectoryPicker) window.showDirectoryPicker = async () => (await storage()).getDirectoryHandle('e2e-export', { create: true });
    window.E2E_STORAGE = storage;
  });
  if (flags.includes('--no-storage')) await page.addInitScript(() => { navigator.storage.getDirectory = () => Promise.reject(new DOMException('refused', 'SecurityError')); });
  page.on('pageerror', (e) => problems.push('pageerror: ' + e.message));
  page.on('console', (m) => { if (m.type() === 'debug') console.log('  ' + m.text()); if (['error', 'warning'].includes(m.type())) problems.push(m.type() + ': ' + m.text()); });
  page.on('dialog', (d) => { problems.push('dialog: ' + d.message()); console.log('dialog: ' + d.message()); d.dismiss(); });
  page.on('requestfailed', (r) => problems.push('requestfailed: ' + r.url()));
  page.on('crash', () => { console.log('FAIL: the page crashed'); process.exit(1); });
  const outside = [];
  page.on('request', (r) => { if (!/^(http:\/\/127\.0\.0\.1|blob:|data:)/.test(r.url())) outside.push(r.url()); });

  const mem = { peak: 0, renderer: 0 };                 // Linux: proportional set size of the browser's processes, MB
  const sample = () => {
    let total = 0, biggest = 0;
    for (const pid of fs.readdirSync('/proc').filter((p) => /^\d+$/.test(p))) {
      try {
        const cmd = fs.readFileSync(`/proc/${pid}/cmdline`, 'utf8');
        if (!/chrome|headless_shell|msedge|firefox|WebKit|MiniBrowser/.test(cmd)) continue;
        const kb = +fs.readFileSync(`/proc/${pid}/smaps_rollup`, 'utf8').match(/^Pss:\s+(\d+)/m)[1];
        total += kb / 1024; if (/--type=renderer|-contentproc|WebKitWebProcess/.test(cmd)) biggest = Math.max(biggest, kb / 1024);
      } catch (e) { /* gone */ }
    }
    mem.phase = Math.max(mem.phase || 0, Math.round(total)); mem.now = Math.round(biggest); mem.peak = Math.max(mem.peak, Math.round(total)); mem.renderer = Math.max(mem.renderer, Math.round(biggest));
  };
  const sampler = fs.existsSync('/proc/self/smaps_rollup') ? setInterval(sample, 300) : null;
  await page.goto(`http://127.0.0.1:${server.address().port}/stemlab/?${flags.filter((f) => f.startsWith('--') && f.includes('=') && !f.startsWith('--browser=')).map((f) => f.slice(2)).join('&')}`);
  await page.waitForTimeout(2500);                        // the service worker reloads the page once
  const version = (profile ? browser.browser() : browser) ? (profile ? browser.browser() : browser).version() : await page.evaluate(() => navigator.userAgent);
  const env = await page.evaluate(() => ({ isolated: self.crossOriginIsolated, cores: navigator.hardwareConcurrency, ua: navigator.userAgent }));
  console.log('browser:', which, version, JSON.stringify(env));
  await page.setInputFiles('#fileInput', song);
  if (flags.includes('--quick')) await page.selectOption('#engine', 'quick');
  const better = flags.includes('--notes=bp');
  await page.selectOption('#webNotes', better ? 'bp' : 'fast');
  const high = flags.includes('--high');
  if (high) {
    await page.selectOption('#quality', 'high');
    await page.waitForSelector('#webHigh:not([hidden])');
    await page.waitForTimeout(500);
    console.log('before starting:', await page.textContent('#webHigh'));
    await page.screenshot({ path: path.join(out, 'high.png') });
  }
  const modelRequests = [];
  page.on('request', (r) => { if (/scnet_large/.test(r.url())) modelRequests.push(r.url()); });
  const t0 = Date.now();
  await page.click('#startBtn');
  let job, last = '';
  const limit = +(process.env.E2E_LIMIT_S || 1500);
  for (;;) {
    if (Date.now() - t0 > limit * 1000) { job = { status: 'timeout', stage: last }; break; }
    await page.waitForTimeout(1000);
    job = await page.evaluate(async () => {
      const list = await (await fetch('/api/jobs')).json();
      if (!list.length) return { status: 'none', error: document.getElementById('errorBox').textContent };
      return (await fetch('/api/jobs/' + list[0].id)).json();
    });
    const line = `${job.status} ${job.stage || ''}`;
    if (line !== last) { console.log(((Date.now() - t0) / 1000).toFixed(1), line, job.error || '', 'renderer now ' + mem.now + ' MB'); last = line; }
    if (['done', 'error', 'cancelled'].includes(job.status) || (job.status === 'none' && job.error)) break;
  }
  const phases = {};
  const phase = (name) => { phases[name] = mem.phase; console.log('peak', name, mem.phase, 'MB'); mem.phase = 0; };      // peak of all browser processes since the last call
  phase('analysis');
  const result = { browser: which, version, ...env, phases_MB: phases, peak_MB_analysis: { ...mem }, wall_s: (Date.now() - t0) / 1000, times: await page.evaluate(() => window.STEMLAB_TIMES || null), job };
  if (job.status === 'done') {
    // the page asks once a second: wait until IT has the stems (the original alone is playable earlier)
    await page.waitForFunction(() => S.stemsRendered && !S.loadingStems && Object.keys(S.buffers).length > 1, null, { timeout: 60000 });
    await page.waitForSelector('#playBtn:not([disabled])', { timeout: 60000 });
    const audio = () => page.evaluate(() => (typeof S !== 'undefined' && S.ctx ? { state: S.ctx.state, clock: +S.ctx.currentTime.toFixed(2), playing: S.playing, loading: !!S.loadingStems, buffers: Object.keys(S.buffers).length, disabled: document.getElementById('playBtn').disabled } : null));
    result.before_play = await audio();
    await page.click('#playBtn');
    await page.waitForTimeout(1000);
    result.after_play = await audio();
    await page.waitForFunction(() => /[1-9]/.test(document.getElementById('timeCur').dataset.v || ''), null, { timeout: 15000 }).catch(() => {});
    result.playing_time = await page.evaluate(() => { const e = document.getElementById('timeCur'); return e.dataset.v || e.textContent; });
    await page.click('#playBtn');
    result.ui = await page.evaluate(() => Object.fromEntries(['bpmBig', 'keyBig', 'camBig', 'scaleBig', 'energyBig', 'chordProg'].map((i) => { const e = document.getElementById(i); return [i, e.dataset.v || e.textContent]; })));
    result.stem_rows = await page.locator('#stems > *').count();
    result.transcribers = [...new Set(((job.report || {}).stems || []).map((s) => s.transcriber).filter(Boolean))];
    result.warnings = job.warnings;
    if (high) { result.high_model_files = modelRequests.length; if (!modelRequests.length) problems.push('the large model was not fetched'); }
    else if (modelRequests.length) problems.push('the large model was fetched without being chosen');
    if (high && !better && !result.transcribers.includes('basic-pitch')) problems.push('High should use Basic Pitch: ' + result.transcribers);
    if (!high && better && result.transcribers.join() !== 'basic-pitch' && !result.transcribers.includes('basic-pitch')) problems.push('Basic Pitch was not used: ' + result.transcribers + ' ' + job.warnings);
    if (!better && !high && result.transcribers.join() !== 'cqt') problems.push('standard notes expected: ' + result.transcribers);
    result.note = await page.evaluate(() => (document.getElementById('webStatus') || {}).textContent || '');
    /* pictures for a person to look at: a slow one (WebKit on a runner) says nothing about the page, the steps below do */
    const shot = (name, opts) => page.screenshot({ path: path.join(out, name), ...opts }).catch((e) => console.log('no picture', name, e.message.split('\n')[0]));
    await shot('results.png');
    await shot('results_full.png', { fullPage: true });
    /* exports like the source: WAV / FLAC at the upload's rate, depth and length, MP3 at no more than its bitrate */
    const likeSource = async () => {
      const up = audioInfo(fs.readFileSync(song)), report = result.like_source = { upload: up };
      const fetched = async (act) => {
        const [d] = await Promise.all([page.waitForEvent('download', { timeout: +(process.env.E2E_EXPORT_S || 45) * 1000 }), act()]);
        const to = path.join(out, 'like_' + d.suggestedFilename()); await d.saveAs(to);
        const data = /\.zip$/.test(to) ? readZip(to).files : fs.readFileSync(to);
        fs.rmSync(to);
        return { name: d.suggestedFilename(), data };
      };
      const verify = (what, data, length) => {
        const f = audioInfo(data), wrong = [];
        if (f.type !== up.type) wrong.push('type ' + f.type);
        if (up.type === 'mp3') {
          if (f.rate !== 44100 || f.kbps > up.size * 8 / job.duration / 1000 + 0.1) wrong.push(`${f.rate} Hz ${f.kbps} kbps`);
          if (length === 'whole' && Math.abs(f.frames / 44100 - job.duration) > 0.03) wrong.push('length ' + f.frames);
        } else {
          if (f.rate !== up.rate || f.bits !== Math.min(up.bits, 24) || f.channels !== up.channels) wrong.push(`${f.bits}-bit ${f.rate} Hz ${f.channels} ch`);
          if (length === 'whole' ? f.frames !== up.frames : f.frames > up.frames) wrong.push(f.frames + ' frames');
        }
        if (f.size > up.size && up.type !== 'flac') wrong.push(`${f.size} bytes, the upload has ${up.size}`);
        if (wrong.length) problems.push(`${what}: ${wrong.join(', ')}`);
        return f;
      };
      await page.click('#exportBtn');
      report.preselected = await page.evaluate(() => document.querySelector('input[name=exFmt]:checked').value);
      if (report.preselected !== up.type) problems.push('preselected format: ' + report.preselected);
      await page.waitForTimeout(800);
      report.labels = await page.evaluate(() => ['exFmtWav', 'exFmtFlac', 'exFmtMp3', 'exRate', 'exSize'].map((i) => document.getElementById(i).textContent));
      await page.screenshot({ path: path.join(out, 'like_source.png') });
      const sizes = [];
      for (const start of [true, false]) {                // "Start on first downbeat", as preselected, then off
        await page.setChecked('#exStart', start);
        const zip = await fetched(() => page.click('#exZip'));
        const files = Object.entries(zip.data).filter(([name]) => name.startsWith('stems/'));
        if (files.length !== 8 || files.some(([name]) => !name.endsWith('.' + up.type))) problems.push('zip stems: ' + Object.keys(zip.data));
        const info = files.map(([name, data]) => verify(`zip ${name}${start ? ' (on the downbeat)' : ''}`, data, start ? 'at most' : 'whole'));
        sizes.push(...info.map((f) => f.size));
        report[start ? 'zip_on_downbeat' : 'zip'] = info[0];
      }
      await page.setChecked('#exStart', true);
      await page.click('#exClose');
      report.button = await page.locator('[data-stem="drums"] a.stem-dl').first().textContent();
      if (report.button !== up.type.toUpperCase()) problems.push('download button says ' + report.button);
      const one = await fetched(() => page.locator('[data-stem="drums"] a.stem-dl').first().click());
      report.single = { name: one.name, ...verify('single stem download', one.data, 'whole') };
      report.largest_stem_vs_upload = +(Math.max(...sizes, one.data.length) / up.size).toFixed(4);
      console.log('like the source:', JSON.stringify(report));
    };
    const stems = path.join(out, 'stems'); fs.mkdirSync(stems, { recursive: true });
    const save = async (act, file) => {
      const from = Date.now();
      const [d] = await Promise.all([page.waitForEvent('download', { timeout: +(process.env.E2E_EXPORT_S || 45) * 1000 }), act()]);
      if (!/\.wav$/.test(d.suggestedFilename())) console.log('export:', d.suggestedFilename(), ((Date.now() - from) / 1000).toFixed(0), 's, renderer now', mem.now, 'MB');
      const to = file || path.join(out, d.suggestedFilename()); await d.saveAs(to);
      const size = fs.statSync(to).size, inside = /\.zip$/.test(to) ? readZip(to) : null;
      if (inside) { console.log('  zip:', inside.length, 'files, checksums correct'); if (inside.mp3) { result.mp3_samples = [...new Set(inside.mp3)]; console.log('  mp3: samples', result.mp3_samples.join(' ')); } fs.rmSync(to); }        // large, and checked
      return path.basename(to) + ' ' + size + (inside ? ' ' + inside.length + ' files' : '');
    };
    for (const id of ['drums', 'bass', 'midbass', 'pad', 'chords', 'melody', 'vocals', 'sfx']) {
      await save(() => page.evaluate(([j, s]) => { const a = document.createElement('a'); a.href = `/api/jobs/${j}/stems/${s}.wav`; a.download = ''; document.body.append(a); a.click(); a.remove(); }, [job.id, id]), path.join(stems, id + '.wav'));
    }
    fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify(result, null, 1));
    phase('play_and_stem_downloads');
    if (flags.includes('--like-source')) { await likeSource(); phase('like_source'); }
    if (!flags.includes('--no-extras')) {
      result.downloads = [];
      const clickHref = (href) => () => page.evaluate((h) => { const a = document.createElement('a'); a.href = h; a.download = ''; document.body.append(a); a.click(); a.remove(); }, href);
      result.downloads.push(await save(() => page.click('#chordMidi')));
      result.downloads.push(await save(() => page.locator('a.midi-dl').first().click()));
      await page.click('#exportBtn');
      await page.screenshot({ path: path.join(out, 'export.png') });
      await page.waitForTimeout(800);
      result.downloads.push(await save(() => page.click('#exZip')));
      result.downloads.push(await save(() => page.click('#exAls')));
      result.downloads.push(await save(clickHref(`/api/jobs/${job.id}/export?fmt=flac&transpose=2&start_downbeat=1&quantize=1/16&stems=bass,melody`)));
      result.downloads.push(await save(clickHref(`/api/jobs/${job.id}/export?fmt=mp3&report=0&midi=0`)));
      const seconds = await page.evaluate(() => S.duration);
      if (!result.mp3_samples || result.mp3_samples.length !== 1 || Math.abs(result.mp3_samples[0] / 44100 - seconds) > 0.02) problems.push(`MP3 length: ${result.mp3_samples} samples for ${seconds} s`);
      if (flags.includes('--heavy')) result.downloads.push(await save(clickHref(`/api/jobs/${job.id}/export?transpose=2`)));
      const canFolder = await page.evaluate(() => !!window.showDirectoryPicker);
      if (canFolder !== (await page.locator('#exGo').isVisible())) problems.push('"Export to folder" should show exactly where the browser can do it');
      if (canFolder) {
        await page.click('#exGo');
        await page.waitForSelector('text=/Exported [0-9]+ files to /', { timeout: 60000 }).catch(() => problems.push('export to folder: no confirmation'));
        result.folder = await page.evaluate(async () => {
          const out = [], root = await (await window.E2E_STORAGE()).getDirectoryHandle('e2e-export');
          for await (const name of root.keys()) for await (const [file, h] of (await root.getDirectoryHandle(name)).entries()) out.push(`${name}/${file} ${(await h.getFile()).size}`);
          await (await window.E2E_STORAGE()).removeEntry('e2e-export', { recursive: true });
          return out.sort();
        });
        console.log('folder export:', result.folder.length, 'files');
        const own = await page.evaluate(() => document.querySelector('input[name=exFmt]:checked').value);      // the song's own format
        if (result.folder.filter((f) => new RegExp(`\\.${own} [0-9]{4,}$`).test(f)).length !== 8 || !result.folder.some((f) => /report\.json/.test(f))) problems.push('export to folder: ' + result.folder.join(', '));
      } else await page.click('#exClose');
      phase('exports');
      result.settings = await page.evaluate(async (id) => (await (await fetch(`/api/jobs/${id}/settings`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ tempo_scale: 2, key: 'C major' }) })).json()), job.id).then((s) => ({ bpm: s.tempo.bpm, key: s.key.name }));
      for (const part of ['Split drums', 'Split vocals']) {
        const t = Date.now();
        await page.getByRole('button', { name: part }).click();
        await page.waitForSelector(`text=${part === 'Split drums' ? 'Split from the drums stem' : 'APPROXIMATE split'}`, { timeout: 120000 }).catch(() => problems.push(part + ': parts did not appear'));
        console.log(part, ((Date.now() - t) / 1000).toFixed(1), 's, renderer now', mem.now, 'MB');
      }
      await page.screenshot({ path: path.join(out, 'splits.png'), fullPage: true });
      phase('splits');
      result.downloads.push(await save(clickHref(`/api/jobs/${job.id}/export?stems=drums,kick,snare,hats,lead,backing`)));
      phase('export_parts');
      if (flags.includes('--ai-drums')) {
        const yes = async () => { await page.click('#aiDrumsBtn'); await page.waitForSelector('#cfYes', { state: 'visible' }); const text = await page.textContent('#cfText'); await page.click('#cfYes'); return text; };
        result.drum_question = await yes();
        await page.waitForSelector('text=/drum model|Splitting the drums/', { timeout: 60000 });
        await page.getByRole('button', { name: 'Cancel', exact: true }).filter({ visible: true }).first().click();
        await page.waitForSelector('text=Split cancelled', { timeout: 30000 });
        const from = Date.now();
        await yes();
        await page.waitForSelector('text=/by the DrumSep AI model/', { timeout: +(process.env.E2E_DRUM_S || 900) * 1000 }).catch(() => problems.push('the AI drum parts did not appear'));
        result.ai_drums_s = (Date.now() - from) / 1000;
        result.ai_drum_parts = await page.evaluate(() => ({ method: S.info.sub_method, ids: (S.info.sub_stems || []).map((x) => x.id), levels: (S.info.sub_stems || []).map((x) => x.id + ' ' + x.rms_db) }));
        if (result.ai_drum_parts.method !== 'model' || !['kick', 'snare', 'toms', 'cymbals'].every((x) => result.ai_drum_parts.ids.includes(x))) problems.push('AI drum split: ' + JSON.stringify(result.ai_drum_parts));
        console.log('AI drum split', result.ai_drums_s.toFixed(0), 's');
        const audio = await page.evaluate(() => ({ missing: Object.keys(S.gains).filter((id) => !S.buffers[id]), play: !document.getElementById('playBtn').disabled }));
        if (audio.missing.length || !audio.play) problems.push('playback not restored after the AI drum split: ' + JSON.stringify(audio));
        await page.screenshot({ path: path.join(out, 'ai_drums.png'), fullPage: true });
        phase('ai_drums');
        result.downloads.push(await save(clickHref(`/api/jobs/${job.id}/export?stems=kick,snare,toms,cymbals`)));
      }
    }
    /* saved songs: still there after a reload, the oldest goes at the storage limit, delete removes for good */
    if (flags.includes('--no-storage')) {
      result.note = await page.evaluate(() => (document.getElementById('webStorage') || {}).textContent || '');
      if (!/cannot save songs/.test(result.note)) problems.push('no note about songs not being saved: ' + result.note);
    } else if (!flags.includes('--no-extras') && !flags.includes('--private')) {
      const reload = async () => { await page.waitForFunction(() => window.STEMLAB_LIBRARY.saving === 0, null, { timeout: 60000 }); await page.reload(); await page.waitForTimeout(2500); return page.evaluate(async () => (await (await fetch('/api/jobs')).json()).map((j) => [j.id, j.status, j.filename])); };
      const saved = result.saved = {};
      saved.after_reload = await reload();
      if (saved.after_reload.length !== 1 || saved.after_reload[0][1] !== 'done') problems.push('saved song missing after a reload: ' + JSON.stringify(saved.after_reload));
      else {
        await page.locator('#recentList .t-row-inner').first().click();
        await page.waitForFunction(() => S.stemsRendered && !S.loadingStems && Object.keys(S.buffers).length > 7, null, { timeout: 60000 });
        saved.rows = await page.locator('#stems > *').count();
        saved.sub_stems = await page.evaluate(() => (S.info.sub_stems || []).map((x) => x.id));
        saved.key = await page.evaluate(() => { const e = document.getElementById('keyBig'); return e.dataset.v || e.textContent; });
        saved.download = await save(() => page.evaluate((id) => { const a = document.createElement('a'); a.href = `/api/jobs/${id}/export?stems=drums,kick,bass`; a.download = ''; document.body.append(a); a.click(); a.remove(); }, job.id));
        await page.screenshot({ path: path.join(out, 'saved.png') });
        if (saved.rows !== 8 || !saved.sub_stems.includes('kick') || !/ 6 files| 7 files|[0-9] files/.test(saved.download)) problems.push('saved song incomplete: ' + JSON.stringify(saved));
        phase('saved_reopen');
        await page.evaluate(() => localStorage.setItem('stemlab.web.limit', '0.000001'));     // only the newest fits
        await page.setInputFiles('#fileInput', song);
        await page.selectOption('#engine', 'quick');
        await page.click('#startBtn');
        await page.waitForSelector('text=/removed ".*" \\(the oldest\\)/', { timeout: limit * 1000 }).catch(() => problems.push('no message about the removed song'));
        saved.after_limit = await reload();
        if (saved.after_limit.length !== 1 || saved.after_limit[0][0] === job.id) problems.push('storage limit: ' + JSON.stringify(saved.after_limit));
        else await page.evaluate(async (id) => { await fetch('/api/jobs/' + id, { method: 'DELETE' }); localStorage.removeItem('stemlab.web.limit'); }, saved.after_limit[0][0]);
        saved.after_delete = await reload();
        if (saved.after_delete.length) problems.push('deleted song still listed: ' + JSON.stringify(saved.after_delete));
      }
      phase('second_song');
    }
  } else await page.screenshot({ path: path.join(out, 'failed.png') });
  clearInterval(sampler); result.peak_MB_session = mem;
  result.problems = [...new Set(problems)]; result.outside_requests = outside;
  fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify(result, null, 1));
  const { job: j, ...rest } = result;
  console.log(JSON.stringify(rest, null, 1));
  await browser.close(); server.close();
  if (profile) fs.rmSync(profile, { recursive: true, force: true });
  const failed = [];
  if (j.status !== 'done') failed.push(`the job is ${j.status}: ${j.error || j.stage}`);
  else {
    if (result.stem_rows !== 8) failed.push('stem rows: ' + result.stem_rows);
    for (const f of fs.readdirSync(path.join(out, 'stems'))) if (fs.statSync(path.join(out, 'stems', f)).size < 1000) failed.push('empty stem ' + f);
    if (!/[1-9]/.test(result.playing_time)) failed.push('playback did not advance: ' + result.playing_time + ' ' + JSON.stringify([result.before_play, result.after_play]));
  }
  failed.push(...result.problems.filter((p) => !p.startsWith('warning:') && !p.startsWith('requestfailed: blob:')));
  if (outside.length) failed.push('requests to other sites: ' + outside.join(' '));
  console.log(failed.length ? 'FAIL: ' + failed.join(' | ') : 'PASS');
  process.exit(failed.length ? 1 : 0);
})().catch((e) => { console.error(e); process.exit(1); });
