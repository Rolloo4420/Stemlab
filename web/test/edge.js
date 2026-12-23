/* Formats, bad input, cancel (during separation and during analysis), retry, several files, export after all that.
   usage: node web/test/edge.js DIR_WITH_TEST_FILES [case ...]      files: see CASES below */
const path = require('path'), { chromium } = require('playwright'), serve = require('./serve');
const [dir, ...only] = process.argv.slice(2);
(async () => {
  const server = await serve(0), browser = await chromium.launch(), page = await browser.newPage({ acceptDownloads: true });
  const problems = [];
  page.on('pageerror', (e) => problems.push(e.message));
  page.on('dialog', (d) => { problems.push('dialog: ' + d.message()); d.dismiss(); });
  await page.goto(`http://127.0.0.1:${server.address().port}/stemlab/`);
  await page.waitForTimeout(2500);
  const list = () => page.evaluate(async () => (await (await fetch('/api/jobs')).json()).map((j) => [j.name, j.status, j.stage, j.error, j.progress]));
  const job = (i = 0) => page.evaluate(async (i) => { const l = await (await fetch('/api/jobs')).json(); return l[i] && (await (await fetch('/api/jobs/' + l[i].id)).json()); }, i);
  const newest = () => page.evaluate(async () => ((await (await fetch('/api/jobs')).json())[0] || {}).id || '');
  const start = async (files) => {          // returns once the new job is listed
    const before = await newest();
    await page.setInputFiles('#fileInput', files.map((f) => path.join(dir, f))); await page.click('#startBtn');
    await until(async () => (await newest()) !== before, 60);
  };
  const until = async (test, secs = 150) => { for (let i = 0; i < secs * 5; i++) { const v = await test(); if (v) return v; await page.waitForTimeout(200); } throw new Error('timeout ' + JSON.stringify(await list())); };
  const finished = () => until(async () => { const j = await job(); return j && ['done', 'error', 'cancelled'].includes(j.status) && j; });
  const text = (sel) => page.textContent(sel);
  const summary = (j) => j.status === 'done' ? `done ${j.report.tempo.bpm} BPM, ${j.report.key.name}, ${j.stems_info.audio_format.bits}-bit ${j.stems_info.audio_format.channels}ch` : `${j.status}: ${j.error}`;
  const CASES = {
    async formats() { for (const f of ['synth20.mp3', 'short.m4a', 'synth24.wav', 'six.flac', 'silence.wav']) { await start([f]); console.log(' ', f, summary(await finished())); } },
    async bad() {
      for (const f of ['broken.wav', 'tiny.wav']) {
        const before = (await list()).length;
        await start([f]);
        await finished();
        await page.waitForTimeout(1500);
        console.log(' ', f, '| box:', await text('#errorBox'), '| newest job:', (await list()).length > before ? JSON.stringify((await list())[0]) : 'none');
      }
    },
    async cancel() {
      for (const [when, at] of [['separating', /^Separating \(SCNet\)/], ['analysing', /^(Splitting|Writing|Analy|Detect)/]]) {
        await start(['synth20.wav']);
        await until(async () => at.test(((await job()) || {}).stage || ''));
        await page.click('#cancelBtn');
        await page.waitForTimeout(1500);
        console.log('  cancel while', when, '->', (await list())[0].slice(1, 3).join(' '));
      }
      await start(['synth20.wav']);
      console.log('  next job after cancels:', summary(await finished()));
    },
    async retry() {
      await start(['synth20.wav']);
      await until(async () => /^Separating/.test(((await job()) || {}).stage || ''));
      await page.click('#cancelBtn'); await page.waitForTimeout(500);
      const r = await page.evaluate(async () => { const l = await (await fetch('/api/jobs')).json(); const r = await fetch(`/api/jobs/${l[0].id}/retry`, { method: 'POST' }); return [r.status, l[0].id, (await r.json()).id]; });
      console.log('  retry', r[0], 'same id:', r[1] === r[2], summary(await finished()));
    },
    async several() {
      await start(['synth20.wav', 'synth20.mp3']);
      await until(async () => (await list()).slice(0, 2).every((j) => j[1] === 'done'), 250);
      const l = await list(); console.log('  both:', JSON.stringify(l.slice(0, 2).map((j) => j.slice(0, 2))));
      for (const i of [1, 0]) {          // the older one has to be handed back to Python
        const r = await page.evaluate(async (i) => {
          const l = await (await fetch('/api/jobs')).json(), id = l[i].id;
          const z = await fetch(`/api/jobs/${id}/export?fmt=wav&stems=bass,drums`);
          const s = await (await fetch(`/api/jobs/${id}/settings`, { method: 'POST', body: JSON.stringify({ grid_nudge_ms: 10 }) })).json();
          const sp = await (await fetch(`/api/jobs/${id}/split/drums`, { method: 'POST' })).json();
          const k = await fetch(`/api/jobs/${id}/stems/kick.wav`);
          return [l[i].name, z.status, (await z.blob()).size, s.settings && s.settings.grid_nudge_ms, sp.status, k.status, (await (await fetch('/api/jobs/' + id)).json()).report.tempo.nudge_ms];
        }, i);
        console.log('  export, nudge, split, kick:', JSON.stringify(r));
      }
      const d = await page.evaluate(async () => { const l = await (await fetch('/api/jobs')).json(); const r = await fetch('/api/jobs/' + l[0].id, { method: 'DELETE' }); return [r.status, (await (await fetch('/api/jobs')).json()).length === l.length - 1]; });
      console.log('  delete', JSON.stringify(d));
    },
    async noservice() {                  // e.g. a Firefox private window: no service worker, so no threads
      const ctx = await browser.newContext({ serviceWorkers: 'block' }), p = await ctx.newPage();
      await p.goto(`http://127.0.0.1:${server.address().port}/stemlab/`);
      await p.setInputFiles('#fileInput', path.join(dir, 'synth20.wav')); await p.click('#startBtn');
      for (let i = 0; i < 300; i++) { await p.waitForTimeout(500); if (['done', 'error'].includes(await p.evaluate(async () => (((await (await fetch('/api/jobs')).json())[0]) || {}).status))) break; }
      console.log('  isolated:', await p.evaluate(() => self.crossOriginIsolated), '| key:', await p.evaluate(async () => (await (await fetch('/api/jobs')).json())[0].status));
      await ctx.close();
    },
  };
  for (const [name, run] of Object.entries(CASES)) {
    if (only.length && !only.includes(name)) continue;
    console.log(name);
    try { await run(); } catch (e) { console.log('  FAILED:', e.message.split('\n')[0]); }
  }
  console.log('page errors:', JSON.stringify(problems));
  await browser.close(); server.close();
})();
