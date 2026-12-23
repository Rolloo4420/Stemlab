/* Drop a file into the built page in Chromium, wait for the analysis, check the results, try splits and exports.
   usage: node web/test/e2e.js song.wav OUTDIR [--quick] [--no-extras] [--private] [--workers=N] [--overlap=0|1]        (needs playwright)
   A normal browser profile is used (disk storage, cache on disk); --private behaves like a private window. */
const fs = require('fs'), path = require('path'), { chromium } = require('playwright'), serve = require('./serve');
const [song, out, ...flags] = process.argv.slice(2);
(async () => {
  fs.mkdirSync(out, { recursive: true });
  const server = await serve(0);
  const options = { viewport: { width: 1360, height: 950 }, acceptDownloads: true };
  const profile = flags.includes('--private') ? null : fs.mkdtempSync(path.join(require('os').tmpdir(), 'stemlab-profile-'));
  const browser = profile ? await chromium.launchPersistentContext(profile, options) : await chromium.launch();
  const page = await browser.newPage(profile ? {} : options);
  const problems = [];
  page.on('pageerror', (e) => problems.push('pageerror: ' + e.message));
  page.on('console', (m) => { if (m.type() === 'debug') console.log('  ' + m.text()); if (['error', 'warning'].includes(m.type())) problems.push(m.type() + ': ' + m.text()); });
  page.on('dialog', (d) => { problems.push('dialog: ' + d.message()); console.log('dialog: ' + d.message()); d.dismiss(); });
  page.on('requestfailed', (r) => problems.push('requestfailed: ' + r.url()));
  const outside = [];
  page.on('request', (r) => { if (!/^(http:\/\/127\.0\.0\.1|blob:|data:)/.test(r.url())) outside.push(r.url()); });

  const mem = { peak: 0, renderer: 0 };                 // Linux: proportional set size of the browser's processes, MB
  const sample = () => {
    let total = 0, biggest = 0;
    for (const pid of fs.readdirSync('/proc').filter((p) => /^\d+$/.test(p))) {
      try {
        const cmd = fs.readFileSync(`/proc/${pid}/cmdline`, 'utf8');
        if (!/chrome|headless_shell/.test(cmd)) continue;
        const kb = +fs.readFileSync(`/proc/${pid}/smaps_rollup`, 'utf8').match(/^Pss:\s+(\d+)/m)[1];
        total += kb / 1024; if (cmd.includes('--type=renderer')) biggest = Math.max(biggest, kb / 1024);
      } catch (e) { /* gone */ }
    }
    mem.now = Math.round(biggest); mem.peak = Math.max(mem.peak, Math.round(total)); mem.renderer = Math.max(mem.renderer, Math.round(biggest));
  };
  const sampler = fs.existsSync('/proc/self/smaps_rollup') ? setInterval(sample, 700) : null;
  await page.goto(`http://127.0.0.1:${server.address().port}/stemlab/?${flags.filter((f) => f.startsWith('--') && f.includes('=')).map((f) => f.slice(2)).join('&')}`);
  await page.waitForTimeout(2500);                        // the service worker reloads the page once
  console.log('isolated:', await page.evaluate(() => self.crossOriginIsolated));
  await page.setInputFiles('#fileInput', song);
  if (flags.includes('--quick')) await page.selectOption('#engine', 'quick');
  const t0 = Date.now();
  await page.click('#startBtn');
  let job, last = '';
  for (;;) {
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
  const result = { peak_MB_analysis: { ...mem }, wall_s: (Date.now() - t0) / 1000, times: await page.evaluate(() => window.STEMLAB_TIMES || null), job };
  if (job.status === 'done') {
    await page.waitForSelector('#playBtn:not([disabled])', { timeout: 60000 });
    await page.click('#playBtn');
    await page.waitForTimeout(1500);
    result.playing_time = await page.textContent('#timeCur');
    await page.click('#playBtn');
    result.ui = await page.evaluate(() => Object.fromEntries(['bpmBig', 'keyBig', 'camBig', 'scaleBig', 'energyBig', 'chordProg'].map((i) => [i, document.getElementById(i).textContent])));
    result.stem_rows = await page.locator('#stems > *').count();
    await page.screenshot({ path: path.join(out, 'results.png') });
    await page.screenshot({ path: path.join(out, 'results_full.png'), fullPage: true });
    const stems = path.join(out, 'stems'); fs.mkdirSync(stems, { recursive: true });
    const save = async (act, file) => {
      const [d] = await Promise.all([page.waitForEvent('download', { timeout: 45000 }), act()]);
      const to = file || path.join(out, d.suggestedFilename()); await d.saveAs(to); return path.basename(to) + ' ' + fs.statSync(to).size;
    };
    for (const id of ['drums', 'bass', 'midbass', 'pad', 'chords', 'melody', 'vocals', 'sfx']) {
      await save(() => page.evaluate(([j, s]) => { const a = document.createElement('a'); a.href = `/api/jobs/${j}/stems/${s}.wav`; a.download = ''; document.body.append(a); a.click(); a.remove(); }, [job.id, id]), path.join(stems, id + '.wav'));
    }
    fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify(result, null, 1));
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
      await page.click('#exClose');
      result.settings = await page.evaluate(async (id) => (await (await fetch(`/api/jobs/${id}/settings`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ tempo_scale: 2, key: 'C major' }) })).json()), job.id).then((s) => ({ bpm: s.tempo.bpm, key: s.key.name }));
      for (const part of ['Split drums', 'Split vocals']) {
        const t = Date.now();
        await page.getByRole('button', { name: part }).click();
        await page.waitForSelector(`text=${part === 'Split drums' ? 'Split from the drums stem' : 'APPROXIMATE split'}`, { timeout: 120000 }).catch(() => problems.push(part + ': parts did not appear'));
        console.log(part, ((Date.now() - t) / 1000).toFixed(1), 's');
      }
      await page.screenshot({ path: path.join(out, 'splits.png'), fullPage: true });
    }
  } else await page.screenshot({ path: path.join(out, 'failed.png') });
  clearInterval(sampler); result.peak_MB_session = mem;
  result.problems = problems; result.outside_requests = outside;
  fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify(result, null, 1));
  const { job: j, ...rest } = result;
  console.log(JSON.stringify(rest, null, 1));
  await browser.close(); server.close();
  if (profile) fs.rmSync(profile, { recursive: true, force: true });
})().catch((e) => { console.error(e); process.exit(1); });
