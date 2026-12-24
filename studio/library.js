/* Saved songs: every finished song is a folder of the browser's private disk storage (OPFS), so that it is still there
   after a reload or a closed tab. Its stems are written there directly by the Python worker; this file adds the rest,
   lists, deletes, and removes the oldest songs when the storage limit is reached. Nothing leaves the computer.
   A private window has no such storage (or forgets it): songs then last as long as the tab, as before. */
'use strict';
(function () {
  const SONGS = 'stemlab-songs', GB = 1e9, BASE = new URL('.', document.currentScript.src).href;
  const root = () => navigator.storage.getDirectory().then((r) => r.getDirectoryHandle(SONGS, { create: true }));
  const songs = new Map();                              // id -> { bytes, created, name }
  let worker = null, seq = 0;
  const waiting = new Map();
  function write(msg) {                                 // Safari can only write from a worker
    if (!worker) {
      worker = new Worker(BASE + 'libworker.js');
      worker.onmessage = (e) => { const p = waiting.get(e.data.id); waiting.delete(e.data.id); if (p) (e.data.error ? p.reject(new Error(e.data.error)) : p.resolve()); };
      worker.onerror = () => { waiting.forEach((p) => p.reject(new Error('the storage worker stopped'))); waiting.clear(); worker = null; };
    }
    const id = ++seq;
    return new Promise((resolve, reject) => { waiting.set(id, { resolve, reject }); worker.postMessage({ ...msg, id }); });
  }
  /* held while the page lives: a folder without meta.json whose lock nobody holds was left by a closed tab */
  const lock = (song) => { if (navigator.locks) navigator.locks.request('stemlab-song-' + song, () => new Promise(() => {})); };

  const lib = {
    ok: false, songs, saving: 0,
    limit() { return (+localStorage.getItem('stemlab.web.limit') || 3) * GB; },
    total() { return [...songs.values()].reduce((t, s) => t + s.bytes, 0); },
    lock,
    /* -> the saved songs, oldest first: { meta, stems: Map, saved, original } */
    async open() {
      const found = [];
      try {
        const dir = await root();
        await write({ op: 'probe' });
        lib.ok = true;
        const names = [];
        for await (const name of dir.keys()) names.push(name);
        const held = navigator.locks ? new Set((await navigator.locks.query()).held.map((l) => l.name)) : null;
        for (const name of names) {
          try {
            const song = await dir.getDirectoryHandle(name), file = async (f) => (await song.getFileHandle(f)).getFile();
            let meta = null;
            try { meta = JSON.parse(await (await file('meta.json')).text()); } catch (e) { /* unfinished */ }
            if (!meta) { if (held && !held.has('stemlab-song-' + name)) await dir.removeEntry(name, { recursive: true }); continue; }
            const stems = new Map(), saved = {};
            for (const [sid, f] of Object.entries(meta.stems)) stems.set(sid, await file(f));
            for (const [rel, f] of Object.entries(meta.saved)) saved[rel] = new Blob([await (await file(f)).arrayBuffer()]);    // small, rewritten later
            const original = new File([await file(meta.original)], meta.filename);
            songs.set(meta.id, { bytes: meta.bytes, created: meta.pub.created, name: meta.filename });
            found.push({ meta, stems, saved, original });
          } catch (e) { console.warn('a saved song could not be read: ' + e.message); }
        }
      } catch (e) { lib.ok = false; }                   // private window, or no storage at all
      return found.sort((a, b) => a.meta.pub.created - b.meta.pub.created);
    },
    /* j: the job; written: sid -> { name, blob } of what is in the folder already */
    async save(j) {
      const id = j.pub.id, files = [], stems = {}, saved = {}, stamp = Date.now().toString(36);
      j.written = j.written || {};
      let bytes = 0, n = 0;
      for (const [sid, blob] of j.stems) {
        const old = j.written[sid];
        const name = old && old.blob === blob ? old.name : `${sid}_${stamp}.wav`;
        if (!old || old.blob !== blob) files.push({ name, blob });
        stems[sid] = name; bytes += blob.size;
      }
      for (const [rel, blob] of Object.entries(j.saved)) { const name = `s${n++}.bin`; files.push({ name, blob }); saved[rel] = name; bytes += blob.size; }
      const original = 'original';
      if (!j.hasOriginal) files.push({ name: original, blob: j.file });
      bytes += j.file.size;
      const meta = { v: 1, id, pub: j.pub, engine: j.engine, lossy: j.lossy, filename: j.file.name, stems, saved, original, bytes };
      await write({ op: 'save', song: id, files, meta: JSON.stringify(meta), keep: [...Object.values(stems), ...Object.values(saved), original] });
      for (const [sid, blob] of j.stems) j.written[sid] = { name: stems[sid], blob };
      j.hasOriginal = true;
      songs.set(id, { bytes, created: j.pub.created, name: j.file.name });
    },
    async remove(id) {
      songs.delete(id);
      try { await (await root()).removeEntry(id, { recursive: true }); } catch (e) { /* not saved */ }
    },
    /* the oldest songs that have to go: the browser has less than `need` bytes free, or (need 0) they are over the limit */
    async surplus(need, keep) {
      const limit = need ? Infinity : lib.limit();
      let free = Infinity;
      try { const e = await navigator.storage.estimate(); if (e.quota) free = e.quota - (e.usage || 0); } catch (e) { /* unknown */ }
      let total = lib.total();
      const out = [];
      for (const [id, s] of [...songs].sort((a, b) => a[1].created - b[1].created)) {
        if (total <= limit && free >= need) break;
        if (keep.includes(id)) continue;
        out.push([id, s.name]); total -= s.bytes; free += s.bytes;
      }
      return out;
    },
  };
  window.STEMLAB_LIBRARY = lib;
})();
