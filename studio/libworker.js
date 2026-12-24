/* Writes a saved song (library.js). meta.json is written last: a folder without it is an unfinished song. */
'use strict';
const songs = () => navigator.storage.getDirectory().then((r) => r.getDirectoryHandle('stemlab-songs', { create: true }));
async function put(dir, name, blob) {
  const handle = await (await dir.getFileHandle(name, { create: true })).createSyncAccessHandle();
  try {
    await handle.truncate(0);                          // a promise in older Safari
    const reader = new FileReaderSync(), step = 8 << 20;
    for (let at = 0; at < blob.size; at += step) {
      const buf = reader.readAsArrayBuffer(blob.slice(at, at + step));
      if (handle.write(new Uint8Array(buf), { at }) !== buf.byteLength) throw new Error('the disk storage is full');
      if (buf.transfer) buf.transfer(0);
    }
    await handle.flush();
  } finally { await handle.close(); }
}
const ops = {
  async probe() {                                      // does this window have storage that can be written?
    const dir = await songs(), name = '.probe' + Math.random().toString(36).slice(2);
    const song = await dir.getDirectoryHandle(name, { create: true });
    await put(song, 'p', new Blob(['1']));
    await dir.removeEntry(name, { recursive: true });
  },
  async save(m) {
    const dir = await (await songs()).getDirectoryHandle(m.song, { create: true });
    for (const f of m.files) await put(dir, f.name, f.blob);
    await put(dir, 'meta.json', new Blob([m.meta]));
    const old = [];
    for await (const name of dir.keys()) if (name !== 'meta.json' && !m.keep.includes(name)) old.push(name);
    for (const name of old) { try { await dir.removeEntry(name); } catch (e) { /* still being read */ } }
  },
};
let queue = Promise.resolve();
onmessage = (e) => {
  const m = e.data;
  queue = queue.then(() => ops[m.op](m)).then(() => postMessage({ id: m.id }), (err) => postMessage({ id: m.id, error: String((err && err.message) || err) }));
};
