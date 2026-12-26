/* Where the Python worker puts large results: the browser's private disk storage (OPFS), so that they do not use memory.
   Without it (private windows, very old browsers, a full disk) they are kept in memory instead. One folder per open page
   and job; folders of pages that are gone are removed when the next page opens (see web.js). */
'use strict';
self.openStore = async function (session, job, needBytes) {             // session null: a saved song's own folder
  let dir = null;
  try {
    const est = navigator.storage.estimate ? await navigator.storage.estimate() : null;
    if (!est || !est.quota || est.quota - (est.usage || 0) > needBytes) {
      const root = await (await navigator.storage.getDirectory()).getDirectoryHandle(session ? 'stemlab' : 'stemlab-songs', { create: true });
      dir = await (session ? await root.getDirectoryHandle(session, { create: true }) : root).getDirectoryHandle(job, { create: true });
    }
  } catch (e) { dir = null; }
  return dir;
};
/* A file that can be written and read synchronously (Python cannot wait). It moves into memory if the disk refuses:
   a private window's storage is small, and the estimate above can be too hopeful. */
self.scratchFile = async function (dir, name) {
  let file = null, h = null, size = 0, parts = [];
  if (dir) {
    try {
      file = await dir.getFileHandle(name, { create: true });
      h = await file.createSyncAccessHandle();
      await h.truncate(0);                             // a promise in older Safari
    } catch (e) { h = null; }                          // no synchronous handles here
  }
  const fromDisk = () => { const out = new Uint8Array(size); h.read(out, { at: 0 }); return out; };
  const close = async () => { try { await h.close(); await dir.removeEntry(name); } catch (e) { /* already gone */ } };
  return {
    append(bytes) {
      if (h) {
        try {
          if (h.write(bytes, { at: size }) !== bytes.byteLength) throw new Error('short write');
          size += bytes.byteLength;
          return;
        } catch (e) {
          parts = [new Blob([fromDisk()])];
          close();                                     // frees the space for the files that stay on disk
          h = null;
        }
      }
      parts.push(new Blob([bytes]));
    },
    onDisk() { return !!h; },
    read() { return h ? fromDisk().buffer : new FileReaderSync().readAsArrayBuffer(new Blob(parts)); },
    async blob() {
      if (h) { await h.flush(); await h.close(); return file.getFile(); }
      const b = new Blob(parts); parts = []; return b;
    },
    async remove() { parts = []; if (h) await close(); h = null; },
  };
};
