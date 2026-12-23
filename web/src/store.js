/* Where the Python worker puts large results: the browser's private disk storage (OPFS), so that they do not use memory.
   Without it (private windows, very old browsers, a full disk) they are kept in memory instead. One folder per open page
   and job; folders of pages that are gone are removed when the next page opens (see web.js). */
'use strict';
self.openStore = async function (session, job, needBytes) {
  let dir = null;
  try {
    const est = navigator.storage.estimate ? await navigator.storage.estimate() : null;
    if (!est || !est.quota || est.quota - (est.usage || 0) > needBytes) {
      const root = await (await navigator.storage.getDirectory()).getDirectoryHandle('stemlab', { create: true });
      dir = await (await root.getDirectoryHandle(session, { create: true })).getDirectoryHandle(job, { create: true });
    }
  } catch (e) { dir = null; }
  return dir;
};
/* a file that can be written and read synchronously (Python cannot wait), or its stand-in in memory */
self.scratchFile = async function (dir, name) {
  if (dir) {
    try {
      const file = await dir.getFileHandle(name, { create: true }), h = await file.createSyncAccessHandle();
      await h.truncate(0);                             // a promise in older Safari
      let size = 0;
      return {
        append(bytes) { const n = h.write(bytes, { at: size }); if (n !== bytes.byteLength) throw new Error('The disk is full.'); size += n; },
        read() { const out = new Uint8Array(size); h.read(out, { at: 0 }); return out.buffer; },
        async blob() { await h.flush(); await h.close(); return file.getFile(); },
        async remove() { try { await h.close(); await dir.removeEntry(name); } catch (e) { /* already gone */ } },
      };
    } catch (e) { /* no synchronous handles here: fall through to memory */ }
  }
  let parts = [];
  return {
    append(bytes) { parts.push(new Blob([bytes])); },
    read() { return new FileReaderSync().readAsArrayBuffer(new Blob(parts)); },
    async blob() { const b = new Blob(parts); parts = []; return b; },
    async remove() { parts = []; },
  };
};
