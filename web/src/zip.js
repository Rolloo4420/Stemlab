/* A stored (uncompressed) zip put together from Blobs: the audio is only read to compute its checksum, never held as a
   whole, and the result is a Blob that refers to the parts. Used by the Python worker. */
'use strict';
(function () {
  const T = Array.from({ length: 8 }, () => new Uint32Array(256));
  for (let i = 0; i < 256; i++) { let c = i; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; T[0][i] = c >>> 0; }
  for (let i = 0; i < 256; i++) for (let k = 1; k < 8; k++) T[k][i] = (T[0][T[k - 1][i] & 255] ^ (T[k - 1][i] >>> 8)) >>> 0;
  function crc32(blob) {
    const reader = new FileReaderSync(), step = 4 << 20;
    let c = 0xffffffff;
    for (let at = 0; at < blob.size; at += step) {
      const buf = reader.readAsArrayBuffer(blob.slice(at, at + step)), n = buf.byteLength, words = new Uint32Array(buf, 0, n >> 2);
      let i = 0;
      for (let w = 0; w + 2 <= words.length; w += 2, i += 8) {
        const a = words[w] ^ c, b = words[w + 1];
        c = T[7][a & 255] ^ T[6][(a >>> 8) & 255] ^ T[5][(a >>> 16) & 255] ^ T[4][a >>> 24]
          ^ T[3][b & 255] ^ T[2][(b >>> 8) & 255] ^ T[1][(b >>> 16) & 255] ^ T[0][b >>> 24];
      }
      const tail = new Uint8Array(buf, i);
      for (let k = 0; k < tail.length; k++) c = T[0][(c ^ tail[k]) & 255] ^ (c >>> 8);
      if (buf.transfer) buf.transfer(0);
    }
    return (c ^ 0xffffffff) >>> 0;
  }
  /* entries: [{name, blob}] -> Blob */
  self.makeZip = function (entries) {
    const parts = [], central = [], enc = new TextEncoder(), now = new Date();
    const time = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
    const date = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
    const header = (size, fields) => {
      const b = new Uint8Array(size), v = new DataView(b.buffer);
      let at = 0;
      for (const [bytes, x] of fields) { if (bytes === 2) v.setUint16(at, x, true); else v.setUint32(at, x, true); at += bytes; }
      return { b, at };
    };
    let offset = 0, cdSize = 0;
    for (const e of entries) {
      const name = enc.encode(e.name), crc = crc32(e.blob), n = e.blob.size;
      if (offset + n > 0xfffff000) throw new Error('This export is larger than 4 GB: choose fewer stems, or FLAC or MP3.');
      const common = [[2, 20], [2, 0x800], [2, 0], [2, time], [2, date], [4, crc], [4, n], [4, n], [2, name.length]];
      const local = header(30 + name.length, [[4, 0x04034b50], ...common, [2, 0]]);
      local.b.set(name, local.at);
      const dir = header(46 + name.length, [[4, 0x02014b50], [2, 0x0314], ...common, [2, 0], [2, 0], [2, 0], [2, 0], [4, 0x81a40000], [4, offset]]);
      dir.b.set(name, dir.at);
      parts.push(local.b, e.blob); central.push(dir.b);
      offset += local.b.length + n; cdSize += dir.b.length;
    }
    const end = header(22, [[4, 0x06054b50], [2, 0], [2, 0], [2, entries.length], [2, entries.length], [4, cdSize], [4, offset], [2, 0]]);
    return new Blob([...parts, ...central, end.b], { type: 'application/zip' });
  };
})();
