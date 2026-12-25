/* MP3 export: LAME 3.100 compiled to WebAssembly (vendor/lame, LGPL), at the constant bitrate the desktop app would give ffmpeg
   (app/audiofmt.py mp3_kbps: never above the upload's).
   The encoder does not write the gapless information that ffmpeg adds, so a stem would start 25 ms late in a DAW: the
   standard LAME "Info" frame with the encoder delay and padding is put in front here. */
'use strict';
(function () {
  const RATE = 44100, RATES = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320], DELAY = 576, SPF = 1152, BLOCK = 100 * SPF;
  function crc16(bytes) {
    let c = 0;
    for (const b of bytes) { c ^= b; for (let k = 0; k < 8; k++) c = c & 1 ? (c >>> 1) ^ 0xa001 : c >>> 1; }
    return c;
  }
  const frameSize = (b, at) => Math.floor(144 * RATES[b[at + 2] >> 4] * 1000 / RATE) + ((b[at + 2] >> 1) & 1);
  function infoFrame(stream, samples, channels, kbps) {
    let frames = 0;
    for (let at = 0; at + 4 <= stream.length; at += frameSize(stream, at)) frames++;
    const own = Math.max(kbps, 64);                                        // the tag does not fit in a smaller frame
    const size = Math.floor(144 * own * 1000 / RATE), f = new Uint8Array(size), v = new DataView(f.buffer);
    f.set(stream.subarray(0, 4)); f[2] = (RATES.indexOf(own) << 4) | (f[2] & 0x0d);       // the same header, without padding
    let at = 4 + (channels === 1 ? 17 : 32);
    const ascii = (s) => { for (const ch of s) f[at++] = ch.charCodeAt(0); };
    ascii('Info'); v.setUint32(at, 0x0f); at += 4;
    v.setUint32(at, frames); at += 4;
    v.setUint32(at, size + stream.length); at += 4;
    for (let i = 0; i < 100; i++) f[at++] = Math.floor(i * 256 / 100);      // seek table: constant bit rate
    v.setUint32(at, 57); at += 4;
    ascii('LAME3.100');
    f[at++] = 1;                                                            // constant bit rate
    at += 1 + 8 + 1;                                                        // lowpass, replay gain, flags
    f[at++] = Math.min(255, kbps);
    const padding = Math.max(0, Math.min(4095, frames * SPF - DELAY - samples));
    f[at++] = DELAY >> 4; f[at++] = ((DELAY & 15) << 4) | (padding >> 8); f[at++] = padding & 255;
    at += 1 + 1 + 2;                                                        // misc, gain, preset
    v.setUint32(at, size + stream.length); at += 4;
    at += 2;                                                                // checksum of the music: left out
    v.setUint16(at, crc16(f.subarray(0, at)));
    return f;
  }
  let encoder = null;
  self.loadMp3 = async (base) => {
    if (encoder) return;
    await import(base + 'vendor/lame/WasmMediaEncoder.min.js');
    encoder = await self.WasmMediaEncoder.createEncoder('audio/mpeg', base + 'vendor/lame/mp3.wasm');
  };
  /* channels: Float32Arrays of equal length -> the bytes of the .mp3 */
  self.encodeMp3 = (channels, kbps = 256) => {
    const n = channels[0].length, parts = [];
    encoder.configure({ sampleRate: RATE, outputSampleRate: RATE, channels: channels.length, bitrate: kbps });   // or LAME lowers the rate at low bitrates
    let size = 0;
    const take = (view) => { if (view.length) { parts.push(view.slice()); size += view.length; } };    // a view of the encoder's memory
    for (let at = 0; at < n; at += BLOCK) take(encoder.encode(channels.map((c) => c.subarray(at, at + BLOCK))));
    take(encoder.finalize());
    const stream = new Uint8Array(size);
    let at = 0;
    for (const p of parts) { stream.set(p, at); at += p.length; }
    const head = infoFrame(stream, n, channels.length, kbps), out = new Uint8Array(head.length + size);
    out.set(head); out.set(stream, head.length);
    return out;
  };
})();
