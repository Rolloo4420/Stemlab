/* A synthetic test song (drums, bass, chords, a lead and a wordless "voice" at 120 BPM, C major), 16-bit stereo WAV.
   Deterministic, so every browser and every run gets the same file. usage: node web/test/synth.js SECONDS out.wav */
const fs = require('fs');
const [secs, out] = [+process.argv[2], process.argv[3]];
const SR = 44100, n = Math.round(secs * SR), L = new Float32Array(n), R = new Float32Array(n);
let seed = 12345;
const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) | 0) >>> 0) / 2147483648 - 1;
const hz = (m) => 440 * 2 ** ((m - 69) / 12);
function add(at, len, f, pan = 0) {
  const a = Math.round(at * SR), m = Math.round(len * SR);
  for (let i = 0; i < m && a + i < n; i++) { const v = f(i / SR); L[a + i] += v * (1 - pan); R[a + i] += v * (1 + pan); }
}
const chords = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]];       // Am F C G
const tune = [72, 74, 76, 79, 76, 74, 72, 71];
for (let beat = 0; beat * 0.5 < secs; beat++) {
  const t = beat * 0.5, chord = chords[Math.floor(beat / 4) % 4];
  add(t, 0.25, (s) => 0.5 * Math.sin(2 * Math.PI * (50 * s + 3 * (1 - Math.exp(-30 * s)))) * Math.exp(-14 * s));
  if (beat % 2) add(t, 0.2, (s) => 0.22 * rnd() * Math.exp(-22 * s));
  add(t + 0.25, 0.08, (s) => 0.09 * rnd() * Math.exp(-60 * s), 0.3);
  add(t, 0.45, (s) => { const w = 2 * Math.PI * hz(chord[0] - 24) * s; return 0.2 * (Math.sin(w) + 0.3 * Math.sin(2 * w)) * Math.min(1, s / 0.01); });
  if (beat % 4 === 0) for (const note of chord) add(t, 1.95, (s) => { const w = 2 * Math.PI * hz(note) * s; return 0.05 * (Math.sin(w) + 0.4 * Math.sin(3 * w)) * Math.min(1, s / 0.15, (1.95 - s) / 0.15); }, -0.25);
  if (beat % 32 >= 8) add(t, 0.4, (s) => 0.08 * Math.sin(2 * Math.PI * hz(tune[beat % 8]) * s) * Math.exp(-4 * s), 0.35);
  if (beat % 16 >= 4 && beat % 2 === 0) add(t, 0.9, (s) => {
    const w = 2 * Math.PI * hz(chord[2]) * s + 0.6 * Math.sin(2 * Math.PI * 5.5 * s);
    return 0.07 * (Math.sin(w) + 0.5 * Math.sin(2 * w) + 0.3 * Math.sin(3 * w)) * Math.min(1, s / 0.06, (0.9 - s) / 0.1);
  });
}
const b = Buffer.alloc(44 + n * 4);
b.write('RIFF', 0); b.writeUInt32LE(36 + n * 4, 4); b.write('WAVEfmt ', 8); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(2, 22);
b.writeUInt32LE(SR, 24); b.writeUInt32LE(SR * 4, 28); b.writeUInt16LE(4, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(n * 4, 40);
const clip = (v) => Math.round(Math.max(-1, Math.min(1, v)) * 32767);
for (let i = 0; i < n; i++) { b.writeInt16LE(clip(L[i]), 44 + i * 4); b.writeInt16LE(clip(R[i]), 46 + i * 4); }
fs.writeFileSync(out, b);
