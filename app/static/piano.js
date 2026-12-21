/* StemLab piano component (SVG). Usage:
 *   const p = Piano.create(containerEl, {from:48, to:84, mode:'pc'|'exact', pcWeights:{0..11:w}, midiWeights:{midi:w},
 *                                         scalePcs:[...], labels:'used'|'all'|'none', color:'#3fb8ff'});
 *   p.update({live:[midi,...]})   // partial option update + redraw
 */
(function (global) {
  const SHARPS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
  const FLATS = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];
  let NAMES = SHARPS;
  const BLACK = new Set([1, 3, 6, 8, 10]);
  const SVGNS = 'http://www.w3.org/2000/svg';

  function el(name, attrs, parent) {
    const e = document.createElementNS(SVGNS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function hexRgb(h) { h = h.replace('#', ''); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); }
  function lumOf(rgb) { const c = rgb.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; }
  /* label colour with the best contrast on a solid key fill */
  function labelOn(fill) {
    const L = lumOf(hexRgb(fill));
    return (L + 0.05) / 0.05 >= 1.05 / (L + 0.05) ? '#05060a' : '#ffffff';
  }
  function shade(hex, k) { return '#' + hexRgb(hex).map((v) => Math.round(v * k).toString(16).padStart(2, '0')).join(''); }
  /* weight -> 3 steps (bar length only, never opacity) */
  function step(w) { return w >= 0.66 ? 1 : w >= 0.33 ? 0.62 : 0.3; }
  function rr(e) { e.style.setProperty('rx', 'var(--r-key)'); return e; }
  function noteName(m) { return NAMES[m % 12] + (Math.floor(m / 12) - 1); }

  function create(container, options) {
    const state = Object.assign({
      from: 48, to: 83, mode: 'pc', pcWeights: {}, midiWeights: {}, scalePcs: [], showScale: false, labels: 'used',
      color: '#3fb8ff', outPcs: [], live: [], height: 90,
    }, options || {});

    function weightOf(m) {
      if (state.mode === 'exact') return state.midiWeights[m] || 0;
      return state.pcWeights[m % 12] || 0;
    }
    function draw() {
      container.textContent = '';
      container.classList.add('piano');
      let first = state.from, last = state.to;
      // whole range from white key to white key
      while (BLACK.has(first % 12)) first--;
      while (BLACK.has(last % 12)) last++;
      let whites = 0;
      for (let m = first; m <= last; m++) if (!BLACK.has(m % 12)) whites++;
      const ww = 24, H = state.height, bh = H * 0.62, bw = ww * 0.6;
      const W = whites * ww;
      const svg = el('svg', { viewBox: `0 0 ${W} ${H + 14}`, preserveAspectRatio: 'xMidYMid meet', class: 'piano-svg' });
      svg.style.width = '100%'; svg.style.display = 'block';
      const live = new Set(state.live);
      const scale = new Set(state.scalePcs);
      const xs = {};
      let x = 0;
      const outPcs = new Set(state.outPcs || []);
      const col = state.color, edge = shade(col, 0.55), blk = shade(col, 0.8);
      function cornerMark(cx, cy, sz) {
        el('path', { d: `M${cx - sz} ${cy} L${cx} ${cy} L${cx} ${cy + sz} Z`, fill: '#ffb300', stroke: '#3a2600', 'stroke-width': 1, 'stroke-linejoin': 'round' }, svg);
      }
      function weightBar(kx, kw, ky, w, color) {
        const bw2 = Math.max(4, (kw - 6) * step(w));
        rr(el('rect', { x: kx + (kw - bw2) / 2, y: ky, width: bw2, height: 3, fill: color }, svg));
      }
      // white keys
      for (let m = first; m <= last; m++) {
        if (BLACK.has(m % 12)) continue;
        xs[m] = x;
        const w = weightOf(m), used = w > 0;
        rr(el('rect', { x: x + 0.5, y: 0.5, width: ww - 1, height: H - 1, fill: '#ffffff', stroke: '#8f97ab', 'stroke-width': 1 }, svg));
        if (used) {
          rr(el('rect', { x: x + 2, y: 2, width: ww - 4, height: H - 4, fill: col, stroke: edge, 'stroke-width': 2 }, svg));
          if (outPcs.has(m % 12)) cornerMark(x + ww - 3, 3, 7);
          weightBar(x + 2, ww - 4, H - 8, w, labelOn(col));
        }
        if (state.showScale && scale.has(m % 12)) el('circle', { cx: x + ww / 2, cy: H - 22, r: 2.5, fill: '#0b0c10', 'fill-opacity': 0.55 }, svg);
        if (state.labels === 'all' || (state.labels === 'used' && used)) {
          const t = el('text', { x: x + ww / 2, y: H - 12, 'text-anchor': 'middle', 'font-size': state.labels === 'all' || state.mode === 'exact' ? 8 : 9,
            fill: used ? labelOn(col) : '#5a6074', 'font-family': 'var(--font)', 'font-weight': used ? 800 : 400 }, svg);
          t.textContent = (state.mode === 'exact' || state.labels === 'all') ? noteName(m) : NAMES[m % 12];
        }
        x += ww;
      }
      // black keys
      const liveRects = [];
      for (let m = first; m <= last; m++) {
        if (BLACK.has(m % 12)) {
          const prev = xs[m - 1];
          if (prev === undefined) continue;
          const bx = prev + ww - bw / 2, w = weightOf(m), used = w > 0;
          if (used) {
            rr(el('rect', { x: bx, y: 0, width: bw, height: bh, fill: blk, stroke: '#f2f4fa', 'stroke-width': 1.5 }, svg));
            if (outPcs.has(m % 12)) cornerMark(bx + bw - 1.5, 1.5, 6);
            weightBar(bx, bw, bh - 6, w, labelOn(blk));
            if (state.labels !== 'none') {
              const t = el('text', { x: bx + bw / 2, y: bh - 10, 'text-anchor': 'middle', 'font-size': state.mode === 'exact' ? 6.5 : 8, fill: labelOn(blk), 'font-family': 'var(--font)', 'font-weight': 800 }, svg);
              t.textContent = state.mode === 'exact' ? noteName(m) : NAMES[m % 12];
            }
          } else {
            rr(el('rect', { x: bx, y: 0, width: bw, height: bh, fill: '#14161c', stroke: '#000' }, svg));
          }
          if (live.has(m)) liveRects.push([bx, 0, bw, bh]);
        } else if (live.has(m) && xs[m] !== undefined) liveRects.push([xs[m], 0, ww, H]);
      }
      // live keys: bright ring on top, fill untouched
      liveRects.forEach(([lx, ly, lw, lh]) => {
        const g = { x: lx + 1.5, y: ly + 1.5, width: lw - 3, height: lh - 3, fill: 'none' };
        rr(el('rect', Object.assign({ stroke: '#000', 'stroke-width': 5, 'stroke-opacity': 0.85 }, g), svg));
        rr(el('rect', Object.assign({ stroke: '#fff23a', 'stroke-width': 3 }, g), svg));
      });
      // octave labels under C keys
      for (let m = first; m <= last; m++) {
        if (m % 12 === 0 && xs[m] !== undefined) {
          const t = el('text', { x: xs[m] + 2, y: H + 11, 'font-size': 9, style: 'fill:var(--text-2)', 'font-family': 'var(--font)' }, svg);
          t.textContent = 'C' + (Math.floor(m / 12) - 1);
        }
      }
      container.appendChild(svg);
    }

    const api = {
      state,
      update(opts) { Object.assign(state, opts || {}); draw(); },
      setLive(list) {
        const a = state.live.join(','), b = list.join(',');
        if (a !== b) { state.live = list; draw(); }
      },
    };
    draw();
    return api;
  }

  /** Display range for a list of midi notes: whole octaves (C..B). Min `minOct` octaves; if `maxOct` is given and the
   *  used span is wider, the window of maxOct octaves holding the most weight is shown (weights: {midi: w}). */
  function rangeFor(midis, minOct, maxOct, weights) {
    minOct = minOct || 2;
    if (!midis || !midis.length) return { from: 48, to: 48 + 12 * minOct - 1, outside: 0 };
    const lo = Math.min.apply(null, midis), hi = Math.max.apply(null, midis);
    let o0 = Math.floor(lo / 12), o1 = Math.floor(hi / 12);                // octave indices (C-based)
    let outside = 0;
    if (maxOct && o1 - o0 + 1 > maxOct) {
      let best = -1, bo = o0;
      for (let o = o0; o + maxOct - 1 <= o1; o++) {
        let w = 0;
        midis.forEach((m) => { if (Math.floor(m / 12) >= o && Math.floor(m / 12) < o + maxOct) w += (weights && weights[m]) || 1; });
        if (w > best) { best = w; bo = o; }
      }
      o0 = bo; o1 = bo + maxOct - 1;
      outside = midis.filter((m) => Math.floor(m / 12) < o0 || Math.floor(m / 12) > o1).length;
    }
    while (o1 - o0 + 1 < minOct) { if (o1 < 8) o1++; else o0--; }
    return { from: Math.max(0, o0 * 12), to: Math.min(131, o1 * 12 + 11), outside };
  }

  function setNaming(flats) { NAMES = flats ? FLATS : SHARPS; }

  global.Piano = { create, rangeFor, setNaming, noteName, get NAMES() { return NAMES; } };
})(window);
