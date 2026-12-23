/* Python (Pyodide) worker: runs the desktop app's own analysis and export code (app/*.py). One call at a time. */
'use strict';
let py = null, bridge = null;       // a module worker: Pyodide 314 does not run in a classic one

async function init(m) {
  const { loadPyodide } = await import(m.base + 'vendor/pyodide/pyodide.mjs');
  py = await loadPyodide({ indexURL: m.base + 'vendor/pyodide/' });
  await py.loadPackage(m.packages.map((p) => (p.endsWith('.whl') ? m.base + 'vendor/wheels/' + p : p)), { messageCallback: () => {} });
  const zip = await (await fetch(m.base + 'py.zip')).arrayBuffer();
  py.unpackArchive(zip, 'zip', { extractDir: '/site' });
  self.emit = (kind, json, files) => {
    const msg = { event: kind, data: JSON.parse(json) };
    if (files) {
      msg.files = {};
      const map = files.toJs ? files.toJs() : files;
      for (const [name, path] of map) msg.files[name] = py.FS.readFile(path);
    }
    postMessage(msg, msg.files ? Object.values(msg.files).map((a) => a.buffer) : []);
  };
  py.runPython("import sys; sys.path.insert(0, '/site')");
  bridge = py.pyimport('webmain');
}

const ops = {
  init,
  request(m) {
    if (m.upload) py.FS.writeFile('/tmp/upload', new Uint8Array(m.upload.data));
    const r = JSON.parse(bridge.request(m.method, m.url, m.body || '', m.upload ? m.upload.name : '', !!(m.upload && m.upload.lossy)));
    if (r.file) { r.data = py.FS.readFile(r.file); bridge.cleanup(r.file); }
    return r;
  },
  load(m) {                                   // decode in Python (same code as the desktop app) and hand the mix to JS
    const proxy = bridge.load(m.job);
    const buf = proxy.getBuffer('f32');
    const n = buf.shape[1], L = buf.data.slice(buf.offset, buf.offset + n), R = buf.data.slice(buf.offset + n, buf.offset + 2 * n);
    buf.release(); proxy.destroy();
    return { L, R };
  },
  run(m) {                                    // the SCNet sources go into Python, then the desktop job runs as is
    const names = ['drums', 'bass', 'other', 'vocals'];
    if (m.sources) {
      names.forEach((s, i) => {
        const proxy = bridge.source(s, m.sources[i][0].length);
        const buf = proxy.getBuffer('f32');
        buf.data.set(m.sources[i][0], buf.offset);
        buf.data.set(m.sources[i][1], buf.offset + m.sources[i][0].length);
        buf.release(); proxy.destroy();
        m.sources[i] = null;
      });
    }
    return JSON.parse(bridge.run(m.job));
  },
};

onmessage = async (e) => {
  const m = e.data;
  try {
    const result = await ops[m.op](m);
    const transfer = [];
    if (result && result.data) transfer.push(result.data.buffer);
    if (result && result.L) transfer.push(result.L.buffer, result.R.buffer);
    postMessage({ id: m.id, result: result || null }, transfer);
  } catch (err) {
    postMessage({ id: m.id, error: String((err && err.message) || err).slice(-1500) });
  }
};
