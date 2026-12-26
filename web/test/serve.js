/* Static server for the built site, under /stemlab/ like a GitHub Pages project site. No special headers.
   usage: node web/test/serve.js [port] */
const http = require('http'), fs = require('fs'), path = require('path');
const DIST = path.join(__dirname, '..', 'dist');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json' };
function serve(port) {
  return new Promise((ok) => {
    const s = http.createServer((q, r) => {
      let p = decodeURIComponent(q.url.split('?')[0]);
      if (p === '/' || p === '/stemlab') { r.writeHead(302, { location: '/stemlab/' }); return r.end(); }
      p = path.join(DIST, p.replace(/^\/stemlab\//, '/'));
      if (p.endsWith(path.sep)) p += 'index.html';
      if (!p.startsWith(DIST) || !fs.existsSync(p)) { r.writeHead(404); return r.end(); }
      r.writeHead(200, { 'content-type': TYPES[path.extname(p)] || 'application/octet-stream', 'content-length': fs.statSync(p).size });
      fs.createReadStream(p).pipe(r);
    }).listen(port, '127.0.0.1', () => ok(s));
  });
}
module.exports = serve;
if (require.main === module) serve(+process.argv[2] || 8000).then((s) => console.log('http://127.0.0.1:' + s.address().port + '/stemlab/'));
