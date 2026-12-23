"""Just enough of FastAPI for app/server.py: the decorators record routes and dispatch() calls them directly."""
import inspect
import re
import sys

_BACKGROUND = {}


class HTTPException(Exception):
    def __init__(self, status_code, detail=""):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


class FastAPI:
    def __init__(self, **kw):
        self.routes = []

    def _route(self, method, path):
        def add(fn):
            rx = re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", path.replace(".", r"\.")) + "$")
            self.routes.append((method, rx, fn))
            return fn
        return add

    def get(self, path):
        return self._route("GET", path)

    def post(self, path):
        return self._route("POST", path)

    def delete(self, path):
        return self._route("DELETE", path)

    def add_middleware(self, *a, **k):
        pass

    def mount(self, *a, **k):
        pass


class _Default:
    def __init__(self, default=None, **kw):
        self.default = default


File = Form = _Default


class UploadFile:
    def __init__(self, path, filename):
        self.filename, self._f = filename, open(path, "rb")

    async def read(self, n=-1):
        return self._f.read(n)


from .responses import FileResponse  # noqa: E402


def run_background(path):
    task = _BACKGROUND.pop(path, None)
    if task:
        task.func(*task.args)


def dispatch(app, method, path, query, body, files):
    import json
    for m, rx, fn in app.routes:
        hit = m == method and rx.match(path)
        if not hit:
            continue
        data = json.loads(body) if body else {}
        g = vars(sys.modules[fn.__module__])
        kw = {}
        for name, p in inspect.signature(fn).parameters.items():
            ann = p.annotation if isinstance(p.annotation, str) else getattr(p.annotation, "__name__", "")
            model = g.get(ann)
            default = p.default.default if isinstance(p.default, _Default) else p.default
            if name in hit.groupdict():
                kw[name] = hit.group(name)
            elif hasattr(model, "__fields_shim__"):
                kw[name] = model(**data)
            elif name == "files":
                kw[name] = files or []
            elif name == "file":
                kw[name] = None
            else:
                v = query.get(name, data.get(name, default))
                kw[name] = int(v) if ann == "int" else float(v) if ann == "float" else v
        res = fn(**kw)
        if inspect.iscoroutine(res):
            try:
                res.send(None)
                raise RuntimeError("unexpected await")
            except StopIteration as done:
                res = done.value
        if isinstance(res, FileResponse) and res.background:
            _BACKGROUND[str(res.path)] = res.background
        return res
    raise HTTPException(404, "Not found")
