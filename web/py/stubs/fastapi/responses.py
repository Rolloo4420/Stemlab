class FileResponse:
    def __init__(self, path, media_type="application/octet-stream", filename=None, background=None, headers=None):
        self.path, self.media_type, self.filename, self.background = path, media_type, filename, background


class JSONResponse:
    def __init__(self, content=None, **kw):
        self.content = content


class HTMLResponse(JSONResponse):
    pass
