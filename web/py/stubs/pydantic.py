class BaseModel:
    __fields_shim__ = True

    def __init__(self, **data):
        for name in type(self).__dict__.get("__annotations__", {}):
            setattr(self, name, data.get(name, getattr(type(self), name, None)))
