class BackgroundTask:
    def __init__(self, func, *args):
        self.func, self.args = func, args
