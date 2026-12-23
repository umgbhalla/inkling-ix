import time


class Cache:
    def __init__(self, size, ttl, clock=time.monotonic):
        self.size = size
        self.ttl = ttl
        self.clock = clock
        self.data = {}

    def put(self, key, value, ttl=None):
        self.data[key] = value

    def get(self, key, default=None):
        return self.data.get(key, default)
