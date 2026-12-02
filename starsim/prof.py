"""Tiny section timer.  With profiling on, each section waits for the GPU to
finish (ti.sync) so the times are real; with it off it costs nothing."""
import time
import taichi as ti


class Prof:
    def __init__(self, on=False):
        self.on = on; self.t = {}; self.n = 0; self._last = None

    def start(self):
        if self.on:
            ti.sync(); self._last = time.perf_counter()

    def lap(self, name):
        if self.on:
            ti.sync(); now = time.perf_counter()
            self.t[name] = self.t.get(name, 0.0) + now - self._last
            self._last = now

    def step_done(self):
        self.n += 1

    def report(self, reset=True):
        if not self.on or self.n == 0:
            return ""
        tot = sum(self.t.values())
        parts = "  ".join(f"{k} {v / self.n * 1e3:.1f}" for k, v in sorted(self.t.items(), key=lambda kv: -kv[1]))
        s = f"[profile] {tot / self.n * 1e3:.1f} ms/step over {self.n} steps:  {parts}  (ms)"
        if reset:
            self.t = {}; self.n = 0
        return s
