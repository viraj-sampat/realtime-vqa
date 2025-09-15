import time
import torch


class FPSTracker:
    def __init__(self, avg_over=30):
        self.avg_over = avg_over
        self.times = []
        self._start = None

    def tick(self):
        self._start = time.time()

    def tock(self):
        if self._start is None: return
        dt = time.time() - self._start
        self.times.append(dt)
        if len(self.times) > self.avg_over:
            self.times.pop(0)
        self._start = None

    @property
    def fps(self):
        if not self.times: return 0.0
        return 1.0 / (sum(self.times) / len(self.times))


def get_device(name: str):
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
