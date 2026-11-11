"""System metrics sampler: one row per second in a background thread."""

import threading
import time

import psutil


class SystemSampler:
    """Record process CPU%, cumulative CPU time and RSS once per second."""

    def __init__(self, interval=1.0, on_row=None):
        self.interval = float(interval)
        self.on_row = on_row  # called with each row as it is sampled (streaming)
        self.rows = []
        self._stop = threading.Event()
        self._thread = None
        self._process = psutil.Process()

    def _run(self):
        """Sample loop; runs until stop() is called."""
        self._process.cpu_percent(None)  # prime the counter
        start = time.time()
        while not self._stop.wait(self.interval):
            cpu_times = self._process.cpu_times()
            row = {
                "time": round(time.time() - start, 2),
                "cpu_percent": self._process.cpu_percent(None),
                "cpu_time_seconds": round(cpu_times.user + cpu_times.system, 3),
                "ram_mb": round(self._process.memory_info().rss / 1e6, 2),
            }
            self.rows.append(row)
            if self.on_row is not None:
                try:
                    self.on_row(row)
                except Exception:
                    pass

    def start(self):
        """Start sampling in a daemon thread."""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop sampling and return the collected rows."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval * 2)
        return self.rows