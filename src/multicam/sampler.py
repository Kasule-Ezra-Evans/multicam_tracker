"""System metrics sampler: one row per second in a background thread."""

import threading
import time

import psutil


class SystemSampler:
    """Record process CPU%, cumulative CPU time and RSS once per second."""

    def __init__(self, interval=1.0):
        self.interval = float(interval)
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
            self.rows.append({
                "time": round(time.time() - start, 2),
                "cpu_percent": self._process.cpu_percent(None),
                "cpu_time_seconds": round(cpu_times.user + cpu_times.system, 3),
                "ram_mb": round(self._process.memory_info().rss / 1e6, 2),
            })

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