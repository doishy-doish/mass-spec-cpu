"""heartbeat.py — step-level observability for long builds (stdlib only).

Two uses:
  HB.mark("phase_name", key=value, ...)   # one timestamped line: t, RSS, free disk + phase
  hb = HB.Heartbeat(every=20.0, tag="..."); hb.start() ... hb.stop()
      # background thread printing "[hb] alive" every N sec so a silent hang
      # still shows signs of life; a host death leaves a last-known-state line.

Never raises: every reading is guarded so observability can never break a build.
"""
from __future__ import annotations

import shutil
import sys
import threading
import time

_T0 = time.time()


def _rss_mb() -> float:
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KB, macOS reports bytes
        if sys.platform == "darwin":
            rss = rss / (1024 * 1024)
        else:
            rss = rss / 1024
        return rss
    except Exception:
        return -1.0


def _disk_free_gb(path: str = ".") -> float:
    try:
        return shutil.disk_usage(path).free / 1e9
    except Exception:
        return -1.0


def mark(step: str, **kv) -> None:
    try:
        el = time.time() - _T0
        extra = (" " + " ".join(f"{k}={v}" for k, v in kv.items())) if kv else ""
        print(f"[hb] t={el:8.1f}s rss={_rss_mb():8.0f}MB disk={_disk_free_gb():6.1f}GB :: {step}{extra}",
              flush=True)
    except Exception:
        pass


class Heartbeat(threading.Thread):
    daemon = True

    def __init__(self, every: float = 20.0, tag: str = "") -> None:
        super().__init__()
        self.every = every
        self.tag = tag
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.wait(self.every):
            mark(("alive " + self.tag).strip())

    def stop(self) -> None:
        self._stop.set()
