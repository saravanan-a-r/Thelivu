"""Resource readings of the running process, reported by every server at GET /stats."""
from __future__ import annotations

import resource
import sys
import time

import psutil

_process = psutil.Process()
_started = time.time()


def process_stats() -> dict:
    """Memory (bytes) and CPU time of this process, and GPU memory when PyTorch uses CUDA."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak = usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024   # Linux reports KiB
    stats = {
        "uptime_s": round(time.time() - _started, 3),
        "rss_bytes": _process.memory_info().rss,
        "peak_rss_bytes": peak,
        "cpu_user_s": usage.ru_utime,
        "cpu_system_s": usage.ru_stime,
        "threads": _process.num_threads(),
    }
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        stats["gpu_allocated_bytes"] = torch.cuda.memory_allocated()
        stats["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        stats["gpu_reserved_bytes"] = torch.cuda.memory_reserved()
    return stats


class Stopwatch:
    """Named durations in milliseconds: `with watch("search"): ...`."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}
        self._started = time.perf_counter()

    def __call__(self, name: str) -> _Lap:
        return _Lap(self, name)

    def total(self) -> float:
        return (time.perf_counter() - self._started) * 1000


class _Lap:
    def __init__(self, watch: Stopwatch, name: str):
        self.watch, self.name = watch, name

    def __enter__(self) -> None:
        self.started = time.perf_counter()

    def __exit__(self, *_: object) -> None:
        elapsed = (time.perf_counter() - self.started) * 1000
        self.watch.ms[self.name] = self.watch.ms.get(self.name, 0.0) + elapsed
