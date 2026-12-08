"""Stage timing and GPU memory: torch peak allocation per stage plus NVML sampling (catches external processes)."""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class _NvmlSampler:
    def __init__(self, period: float = 0.2):
        self.period = period
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nv = pynvml
        except Exception:
            self._nv = None

    def _run(self):
        while not self._stop.is_set():
            try:
                used = self._nv.nvmlDeviceGetMemoryInfo(self._h).used / 2**20
                self.peak_mb = max(self.peak_mb, used)
            except Exception:
                pass
            self._stop.wait(self.period)

    def start(self):
        if self._nv is None:
            return self
        self.peak_mb = 0.0
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> float | None:
        if self._nv is None or self._thread is None:
            return None
        self._stop.set()
        self._thread.join()
        return self.peak_mb


class Profiler:
    """with prof.stage("name"): ...  ->  prof.records: [{stage, seconds, torch_peak_mb, nvml_peak_mb}]"""

    def __init__(self, log=print):
        self.records: list[dict] = []
        self.log = log
        self.t0 = time.time()
        self.baseline_mb = None
        s = _NvmlSampler()
        if s._nv is not None:
            self.baseline_mb = s._nv.nvmlDeviceGetMemoryInfo(s._h).used / 2**20

    @contextmanager
    def stage(self, name: str):
        import torch
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        s = _NvmlSampler().start()
        t = time.time()
        try:
            yield
        finally:
            if cuda:
                torch.cuda.synchronize()
            rec = {"stage": name, "seconds": round(time.time() - t, 2),
                   "torch_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
                   "nvml_peak_mb": None}
            nv = s.stop()
            if nv is not None:
                rec["nvml_peak_mb"] = round(nv, 1)
            self.records.append(rec)

    def summary(self) -> dict:
        tp = [r["torch_peak_mb"] for r in self.records if r["torch_peak_mb"] is not None]
        nv = [r["nvml_peak_mb"] for r in self.records if r["nvml_peak_mb"] is not None]
        return {"total_seconds": round(sum(r["seconds"] for r in self.records), 1),
                "wall_seconds": round(time.time() - self.t0, 1),
                "torch_peak_mb": max(tp) if tp else None,
                "nvml_peak_mb": max(nv) if nv else None,
                "nvml_baseline_mb": None if self.baseline_mb is None else round(self.baseline_mb, 1),
                "stages": self.records}

    def save(self, path: Path):
        Path(path).write_text(json.dumps(self.summary(), indent=1, ensure_ascii=False), encoding="utf-8")
