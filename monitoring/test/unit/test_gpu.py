"""
Unit tests for the GPU sampler, with NVML replaced by fakes.

No GPU is touched: every NVML call the sampler makes is patched, and the
sampling interval is long enough that the background thread never takes a
reading of its own. What is pinned is what reaches the charts -- which
readings exist on a device that does not report all of them, and how a
window's samples are summarised (the mean, except the SM clock's minimum and
the memory peak, which are what show throttling and an approaching OOM).
"""

from __future__ import annotations

from types import SimpleNamespace

import pynvml
import pytest

from src.gpu import GpuSampler


class FakeNvml:
    """The NVML calls `gpu.py` makes, answering like a vGPU: no temperature, no power."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.shutdowns = 0
        monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
        monkeypatch.setattr(pynvml, "nvmlShutdown", self._shutdown)
        monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByUUID", lambda uuid: "handle")
        monkeypatch.setattr(
            pynvml,
            "nvmlDeviceGetUtilizationRates",
            lambda handle: SimpleNamespace(gpu=50, memory=20),
        )
        monkeypatch.setattr(pynvml, "nvmlDeviceGetClockInfo", lambda handle, clock: 1410)
        monkeypatch.setattr(
            pynvml, "nvmlDeviceGetMemoryInfo", lambda handle: SimpleNamespace(used=4 * 2**30)
        )
        monkeypatch.setattr(pynvml, "nvmlDeviceGetTemperature", self._not_supported)
        monkeypatch.setattr(pynvml, "nvmlDeviceGetPowerUsage", self._not_supported)

    def _shutdown(self) -> None:
        self.shutdowns += 1

    @staticmethod
    def _not_supported(*args):
        raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)


@pytest.fixture
def nvml(monkeypatch: pytest.MonkeyPatch) -> FakeNvml:
    return FakeNvml(monkeypatch)


@pytest.fixture
def sampler(nvml: FakeNvml):
    sampler = GpuSampler("GPU-test", interval_seconds=3600)
    yield sampler
    sampler.close()


def add_samples(sampler: GpuSampler, **values: list[float]) -> None:
    with sampler._lock:
        for name, readings in values.items():
            sampler._samples[name].extend(readings)


def test_readings_the_device_does_not_report_are_left_out(sampler: GpuSampler) -> None:
    assert set(sampler._readings) == {
        "utilization_pct",
        "memory_bandwidth_pct",
        "sm_clock_mhz",
        "memory_used_gib",
    }


def test_each_reading_is_converted_to_its_charted_unit(sampler: GpuSampler) -> None:
    readings = {name: read() for name, read in sampler._readings.items()}
    assert readings == {
        "utilization_pct": 50.0,
        "memory_bandwidth_pct": 20.0,
        "sm_clock_mhz": 1410.0,
        "memory_used_gib": 4.0,
    }


def test_a_window_is_summarised_by_mean_minimum_and_peak(sampler: GpuSampler) -> None:
    add_samples(
        sampler,
        utilization_pct=[40.0, 60.0, 80.0],
        sm_clock_mhz=[1410.0, 1200.0, 1410.0],
        memory_used_gib=[10.0, 31.5, 12.0],
    )
    summary = sampler.drain()
    assert summary["gpu/utilization_pct"] == pytest.approx(60.0)
    assert summary["gpu/sm_clock_mhz"] == pytest.approx(1340.0)
    assert summary["gpu/sm_clock_min_mhz"] == pytest.approx(1200.0)
    assert summary["gpu/memory_used_gib"] == pytest.approx(31.5)
    assert "gpu/memory_bandwidth_pct" not in summary  # no samples, no point


def test_draining_starts_a_new_window(sampler: GpuSampler) -> None:
    add_samples(sampler, utilization_pct=[90.0])
    assert sampler.drain() == {"gpu/utilization_pct": 90.0}
    assert sampler.drain() == {}
    add_samples(sampler, utilization_pct=[10.0])
    assert sampler.drain() == {"gpu/utilization_pct": 10.0}


def test_a_failed_reading_is_raised_by_the_next_drain(sampler: GpuSampler) -> None:
    sampler._error = pynvml.NVMLError(pynvml.NVML_ERROR_GPU_IS_LOST)
    with pytest.raises(pynvml.NVMLError):
        sampler.drain()


def test_close_stops_the_thread_and_shuts_nvml_down(nvml: FakeNvml) -> None:
    sampler = GpuSampler("GPU-test", interval_seconds=3600)
    sampler.close()
    assert not sampler._thread.is_alive()
    assert nvml.shutdowns == 1
