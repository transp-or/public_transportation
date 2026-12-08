"""Process memory units and platform-specific readings."""

import ctypes
import sys
from types import SimpleNamespace

import pytest

from public_transportation import _memory


def test_native_process_memory_readings_are_positive():
    assert _memory.peak_rss_bytes() > 0
    assert _memory.current_rss_bytes() > 0
    if sys.platform == "win32":
        current, peak = _memory._windows_working_set_bytes()
        assert 0 < current <= peak
        assert _memory.available_physical_memory_bytes() > 0


@pytest.mark.parametrize(("platform", "expected"), [("darwin", 12345), ("linux", 12641280)])
def test_unix_peak_rss_units(platform, expected, monkeypatch):
    monkeypatch.setattr(_memory, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setitem(
        sys.modules,
        "resource",
        SimpleNamespace(
            RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=12345)
        ),
    )

    assert _memory.peak_rss_bytes() == expected


def test_windows_reports_current_peak_and_available_bytes_without_resource(monkeypatch):
    monkeypatch.setattr(_memory, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setitem(sys.modules, "resource", None)
    current_bytes, peak_bytes, available_bytes = (3 * 1024**3, 5 * 1024**3, 7 * 1024**3)

    def read_process(handle, pointer, length):
        counters = ctypes.cast(
            pointer, ctypes.POINTER(_memory._ProcessMemoryCounters)
        ).contents
        assert handle == 17
        assert length == counters.cb == ctypes.sizeof(counters)
        counters.WorkingSetSize = current_bytes
        counters.PeakWorkingSetSize = peak_bytes
        return 1

    def read_system(pointer):
        status = ctypes.cast(pointer, ctypes.POINTER(_memory._MemoryStatus)).contents
        assert status.dwLength == ctypes.sizeof(status)
        status.ullAvailPhys = available_bytes
        return 1

    monkeypatch.setattr(
        _memory,
        "_windows_kernel",
        lambda: SimpleNamespace(
            GetCurrentProcess=lambda: 17,
            K32GetProcessMemoryInfo=read_process,
            GlobalMemoryStatusEx=read_system,
        ),
    )

    assert _memory.current_rss_bytes() == current_bytes
    assert _memory.peak_rss_bytes() == peak_bytes
    assert _memory.optional_peak_rss_bytes() == peak_bytes
    assert _memory.available_physical_memory_bytes() == available_bytes


def test_windows_rss_failure_is_not_a_missing_observation(monkeypatch):
    monkeypatch.setattr(_memory, "sys", SimpleNamespace(platform="win32"))

    def fail():
        raise OSError("memory counters unavailable")

    monkeypatch.setattr(_memory, "_windows_working_set_bytes", fail)

    with pytest.raises(OSError, match="memory counters unavailable"):
        _memory.optional_peak_rss_bytes()
    with pytest.raises(OSError, match="memory counters unavailable"):
        _memory.current_rss_bytes()
