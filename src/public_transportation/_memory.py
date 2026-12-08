"""Process and system memory observations in bytes."""

from __future__ import annotations

import ctypes
import os
import sys
from functools import cache
from pathlib import Path


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


@cache
def _windows_kernel():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_uint32,
    ]
    kernel.K32GetProcessMemoryInfo.restype = ctypes.c_int32
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatus)]
    kernel.GlobalMemoryStatusEx.restype = ctypes.c_int32
    return kernel


def _windows_working_set_bytes() -> tuple[int, int]:
    kernel = _windows_kernel()
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not kernel.K32GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.WorkingSetSize, counters.PeakWorkingSetSize


def peak_rss_bytes() -> int:
    """Return the high-water mark for this process's resident memory."""
    if sys.platform == "win32":
        return _windows_working_set_bytes()[1]

    import resource

    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak if sys.platform == "darwin" else peak * 1024


def optional_peak_rss_bytes() -> int | None:
    """Keep the Unix fallback for platforms without process RSS telemetry."""
    # A Windows API failure must not silently bypass a configured RSS guard.
    if sys.platform == "win32":
        return peak_rss_bytes()
    try:
        return peak_rss_bytes()
    except (ImportError, OSError, ValueError):
        return None


def current_rss_bytes() -> int | None:
    """Use current RSS on Windows and Linux, and peak RSS elsewhere."""
    if sys.platform == "win32":
        return _windows_working_set_bytes()[0]
    if sys.platform.startswith("linux"):
        try:
            fields = Path("/proc/self/statm").read_text(encoding="ascii").split()
            return int(fields[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            return None
    return optional_peak_rss_bytes()


def available_physical_memory_bytes() -> int | None:
    """Return the available physical memory estimate, when exposed by the OS."""
    try:
        if sys.platform == "win32":
            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            if not _windows_kernel().GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            value = status.ullAvailPhys
        else:
            pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            value = pages * page_size
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return value if value > 0 else None
