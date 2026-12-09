"""Durable publication of a flushed, closed file staged beside its target."""

from __future__ import annotations

import ctypes
import os
import sys
from functools import cache
from pathlib import Path

_MOVEFILE_REPLACE_EXISTING = 0x1
_MOVEFILE_WRITE_THROUGH = 0x8


@cache
def _windows_move_file_ex():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    move = kernel.MoveFileExW
    move.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32)
    move.restype = ctypes.c_int32
    return move


def durable_replace(source: str | Path, destination: Path) -> None:
    """Publish an already fsynced file by an atomic, durable replacement.

    Callers stage the file in the destination directory and close it before
    publication. On POSIX, synchronize that directory after renaming. Windows
    uses the native write-through rename; no cross-volume copy is allowed.
    """
    if sys.platform == "win32":
        move = _windows_move_file_ex()
        flags = _MOVEFILE_REPLACE_EXISTING | _MOVEFILE_WRITE_THROUGH
        if not move(os.fspath(source), os.fspath(destination), flags):
            raise ctypes.WinError(ctypes.get_last_error())
        return

    os.replace(source, destination)
    directory_fd = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
