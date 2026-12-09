from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from public_transportation import _durable_io


def test_durable_replace_publishes_a_flushed_file(tmp_path):
    target = tmp_path / "current.json"
    target.write_bytes(b"old")
    staged = tmp_path / ".current.tmp"
    with staged.open("wb") as stream:
        stream.write(b"new")
        stream.flush()
        os.fsync(stream.fileno())

    _durable_io.durable_replace(staged, target)

    assert target.read_bytes() == b"new"
    assert not staged.exists()


@pytest.mark.parametrize("synchronization_fails", [False, True])
def test_posix_replaces_then_syncs_the_parent(tmp_path, monkeypatch, synchronization_fails):
    staged = tmp_path / ".current.tmp"
    target = tmp_path / "current.json"
    calls = []

    def fsync(fd):
        calls.append(("fsync", fd))
        if synchronization_fails:
            raise OSError("directory sync failed")

    monkeypatch.setattr(_durable_io, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        _durable_io,
        "os",
        SimpleNamespace(
            O_RDONLY=os.O_RDONLY,
            replace=lambda source, dest: calls.append(("replace", source, dest)),
            open=lambda path, flags: calls.append(("open", path, flags)) or 17,
            fsync=fsync,
            close=lambda fd: calls.append(("close", fd)),
        ),
    )

    if synchronization_fails:
        with pytest.raises(OSError, match="directory sync failed"):
            _durable_io.durable_replace(staged, target)
    else:
        _durable_io.durable_replace(staged, target)
    assert calls == [
        ("replace", staged, target),
        ("open", tmp_path, os.O_RDONLY),
        ("fsync", 17),
        ("close", 17),
    ]


@pytest.mark.parametrize("success", [True, False])
def test_windows_uses_write_through_and_propagates_errors(tmp_path, monkeypatch, success):
    staged = tmp_path / ".current.tmp"
    target = tmp_path / "current.json"
    calls = []

    def move(source, destination, flags):
        calls.append((source, destination, flags))
        return success

    monkeypatch.setattr(_durable_io, "sys", SimpleNamespace(platform="win32"))
    # Only path conversion is allowed: no os.replace or directory fsync fallback.
    monkeypatch.setattr(_durable_io, "os", SimpleNamespace(fspath=os.fspath))
    monkeypatch.setattr(_durable_io, "_windows_move_file_ex", lambda: move)
    monkeypatch.setattr(
        _durable_io,
        "ctypes",
        SimpleNamespace(
            get_last_error=lambda: 5,
            WinError=lambda code: PermissionError(code, "write-through rename failed"),
        ),
    )

    if success:
        _durable_io.durable_replace(staged, target)
    else:
        with pytest.raises(PermissionError, match="write-through rename failed"):
            _durable_io.durable_replace(staged, target)
    assert calls == [(str(staged), str(target), 0x1 | 0x8)]
