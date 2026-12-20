"""Independent and digest-checked host copies, including unsafe destinations."""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import qa_copy_on_write as host

from common import digest


def test_reject_unsafe(tmp_path):
    a = tmp_path / "a"
    a.write_bytes(b"fixed")
    with pytest.raises(ValueError):
        host.copy_public(a, tmp_path / "other", {a: digest(a)})
    with tempfile.TemporaryDirectory(prefix="va-local-qa-") as root:
        f = Path(root) / "a"
        f.symlink_to(a)
        with pytest.raises(ValueError):
            host.copy_public(a, f, {a: digest(a)})


def test_scoped(monkeypatch):
    monkeypatch.setattr(host.sys, "platform", "darwin")
    monkeypatch.setattr(host.qa_isolate, "assets", lambda: [])
    assert host.qa_isolate.shutil is shutil
    with pytest.raises(ZeroDivisionError):
        with host.local_copies():
            assert host.qa_isolate.shutil is not shutil
            _ = 1 / 0
    assert host.qa_isolate.shutil is shutil


@pytest.mark.skipif(sys.platform != "darwin", reason="APFS local host")
def test_independent():
    with (
        tempfile.TemporaryDirectory() as src,
        tempfile.TemporaryDirectory(prefix="va-local-qa-") as root,
    ):
        a = Path(src) / "public"
        a.write_bytes(b"abc" * 1000)
        dst = Path(root) / "public"
        host.copy_public(a, dst, {a: digest(a)})
        assert dst.read_bytes() == a.read_bytes() and not os.path.samefile(a, dst)
        dst.write_bytes(b"def")
        assert a.read_bytes() == b"abc" * 1000
