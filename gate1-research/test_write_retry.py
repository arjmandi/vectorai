"""Exercise partial writes, path boundaries and restoration of the host environment."""

import errno
from pathlib import Path

import pytest
from write_retry import local_io, protected


def test_short_write(tmp_path):
    trial = tmp_path / "test"
    pauses = []

    def partial(path, data):
        if not pauses:
            path.write_bytes(data[:1])
            raise OSError(errno.ENOSPC, "No space")
        return path.write_bytes(data)

    assert protected(partial, tmp_path.resolve(), pauses.append)(trial, b"abc") == 3
    assert pauses == [1] and trial.read_bytes() == b"abc"


@pytest.mark.parametrize(
    "reason,inside,n", [(errno.EACCES, True, 0), (errno.ENOSPC, False, 0), (errno.ENOSPC, True, 2)]
)
def test_retry_limit(tmp_path, reason, inside, n):
    root = tmp_path / "out"
    root.mkdir()
    pauses = []

    def bad(path):
        raise OSError(reason, "failed")

    with pytest.raises(OSError) as exc:
        protected(bad, root.resolve(), pauses.append, 3)((root if inside else tmp_path) / "case")
    assert exc.value.errno == reason and len(pauses) == n


def test_normal(tmp_path):
    f = Path.write_bytes
    pauses = []
    with local_io(tmp_path.resolve(), pauses.append):
        p = tmp_path / "x" / "y"
        p.mkdir(parents=True, exist_ok=True)
        a = p / "a"
        b = p / "b"
        assert a.write_bytes(b"ok") == 2
        assert b.write_text("temp") == 4
        a.replace(b)
        assert b.read_text() == "ok" and not a.exists()
    assert f is Path.write_bytes and not pauses
