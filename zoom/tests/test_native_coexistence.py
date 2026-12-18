"""Independent extensions can share a Python class name in a combined service."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BEFORE = {
    "fans": "6c450cec01739661e46ec2cf78d272d532881cb8b6ec2a3bb007f5b82ff523b5",
    "glimpse": "a49e249d62b1d27eec2e36e1a9088d7a890a3962e714eb587a668f4de5fd0688",
    "river": "3b4169d5f51dec3fe4dd458b83b9a3a22bf411a8e745e8923402f4e20de65019",
    "latch": "f18e4c815514aeb10ea7c34ad6dbc28be273e20ecc5b55e6c156878b8fab310c",
    "novel": "f12329d69a83ac8d576c234d9886b08e8d27f0aca697ce96abfd608ebdb28425",
    "reciprocal": "70870f95438be4c33e84ff2d7b346219fd5d62741e259712bd8de360a978afd0",
    "kapok": "ad646e02f786d0efa64f38f3a53ab70234a9ab0d96bcd83cb6754a0a618411f4",
    "moringa": "f4149e7a9241bb41c2b8a4020d5293597c1cc3b3eaaf3adb29b774a45a218497",
}


@pytest.mark.parametrize("module", BEFORE)
def test_original_source_except_registration(module):
    b = (ROOT / "native" / (module + ".cpp")).read_bytes()
    assert b.count(b",py::module_local()") == 1
    original = b.replace(b",py::module_local()", b"")
    if module in ("kapok", "moringa"):
        original = b"".join(
            line
            for line in original.splitlines(keepends=True)
            if b" registers a different " not in line
        )
    assert hashlib.sha256(original).hexdigest() == BEFORE[module]


PROBE = """
import sys
from src.native import extension
from src.wordfield import engine
bindings=[
    ("fans","Tree","split"),("rates","Tree","read"),
    ("glimpse","Reader","batch"),("vertices","Reader","read"),
    ("river","Forest","read"),("spruce","Forest","predict"),
    ("novel","Index","insert"),("latch","Index","read"),
    ("reciprocal","Index","nodes"),("water","Index","search"),
    ("moringa","Planner","solve"),("oregano_place","Planner","solve"),
    ("kapok","Solver","apply"),("harmonic","Solver","bounded"),
    ("fennel","Page","fill"),("mulberry","Page","count"),
]
classes=set()
for k,c,method in bindings[::int(sys.argv[1])]:
    native=engine() if k=="novel" else extension(k)
    cls=getattr(native,c)
    assert cls not in classes and hasattr(cls,method)
    classes.add(cls)
assert len(classes)==16
"""


@pytest.mark.parametrize("order", [1, -1])
def test_load_all_together(order):
    subprocess.run([sys.executable, "-c", PROBE, str(order)], cwd=ROOT, check=True)
