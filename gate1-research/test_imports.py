"""Catch transitive import changes in replay stages outside fast unit tests."""

import ast
import importlib
from pathlib import Path


def test_local_imports():
    here = Path(__file__).parent
    modules = {path.stem for path in here.glob("*.py")}
    for path in sorted(here.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.ImportFrom) or node.module not in modules:
                continue
            origin = importlib.import_module(node.module)
            for item in node.names:
                assert hasattr(origin, item.name), (path, node.lineno, node.module, item.name)
