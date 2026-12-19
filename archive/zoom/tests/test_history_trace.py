from experiments.history_trace import inspect, trace


def test_distinguish_direct_binding_copy_label_and_unrelated_uses():
    sources = {
        "t": trace(b'from src.attention_flow import read_head\nread_head(q,k,v,n,mode="ddim")\n'),
        "s": trace(b'OUT / "library" / "gate.npz"\n'),
        "u": trace(b'v = diffusion(x)\nf = load_other_model("gateXnpz")\n'),
        "v": trace(b"from src.field import generate\nimport bookfield.src.field"),
    }
    names = {
        "zoom/experiments/flow.py": "t",
        "zoom/src/s.py": "s",
        "zoom/native/test.cpp": "u",
        "zoom/output/copy.npy": "z",
        "zoom/evidence/REPORT.md": "t",
        "zoom/src/read.py": "v",
    }
    totals, hits = inspect(names, sources, {"z": "baseline"})
    assert totals["reports"] == 1 and totals["implementation"] == 4
    assert totals["copies"] == 1
    assert totals["attention_weights"] == totals["attention_flow"] == totals["ddim"] == 1
    assert totals["book_module"] == totals["old_solver"] == 1
    assert all(r[0] != "zoom/native/test.cpp" for r in hits)
    assert ("zoom/output/copy.npy", "z", "exact_copy", "baseline") in hits


def test_explicit_study_and_reused_coefficients():
    raw = trace(
        b'previous = root / "bookfield"\n\npath = previous / "output" / f"{book}-responses.npz"'
    )
    assert raw["project"] == (1,) and raw["archive"] == (3,) and not raw["attention_weights"]
