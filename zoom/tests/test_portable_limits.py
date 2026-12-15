from experiments.portable import build
from experiments.portable import test_views as check_views


def test_relevant_focus():
    raw = " ".join(
        f"Then Mari read the library volume numbered {i} and took notes." for i in range(120)
    )
    x = dict(text=raw, chapters=[(0, len(raw.split()))], title="One chapter")
    b, _, _ = build(x, "source")
    result = check_views(b, dict(book=["Library."], chapters=[["Notes."]]))
    assert len(result) == 6 and all(0 <= z["clipped"] for z in result)
    assert any(z["clipped"] > 0 for z in result)
    assert all(r["words"] <= s["words"] for r, s in zip(result[:3], result[3:], strict=True))
