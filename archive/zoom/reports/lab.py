"""Assemble the standalone, local-only reader. No third-party module required."""

import csv
import json

from .books import OUT, ROOT, WORKS, export

LAB = ROOT / "lab"
FILE = OUT / "Vectorai-Zoom.html"
METRICS = {
    "mixed_0.015": "Adaptive exit",
    "direct_0.015": "Direct confidence exit",
    "fixed8": "Eight fixed reads",
    "fixed4": "Four fixed reads",
    "fixed2": "Two fixed reads",
    "fixed1": "One fixed read",
    "fixed8r": "Eight reads with learned locations",
    "prior_0.0": "Conservative verification",
    "only": "Location prediction alone",
}
RANKINGS = {
    "topic_probability_per_word": "Probability per word",
    "mixed_topic": "Same score without length",
    "local_complete_1": "Discounted completion rule",
    "local": "Local relevance",
    "mixed": "Hybrid retrieval",
    "late": "Late interaction",
    "bm": "BM25",
}


def table(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def experiment_data():
    rows = {r["method"]: r for r in table("lens")}
    paired = {r["baseline"]: r for r in table("lens_diff") if r["method"] == "mixed_0.015"}
    timing = {}
    for method, title in METRICS.items():
        r = rows[method]
        data = dict(title=title, **{v: float(r[v]) for v in ("seconds", "reads", "f1", "hit")})
        if method in paired:
            data["interval"] = {k: float(paired[method][k]) for k in ("ratio", "lo", "hi")}
        timing[method] = data
    novels = {}
    scores = {(r["method"], int(r["cap"])): r for r in table("volume_limits_test")}
    for cap in (128, 256, 512, 1024, 2048, 4096):
        novels[cap] = [
            dict(
                title=title,
                **{v: float(scores[(method, cap)][v]) for v in ("full", "any", "words", "shown")},
            )
            for method, title in RANKINGS.items()
        ]
    interval = next(
        r
        for r in table("volume_limits_test_diff")
        if r["cap"] == "1024"
        and r["method"] == "topic_probability_per_word"
        and r["control"] == "mixed_topic"
    )
    assert [round(100 * float(interval[k]), 2) for k in ("lo", "hi")] == [1.67, 3.96]
    return dict(novels=novels, timing=timing)


def render():
    page = (LAB / "index.html").read_text()
    d = dict(books=[export(k) for k in WORKS], **experiment_data())
    for slot, name in [("STYLE", "lab.css"), ("ENGINE", "reader.js"), ("APP", "app.js")]:
        body = (LAB / name).read_text()
        assert "</script>" not in body
        page = page.replace("/*" + slot + "*/", body)
    data = json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = page.replace("/*DATA*/", data)
    assert "/*" not in page.split("</head>")[0]
    return page


if __name__ == "__main__":
    FILE.write_text(render())
    print(FILE.name, FILE.stat().st_size, "bytes")
