"""Assemble the live pilot directly from policies selected on development articles."""

import json

from src.data import OUT

from .lens_live import controls


def read(stem):
    return json.loads((OUT / (stem + ".json")).read_text())


def plan():
    tests = controls()
    tests.update(only=dict(only=True))
    for k in [1, 2, 4, 8]:
        tests[f"fixed{k}r"] = dict(gain=2.0, defer=f"fixed{k}")
    direct = read("reorder_main")
    for k in ["prior_0.0", "mixed_0.0", "direct_0.0", "mixed_0.01", "direct_0.01"]:
        tests[k] = direct[k]
    challenges = read("competition_main")
    for k in ["joint_0.0", "joint_0.01", "token_0.01"]:
        tests[k] = dict(competition=challenges[k])
    tests["fixed_token1"] = dict(competition=challenges["token_0.01"], fixed_verify=1)
    tests["joint_block"] = dict(competition=challenges["joint_0.0"], schedule=[1, 2, 4, 8])
    tests["joint_eight"] = dict(competition=challenges["joint_0.0"], fixed_verify=8)
    clip = read("clip_main")["all_0.01"]
    clip["probe"] = read("clip_main_jobs")[clip.pop("job")]
    tests["ribbon"] = clip
    c = read("crop_main")
    params = read("crop_main_settings")
    for k in [
        "adaptive_0.0",
        "adaptive_0.01",
        "flow_0.01",
        "simple_0.01",
        "width_0.0",
        "width_0.01",
        "no_exit_0.01",
    ]:
        if k not in c:
            continue
        v = c[k].copy()
        job = v.pop("job")
        assert params[job]
        v["crop"] = params[job]
        if v not in tests.values():
            tests["crop_" + k] = v
    return tests


if __name__ == "__main__":
    cfg = plan()
    (OUT / "lens_pilot.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(len(cfg))
