import json

from ss.report import topic1, topic2


def test_topic1_writes_outputs(tmp_path):
    topic1(tmp_path, animate=False)
    for name in ("t1_convergence", "t1_floor", "t1_alpha"):
        assert (tmp_path / "img" / f"{name}.png").exists()
    data = json.loads((tmp_path / "data" / "t1.json").read_text())
    assert {"sklearn_match", "floor", "ceiling", "missing_class_draws", "alpha", "newton_iters",
            "gd_iters_to_1e-3"} <= data.keys()
    assert len(data["floor"]["per_seed"]) == 20
    m = json.loads((tmp_path / "data" / "digits_map.json").read_text())
    assert len(m["xy"]) == len(m["y"]) == len(m["pixels"]) == 1797 and len(m["pixels"][0]) == 64


def test_topic2_writes_outputs(tmp_path):
    topic2(tmp_path, animate=False, seeds=range(2), sweep=(0.75, 0.95))
    for name in ("t2_rounds", "t2_gain", "t2_threshold"):
        assert (tmp_path / "img" / f"{name}.png").exists()
    data = json.loads((tmp_path / "data" / "t2.json").read_text())
    assert {"threshold", "k_best", "sweep", "sklearn_match"} <= data.keys()
    for crit in ("threshold", "k_best"):
        d = data[crit]
        assert {"acc", "gain", "wins", "pseudo"} <= d.keys()
        assert d["acc"]["min"] <= d["acc"]["mean"] <= d["acc"]["max"]
        assert 0 <= d["wins"] <= 2 and len(d["gain"]["per_seed"]) == 2
        assert all(0 <= r["wrong"] <= r["added"] for r in d["pseudo"])
        assert 0.1 <= d["top_class_share"] <= 1  # share of pseudo-labels given to the top digit
    assert data["sklearn_match"]["draws"] == 2 * 2
    assert len(data["sweep"]["thresholds"]) == len(data["sweep"]["acc"]) == 2
