import json

from ss.report import topic1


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
