import json

from ss.report import _median_or_none, topic1, topic2, topic3, topic4, topic5, topic6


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


def test_topic3_writes_outputs(tmp_path):
    topic3(tmp_path, animate=False, seeds=range(2), gammas=(0.25, 20), ks=(5, 7))
    for name in ("t3_iterations", "t3_gain", "t3_sweep"):
        assert (tmp_path / "img" / f"{name}.png").exists()
    data = json.loads((tmp_path / "data" / "t3.json").read_text())
    assert {"knn", "rbf", "sweep", "sklearn_match"} <= data.keys()
    for kernel in ("knn", "rbf"):
        d = data[kernel]
        keys = {"acc", "gain", "wins", "n_iter", "converged", "unreachable", "closed_acc"}
        assert keys <= d.keys()
        assert d["acc"]["min"] <= d["acc"]["mean"] <= d["acc"]["max"]
        assert 0 <= d["wins"] <= 2 and 0 <= d["converged"] <= 2 and len(d["n_iter"]) == 2
    assert len(data["knn"]["acc_by_round"]) == 1000
    assert 0 <= data["rbf"]["nearest_label_agree"]["min"] <= 1
    assert data["rbf"]["closed_acc"] is None and 0.99 < data["rbf"]["self_weight_median"] <= 1
    assert data["sweep"]["gamma"]["values"] == [0.25, 20] and len(data["sweep"]["k"]["acc"]) == 2
    m = data["sklearn_match"]
    assert m["draws"] == 4 and m["exact"] + m["stop_ties"] == 4 and m["knn_tie_rows"] == 46
    assert m["max_dist_diff"] < 1e-9 and 0 <= m["sklearn_knn_acc_diff"] < 0.05


def test_topic4_writes_outputs(tmp_path):
    topic4(tmp_path, animate=False, seeds=range(2), alphas=(0.2, 0.9))
    for name in ("t4_rounds", "t4_gain", "t4_alpha"):
        assert (tmp_path / "img" / f"{name}.png").exists()
    data = json.loads((tmp_path / "data" / "t4.json").read_text())
    assert {"knn", "rbf", "sweep", "sklearn_match"} <= data.keys()
    for kernel in ("knn", "rbf"):
        d = data[kernel]
        keys = {"acc", "gain", "wins", "vs_prop", "n_iter", "converged", "overruled",
                "unreachable", "closed_acc", "acc_by_round", "prop_acc_by_round"}
        assert keys <= d.keys()
        assert d["acc"]["min"] <= d["acc"]["mean"] <= d["acc"]["max"]
        assert 0 <= d["wins"] <= 2 and 0 <= d["vs_prop"]["wins"] <= 2
        assert d["vs_prop"]["min"] <= d["vs_prop"]["mean"] <= d["vs_prop"]["max"]
        assert len(d["acc_by_round"]) == 30 and len(d["prop_acc_by_round"]) == 1000
        assert 0 <= d["converged"] <= 2 and d["overruled"] >= 0
        assert d["zero_rows"] >= d["unreachable"] - 1e-9
    assert data["knn"]["closed_acc"] is not None
    assert data["sweep"]["alpha"]["values"] == [0.2, 0.9]
    assert len(data["sweep"]["alpha"]["knn"]) == 2 and len(data["sweep"]["alpha"]["rbf"]) == 2
    assert len(data["sweep"]["alpha"]["knn_zero_rows"]) == 2
    m = data["sklearn_match"]
    assert m["draws"] == 4 and m["exact"] + m["stop_ties"] == 4 and m["max_dist_diff"] < 1e-9


def test_topic5_writes_outputs(tmp_path):
    topic5(tmp_path, animate=False, seeds=range(2), starts=(10, 20), batches=(5,))
    for name in ("t5_curve", "t5_gain", "t5_sweep"):
        assert (tmp_path / "img" / f"{name}.png").exists()
    data = json.loads((tmp_path / "data" / "t5.json").read_text())
    assert {"spreading", "softmax", "digits_seen", "sweep", "sklearn_example"} <= data.keys()
    for picker in ("spreading", "softmax"):
        d = data[picker]
        assert d["random"]["by_labels"]["n"] == list(range(10, 55, 5))
        for s in ("least_confidence", "margin", "entropy"):
            assert {"acc", "gain", "wins", "by_labels"} <= d[s].keys()
            assert d[s]["acc"]["min"] <= d[s]["acc"]["mean"] <= d[s]["acc"]["max"]
            assert 0 <= d[s]["wins"] <= 2 and len(d[s]["gain"]["per_seed"]) == 2
    ds = data["digits_seen"]
    assert 0 < ds["start"] <= 10 and 0 <= ds["missing_draws"]["entropy_50"] <= 2
    assert data["sweep"]["starts"] == [10, 20] and len(data["sweep"]["gain"]["5"]) == 2
    assert data["sklearn_example"] == {"rounds": 5, "equal": 5}


def test_topic6_writes_outputs(tmp_path):
    from ss import active, data

    topic6(tmp_path, animate=False, seeds=range(2), labels=(10, 50))
    for name in ("t6_curve", "t6_gain", "t6_equal"):
        assert (tmp_path / "img" / f"{name}.png").exists()
    d = json.loads((tmp_path / "data" / "t6.json").read_text())
    assert d["labels"] == [10, 50] and set(d["methods"]) == {
        "softmax", "self_training", "propagation", "spreading", "active"}
    for m, v in d["methods"].items():
        b = v["by_labels"]
        assert all(lo <= mu <= hi for lo, mu, hi in zip(b["min"], b["mean"], b["max"], strict=True))
        if m != "softmax":
            assert 0 <= v["gain_at_50"]["wins"] <= 2 and len(v["wins_by_labels"]) == 2
    assert len(d["equal"]["per_seed"]) == 2 and 0 < d["ceiling"] < 1
    assert d["active_vs_random"]["wins_by_labels"][0] == 0  # same 10 start labels: a tie
    # random labels + spreading at 50 = topic 5's random baseline on the same draw
    X, y = data.load()
    for s in range(2):
        t5 = active.run(s, "random", X=X, y=y)["acc"][-1]
        assert d["methods"]["spreading"]["per_seed"][s][1] == t5
        t5 = active.run(s, "entropy", X=X, y=y)["acc"][-1]
        assert d["methods"]["active"]["per_seed"][s][1] == t5


def test_median_or_none():
    assert _median_or_none([50, None, 100]) == 100
    assert _median_or_none([50, None, None]) is None
