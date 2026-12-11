"""propagation.js (the browser lab) must build the same graph and labels as ss.propagation."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ss import data, graph
from ss.propagation import LabelPropagation

PROPAGATION_JS = Path(__file__).parents[1] / "site" / "propagation.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_propagationjs_matches_python(tmp_path):
    X, y = data.load()
    partials = []
    for s in (0, 1, 2):
        p = np.full(len(y), -1)
        p[data.draw(s)] = y[data.draw(s)]
        partials.append(p)
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"X": X.tolist(), "ys": [p.tolist() for p in partials]}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ knnGraph, propagate }} from {json.dumps(PROPAGATION_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const nb = knnGraph(d.X, 7);
console.log(JSON.stringify({{ nb: [...nb], runs: d.ys.map((y) => {{
  const r = propagate(nb, 7, y, {{ maxIter: 1000, tol: 1e-3 }});
  return {{ transduction: [...r.transduction], nIter: r.nIter, converged: r.converged }};
}}) }}));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    W = graph.knn(X, 7)
    nb = np.array(out["nb"]).reshape(len(y), 7)
    assert (nb[:, 0] == np.arange(len(y))).all()  # self first
    W_js = np.zeros_like(W)
    np.put_along_axis(W_js, nb, 1.0, axis=1)
    assert (W_js == W).all()
    for p, r in zip(partials, out["runs"], strict=True):
        lp = LabelPropagation(kernel="knn").fit(X, p)
        assert lp.stop_margin_ > 1e-9
        assert r["nIter"] == lp.n_iter_ and r["converged"] == lp.converged_
        assert r["transduction"] == lp.transduction_.tolist()


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_spreadjs_matches_python(tmp_path):
    from ss.spreading import LabelSpreading

    X, y = data.load()
    partials = []
    for s in (0, 1, 2):
        p = np.full(len(y), -1)
        p[data.draw(s)] = y[data.draw(s)]
        partials.append(p)
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"X": X.tolist(), "ys": [p.tolist() for p in partials]}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ knnGraph, spread }} from {json.dumps(PROPAGATION_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const nb = knnGraph(d.X, 7);
console.log(JSON.stringify(d.ys.map((y) => {{
  const r = spread(nb, 7, y, {{ alpha: 0.2, maxIter: 30, tol: 1e-3 }});
  return {{ transduction: [...r.transduction], nIter: r.nIter, converged: r.converged,
           overruled: r.overruled }};
}})));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    for p, r in zip(partials, json.loads(res.stdout), strict=True):
        ls = LabelSpreading(kernel="knn").fit(X, p)
        assert ls.stop_margin_ > 1e-9
        assert r["nIter"] == ls.n_iter_ and r["converged"] == ls.converged_
        assert r["transduction"] == ls.transduction_.tolist()
        assert r["overruled"] == ls.overruled_


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_suggestjs_matches_python(tmp_path):
    from ss import active
    from ss.spreading import LabelSpreading

    X, y = data.load()
    cases = []
    # 3 labels: many blank rows (ties by index); 400 labels: no blank rows, so entropy decides
    for s, n in ((0, 50), (1, 50), (2, 3), (3, 400), (4, 400)):
        p = np.full(len(y), -1)
        idx = data.draw(s, n=max(n, 50))[:n]
        p[idx] = y[idx]
        cases.append(p)
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"X": X.tolist(), "ys": [p.tolist() for p in cases]}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ knnGraph, spread, suggest }} from {json.dumps(PROPAGATION_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const nb = knnGraph(d.X, 7);
console.log(JSON.stringify(d.ys.map((y) => {{
  const r = spread(nb, 7, y);
  return suggest(r.beliefs, r.classes.length, y);
}})));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    for p, got in zip(cases, json.loads(res.stdout), strict=True):
        P = LabelSpreading(kernel="knn").fit(X, p).label_distributions_
        want = active.query(P, np.flatnonzero(p == -1), "entropy", 1)[0]
        assert got == want
        if (p != -1).sum() == 400:
            assert P[p == -1].sum(axis=1).min() > 0  # the case really exercises entropy
