"""selftrain.js (the browser lab) must pick the same pseudo-labels as ss.selftrain."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ss import data
from ss.selftrain import SelfTraining

SELFTRAIN_JS = Path(__file__).parents[1] / "site" / "selftrain.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_selftrainjs_matches_python(tmp_path):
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
import {{ selfTrain }} from {json.dumps(SELFTRAIN_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
console.log(JSON.stringify(d.ys.map((y) => {{
  const r = selfTrain(d.X, y, {{ alpha: 1, threshold: 0.75, maxIter: 10 }});
  return {{ transduction: r.transduction, labeledIter: r.labeledIter, nIter: r.nIter,
           termination: r.termination, classes: r.model.classes }};
}})));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    for p, out in zip(partials, json.loads(res.stdout), strict=True):
        st = SelfTraining().fit(X, p)
        assert min(st.margins_) > 1e-5  # JS probabilities match to ~1e-6; no near-ties here
        assert out["labeledIter"] == st.labeled_iter_.tolist()
        assert out["transduction"] == st.transduction_.tolist()
        assert out["nIter"] == st.n_iter_ and out["termination"] == st.termination_condition_
        assert out["classes"] == st.classes_.tolist()
