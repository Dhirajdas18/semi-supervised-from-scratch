"""softmax.js (the browser lab) must fit the same model as ss.softmax."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ss import data
from ss.softmax import Softmax

SOFTMAX_JS = Path(__file__).parents[1] / "site" / "softmax.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_softmaxjs_matches_python(tmp_path):
    X, y = data.load()
    draws = [data.draw(s) for s in (0, 1, 6)] + [data.draw(2, n=3)]
    cases = [{"X": X[i].tolist(), "y": y[i].tolist()} for i in draws]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": cases, "all": X.tolist()}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ fit, predictProba }} from {json.dumps(SOFTMAX_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
console.log(JSON.stringify(d.cases.map((c) => {{
  const m = fit(c.X, c.y, {{ alpha: 1 }});
  return {{ classes: m.classes, proba: predictProba(m, d.all) }};
}})));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    for i, out in zip(draws, json.loads(res.stdout), strict=True):
        m = Softmax(alpha=1.0).fit(X[i], y[i])
        assert out["classes"] == m.classes_.tolist()
        assert np.abs(np.array(out["proba"]) - m.predict_proba(X)).max() < 1e-6
