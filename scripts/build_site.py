"""Assemble the Pages site: site/ (page + softmax.js) plus docs/data (numbers, digits map)."""

import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "_site"
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(root / "site", out)
shutil.copytree(root / "docs" / "data", out / "data")
print(f"built {out}")
