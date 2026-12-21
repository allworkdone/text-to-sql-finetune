"""Same data, prompt and scorer as the Colab notebook: runs the notebook's own cells (one source of truth)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.show = lambda *a, **k: plt.close("all")  # the notebook draws charts; not needed here
ROOT = Path(__file__).resolve().parents[1]
g = {}
_cwd_db = ROOT / "mac" / "restaurants.db"
for cell in json.load(open(ROOT / "notebooks/qlora_text_to_sql.ipynb"))["cells"]:
    src = "".join(cell["source"])
    if cell["cell_type"] != "code" or src.startswith("!pip"):
        continue
    if "import torch" in src:  # stop before the GPU part
        break
    exec(src.replace("'restaurants.db'", repr(str(_cwd_db))), g)

SYSTEM, train_rows, test_rows = g["SYSTEM"], g["train_rows"], g["test_rows"]
clean, is_correct, run_sql, con = g["clean"], g["is_correct"], g["run_sql"], g["con"]
