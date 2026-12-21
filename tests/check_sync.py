"""The app must use the exact prompt and data the model was trained on. Fails if the notebook and app/db.py drift.

    python3 tests/check_sync.py
"""
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import db  # noqa: E402

cells = ["".join(c["source"]) for c in json.load(open(ROOT / "notebooks/qlora_text_to_sql.ipynb"))["cells"] if c["cell_type"] == "code"]
db_cell = next(c for c in cells if "CREATE TABLE restaurants" in c)
nb = {}
with tempfile.TemporaryDirectory() as tmp:
    exec(db_cell.replace("'restaurants.db'", repr(f"{tmp}/nb.db")), nb)
    nb["con"].close()
    system_line = next(l for c in cells for l in c.splitlines() if l.startswith("SYSTEM = "))
    exec(system_line, nb)
    db.build(f"{tmp}/app.db")
    dump = lambda p: list(sqlite3.connect(p).iterdump())
    assert nb["SCHEMA"] == db.SCHEMA, "SCHEMA differs between notebook and app/db.py"
    assert nb["SYSTEM"] == db.SYSTEM, "SYSTEM prompt differs between notebook and app/db.py"
    assert dump(f"{tmp}/nb.db") == dump(f"{tmp}/app.db"), "database contents differ"
assert db.clean("```sql\nSELECT 1;\n```\nok") == "SELECT 1;"
print("check_sync: notebook and app agree (schema, prompt, data)")
