"""Write mac/data/{train,valid}.jsonl in mlx-lm chat format. valid = 20 training rows, only to watch the loss."""
import json
from pathlib import Path

from data import SYSTEM, train_rows

out = Path(__file__).with_name("data")
out.mkdir(exist_ok=True)
row = lambda e: {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": e["question"]},
                              {"role": "assistant", "content": e["sql"]}]}
for name, rows in [("train", train_rows), ("valid", train_rows[:20])]:
    (out / f"{name}.jsonl").write_text("".join(json.dumps(row(e)) + "\n" for e in rows))
print(f"train {len(train_rows)} rows, valid 20 rows -> {out}")
