"""Score every model on the 58-question test set and the 15 harder unseen questions; write docs/*.png and docs/results.json.

    mac/.venv/bin/python mac/report.py            (needs Ollama running with the models below)
    mac/.venv/bin/python mac/report.py --charts   (redraw charts from docs/results.json, no model calls)
"""
import json
import sys
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data import SYSTEM, clean, con, is_correct, test_rows, train_rows

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
HARD = json.load(open(ROOT / "data/hard_test.json"))
SHOTS = train_rows[:3]
MODELS = [  # (label, ollama model, few-shot?)
    ("Base, zero-shot", "qwen2.5:1.5b-instruct", False),
    ("Base, few-shot", "qwen2.5:1.5b-instruct", True),
    ("Colab QLoRA, exported", "sql-qwen", False),
    ("Mac LoRA, exported", "sql-qwen-mac", False),
]


def ask(model, q, few):
    msgs = [{"role": "system", "content": SYSTEM}]
    for e in SHOTS if few else []:
        msgs += [{"role": "user", "content": e["question"]}, {"role": "assistant", "content": e["sql"]}]
    body = json.dumps({"model": model, "stream": False, "options": {"temperature": 0},
                       "messages": msgs + [{"role": "user", "content": q}]}).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return clean(json.load(r)["message"]["content"])


def loose(sql):
    """Harder set: compare result rows with floats rounded to 1 decimal (ROUND or not is not the point here)."""
    try:
        return sorted(tuple(round(v, 1) if isinstance(v, float) else v for v in row) for row in con.execute(sql).fetchall())
    except Exception:
        return None


results = json.load(open(DOCS / "results.json")) if "--charts" in sys.argv else {}
for label, model, few in ([] if results else MODELS):
    fixed = [{"kind": e["kind"], "ok": is_correct(ask(model, e["question"], few), e["sql"])} for e in test_rows]
    hard = []
    for e in HARD:
        pred = ask(model, e["question"], few)
        got = loose(pred)
        hard.append({"new": e["new"], "question": e["question"], "pred": pred, "ok": got is not None and got == loose(e["sql"])})
    results[label] = {"fixed": fixed, "hard": hard}
    print(f"{label:24s} fixed {sum(r['ok'] for r in fixed)}/{len(fixed)}   hard {sum(r['ok'] for r in hard)}/{len(hard)}")

DOCS.mkdir(exist_ok=True)
if "--charts" not in sys.argv:
    json.dump(results, open(DOCS / "results.json", "w"), indent=1)
labels = list(results)
colors = ["#9ca3af", "#60a5fa", "#f59e0b", "#16a34a"]
pct = lambda rows: 100 * sum(r["ok"] for r in rows) / len(rows)

# 1. Overall: fixed test set vs harder unseen questions
x, w = np.arange(len(labels)), 0.38
plt.figure(figsize=(9, 4))
for off, key, name, alpha in [(-w / 2, "fixed", f"58 test questions (8 trained question types)", 1), (w / 2, "hard", f"{len(HARD)} harder questions (new types)", 0.55)]:
    vals = [pct(results[l][key]) for l in labels]
    bars = plt.bar(x + off, vals, w, color=colors, alpha=alpha, edgecolor="k", label=name)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
plt.xticks(x, labels); plt.ylim(0, 112); plt.ylabel("execution accuracy (%)"); plt.legend(loc="upper left", fontsize=8)
plt.title("Fine-tuning wins on the trained task; harder unseen questions show its limits")
plt.tight_layout(); plt.savefig(DOCS / "accuracy.png", dpi=120); plt.close()

# 2. Per question type on the 58-question set
kinds = sorted({r["kind"] for r in results[labels[0]]["fixed"]})
x, w = np.arange(len(kinds)), 0.2
plt.figure(figsize=(11, 4))
for i, l in enumerate(labels):
    per = [100 * np.mean([r["ok"] for r in results[l]["fixed"] if r["kind"] == k]) for k in kinds]
    plt.bar(x + (i - 1.5) * w, per, w, label=l, color=colors[i])
plt.xticks(x, kinds, rotation=25, ha="right"); plt.ylabel("accuracy (%)"); plt.ylim(0, 105)
plt.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01))
plt.title("Accuracy by question type (58 held-out questions)", pad=30); plt.tight_layout(); plt.savefig(DOCS / "per_type.png", dpi=120); plt.close()

# 3. Training loss, copied from the two training logs (Colab trainer output, mlx_lm.lora output)
plt.figure(figsize=(9, 3.5))
plt.subplot(1, 2, 1); plt.plot([5, 10, 15, 20, 25, 30, 35], [0.4165, 0.0396, 0.0084, 0.0024, 0.0009, 0.0005, 0.0005], marker="o")
plt.yscale("log"); plt.title("Colab T4, QLoRA: training loss"); plt.xlabel("step")
plt.subplot(1, 2, 2); plt.plot([1, 25, 50, 75], [1.324, 0.057, 0.001, 0.0001], marker="o", color="#16a34a")
plt.yscale("log"); plt.title("Mac M5, LoRA (MLX): validation loss"); plt.xlabel("iteration")
plt.annotate("logged as 0.000\n(drawn at 1e-4)", (75, 0.0001), (40, 0.0004), fontsize=8, arrowprops=dict(arrowstyle="->"))
plt.tight_layout(); plt.savefig(DOCS / "loss.png", dpi=120); plt.close()
print("charts ->", DOCS)
