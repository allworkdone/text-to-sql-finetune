"""Execution accuracy on the 58 held-out questions.

    python mac/eval.py mlx [adapter_path]     # MLX model + adapter, before any export
    python mac/eval.py ollama sql-qwen-mac    # any Ollama model, after export
"""
import json
import sys
import urllib.request

from data import SYSTEM, clean, is_correct, test_rows

kind, target = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
msgs = lambda q: [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]

if kind == "mlx":
    from mlx_lm import generate, load
    model, tok = load("Qwen/Qwen2.5-1.5B-Instruct", adapter_path=target)
    ask = lambda q: generate(model, tok, tok.apply_chat_template(msgs(q), add_generation_prompt=True), max_tokens=150)
else:
    def ask(q):
        body = json.dumps({"model": target, "stream": False, "options": {"temperature": 0}, "messages": msgs(q)}).encode()
        req = urllib.request.Request("http://localhost:11434/api/chat", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)["message"]["content"]

misses = []
for e in test_rows:
    pred = clean(ask(e["question"]))
    if not is_correct(pred, e["sql"]):
        misses.append((e["kind"], e["question"], pred))
ok = len(test_rows) - len(misses)
print(f"{kind} {target or 'base'}: {ok}/{len(test_rows)} = {100 * ok / len(test_rows):.0f}%")
for m in misses:
    print("  MISS", *m, sep=" | ")
