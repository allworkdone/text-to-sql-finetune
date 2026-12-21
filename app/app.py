"""Demo: ask a question in English, get SQL from the fine-tuned model (via Ollama), see the result.

    python app/app.py                      # http://localhost:7860
    MODEL=qwen2.5:1.5b-instruct python app/app.py   # same app on the base model, for comparison
    DEMO_USER=x DEMO_PASS=y python app/app.py      # password-protect it before sharing a public link
"""
import json
import os
import time
import urllib.request

import gradio as gr

from db import SYSTEM, clean, connect_readonly

MODEL = os.environ.get("MODEL", "sql-qwen-mac")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MAX_ROWS, MAX_SECONDS = 100, 3


def generate_sql(question):
    body = json.dumps({"model": MODEL, "stream": False, "options": {"temperature": 0},
                       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]}).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["message"]["content"]


def run(sql):
    con = connect_readonly()
    deadline = time.monotonic() + MAX_SECONDS
    con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)  # stop runaway queries
    try:
        cur = con.execute(sql)
        cols = [c[0] for c in cur.description or []]
        return cols, cur.fetchmany(MAX_ROWS)
    finally:
        con.close()


def answer(question):
    if not question.strip():
        return "", None, ""
    t = time.monotonic()
    try:
        sql = clean(generate_sql(question))
    except Exception as e:
        return "", None, f"Model not reachable at {OLLAMA} ({e}). Is Ollama running with model '{MODEL}'?"
    ms = int((time.monotonic() - t) * 1000)
    try:
        cols, rows = run(sql)
        return sql, gr.update(value=[list(r) for r in rows], headers=cols), f"{MODEL} · {ms} ms · {len(rows)} row(s)"
    except Exception as e:
        return sql, None, f"SQL error: {e}"


EXAMPLES = ["How many Swiggy orders did Momo Magic get?", "Top 3 restaurants by number of orders in March.",
            "What percent of Pizza Hub's revenue came from Zomato?", "Which restaurant in Pune made the most money?",
            "What was the total revenue on 2026-02-14?"]

with gr.Blocks(title="Text-to-SQL, fine-tuned") as demo:
    gr.Markdown("# Restaurant analytics: ask in English, get SQL\n"
                "Qwen2.5-1.5B fine-tuned with LoRA on this schema. The SQL runs on a **read-only** SQLite copy.")
    q = gr.Textbox(label="Question", placeholder=EXAMPLES[0])
    go = gr.Button("Ask", variant="primary")
    sql_out = gr.Code(label="Generated SQL", language="sql")
    table = gr.Dataframe(label="Result")
    info = gr.Markdown()
    gr.Examples(EXAMPLES, q)
    go.click(answer, q, [sql_out, table, info])
    q.submit(answer, q, [sql_out, table, info])

if __name__ == "__main__":
    user, pw = os.environ.get("DEMO_USER"), os.environ.get("DEMO_PASS")
    demo.launch(server_name="127.0.0.1", server_port=7860, auth=(user, pw) if user and pw else None)
