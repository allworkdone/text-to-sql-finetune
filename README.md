# Text-to-SQL, fine-tuned: QLoRA domain adaptation of Qwen2.5-1.5B

Ask a restaurant-analytics question in plain English, get a SQL query, see the answer.
A small open model is **instruction fine-tuned with QLoRA** on one domain schema, **evaluated by execution accuracy** on held-out questions, and **served locally** through Ollama with a read-only demo app.

```mermaid
flowchart LR
    A[SQLite restaurant DB<br/>4,000 orders] --> B[~350 question → SQL<br/>instruction pairs]
    B --> C[Train / test split<br/>by SQL, no leakage]
    C --> D[QLoRA fine-tune<br/>Qwen2.5-1.5B, 4-bit base]
    D --> E[Eval: execution accuracy<br/>base vs few-shot vs tuned]
    D --> F[Merge + GGUF export]
    F --> G[Ollama on a laptop]
    G --> H[Gradio demo<br/>read-only DB]
    H --> I[Public link via ngrok]
```

## Results

![Accuracy on both test sets](docs/accuracy.png)

| Model | 58 held-out questions (8 trained question types) | 15 harder questions (new types) |
|---|---|---|
| Base Qwen2.5-1.5B, zero-shot | 21/58 = 36% | 7/15 |
| Base, few-shot (3 examples in the prompt) | 45/58 = 78% | 9/15 |
| Colab QLoRA, merged + 8-bit GGUF | 53/58 = 91% | 9/15 |
| **Mac LoRA (MLX), merged + 8-bit GGUF** | **58/58 = 100%** | **5/15** |

All rows scored on the same Mac through Ollama (`mac/report.py`). On Colab, before export, the QLoRA model also scored 58/58 and the few-shot base 33/58 (57%): the few-shot number depends on the runtime and quantization of the base model.

**1. Fine-tuning works on the trained task.** 36% → 100% on questions whose SQL never appears in training, scored by running the SQL and comparing result rows.

**2. Exporting can silently cost accuracy.** The QLoRA model lost 5 questions (all "revenue of X in month Y") after merging into the 16-bit base and exporting to 8-bit GGUF. The Mac model, trained with plain LoRA on 16-bit weights and exported to the same 8-bit format, lost none. So the drift came from merging an adapter trained against NF4 4-bit weights into full-precision weights, not from quantization. Train on the precision you merge into, and evaluate after every export.

**3. It overfit.** On 15 [harder questions](data/hard_test.json) with new question types (group-bys, date ranges, comparisons, a typo, Hinglish, three filters) the 100% model scored **5/15, below the untuned model (7/15)**. It forces every question into one of the 8 patterns it learned: invented tables, a made-up city, a dropped filter. Validation loss reached 0.000, the warning sign. Next: fewer epochs, more varied data, general examples mixed in, and this set as a release gate. (Harder set scoring compares result rows with floats rounded to 1 decimal.)

![Accuracy by question type](docs/per_type.png)
![Training loss](docs/loss.png)

Training: Colab T4 QLoRA 38 steps (~70 s); Mac M5 LoRA with MLX 75 iterations, 18.5M trainable parameters (1.2%), whole pipeline incl. 3 GB model download 12 min.

## What's inside

| Path | What |
|---|---|
| [`notebooks/qlora_text_to_sql.ipynb`](notebooks/qlora_text_to_sql.ipynb) | The whole pipeline on a free Colab T4: data, baselines, QLoRA training, evaluation with charts, GGUF export |
| [`app/`](app) | Gradio demo: question → Ollama → SQL → read-only SQLite → table |
| [`mac/`](mac) | Same training on Apple Silicon with MLX (LoRA on 16-bit): `./mac/train.sh` trains, evaluates, exports to GGUF, loads into Ollama as `sql-qwen-mac`, evaluates again |
| [`Modelfile`](Modelfile) | Loads the Colab-exported GGUF into Ollama with the Qwen chat template |
| [`serve.sh`](serve.sh) | Starts the demo and shares it via ngrok |
| [`mac/report.py`](mac/report.py) | Scores all models on both test sets, writes the charts in `docs/` |
| [`data/hard_test.json`](data/hard_test.json) | 15 harder questions of new types, with reference SQL |
| [`tests/check_sync.py`](tests/check_sync.py) | Fails if the app's prompt or data drift from what the model was trained on |

## Run it

**1. Train (free, about 30 min):** open the notebook in [Colab](https://colab.research.google.com) (File → Upload notebook), set Runtime → T4 GPU, Run all. It saves the adapter and `sql-qwen-q8.gguf` to your Google Drive.

**Or train on a Mac (Apple Silicon, free):** `./mac/train.sh` (about 12 min on an M5, including the model download).

**2. Serve on a Mac / Linux box:**
```bash
# put sql-qwen-q8.gguf from Google Drive into model/
ollama create sql-qwen -f Modelfile
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python app/app.py                         # http://localhost:7860
MODEL=qwen2.5:1.5b-instruct .venv/bin/python app/app.py   # same app on the untuned base model, to compare
```

**3. Share:** `DEMO_USER=... DEMO_PASS=... ./serve.sh` (keeps the machine awake, prints a public ngrok URL).

## Design notes

- **Why fine-tune here, not RAG:** the schema is fixed and the task is narrow, so the gain is in behaviour (right tables, joins, output format), not in new facts. RAG fits when knowledge changes often.
- **QLoRA settings:** NF4 4-bit base, LoRA r=16, alpha=32, dropout 0.05, all linear layers (q, k, v, o, gate, up, down); loss on the completion (SQL) only; 2 epochs, lr 2e-4, cosine schedule.
- **Safety of model-written SQL:** the demo opens SQLite in read-only mode, caps results at 100 rows and stops any query after 3 s. Ollama's own port is never exposed.

## Limitations and next steps

- Synthetic, template-generated training questions: the model overfits them (see result 3). Next: more varied and real questions, fewer epochs, general examples mixed in.
- One small model. Next: compare against Qwen2.5-7B, and plot accuracy against epochs to show where overfitting starts.
- Preference tuning (DPO) on pairs of correct vs incorrect queries.

---
Built by [Abhishek Kumar](https://github.com/allworkdone).
