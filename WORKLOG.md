# Work log

What was done on this project, when, and what's next. Newest at the bottom.

## 2026-12-21: project set up

- Built the Colab notebook `notebooks/qlora_text_to_sql.ipynb`: fake restaurant SQLite DB, ~350 question→SQL pairs, train/test split by SQL (no leakage), baselines (zero-shot, few-shot), QLoRA training on Qwen2.5-1.5B, execution-accuracy evaluation with charts, adapter saved to Google Drive, merge + GGUF export for Ollama.
- Tested without a GPU: diagrams, DB, dataset, scorer all run. Found and fixed an infinite loop in dataset generation (some question types have only 9–12 unique questions).
- Built the demo app (`app/`): Gradio, calls Ollama, runs the SQL read-only (100-row cap, 3 s limit). Tested with the untuned base model `qwen2.5:1.5b-instruct`: works, ~0.5–1 s per answer, got 2 of 5 example questions wrong (bad column references). Writes to the DB are blocked.
- Added `Modelfile`, `serve.sh` (Ollama → app → ngrok, keeps the Mac awake), `tests/check_sync.py` (passes).
- Created private GitHub repo https://github.com/allworkdone/text-to-sql-finetune.

**Not yet run:** everything that needs a GPU (training, evaluation of the tuned model, GGUF export).

## 2026-12-21: first Colab run (driven via Playwriter in the browser)

- Uploaded the notebook to Colab (saved in Google Drive as `qlora_text_to_sql.ipynb`, private). Runtime picked T4 automatically from the notebook settings.
- Run all started. Installs OK, dataset built (291 train / 58 test), scorer self-check passed.
- Model loaded in 4-bit: 1.15 GB GPU memory.
- Baselines running at ~5 s per question (~5 min per baseline).
- Baselines: **base zero-shot 21/58 = 36%**, **base few-shot 33/58 = 57%**.
- Training cell failed: newest `transformers` removed `SFTConfig(warmup_ratio=...)`. Fixed to `warmup_steps=3` in the repo notebook and in the live Colab cell (Colab Find & replace), then ran from that cell down. Baselines kept.
- Training: 38 steps, ~70 s on the T4. Loss 0.42 → 0.0005.
- **Fine-tuned (QLoRA): 58/58 = 100%** on held-out questions whose SQL never appeared in training.
  - Caveat to be honest about: questions come from the same 8 templates as training, so this measures domain adaptation on a fixed task, not open-ended text-to-SQL. Harder, messier questions are the obvious next test.
  - Typical base-model mistakes fixed: filtering a restaurant name on the `platform` column, missing the `restaurants` join, wrong table aliases, grouping when one number was asked.
- Waiting on the user: Colab's "Permit this notebook to access your Google Drive files?" prompt (needed to save the adapter and GGUF).

## 2026-12-21/22: export and local serving

- First Drive mount failed (`ValueError: mount failed`, permission took longer than Colab waits). User approved Drive access; reran from the save cell: mounted, adapter saved to Drive.
- Merged adapter into the 16-bit base (70 s), converted to `sql-qwen-q8.gguf` with llama.cpp (1,646,572,704 bytes), copied to Drive.
- Browser download from Drive needed "Download anyway" (file too big for virus scan); Playwriter couldn't save it in extension mode, user saved it manually. Verified size and GGUF header, moved to `model/`, `ollama create sql-qwen -f Modelfile` OK.
- Re-ran the same 58 test questions on the Mac through Ollama:
  - base `qwen2.5:1.5b-instruct`: 21/58 = 36% (matches Colab exactly, so the test is consistent)
  - **`sql-qwen` (merged, 8-bit GGUF): 53/58 = 91%** (Colab with 4-bit base + adapter: 100%)
  - All 5 misses are `revenue_month` questions ("X revenue for June 2026?"): wrong filters (platform instead of restaurant), wrong year, month compared to a full date. Likely QLoRA merge drift (adapter trained on NF4 weights, merged into fp16) plus 8-bit quantization.
- **Next:** export a 16-bit GGUF to tell merge drift from quantization drift; if merge drift, try merging into the dequantized 4-bit weights or a couple of extra training steps on that question type. Add charts from the Colab run to `docs/`.

## 2026-12-22: Mac training (Apple M5, 24 GB, MLX)

- Why: bitsandbytes (the 4-bit part of QLoRA) needs an Nvidia GPU, so the Colab notebook can't run on the Mac. MLX (`mlx-lm` 0.32) trains on Apple Silicon. A 1.5B model fits in 24 GB at full 16-bit, so plain LoRA with no 4-bit base: this should remove the merge drift suspected of causing 100% → 91% after export.
- Added `mac/`: `data.py` runs the notebook's own data/scorer cells (one source of truth), `prepare.py` writes mlx chat-format jsonl, `lora.yaml` (r=16, scale 2.0 = alpha/r, dropout 0.05, all layers, batch 8, 75 iters ≈ 2 epochs, lr 2e-4 cosine, loss on SQL only), `eval.py` (MLX adapter or any Ollama model), `train.sh` (train → eval → fuse → GGUF q8 → Ollama `sql-qwen-mac` → eval).
- Same 291 train / 58 test rows as the Colab run.
- Ran `./mac/train.sh` end to end: exit 0, 12 min wall clock including the 3 GB base model download, two 58-question evaluations, fuse and GGUF export.
  - 18.5M trainable parameters (1.2%); validation loss 1.32 → 0.057 (iter 25) → 0.000 (iter 75).
  - **MLX model + adapter, before export: 58/58 = 100%.**
  - **Ollama `sql-qwen-mac` (merged, 8-bit GGUF): 58/58 = 100%.**
- Conclusion: the Colab model's 100% → 91% drop is not from 8-bit quantization (same q8 format here loses nothing). It comes from merging an adapter trained against NF4 4-bit weights into fp16 weights. Lesson: train on the precision you merge into, and always evaluate after merging.
- Demo app and `serve.sh` now default to `sql-qwen-mac`.

## 2026-12-22: harder test set, charts, going public

- Added `data/hard_test.json`: 15 questions of types never trained on (group-bys, argmax/argmin, month range, threshold, two-restaurant comparison, two and three filters, a typo, Hinglish, weekday logic, top-N platforms). Every reference query checked to run and return data.
- Added `mac/report.py`: scores all models through Ollama on both sets, writes `docs/accuracy.png`, `docs/per_type.png`, `docs/loss.png`, `docs/results.json`.
- Results (all on the Mac, Ollama):
  - base zero-shot 21/58, hard 7/15
  - base few-shot 45/58 (78%; it was 57% on Colab: base-model runtime/quantization differs), hard 9/15
  - Colab QLoRA exported 53/58, hard 9/15
  - **Mac LoRA exported 58/58, hard 5/15**: overfit. It forces new questions into the 8 trained patterns (invented tables `days`/`cities`, a made-up city, dropped third filter, no GROUP BY lists). Validation loss 0.000 was the warning.
- Before going public: tidied the notebook text and replaced the git history with one clean commit.
- **Next:** retrain with fewer iterations / more varied data and use the hard set as a gate; target: keep ~100% on the trained types without dropping below the base model on new ones.
