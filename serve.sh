#!/usr/bin/env bash
# Run the demo and share it: Ollama model -> Gradio app -> public ngrok URL. Ctrl-C stops everything.
#   ./serve.sh            (set DEMO_USER / DEMO_PASS first to put a password on the public link)
set -euo pipefail
cd "$(dirname "$0")"

curl -sf localhost:11434/api/version >/dev/null || { echo "Ollama is not running: open the Ollama app or run 'ollama serve'"; exit 1; }
ollama list | grep -q '^sql-qwen-mac' || ollama create sql-qwen-mac -f mac/Modelfile   # run ./mac/train.sh first
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; }

trap 'kill 0' EXIT          # stop the app and caffeinate with this script
caffeinate -dims &          # keep the Mac awake while serving
.venv/bin/python app/app.py &
sleep 3
ngrok http 7860             # never expose Ollama's port (11434) itself
