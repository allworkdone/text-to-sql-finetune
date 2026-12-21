#!/usr/bin/env bash
# Train on Apple Silicon with MLX, evaluate, export to GGUF, load into Ollama, evaluate again.
#   ./mac/train.sh          (from the repo root; first run downloads the 3 GB base model)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=mac/.venv/bin/python
[ -d mac/.venv ] || { uv venv -q mac/.venv --python 3.12 && VIRTUAL_ENV=mac/.venv uv pip install -q -r mac/requirements.txt; }

$PY mac/prepare.py
mac/.venv/bin/mlx_lm.lora -c mac/lora.yaml
$PY mac/eval.py mlx mac/adapters                       # before export

mac/.venv/bin/mlx_lm.fuse --model Qwen/Qwen2.5-1.5B-Instruct --adapter-path mac/adapters --save-path mac/fused
[ -d mac/.llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp mac/.llama.cpp
$PY mac/.llama.cpp/convert_hf_to_gguf.py mac/fused --outfile mac/sql-qwen-mac-q8.gguf --outtype q8_0
ollama create sql-qwen-mac -f mac/Modelfile
$PY mac/eval.py ollama sql-qwen-mac                    # after export
