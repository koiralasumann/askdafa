#!/usr/bin/env bash
# Set up AskDafa's search on a Linux GPU machine: Ollama, qwen3-embedding:8b (search), gemma4:26b (answers and the
# search rewrite), and the search index (about 10 minutes to build).
# Run from the project folder, after fetching the law library (scripts/fetch_library.sh):
#   bash scripts/box/search_setup.sh
set -euo pipefail
export OLLAMA_MODELS=${OLLAMA_MODELS:-$PWD/models}
# The published runs used Ollama 0.40.13. Another version may use a different chat template for the model.
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.13 sh
pgrep -x ollama >/dev/null || (setsid nohup ollama serve > ollama.log 2>&1 < /dev/null &)
for i in $(seq 1 30); do curl -s http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
ollama --version
ollama pull qwen3-embedding:8b
ollama pull gemma4:26b
[ -f data/rag/index.json ] || python3 -I scripts/rag/dafa_search.py build
echo "search ready"
