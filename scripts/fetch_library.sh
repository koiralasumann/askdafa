#!/usr/bin/env bash
# Fetch AskDafa's Nepali tax-law library from Hugging Face and lay it out in data/, where the scripts expect it:
#   data/clean-corrected/<act>.ne.jsonl   Income Tax Act 2058 and VAT Act 2052, current Nepali text, one record per section
#   data/library/<document>.jsonl         Rules, directives, Finance Act 2083, FY 2083/84 rate sheets
#   data/library/headings_en.json         English headings, used only to help search
# The dataset keeps all Act sections in one file (data/acts.jsonl) and all other records in another
# (data/library.jsonl); this script splits them back into one file per document.
# Run from the project folder:
#   bash scripts/fetch_library.sh
# Then build the search index (on a machine with Ollama and a GPU):
#   ollama pull qwen3-embedding:8b && python3 -I scripts/rag/dafa_search.py build
# Needs: pip install -U huggingface_hub   (the dataset is public, so no sign-in is needed)
# To split a copy you already downloaded: bash scripts/fetch_library.sh /path/to/dataset/folder
set -euo pipefail
DATASET=${HF_DATASET:-koiralasmn/askdafa-nepal-tax-law}
cd "$(dirname "$0")/.."
python3 -I - "$DATASET" "${1:-}" <<'PY'
import json, sys
from pathlib import Path

dataset, local = sys.argv[1], sys.argv[2]
if local:
    src = Path(local)
else:
    from huggingface_hub import snapshot_download
    src = Path(snapshot_download(repo_id=dataset, repo_type="dataset",
                                 allow_patterns=["data/acts.jsonl", "data/library.jsonl"]))


def split(path, out_dir, name):
    files = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            files.setdefault(name(r), []).append(line if line.endswith("\n") else line + "\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, lines in files.items():
        (out_dir / fname).write_text("".join(lines), encoding="utf-8")
    return files


acts = split(src / "data/acts.jsonl", Path("data/clean-corrected"), lambda r: f"{r['doc_id']}.ne.jsonl")
lib = split(src / "data/library.jsonl", Path("data/library"), lambda r: f"{r['doc_id']}.jsonl")
heads = {}
for line in open(src / "data/library.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r.get("heading_en"):
            heads[r["key"]] = r["heading_en"]
Path("data/library/headings_en.json").write_text(json.dumps(heads, ensure_ascii=False, indent=0), encoding="utf-8")
print(f"ok: {len(acts)} Acts in data/clean-corrected/, {len(lib)} documents in data/library/")
PY
