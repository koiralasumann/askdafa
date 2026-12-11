# Running the test on a GPU machine

AskDafa needs a GPU for the model, the search model and the index build. These scripts run the public test on a Linux GPU machine.

| Script | What it does |
|---|---|
| `search_setup.sh` | Installs Ollama, pulls `qwen3:8b` and `qwen3-embedding:8b`, and builds the search index |
| `exam_box.sh` | Runs `search_setup.sh`, then every run in a steps file, in two passes (pass 2 retries questions that failed) |
| `public/steps.txt` | The public test: the model alone, and the model with AskDafa's search |

## Run it

From the project folder, after fetching the law library (`scripts/fetch_library.sh`):

```bash
WORKDIR=$PWD LOGDIR=$PWD/logs bash scripts/box/exam_box.sh scripts/box/public/steps.txt
```

Add `DRY=1` in front to print the commands without running them. `WORKERS=4` answers 4 questions at once; it needs an 80 GB GPU.

The published public test (three runs, one question at a time, including setup) took about 1 hour 30 minutes on one GPU with 80 GB of memory.

## Steps files

One run per line: `name | exam file | model | switches`. Answers go to `data/eval/runs/<exam>__<model>__<name>.jsonl`. Every run is open book unless the switches include `--closed`, and the search query is always written by `qwen3:8b`, so every model gets the same passages. The other switches are explained in `scripts/eval/run_exam.py`.
