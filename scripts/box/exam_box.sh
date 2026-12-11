#!/bin/bash
# Runs on a Linux GPU machine: AskDafa's search setup, then the exam runs
# listed in a steps file, in two passes (pass 2 only retries questions that failed in pass 1; finished ones are skipped).
#   bash scripts/box/exam_box.sh scripts/box/public/steps.txt
#   DRY=1 bash scripts/box/exam_box.sh scripts/box/public/steps.txt    # print the commands, run nothing
#   OUTS=1 bash scripts/box/exam_box.sh scripts/box/public/steps.txt   # print the answer files it will write
# A steps file has one run per line:  name | exam file | model | switches   (# starts a comment).
# Answers go to data/eval/runs/<exam>__<model>__<name>.jsonl. Every run is open book, with the search query
# written by qwen3:8b, so every model gets the same passages. The switch --closed runs a model alone, with no search.
# WORKERS=4 answers 4 questions at once (Ollama gets 4 slots per model); it needs an 80 GB GPU. Default 1.
# WORKDIR is the project folder (default: the current folder); logs go to LOGDIR (default: logs/ in the current
# folder). From the project folder:
#   WORKDIR=$PWD LOGDIR=$PWD/logs bash scripts/box/exam_box.sh scripts/box/public/steps.txt
set -uo pipefail
STEPS=${1:?usage: exam_box.sh STEPS_FILE}
LINES=()  # no mapfile: bash 3.2 runs this too (OUTS=1)
while IFS= read -r l; do LINES+=("$l"); done < <(grep -v -E '^[[:space:]]*(#|$)' "$STEPS")
out_of() {  # the answer file of one steps line
  local name exam model flags
  IFS='|' read -r name exam model flags <<< "$1"
  echo "data/eval/runs/$(basename $exam .jsonl)__$(echo $model | tr ':' '-' | tr -d '.')__$(echo $name).jsonl"
}
if [ -n "${OUTS:-}" ]; then for l in "${LINES[@]}"; do out_of "$l"; done; exit 0; fi
exec 3>&1  # dry run: commands are printed here, not into the log files they would write
X() { if [ -n "${DRY:-}" ]; then echo "+ $*" >&3; else "$@"; fi; }
E=${LOGDIR:-$PWD/logs}
if [ -n "${DRY:-}" ]; then E=$(mktemp -d); else
  cd "${WORKDIR:-$PWD}" || exit 1
  # One question at a time, so one slot per model: then qwen3:8b (search query), the answering model and the search
  # model all stay loaded on a 40GB GPU, with no reloads between them. WORKERS=4 gives 4 slots: about 6 GB more per
  # slot and model, which only an 80GB GPU holds for all three models.
  export OLLAMA_MODELS=${OLLAMA_MODELS:-$PWD/models} OLLAMA_NUM_PARALLEL=${WORKERS:-1} OLLAMA_MAX_LOADED_MODELS=3
fi
mkdir -p "$E" data/eval/runs
log() { echo "$(date +%T) $*" >> "$E/progress.log"; [ -z "${DRY:-}" ] || echo "# $*" >&3; }
fail() { log "FAILED: $*"; echo "failed: $*" > "$E/done"; exit 1; }
[ ${#LINES[@]} -gt 0 ] || fail "no runs in $STEPS"
log "start: ${#LINES[@]} runs from $STEPS"
X bash scripts/box/search_setup.sh >> "$E/setup.log" 2>&1 || fail "search setup: $(tail -1 "$E/setup.log")"
log "search ready"
for pass in 1 2; do
  for l in "${LINES[@]}"; do
    IFS='|' read -r name exam model flags <<< "$l"
    name=$(echo $name); exam=$(echo $exam); model=$(echo $model); out=$(out_of "$l")
    book="--open-book --rewrite-model qwen3:8b"
    case " $flags " in *" --closed "*) book=""; flags=${flags//--closed/};; esac
    # shellcheck disable=SC2086  # book and flags are lists of switches
    X python3 -I scripts/eval/run_exam.py $book --model "$model" --exam "$exam" \
      $flags --workers "${WORKERS:-1}" --out "$out" >> "$E/$(basename "$out" .jsonl).log" 2>&1
    log "pass $pass: $(basename "$out" .jsonl) ($(wc -l 2>/dev/null < "$out" || echo 0) of $(wc -l < "$exam") answered)"
  done
done
X cp ollama.log "$E/ollama.log"  # written by the "ollama serve" that search_setup.sh started
echo ALL DONE > "$E/done"
