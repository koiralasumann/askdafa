# AskDafa दफा: open Nepali tax-law AI

AskDafa answers everyday questions about Nepal's income tax, TDS, salary tax and VAT, and names the section of law behind each answer. Ask in English or Romanized Nepali. It pairs an open model (Gemma 4 26B, run with [Ollama](https://ollama.com)) with search over a checked library of Nepal's tax law. It runs on one GPU, with no paid AI service.

- Website: [askdafa.com](https://askdafa.com)
- Law library and public test: [huggingface.co/datasets/koiralasmn/askdafa-nepal-tax-law](https://huggingface.co/datasets/koiralasmn/askdafa-nepal-tax-law)
- Earlier trained add-on (LoRA for Qwen3-8B): [huggingface.co/koiralasmn/askdafa-qwen3-8b-lora](https://huggingface.co/koiralasmn/askdafa-qwen3-8b-lora)

## Results

**Public test** ([data/eval/exam-public-v1.jsonl](data/eval/exam-public-v1.jsonl) and [data/eval/exam-public-v2-add.jsonl](data/eval/exam-public-v2-add.jsonl)): 200 questions on FY 2083/84 law. 102 are law lookups (find the section, rate, threshold or deadline) and 98 are simple apply cases (one rule, one simple case). Every answer key quotes the law, and a script checked each quote word for word. Answers were graded blind by AI reviewers following fixed written rules. An empty or cut-off answer counts as a fail.

| Setup | Questions | Passed ↑ | Lookups ↑ | Apply ↑ |
|---|---|---|---|---|
| **Gemma 4 26B + AskDafa** | 200 | **180 (90%)** | **93 of 102** | **87 of 98** |
| Qwen3-8B + AskDafa (earlier release) | first 100 | 63 | 39 of 50 | 24 of 50 |
| Qwen3-8B alone | first 100 | 0 | 0 | 0 |

Gemma 4 26B with AskDafa passes 91 of the first 100 questions and 89 of the 100 added in this release. The score moves a little from run to run: a repeat of the same setup passed 179, and three runs with small setting changes passed between 178 and 186. Read the result as about 90%.

The model is used as released, with no training on top. Two answer keys in the first 100 (`pub-tds-16`, `pub-tds-23`) were updated after a gazette notice changed the tax rate on share gains; each question's `notes` field records the old key.

## What is here

- `scripts/rag/`: search. `dafa_search.py` builds the index from the law library and finds the passages for a question. `build_amendments.py` cuts each Finance Act 2083 change out of the Act, word for word, so it can be shown next to the section it amends. `cite_check.py` checks every section an answer cites against the library.
- `scripts/eval/`: running and grading the test. `run_exam.py` sends questions to a local Ollama model. `prep_marking.py`, `blind.py` and `score_marks.py` do blind grading. `check_public_items.py` checks each key's law quote.
- `scripts/box/`: scripts to run the test on a GPU machine ([scripts/box/README.md](scripts/box/README.md)). `scripts/fetch_library.sh` downloads the law library from Hugging Face.
- `data/eval/`: the 200 public questions (the first 100 and the 100 added later), and 50 lookups reworded in everyday language. The grading rules are in `marking/INSTRUCTIONS.md`.
- `data/rag/`: the prompts, and `amendments-2083.json` (the Finance Act 2083 changes, by section).

## Run it yourself

You need a GPU with at least 48 GB of memory that Ollama supports, Python 3.10 or newer, and Ollama. The scripts use only Python's standard library.

```
git clone https://github.com/koiralasumann/askdafa.git && cd askdafa
pip install -U huggingface_hub
bash scripts/fetch_library.sh                  # law library into data/
ollama pull gemma4:26b
ollama pull qwen3-embedding:8b
python3 -I scripts/rag/dafa_search.py build    # search index, takes 10 to 15 minutes

# See which law search finds for a question
python3 -I scripts/rag/dafa_search.py query "TDS rate on rent paid to an individual"

# Run the first 100 public questions with AskDafa (search + model, thinking on)
python3 -I scripts/eval/run_exam.py --open-book --rewrite-model gemma4:26b --k 10 --max-library 4 --amend --num-predict 16384 --out data/eval/runs/exam-public-v1__gemma4-26b__my-search.jsonl
# The 100 added questions: the same command with --exam data/eval/exam-public-v2-add.jsonl and its own --out file

# Grade: split into batches, mark each batch by the rules, then total the marks
python3 -I scripts/eval/prep_marking.py --exam data/eval/exam-public-v1.jsonl --run data/eval/runs/exam-public-v1__gemma4-26b__my-search.jsonl --batches 4
python3 -I scripts/eval/score_marks.py data/eval/marking/exam-public-v1__gemma4-26b__my-search
```

`bash scripts/box/search_setup.sh` does the whole setup in one step and also installs Ollama. The model uses a fixed seed (2082), but answers can still differ across GPUs and Ollama versions. The published runs used Ollama 0.40.13 and an English translation of the Acts as an extra search aid. That translation is not shared here, so a rerun searches the Nepali text only and may score a little differently.

## Checks

The offline tests need no model, GPU or law library:

```
python3 -I scripts/eval/test_switches.py
python3 -I scripts/eval/test_workers.py
```

## Model

[Gemma 4 26B](https://ollama.com/library/gemma4) run in Ollama as released, with qwen3-embedding:8b for search. Check the model's own license before you use it. The law library holds the Income Tax Act 2058, the VAT Act 2052, their Rules, the IRD directives, the Finance Act 2083, the FY 2083/84 rate sheets, and the tax notices, directives and ordinance published since the Finance Act, cleaned and checked against the official published documents. The earlier release used Qwen3-8B with a trained add-on; its [model card](https://huggingface.co/koiralasmn/askdafa-qwen3-8b-lora) has the details.

## Use it responsibly

AskDafa is a research release and does not give tax advice. It names the section behind each answer so you can read the law yourself. For real tax decisions, check with a qualified tax professional. The law library covers FY 2083/84.

## License

Code: Apache 2.0 ([LICENSE](LICENSE)). Public questions and grading rules (`data/eval/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Earlier trained add-on: Apache 2.0. The law texts are works of the Government of Nepal, published by the Inland Revenue Department. We claim no rights in them.

## Cite

See [CITATION.cff](CITATION.cff).
