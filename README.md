# AskDafa दफा: open Nepali tax-law AI

AskDafa answers everyday questions about Nepal's income tax, TDS, salary tax and VAT, and names the section of law behind each answer. Ask in English or Romanized Nepali. It pairs a small open model (Qwen3-8B, run with [Ollama](https://ollama.com)) with search over a checked library of Nepal's tax law. It runs on one GPU, with no paid AI service.

- Website: [askdafa.com](https://askdafa.com)
- Law library and public test: [huggingface.co/datasets/koiralasmn/askdafa-nepal-tax-law](https://huggingface.co/datasets/koiralasmn/askdafa-nepal-tax-law)
- Trained add-on (LoRA for Qwen3-8B): [huggingface.co/koiralasmn/askdafa-qwen3-8b-lora](https://huggingface.co/koiralasmn/askdafa-qwen3-8b-lora)

## Results

**Public test** ([data/eval/exam-public-v1.jsonl](data/eval/exam-public-v1.jsonl)): 100 questions on FY 2083/84 law. 50 are law lookups (find the section, rate, threshold or deadline) and 50 are simple apply cases (one rule, one simple case). Every answer key quotes the law, and a script checked each quote word for word. Answers were graded blind by AI reviewers following fixed written rules.

| Setup | Passed (of 100) ↑ | Lookups (50) ↑ | Apply (50) ↑ |
|---|---|---|---|
| **Qwen3-8B + AskDafa** | **63** | **39 (78%)** | **24** |
| Trained add-on + AskDafa | 69 | 39 | 30 |
| Trained add-on alone | 1 | n/a | n/a |
| Qwen3-8B alone | 0 | 0 | 0 |

On its own, Qwen3-8B knows almost no Nepali tax law. With the AskDafa law library and search, it passes 63 of 100 questions and 78% of the law lookups. The trained add-on's extra 6 points are within chance.

## What is here

- `scripts/rag/`: search. `dafa_search.py` builds the index from the law library and finds the 8 passages for a question. `cite_check.py` checks every section an answer cites against the library.
- `scripts/eval/`: running and grading the test. `run_exam.py` sends questions to a local Ollama model. `prep_marking.py`, `blind.py` and `score_marks.py` do blind grading. `check_public_items.py` checks each key's law quote.
- `scripts/box/`: scripts to run the test on a GPU machine ([scripts/box/README.md](scripts/box/README.md)). `scripts/fetch_library.sh` downloads the law library from Hugging Face.
- `data/eval/`: the 100 public questions, and the 50 lookups reworded in everyday language. The grading rules are in `marking/INSTRUCTIONS.md`.
- `data/rag/`: the prompts.

## Run it yourself

You need a GPU with at least 40 GB of memory that Ollama supports, Python 3.10 or newer, and Ollama. The scripts use only Python's standard library.

```
git clone https://github.com/koiralasumann/askdafa.git && cd askdafa
pip install -U huggingface_hub
bash scripts/fetch_library.sh                  # law library into data/
ollama pull qwen3:8b
ollama pull qwen3-embedding:8b
python3 -I scripts/rag/dafa_search.py build    # search index, takes 10 to 15 minutes

# See which law search finds for a question
python3 -I scripts/rag/dafa_search.py query "TDS rate on rent paid to an individual"

# Run the public test with AskDafa (search + model, thinking on)
python3 -I scripts/eval/run_exam.py --open-book --rewrite-model qwen3:8b --out data/eval/runs/exam-public-v1__qwen3-8b__my-search.jsonl

# Grade: split into batches, mark each batch by the rules, then total the marks
python3 -I scripts/eval/prep_marking.py --exam data/eval/exam-public-v1.jsonl --run data/eval/runs/exam-public-v1__qwen3-8b__my-search.jsonl --batches 4
python3 -I scripts/eval/score_marks.py data/eval/marking/exam-public-v1__qwen3-8b__my-search
```

`bash scripts/box/search_setup.sh` does the whole setup in one step and also installs Ollama. The model uses a fixed seed (2082), but answers can still differ across GPUs and Ollama versions. The published runs used Ollama 0.40.13 and an English translation of the Acts as an extra search aid. That translation is not shared here, so a rerun searches the Nepali text only and may score a little differently.

## Checks

The offline tests need no model, GPU or law library:

```
python3 -I scripts/eval/test_switches.py
python3 -I scripts/eval/test_workers.py
```

## Model

[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (Apache 2.0), run in Ollama, with qwen3-embedding:8b for search. The law library holds the Income Tax Act 2058, the VAT Act 2052, their Rules, the IRD directives, the Finance Act 2083 and the FY 2083/84 rate sheets, cleaned and checked against the Inland Revenue Department's published documents. The trained add-on is a LoRA for Qwen3-8B trained on 486 worked answers; its [model card](https://huggingface.co/koiralasmn/askdafa-qwen3-8b-lora) has the details.

## Use it responsibly

AskDafa is a research release and does not give tax advice. It names the section behind each answer so you can read the law yourself. For real tax decisions, check with a qualified tax professional. The law library covers FY 2083/84.

## License

Code: Apache 2.0 ([LICENSE](LICENSE)). Public questions and grading rules (`data/eval/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Trained add-on: Apache 2.0. The law texts are works of the Government of Nepal, published by the Inland Revenue Department. We claim no rights in them.

## Cite

See [CITATION.cff](CITATION.cff).
