"""Run an exam through a local Ollama model and save every answer.

Closed book: the model gets only the question (and its shared facts), no documents.
Open book (--open-book): it also gets the top --k sections of the two Acts found by
scripts/rag/dafa_search.py, and the CA method prompt in data/rag/ca_method_prompt.md.
Re-running with the same --out skips items already answered, so an interrupted run
can be continued.

Extra steps, each off unless its switch is given (all but --calc need --open-book):
  --cards       add the best 2 rule cards (data/library/rule-cards-2083.jsonl) after the k passages
  --calc        let the model call a calculator (scripts/rag/calculator.py) while it answers
  --cite-retry  check the answer's citations (scripts/rag/cite_check.py); if any law does not exist,
                ask once for a rewrite that names the bad citations
  --check       a second pass: the model checks its draft against a checklist (data/rag/check_prompt.md)
                and the citation check, then writes the final answer
With any of these on, each answer keeps every step in "stages" (draft, retry, check); "answer" is the final one.
With all of them off, the run is exactly as before they existed.
If the calculator leaves the model with an empty reply, it is asked again without the calculator ("calc_fallback").

The TDS table (scripts/rag/tds_table.py), also off unless given (both need --open-book):
  --tds-table        the model notes the facts and fills a short form (thinking off); code looks up the TDS rule
                     and adds the result after the passages. A question not about a listed payment is unchanged.
  --tds-forms FILE   the same, but with hand-labelled forms from FILE instead of the model's (tests the table alone)
Each answer then keeps the facts, the form and the lookup in "tds".

Example:
    python3 -I scripts/eval/run_exam.py --limit 2
    python3 -I scripts/eval/run_exam.py
    python3 -I scripts/eval/run_exam.py --exam data/eval/exam-public-v1.jsonl --open-book
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLLAMA = "http://127.0.0.1:11434/api/chat"
sys.path.insert(0, str(ROOT / "scripts/rag"))

SYSTEM = (
    "You are a tax assistant for Nepal. Answer the question using Nepal's tax law "
    "(Income Tax Act 2058, VAT Act 2052 and the Finance Act in force). Cite the section "
    "numbers you rely on. Show calculations step by step. Answer in English."
)

# Qwen3's recommended settings for thinking mode, with a fixed seed so runs repeat.
# Long questions can think for 4,000+ tokens before answering, so allow 8,192.
OPTIONS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 2082,
           "num_ctx": 12288, "num_predict": 8192}


OPEN_SYSTEM = (ROOT / "data/rag/ca_method_prompt.md").read_text(encoding="utf-8").strip()
# The passages add several thousand tokens of Nepali text, so allow a larger window. 40960 (qwen3:8b's maximum)
# is the same size the search rewrite uses (dafa_search.rewrite), so Ollama keeps one copy of the model loaded
# instead of reloading it twice per question. Every run before this change (late 9 Dec 2026) used 24576 here.
OPEN_OPTIONS = {**OPTIONS, "num_ctx": 40960}


def open_book_user(question, passages):
    """The user message in open-book mode. Training examples (scripts/train) use this same layout."""
    return "Passages from the Acts:\n\n" + "\n\n".join(passages) + f"\n\n---\n\nQuestion: {question}"


CHECK_PROMPT = (ROOT / "data/rag/check_prompt.md").read_text(encoding="utf-8").strip()
MAX_TOOL_CALLS = 12  # calculator rounds per answer
FLAG_TEXT = {"no_section": "this Act has no such section", "no_subsection": "this section has no such subsection",
             "no_clause": "this section has no such clause", "foreign": "this is another country's law",
             "not_in_passages": "a real section, but not in the passages you were given; check it says what you claim"}
RETRY = ("An automatic check of your answer found citations that are not in Nepal's law:\n{flags}\n\n"
         "Rewrite your whole answer in the same format. Cite only sections that appear in the passages, and don't "
         "cite any other country's law. If you are not sure of a section number, name the Act and state the rule "
         "without a number.")


def question_text(item):
    return f"{item['context']}\n\n{item['question']}" if item.get("context") else item["question"]


def chat(model, messages, think, options, calc=False, fmt=None):
    """One reply from Ollama, as {answer, thinking, done_reason, prompt_tokens, output_tokens, tool_calls}.
    With calc, the model may call the calculator up to MAX_TOOL_CALLS times before it answers. If that leaves an
    empty reply (tool calls can get stuck inside the thinking), it is asked again without the calculator.
    fmt: a JSON schema the reply must follow (Ollama's "format")."""
    first = list(messages)
    messages, calls, out_tokens, thinking, prompt_tokens = list(messages), [], 0, [], None
    for _ in range(MAX_TOOL_CALLS + 1):
        body = {"model": model, "stream": False, "think": think, "options": options, "messages": messages}
        if calc:
            body["tools"] = [calculator.TOOL]
        if fmt:
            body["format"] = fmt
        req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as resp:
            r = json.load(resp)
        msg = r.get("message", {})
        out_tokens += r.get("eval_count") or 0
        prompt_tokens = prompt_tokens or r.get("prompt_eval_count")  # the first call's: the size of the question
        if msg.get("thinking"):
            thinking.append(msg["thinking"])
        tool_calls = msg.get("tool_calls") or [] if calc else []
        if not tool_calls:
            break
        messages.append(msg)
        for tc in tool_calls:
            f = tc.get("function") or {}
            args = f.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"expression": args}
            expr = args.get("expression", "") if isinstance(args, dict) else ""
            result = calculator.calculate(expr) if f.get("name") == "calculate" else "error: the only tool is calculate"
            calls.append({"expression": expr, "result": result})
            messages.append({"role": "tool", "tool_name": "calculate", "content": result})
    out = {"answer": msg.get("content", ""), "thinking": "\n\n".join(thinking), "done_reason": r.get("done_reason"),
           "prompt_tokens": prompt_tokens, "output_tokens": out_tokens}
    if calc and not out["answer"].strip():
        plain = [{**m, "content": m["content"].replace(calculator.PROMPT, "")} if m["role"] == "system" else m
                 for m in first]
        out = chat(model, plain, think, options)
        out.update(calc_fallback=True, prompt_tokens=prompt_tokens, output_tokens=out["output_tokens"] + out_tokens)
    if calc:
        out["tool_calls"] = calls
    return out


def tds_step(args, item, rows, gold):
    """--tds-table / --tds-forms: the form (the model's, or hand-labelled), the lookup, and the text for the model."""
    out = {"facts": None}
    if gold is not None:
        form = gold.get(item["id"], {"payment_type": "not_listed"})
    else:
        q = question_text(item)
        opts = {**OPEN_OPTIONS, "num_predict": 600}  # same num_ctx as every other call: no model reload
        out["facts"] = chat(args.model, [{"role": "user", "content": tds_table.FACTS_PROMPT + q}], False, opts)["answer"]
        r = chat(args.model, [{"role": "user", "content": tds_table.form_prompt(q, out["facts"], rows)}], False, opts,
                 fmt=tds_table.form_schema(rows))
        try:
            form = json.loads(r["answer"])
        except ValueError:
            form, out["form_error"] = {"payment_type": "not_listed"}, r["answer"][:500]
    result = tds_table.lookup(form, rows)
    out.update(form=form, covered=result["covered"], year=result["year"], deciding=result["deciding"],
               rows=[x["id"] for c in result["cases"] for x in c["rows"]], block=tds_table.render(result, form))
    out["sources"] = sorted({q["key"] for c in result["cases"] for x in c["rows"] for q in x.get("quotes", [])})
    return out


def ask(model, item, think, passages=None, calc=False):
    user = question_text(item)
    system, options = SYSTEM, OPTIONS
    if passages is not None:
        system, options = OPEN_SYSTEM, OPEN_OPTIONS
        user = open_book_user(user, passages)
    if calc:
        system += calculator.PROMPT
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return chat(model, messages, think, options, calc), messages


def flag_lines(flags):
    return "\n".join(f"- {c['cited']}: {FLAG_TEXT[c['flag']]}" for c in flags)


def check_step(model, item, think, passages, draft, flags, calc):
    """The second pass (--check): the draft, the passages and the citation check go back with a checklist."""
    system = OPEN_SYSTEM + (calculator.PROMPT if calc else "") + "\n\n---\n\n" + CHECK_PROMPT
    found = flag_lines(flags) if flags else "No problems found."
    user = (open_book_user(question_text(item), passages) + f"\n\n---\n\nDraft answer:\n{draft}"
            + f"\n\n---\n\nAutomatic citation check:\n{found}")
    return chat(model, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                think, OPEN_OPTIONS, calc)


def answer_with_steps(args, item, passages, retrieved):
    """The answer, then --cite-retry and --check if on. Returns (final, stages)."""
    start = time.time()
    first, messages = ask(args.model, item, not args.no_think, passages, args.calc)
    stages = [{"stage": "answer", **first, "seconds": round(time.time() - start, 1)}]
    final = first
    if args.cite_retry:
        flags = cite_check.problems(final["answer"], retrieved)
        stages[-1]["flags"] = flags
        if flags:
            start = time.time()
            retry = chat(args.model, messages + [{"role": "assistant", "content": final["answer"]},
                                                 {"role": "user", "content": RETRY.format(flags=flag_lines(flags))}],
                         not args.no_think, OPEN_OPTIONS, args.calc)
            retry["flags"] = cite_check.problems(retry["answer"], retrieved)
            stages.append({"stage": "retry", **retry, "seconds": round(time.time() - start, 1)})
            final = retry
    if args.check:
        flags = cite_check.problems(final["answer"], retrieved, soft=True)
        start = time.time()
        final = check_step(args.model, item, not args.no_think, passages, final["answer"], flags, args.calc)
        final["flags_given"] = flags
        stages.append({"stage": "check", **final, "seconds": round(time.time() - start, 1)})
    return final, stages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exam", default=str(ROOT / "data/eval/exam-public-v1.jsonl"))
    p.add_argument("--model", default="gemma4:26b")
    p.add_argument("--out", help="default: data/eval/runs/<exam>__<model>__closed.jsonl")
    p.add_argument("--limit", type=int, help="answer only the first N items")
    p.add_argument("--no-think", action="store_true", help="turn off Qwen3's thinking mode")
    p.add_argument("--open-book", action="store_true", help="give the model passages from the Acts")
    p.add_argument("--k", type=int, default=8, help="sections to retrieve in open-book mode")
    p.add_argument("--rewrite-model", help="model that rewrites the search query (default: --model); "
                   "set it to qwen3:8b when testing a fine-tuned model, so every model gets the same passages")
    p.add_argument("--prompt", help="open-book system prompt file (default: data/rag/ca_method_prompt.md, work-first); "
                   "use the prompt the model was trained with")
    p.add_argument("--max-library", type=int, help="most of the k passages that may be library records (default 3)")
    p.add_argument("--amend", action="store_true", help="show the Finance Act 2083 change next to each amended section")
    p.add_argument("--cards", action="store_true", help="add the best 2 rule cards after the passages")
    p.add_argument("--calc", action="store_true", help="let the model call the calculator")
    p.add_argument("--cite-retry", action="store_true", help="one rewrite if the answer cites law that does not exist")
    p.add_argument("--check", action="store_true", help="a second pass that checks the draft before the final answer")
    p.add_argument("--tds-table", action="store_true", help="code looks up the TDS rule from the model's form")
    p.add_argument("--tds-forms", help="hand-labelled forms (JSONL of {id, form}) to use instead of the model's")
    p.add_argument("--workers", type=int, default=1, help="answer this many questions at once; the Ollama server "
                   "must allow as many (OLLAMA_NUM_PARALLEL). Default 1: one at a time, as before")
    p.add_argument("--num-predict", type=int, help="most tokens per answer, thinking included (default 8192)")
    p.add_argument("--temperature", type=float, help="sampling temperature (default 0.6); 0 picks the likeliest token")
    args = p.parse_args()
    if args.temperature is not None:
        OPTIONS["temperature"] = OPEN_OPTIONS["temperature"] = args.temperature
    if args.num_predict:
        OPTIONS["num_predict"] = OPEN_OPTIONS["num_predict"] = args.num_predict
    if (args.cards or args.cite_retry or args.check or args.tds_table or args.tds_forms) and not args.open_book:
        p.error("--cards, --cite-retry, --check, --tds-table and --tds-forms need --open-book")
    if args.tds_table and args.tds_forms:
        p.error("use --tds-table or --tds-forms, not both")
    tds_rows = gold = None
    if args.tds_table or args.tds_forms:
        global tds_table
        import tds_table
        tds_rows = tds_table.load(tds_table.TABLE)
        if args.tds_forms:
            gold = {g["id"]: g["form"] for g in map(json.loads, open(args.tds_forms, encoding="utf-8")) if g}
    steps = args.cite_retry or args.check
    if args.calc:
        global calculator
        import calculator
    if steps:
        global cite_check
        import cite_check
    if args.prompt:
        global OPEN_SYSTEM
        OPEN_SYSTEM = Path(args.prompt).read_text(encoding="utf-8").strip()
    if args.open_book:
        import dafa_search

    items = [json.loads(l) for l in open(args.exam, encoding="utf-8")]
    if args.limit:
        items = items[: args.limit]
    model_tag = args.model.replace(":", "-").replace(".", "")
    mode = "open" if args.open_book else "closed"
    out = Path(args.out or ROOT / f"data/eval/runs/{Path(args.exam).stem}__{model_tag}__{mode}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} items, {len(done)} already answered, {len(todo)} to go", flush=True)

    def answer_one(item):
        start = time.time()
        row = {"id": item["id"], "model": args.model, "mode": f"{mode}_book",
               "think": not args.no_think, "system": OPEN_SYSTEM if args.open_book else SYSTEM,
               "options": OPEN_OPTIONS if args.open_book else OPTIONS}
        passages = None
        if args.open_book:
            rewritten = dafa_search.rewrite(item["question"], args.rewrite_model or args.model)
            hits = dafa_search.search(item["question"], args.k, rewritten, **({"cards": True} if args.cards else {}),
                                      **({"max_library": args.max_library} if args.max_library else {}))
            passages = [dafa_search.passage(h, **({"amend": True} if args.amend else {})) for h in hits]
            row["search_query"] = rewritten
            row["rewrite_model"] = args.rewrite_model or args.model
            row["retrieved"] = [{"key": h["key"], "score": h["score"],
                                 **({"sources": h["sources"]} if h.get("sources") else {})} for h in hits]
        if tds_rows is not None:
            try:
                row["tds"] = tds_step(args, item, tds_rows, gold)
            except Exception as e:  # keep going; the item is retried on the next run
                print(f"  {item['id']} failed in the TDS step: {e}", flush=True)
                return None
            if row["tds"]["block"]:
                passages = passages + [row["tds"]["block"]]
                row["retrieved"].append({"key": "TDS-TABLE", "score": None, "sources": row["tds"]["sources"]})
        switches = [s for s in ("cards", "calc", "cite_retry", "check", "tds_table", "tds_forms") if getattr(args, s)]
        if switches:
            row["switches"] = switches
            if args.calc:
                row["system"] += calculator.PROMPT
        try:
            if steps:
                final, stages = answer_with_steps(args, item, passages, row["retrieved"])
                row.update(answer=final["answer"], thinking=final["thinking"], done_reason=final["done_reason"],
                           prompt_tokens=stages[0]["prompt_tokens"],
                           output_tokens=sum(s["output_tokens"] for s in stages), error=None, stages=stages)
            else:
                r, _ = ask(args.model, item, not args.no_think, passages, args.calc)
                row.update(answer=r["answer"], thinking=r["thinking"], done_reason=r["done_reason"],
                           prompt_tokens=r["prompt_tokens"], output_tokens=r["output_tokens"], error=None)
                if args.calc:
                    row["tool_calls"] = r["tool_calls"]
                    if r.get("calc_fallback"):
                        row["calc_fallback"] = True
        except Exception as e:  # keep going; the item is retried on the next run
            print(f"  {item['id']} failed: {e}", flush=True)
            return None
        row["seconds"] = round(time.time() - start, 1)
        if args.workers > 1:
            row["workers"] = args.workers  # answered alongside others: seconds are not comparable with one at a time
        return row

    def save(n, item, row):
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        cut = " (hit the length limit)" if row["done_reason"] == "length" else ""
        print(f"[{n}/{len(todo)}] {item['id']} {item['tax_area']}: "
              f"{row['output_tokens']} tokens in {row['seconds']}s{cut}", flush=True)

    if args.workers <= 1:
        for n, item in enumerate(todo, start=1):
            row = answer_one(item)
            if row:
                save(n, item, row)
    else:
        # Several questions at once (the Ollama server must allow as many: OLLAMA_NUM_PARALLEL). Answers are saved
        # in the order they finish, from this thread only, so the file never gets two writers.
        from concurrent.futures import ThreadPoolExecutor, as_completed
        if args.open_book:
            dafa_search.load()  # load the index once, before the threads share it
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(answer_one, item): item for item in todo}
            for n, fut in enumerate(as_completed(futures), start=1):
                row = fut.result()
                if row:
                    save(n, futures[fut], row)


if __name__ == "__main__":
    main()
