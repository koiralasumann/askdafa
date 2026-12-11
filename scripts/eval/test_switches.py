"""Offline test of run_exam.py's switches (--cards, --calc, --cite-retry, --check), with a fake Ollama.

    python3 -I scripts/eval/test_switches.py
    python3 -I scripts/eval/test_switches.py --old /path/to/old/run_exam.py   # also compare switches-off with it

No model, search index or law library is needed: a small fake server answers the chat calls, search runs on a tiny
made-up index (three Act sections and two rule cards) with made-up vectors, and the citation check reads the same
made-up sections. Every combination of the four switches
runs on 2 questions, with thinking on and off. The test checks that:
  - with every switch off, each saved row has exactly the fields it had before the switches existed, the requests
    carry no tools, and no rule card is retrieved
  - --cards adds rule cards after the k passages, and only then
  - --calc sends the calculator tool, runs the model's sums and keeps them in "tool_calls"
  - --cite-retry rewrites an answer that cites law that does not exist, once
  - --check sends the draft and the citation check back with the checklist; "answer" is the checked answer
  - --calc asks again without the calculator when the reply comes back empty
  - --tds-table asks for the facts and a form (thinking off, with a JSON schema), adds the lookup after the
    passages only for a listed payment, and --tds-forms uses the given forms with no model calls for them
"""
import importlib.util
import itertools
import json
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rag"))
sys.path.insert(0, str(ROOT / "scripts/eval"))
import dafa_search  # noqa: E402

OLD_FIELDS = {"id", "model", "mode", "think", "system", "options", "search_query", "rewrite_model", "retrieved",
              "answer", "thinking", "done_reason", "prompt_tokens", "output_tokens", "error", "seconds"}
BAD = "Under section 194J of the Income Tax Act, tax is withheld."  # Indian law: the citation check flags it
GOOD = "Under section 88(1) of the Income Tax Act, tax is withheld at 15%. Answer: Rs 15,000."
CHECKED = "Checked. Under section 88(1) of the Income Tax Act, tax is withheld at 15%. Answer: Rs 15,000."
requests = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        requests.append(body)
        msgs = body["messages"]
        msg = {"role": "assistant", "content": ""}
        if body.get("think"):
            msg["thinking"] = "thinking..."
        if body.get("format"):  # the TDS form
            msg["content"] = json.dumps({"payment_type": "interest" if "q-good" in msgs[0]["content"] else "not_listed",
                                         "amount": 100000, "fiscal_year": None, "payee_kind": "unknown"})
        elif msgs[0]["content"].startswith("Read the tax question below"):  # the TDS facts note
            msg["content"] = "Payment: interest. Facts given: amount. Facts missing: payee."
        elif body.get("tools") and "q-empty" in json.dumps(msgs):
            pass  # an empty reply: the tool call got lost
        elif body.get("tools") and not any(m.get("role") == "tool" for m in msgs):
            msg["tool_calls"] = [{"function": {"name": "calculate", "arguments": {"expression": "100000*15%"}}}]
        elif "Draft answer:" in msgs[1]["content"]:
            msg["content"] = CHECKED
        elif any("automatic check of your answer" in m["content"] for m in msgs if m["role"] == "user"):
            msg["content"] = GOOD
        elif "q-bad" in json.dumps(msgs):
            msg["content"] = BAD
        else:
            msg["content"] = GOOD
        out = json.dumps({"message": msg, "done_reason": "stop", "prompt_eval_count": 900, "eval_count": 40}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)


def fake_index():
    def vec(i):
        v = [0.0] * 4
        v[i % 4] = 1.0
        return v
    sections = [
        {"key": "ITA 88", "act": "Income Tax Act 2058", "section": "88", "heading_ne": "", "heading_en": "Withholding",
         "text_ne": "(१) ...", "text_en": "(1) ..."},
        {"key": "ITA 92", "act": "Income Tax Act 2058", "section": "92", "heading_ne": "", "heading_en": "Final",
         "text_ne": "(१) ...", "text_en": "(1) ..."},
        {"key": "VAT 5", "act": "VAT Act 2052", "section": "5", "heading_ne": "", "heading_en": "Exempt",
         "text_ne": "(१) ...", "text_en": "(1) ..."},
        {"key": "CARD tds-a", "act": "rule card", "section": "card tds-a", "heading_ne": "TDS (FY 2083/84)",
         "heading_en": "", "text_ne": "| Interest | 15% | [Income Tax Act s88(1)] |", "text_en": "",
         "kind": "rule_card", "fiscal_year": "2083/84", "sources": ["ITA 88"]},
        {"key": "CARD vat-a", "act": "rule card", "section": "card vat-a", "heading_ne": "VAT (FY 2083/84)",
         "heading_en": "", "text_ne": "| Exempt | [VAT Act s5] |", "text_en": "",
         "kind": "rule_card", "fiscal_year": "2083/84", "sources": ["VAT 5"]},
    ]
    pieces = [{"key": s["key"], "lang": "ne", "text": s["text_ne"], "vec": vec(i)} for i, s in enumerate(sections)]
    return {"model": dafa_search.EMBED_MODEL, "sections": sections, "pieces": pieces,
            "by_key": {s["key"]: s for s in sections}}


def fake_law():
    """The citation check's law (cite_check.law()) for the made-up index, so no law library is needed."""
    import cite_check
    law = {s["key"]: {"ne": s["text_ne"], "en": s["text_en"]} for s in fake_index()["sections"]}
    for v in law.values():
        v["marks"] = cite_check.markers(v["ne"]) | cite_check.markers(v["en"])
    return law


def load_run_exam(path, url):
    spec = importlib.util.spec_from_file_location(f"run_exam_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OLLAMA = url
    return mod


def run(mod, exam, out, flags):
    requests.clear()
    sys.argv = ["run_exam.py", "--exam", str(exam), "--out", str(out), "--open-book", "--k", "2", *flags]
    mod.main()
    return [json.loads(l) for l in open(out, encoding="utf-8")], list(requests)


def main():
    argv = list(sys.argv)  # run() replaces sys.argv for each run_exam call
    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/api/chat"
    dafa_search._index = fake_index()
    dafa_search.embed = lambda texts, model=None: [[1.0, 0.2, 0.1, 0.05] for _ in texts]
    dafa_search.rewrite = lambda q, model="qwen3:8b": "English: test\nTopic: withholding"
    import cite_check  # the same module run_exam imports
    cite_check._law = fake_law()
    tmp = Path(tempfile.mkdtemp())
    exam = tmp / "exam.jsonl"
    exam.write_text("\n".join(json.dumps({"id": i, "tax_area": "tds", "question": f"{i}: tax on interest?"})
                              for i in ("q-good", "q-bad")) + "\n", encoding="utf-8")
    new = load_run_exam(ROOT / "scripts/eval/run_exam.py", url)
    n = 0
    try:
        for think in (True, False):
            for combo in itertools.product([False, True], repeat=4):
                cards, calc, retry, check = combo
                flags = ([] if think else ["--no-think"]) + [f for f, on in zip(
                    ["--cards", "--calc", "--cite-retry", "--check"], combo) if on]
                out = tmp / f"out{n}.jsonl"
                rows, reqs = run(new, exam, out, flags)
                n += 1
                assert len(rows) == 2, (flags, rows)
                for r in rows:
                    keys = [h["key"] for h in r["retrieved"]]
                    assert any(k.startswith("CARD") for k in keys) == cards, (flags, keys)
                    assert keys[:2] == ["ITA 88", "ITA 92"], (flags, keys)  # cards never take one of the k slots
                    assert r["think"] == think
                    if not any(combo):
                        assert set(r) == OLD_FIELDS, (flags, set(r) ^ OLD_FIELDS)
                        continue
                    assert r["switches"] == [s for s, on in zip(["cards", "calc", "cite_retry", "check"], combo) if on]
                    if calc:
                        calls = r["tool_calls"] if not (retry or check) else r["stages"][0]["tool_calls"]
                        assert calls and calls[0]["result"] == "100000*(15/100) = 15,000", calls
                    if retry or check:
                        stages = [s["stage"] for s in r["stages"]]
                        want = ["answer"] + (["retry"] if retry and r["id"] == "q-bad" else []) + (
                            ["check"] if check else [])
                        assert stages == want, (flags, r["id"], stages)
                        if retry and r["id"] == "q-bad":
                            assert r["stages"][0]["flags"] and r["stages"][0]["answer"] == BAD
                            assert r["stages"][1]["answer"] == GOOD and not r["stages"][1]["flags"]
                        assert r["answer"] == (CHECKED if check else GOOD if retry else r["answer"]), (flags, r["id"], r["answer"], r["stages"])
                        if check:
                            sent = [q for q in reqs if "Draft answer:" in q["messages"][1]["content"] and "tools" not in q
                                    or "Draft answer:" in q["messages"][1]["content"] and len(q["messages"]) == 2]
                            assert len(sent) == 2 and "checking a draft answer" in sent[0]["messages"][0]["content"]
                            if r["id"] == "q-bad" and not retry:
                                assert "194J" in sent[-1]["messages"][1]["content"].split("Automatic citation")[1]
                assert all(("tools" in q) == calc for q in reqs), flags
        print(f"ok: {n} switch combinations x 2 questions, thinking on and off")

        # --calc with an empty reply: asked again without the calculator
        ex2 = tmp / "empty.jsonl"
        ex2.write_text(json.dumps({"id": "q-empty", "tax_area": "tds", "question": "q-empty: tax?"}) + "\n")
        rows, reqs = run(new, ex2, tmp / "empty-out.jsonl", ["--calc"])
        assert rows[0]["calc_fallback"] and rows[0]["answer"] == GOOD, rows[0]
        assert "tools" not in reqs[-1] and new.calculator.PROMPT not in reqs[-1]["messages"][0]["content"]
        print("ok: an empty calculator reply is asked again without the calculator")

        # --tds-table and --tds-forms on a one-row table
        table = tmp / "table.jsonl"
        table.write_text(json.dumps({"id": "interest-15", "payment_type": "interest", "fy": ["2082/83", "2083/84"],
                                     "when": {}, "rate": 15, "rule": "Withhold 15% of the interest.",
                                     "final": "advance (not final)", "law": "[Income Tax Act s88(1)]",
                                     "quotes": [{"key": "ITA 88", "quote": "..."}]}) + "\n")
        import tds_table  # the same module run_exam imports
        tds_table.TABLE = table
        rows, reqs = run(new, exam, tmp / "tds-out.jsonl", ["--tds-table", "--no-think"])
        forms = [q for q in reqs if q.get("format")]
        assert len(forms) == 2 and all(q["think"] is False and q["options"]["num_ctx"] == 40960 for q in forms)
        good, bad = rows
        assert good["tds"]["covered"] and good["tds"]["rows"] == ["interest-15"], good["tds"]
        assert "Rs 15,000" in good["tds"]["block"] and good["retrieved"][-1] == {
            "key": "TDS-TABLE", "score": None, "sources": ["ITA 88"]}, good
        answer_req = [q for q in reqs if not q.get("format") and "q-good" in q["messages"][-1]["content"]
                      and q["messages"][0]["role"] == "system"]
        assert "TDS lookup (done by code" in answer_req[0]["messages"][1]["content"]
        assert not bad["tds"]["covered"] and bad["tds"]["block"] is None and len(bad["retrieved"]) == 2
        assert good["switches"] == ["tds_table"]
        gold = tmp / "gold.jsonl"
        gold.write_text(json.dumps({"id": "q-bad", "form": {"payment_type": "interest", "amount": 200000}}) + "\n")
        rows, reqs = run(new, exam, tmp / "gold-out.jsonl", ["--tds-forms", str(gold)])
        assert not any(q.get("format") for q in reqs) and rows[0]["tds"]["facts"] is None
        assert not rows[0]["tds"]["covered"] and "Rs 30,000" in rows[1]["tds"]["block"], rows
        print("ok: --tds-table and --tds-forms add the lookup only for a listed payment")
        if "--old" in argv:  # the same switches-off run with the script from before the switches
            # loaded from scripts/eval/ so it finds the repo's files the same way the new one does
            tmp_copy = ROOT / "scripts/eval/_old_run_exam_for_test.py"
            shutil.copy(argv[argv.index("--old") + 1], tmp_copy)
            try:
                old = load_run_exam(tmp_copy, url)
            finally:
                tmp_copy.unlink()
            for think in ([], ["--no-think"]):
                a, ra = run(old, exam, tmp / f"old{len(think)}.jsonl", think)
                b, rb = run(new, exam, tmp / f"new{len(think)}.jsonl", think)
                strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
                assert strip(a) == strip(b), "switches-off rows differ from the old script"
                assert ra == rb, "switches-off requests differ from the old script"
            print("ok: with every switch off, rows and requests match the old script exactly")
    finally:
        server.shutdown()
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
