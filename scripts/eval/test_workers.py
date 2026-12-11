"""Offline test of run_exam.py --workers (several questions at once), with a fake Ollama that answers slowly.

    python3 -I scripts/eval/test_workers.py

Reuses test_switches.py's fake server and tiny made-up index; no model or real index is needed. Checks that, in both
open-book and closed-book mode:
  - --workers 4 answers every question once, with the same answers and fields as --workers 1 (plus "workers")
  - the fake server really saw several requests at once, and never more than 4
  - --workers 1 rows carry no "workers" field, so one-at-a-time runs look exactly as before
"""
import json
import shutil
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/eval"))
import test_switches as ts  # noqa: E402

live = {"now": 0, "max": 0}
lock = threading.Lock()


class Slow(ts.Fake):
    def do_POST(self):
        with lock:
            live["now"] += 1
            live["max"] = max(live["max"], live["now"])
        time.sleep(0.15)
        try:
            super().do_POST()
        finally:
            with lock:
                live["now"] -= 1


def run(mod, exam, out, flags):
    sys.argv = ["run_exam.py", "--exam", str(exam), "--out", str(out), *flags]
    mod.main()
    return {r["id"]: r for r in map(json.loads, open(out, encoding="utf-8"))}


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/api/chat"
    ts.dafa_search._index = ts.fake_index()
    ts.dafa_search.embed = lambda texts, model=None: [[1.0, 0.2, 0.1, 0.05] for _ in texts]
    ts.dafa_search.rewrite = lambda q, model="qwen3:8b": "English: test\nTopic: withholding"
    tmp = Path(tempfile.mkdtemp())
    exam = tmp / "exam.jsonl"
    ids = [f"q-good-{i}" for i in range(12)] + ["q-bad-1"]
    exam.write_text("".join(json.dumps({"id": i, "tax_area": "tds", "question": f"{i}: tax on interest?"}) + "\n"
                            for i in ids), encoding="utf-8")
    mod = ts.load_run_exam(ROOT / "scripts/eval/run_exam.py", url)
    try:
        for mode in (["--open-book", "--k", "2"], []):
            name = "open" if mode else "closed"
            live["max"] = 0
            one = run(mod, exam, tmp / f"{name}-1.jsonl", mode)
            assert live["max"] == 1, f"{name}: one at a time sent {live['max']} requests at once"
            live["max"] = 0
            four = run(mod, exam, tmp / f"{name}-4.jsonl", mode + ["--workers", "4"])
            assert 1 < live["max"] <= 4, f"{name}: --workers 4 had {live['max']} requests at once"
            assert set(one) == set(four) == set(ids), f"{name}: answered ids differ"
            for i in ids:
                a, b = dict(one[i]), dict(four[i])
                assert "workers" not in a and b.pop("workers") == 4, f"{name}: workers field wrong on {i}"
                a.pop("seconds"), b.pop("seconds")
                assert a == b, f"{name}: {i} differs between one and four at a time"
            print(f"ok: {name} book, --workers 4 gives the same {len(ids)} rows as one at a time "
                  f"(up to {live['max']} requests at once)")
    finally:
        server.shutdown()
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
