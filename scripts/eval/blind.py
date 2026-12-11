"""Blind marking: mix several runs' marking items under neutral ids, then map the marks back.

make:    python3 -I scripts/eval/blind.py make <blind_dir> <n_batches> <run name> [<run name> ...]
         reads data/eval/marking/<run name>/batch-*.jsonl (from prep_marking.py), shuffles all items together,
         writes <blind_dir>/batch-N.jsonl with ids b001..., and the key to <blind_dir>.map.json (outside the folder).
unblind: python3 -I scripts/eval/blind.py unblind <blind_dir>
         reads <blind_dir>/batch-*.marks.jsonl, writes data/eval/marking/<run name>/batch-1.marks.jsonl with the real ids.
"""
import glob, json, os, random, sys

M = "data/eval/marking"


def items_of(run):
    out = []
    for p in sorted(glob.glob(f"{M}/{run}/batch-*.jsonl")):
        if not p.endswith(".marks.jsonl"):
            out += [json.loads(l) for l in open(p, encoding="utf-8")]
    return out


if sys.argv[1] == "make":
    blind, n, runs = sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    pool = [(run, it) for run in runs for it in items_of(run)]
    random.Random(2083).shuffle(pool)
    os.makedirs(blind, exist_ok=True)
    key, size = [], -(-len(pool) // n)
    for b in range(n):
        with open(f"{blind}/batch-{b + 1}.jsonl", "w", encoding="utf-8") as f:
            for k, (run, it) in enumerate(pool[b * size:(b + 1) * size], start=b * size + 1):
                bid = f"b{k:03d}"
                key.append({"blind_id": bid, "run": run, "id": it["id"]})
                f.write(json.dumps({**it, "id": bid}, ensure_ascii=False) + "\n")
    json.dump(key, open(blind.rstrip("/") + ".map.json", "w"), indent=0)
    print(f"{len(pool)} items from {len(runs)} runs -> {n} batches in {blind}")
else:
    blind = sys.argv[2]
    key = {k["blind_id"]: k for k in json.load(open(blind.rstrip("/") + ".map.json"))}
    marks = {}
    for p in sorted(glob.glob(f"{blind}/batch-*.marks.jsonl")):
        for l in open(p, encoding="utf-8"):
            m = json.loads(l)
            k = key[m["id"]]
            marks.setdefault(k["run"], {})[k["id"]] = {**m, "id": k["id"]}
    for run in sorted({k["run"] for k in key.values()}):
        order = [it["id"] for it in items_of(run)]
        got = marks.get(run, {})
        missing = [i for i in order if i not in got]
        with open(f"{M}/{run}/batch-1.marks.jsonl", "w", encoding="utf-8") as f:
            for i in order:
                if i in got:
                    f.write(json.dumps(got[i], ensure_ascii=False) + "\n")
        print(run, len(got), "marks", f"MISSING {missing}" if missing else "")
