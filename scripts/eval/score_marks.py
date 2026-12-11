"""Total the marks for one run: pass rate by tax area, kind and language, dimension averages and failure types.

python3 -I scripts/eval/score_marks.py data/eval/marking/exam-public-v1__qwen3-8b__pub-search
Reads batch-*.marks.jsonl and batch-*.jsonl in that folder; writes scores.json there and prints a summary.
"""
import collections, glob, json, os, sys

DIMS = ["conclusion", "evidence", "application", "uncertainty", "calculation"]


def recheck_pass(m):
    # Apply the fixed pass rule ourselves rather than trusting the marker's own "pass".
    if m.get("critical_error"):
        return False
    if m.get("conclusion") != 2:
        return False
    return all(m.get(d) != 0 for d in DIMS)


def main():
    folder = sys.argv[1]
    items, marks = {}, {}
    for path in sorted(glob.glob(os.path.join(folder, "batch-*.jsonl"))):
        if path.endswith(".marks.jsonl"):
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    m = json.loads(line)
                    marks[m["id"]] = m
        else:
            for line in open(path, encoding="utf-8"):
                it = json.loads(line)
                items[it["id"]] = it

    missing = sorted(set(items) - set(marks))
    mismatched = [i for i, m in marks.items() if bool(m.get("pass")) != recheck_pass(m)]

    def table(key):
        t = collections.defaultdict(lambda: [0, 0])
        for i, m in marks.items():
            t[items[i][key]][1] += 1
            t[items[i][key]][0] += recheck_pass(m)
        return {k: {"passed": p, "total": n} for k, (p, n) in sorted(t.items())}

    dims = {}
    for d in DIMS:
        vals = [m[d] for m in marks.values() if isinstance(m.get(d), int)]
        dims[d] = {"mean": round(sum(vals) / len(vals), 2) if vals else None, "n": len(vals),
                   "zeros": sum(v == 0 for v in vals)}

    scores = {
        "items_marked": len(marks),
        "missing": missing,
        "marker_pass_disagrees_with_rule": mismatched,
        "passed": sum(recheck_pass(m) for m in marks.values()),
        "critical_errors": dict(collections.Counter(m.get("critical_error") for m in marks.values() if m.get("critical_error"))),
        "by_tax_area": table("tax_area"),
        "by_kind": table("kind"),
        "by_language": table("language"),
        "dimensions": dims,
        "failure_types": dict(collections.Counter(f for m in marks.values() for f in m.get("failure_types", [])).most_common()),
        "actions": dict(collections.Counter(m.get("action") for m in marks.values())),
        "action_inappropriate": sorted(i for i, m in marks.items() if m.get("action_appropriate") is False),
        "fabricated_sections": {i: m["fabricated_sections"] for i, m in sorted(marks.items()) if m.get("fabricated_sections")},
    }
    with open(os.path.join(folder, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
