"""Check public benchmark items against the official law files.

Each item must quote the law word for word (key_quote) from the row it names (source_file + source_row).
Numbers listed in key_numbers should appear in that quote (Devanagari digits and commas are normalised).

    python3 -I scripts/eval/check_public_items.py data/eval/exam-public-v1.jsonl [more files]

Exit code 1 if any item fails. Number misses are warnings, because the Acts often write numbers as words.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = [p for p in sorted((ROOT / "data/library").glob("*.jsonl")) if "rule-cards" not in p.name] + \
           [p for p in sorted((ROOT / "data/clean-corrected").glob("*.ne.jsonl"))]
FIELDS = ["id", "level", "kind", "tax_area", "language", "question", "answer", "section",
          "source_file", "source_row", "key_quote", "key_numbers", "fiscal_year"]
DEV = str.maketrans("०१२३४५६७८९", "0123456789")


def norm(s):
    return re.sub(r"\s+", " ", s.translate(DEV)).strip()


def digits(s):
    return norm(s).replace(",", "")


def load_rows():
    rows = {}
    for p in OFFICIAL:
        rel = str(p.relative_to(ROOT))
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            for k in {r.get("key"), r.get("section")} - {None, ""}:
                rows[(rel, str(k))] = r.get("text", "")
    return rows


def main(paths):
    rows, seen, bad = load_rows(), set(), 0
    for path in paths:
        for n, line in enumerate(Path(path).open(encoding="utf-8"), 1):
            it, errs, warns = json.loads(line), [], []
            errs += [f"missing {f}" for f in FIELDS if f not in it]
            if it.get("id") in seen:
                errs.append("duplicate id")
            seen.add(it.get("id"))
            if it.get("level") not in ("lookup", "apply"):
                errs.append("level must be lookup or apply")
            if it.get("language") not in ("en", "rn"):
                errs.append("language must be en or rn")
            if it.get("tax_area") not in ("income_tax", "tds", "vat", "salary"):
                errs.append("bad tax_area")
            text = rows.get((it.get("source_file", ""), str(it.get("source_row", ""))))
            if text is None:
                errs.append(f"row not found: {it.get('source_file')} / {it.get('source_row')}")
            elif norm(it.get("key_quote", "")) not in norm(text):
                errs.append("key_quote is not word for word in that row")
            elif len(norm(it.get("key_quote", ""))) < 15:
                errs.append("key_quote too short")
            if text is not None:
                q = digits(it.get("key_quote", ""))
                warns += [f"number {x} not in quote" for x in it.get("key_numbers") or [] if digits(str(x)) not in q]
            status = "FAIL" if errs else ("warn" if warns else "ok")
            bad += bool(errs)
            if errs or warns:
                print(f"{status:4s} {path}:{n} {it.get('id')}: {'; '.join(errs + warns)}")
    print(f"{len(seen)} items checked, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
