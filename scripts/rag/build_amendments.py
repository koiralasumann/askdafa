"""Map each Act section to the Finance Act 2083 text that amends it.

The Acts in data/clean-corrected are consolidated through Finance Act 2082. Finance Act 2083 section 55 amends
the VAT Act and section 57 amends the Income Tax Act, one numbered item per section: "(८) दफा २१ को,- ...".
This script cuts those items out of data/library/13566-finance-act-2083.jsonl, word for word, and writes
data/rag/amendments-2083.json: {"ITA 21": {"item": "57(8)", "pages": [203], "text": "..."}}.
Nothing is reworded. Income Tax Act schedule items are kept too ("(२६) अनुसूची-१ को दफा १ ..." -> "ITA Schedule-1/para-1");
VAT schedule amendments are left out: they run for pages and the rate sheets carry them.

    python3 -I scripts/rag/build_amendments.py
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FA = ROOT / "data/library/13566-finance-act-2083.jsonl"
OUT = ROOT / "data/rag/amendments-2083.json"
DEV = str.maketrans("०१२३४५६७८९", "0123456789")
SUFFIX = {"क": "A", "ख": "B", "ग": "C", "घ": "D"}
# (Act, Finance Act section, first page, last page of the chapter)
CHAPTERS = [("VAT", "55", 23, 26), ("ITA", "57", 199, 216)]
HEAD = re.compile(r"^[ \t]*\(([०-९]+)\)[ \t]*(दफा[ \t]*([०-९]+)([क-घ]?)\.?|अनुसूची(?:-([०-९]+)[ \t]*को[ \t]*दफा[ \t]*([०-९]+))?)", re.M)


def main():
    pages = {}
    for line in FA.open(encoding="utf-8"):
        r = json.loads(line)
        pages[r["pages"][0]] = r["text"]
    out = {}
    for act, fa_sec, first, last in CHAPTERS:
        text, starts = "", []
        for p in range(first, last + 1):
            starts.append((len(text), p))
            text += pages[p].rstrip() + "\n"
        page_at = lambda pos: max(p for s, p in starts if s <= pos)
        heads, want = [], 1
        for m in HEAD.finditer(text):  # items are numbered 1, 2, 3...: this skips "(१) दफा ..." inside quoted new text
            if int(m.group(1).translate(DEV)) == want:
                heads.append(m)
                want += 1
        for i, m in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            if m.group(2).startswith("अनुसूची"):
                if act != "ITA" or not m.group(5):
                    break
                key = f"ITA Schedule-{m.group(5).translate(DEV)}/para-{m.group(6).translate(DEV)}"
            else:
                key = f"{act} {m.group(3).translate(DEV)}{SUFFIX.get(m.group(4), '')}"
            out[key] = {"item": f"{fa_sec}({m.group(1).translate(DEV)})",
                        "pages": sorted({page_at(m.start()), page_at(end - 1)}),
                        "text": text[m.start():end].strip()}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(f"{k:10s} FA2083 s{v['item']:7s} pages {v['pages']} {len(v['text'])} chars")
    print(f"{len(out)} sections -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
