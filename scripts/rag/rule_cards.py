"""Rule cards: short English tables that join rules spread over several sections of the law.

    python3 -I scripts/rag/rule_cards.py check data/library/rule-cards-work/tds.jsonl   # check one draft file
    python3 -I scripts/rag/rule_cards.py build    # check every draft, then write data/library/rule-cards-2083.jsonl

Drafts are written by helpers following data/library/rule-cards-work/INSTRUCTIONS.md. Every row of a card carries
the law it rests on and short quotes copied from the law library. The check:
  1. every quote is found word for word in the record it names (spaces and line breaks ignored), and the row
     cites that record in its [brackets]
  2. every number in a row appears in one of its quotes, as digits or as words ("fifteen percent", "पाँच लाख")
  3. every law the card cites passes scripts/rag/cite_check.py (no made-up sections or clauses)
  4. every row appears in the card text, and a card is at most MAX_CHARS long
`build` refuses to write anything if any card fails.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rag"))
import cite_check  # noqa: E402

WORK = ROOT / "data/library/rule-cards-work"
OUT = ROOT / "data/library/rule-cards-2083.jsonl"
MAX_CHARS = 1800
EN_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                        "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
EN_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
EN_SCALE = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lakhs": 100000, "million": 1000000,
            "crore": 10000000, "crores": 10000000}
NE_WORDS = {w: n for n, ws in {
    1: "एक", 2: "दुई", 3: "तीन तिन", 4: "चार", 5: "पाँच पांच", 6: "छ", 7: "सात", 8: "आठ", 9: "नौ", 10: "दश दस",
    11: "एघार", 12: "बाह्र", 13: "तेह्र", 14: "चौध", 15: "पन्ध्र", 16: "सोह्र", 17: "सत्र", 18: "अठार", 19: "उन्नाइस",
    20: "बीस बिस", 21: "एक्काइस", 22: "बाइस", 23: "तेइस", 24: "चौबीस", 25: "पच्चीस पच्चिस", 26: "छब्बीस",
    27: "सत्ताइस", 28: "अट्ठाइस", 29: "उनन्तीस", 30: "तीस तिस", 32: "बत्तीस", 35: "पैंतीस पैँतीस", 36: "छत्तीस",
    40: "चालीस चालिस", 45: "पैंतालीस", 50: "पचास", 60: "साठी साठ", 70: "सत्तरी", 75: "पचहत्तर", 80: "असी", 90: "नब्बे",
    100: "सय", 1.5: "डेढ", 2.5: "अढाई"}.items() for w in ws.split()}
NE_SCALE = {"हजार": 1000, "लाख": 100000, "करोड": 10000000}


def norm(text):
    return re.sub(r"\s+", " ", (text or "").translate(cite_check.NE_DIGITS)).strip()


def word_numbers(text):
    """Every number written in words in a text: "twenty thousand" -> 20000, "one point five" -> 1.5, "पाँच लाख"."""
    out = set()
    toks = re.findall(r"[A-Za-z]+|[ऀ-ॿ]+|\d+(?:\.\d+)?", norm(text).lower().replace("-", " "))
    i = 0
    while i < len(toks):
        total, cur, j, seen = 0, 0, i, False
        while j < len(toks):
            t = toks[j]
            if t in EN_UNITS or t in NE_WORDS:
                cur += EN_UNITS.get(t, NE_WORDS.get(t, 0))
            elif t in EN_TENS:
                cur += EN_TENS[t]
            elif re.fullmatch(r"\d+(?:\.\d+)?", t) and not seen:
                cur += float(t)
            elif t in EN_SCALE or t in NE_SCALE:
                scale = EN_SCALE.get(t) or NE_SCALE[t]
                cur = (cur or 1) * scale
                if scale >= 1000:
                    total, cur = total + cur, 0
            elif t == "and" and seen:
                j += 1
                continue
            elif t in ("point", "दशमलव") and seen and j + 1 < len(toks) and (toks[j + 1] in EN_UNITS
                                                                           or toks[j + 1] in NE_WORDS):
                total, cur = total + cur + EN_UNITS.get(toks[j + 1], NE_WORDS.get(toks[j + 1], 0)) / 10, 0
                j += 2
                continue
            elif t == "साढे" and not seen and j + 1 < len(toks) and toks[j + 1] in NE_WORDS:  # साढे सात = 7.5
                cur += NE_WORDS[toks[j + 1]] + 0.5
                j += 2
                seen = True
                continue
            else:
                break
            seen = True
            j += 1
        if seen:
            out.add(total + cur)
        i = max(j, i + 1)
    return out


def numbers(text):
    """Digits in a text as numbers ("Rs 20,000" -> 20000, "1.5%" -> 1.5, "10 lakh" -> 1000000)."""
    out = set()
    for n, scale in re.findall(r"(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*(lakhs?|crores?|thousand|million|हजार|लाख|करोड)\b)?",
                               norm(text), flags=re.I):
        out.add(float(n.replace(",", "")) * (EN_SCALE.get(scale.lower()) or NE_SCALE.get(scale) or 1))
    return out


def row_numbers(row):
    """Numbers a row states as facts: not the law it cites, not section numbers, not the fiscal year."""
    t = re.sub(r"\[[^\]]*\]", " ", row)
    t = re.sub(r"\b(?:FY|fiscal year|income year)\s*\d{4}/\d{2}\b|\b20\d{2}/\d{2}\b|\b20[5-9]\d\b", " ", t, flags=re.I)
    t = re.sub(r"(?i)\b(?:sections?|s|rules?|schedules?|groups?|paras?|clauses?|sub-?sections?)\.?\s?-?\d+[A-Za-z]?"
               r"(?:\s?\([^)]{1,7}\))*", " ", t)
    return numbers(t)


# A quote from one of these must be cited in its row's [brackets] by these words
SOURCE_WORDS = {"RATES-": "rate sheet", "ITD": "Income Tax Directive", "VATD": "VAT Directive",
                "FA2083-BOOKLET": "Finance Act 2083", "FA2083": "Finance Act 2083", "ITR-AMD": "Income Tax Rules",
                "VATR-AMD": "VAT Rules"}


def cites(row, key):
    """Does the row's [law] cite the record this quote came from?"""
    brackets = " ".join(re.findall(r"\[([^\]]*)\]", row))
    if key.split()[0] in ("ITA", "VAT", "ITR", "VATR"):
        cited = {c["key"] for c in cite_check.check(brackets)}
        return any(key == c or key.startswith((c + "/", c + "(")) or c.startswith((key + "/", key + "("))
                   for c in cited)
    word = next(w for prefix, w in SOURCE_WORDS.items() if key.startswith(prefix))
    return word.lower() in brackets.lower()


def check_card(card):
    problems = []
    L = cite_check.law()
    text = card.get("text", "")
    if len(text) > MAX_CHARS:
        problems.append(f"card is {len(text)} characters (max {MAX_CHARS})")
    for c in cite_check.problems(text):
        problems.append(f"card cites {c['cited']!r}: {c['flag']}")
    for row in card.get("rows", []):
        r = row.get("row", "")
        if norm(r) not in norm(text):
            problems.append(f"row not in card text: {r[:60]!r}")
        have = set()
        for q in row.get("quotes", []):
            rec = L.get(q.get("key", "").translate(cite_check.NE_DIGITS))
            if rec is None:
                problems.append(f"no law record {q.get('key')!r}")
                continue
            if norm(q.get("quote")) not in norm(rec["ne"]) and norm(q.get("quote")) not in norm(rec["en"]):
                problems.append(f"quote not found word for word in {q['key']}: {q.get('quote', '')[:70]!r}")
                continue
            if not cites(r, q["key"].translate(cite_check.NE_DIGITS)):
                problems.append(f"quote from {q['key']}, but the row's [law] does not cite it: {r[:60]!r}")
            have |= numbers(q["quote"]) | word_numbers(q["quote"])
        missing = sorted(n for n in row_numbers(r) if n not in have and not any(abs(n - h) < 1e-9 for h in have))
        if missing:
            problems.append(f"numbers not in the row's quotes {[int(n) if n == int(n) else n for n in missing]}: "
                            f"{r[:70]!r}")
        if not row.get("quotes"):
            problems.append(f"row has no quotes: {r[:60]!r}")
    return problems


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def check_file(path):
    bad = 0
    for card in load(path):
        p = check_card(card)
        bad += bool(p)
        print(f"{'FAIL' if p else 'ok  '} {card.get('card_id')}")
        for x in p:
            print(f"       - {x}")
    return bad


def build():
    files = sorted(WORK.glob("*.jsonl"))
    if sum(check_file(f) for f in files):
        sys.exit("some cards fail the check; nothing written")
    with OUT.open("w", encoding="utf-8") as f:
        for path in files:
            for c in load(path):
                f.write(json.dumps({
                    "doc_id": "rule-cards-2083", "key": f"CARD {c['card_id']}", "unit": f"card {c['card_id']}",
                    "title": "AskDafa rule card (a summary of the law, checked against it)",
                    "heading": c["heading"], "text": c["text"], "kind": "rule_card", "fiscal_year": "2083/84",
                    "sources": sorted({q["key"] for r in c["rows"] for q in r["quotes"]}),
                    "source_file": f"data/library/rule-cards-work/{path.name}"}, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        sys.exit(1 if check_file(sys.argv[2]) else 0)
    elif sys.argv[1:2] == ["build"]:
        build()
    else:
        sys.exit(__doc__)
