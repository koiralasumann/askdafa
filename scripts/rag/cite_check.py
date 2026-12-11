"""Check the law an answer cites against the law library, and look things up in it.

An answer that cites a section that does not exist, a clause that is not in that section, or another country's law
is "made-up law".

    python3 -I scripts/rag/cite_check.py text "Income Tax Act 2058, section 92(1)(f) ..."   # check one text
    python3 -I scripts/rag/cite_check.py run data/eval/runs/<run>.jsonl                      # check a run's answers
    python3 -I scripts/rag/cite_check.py show "ITA 88"          # print a section (Nepali and English), rule or record
    python3 -I scripts/rag/cite_check.py grep "house rent"      # find law records that contain these words

Flags per citation:
  no_section      the Act (or the Rules) has no such section (or rule, or schedule)
  no_subsection   the section has no such numbered subsection
  no_clause       the section has no such lettered clause
  foreign         another country's law (India's Income Tax Act 1961, GST, section 194J, ...)
  not_in_passages a real section, but not among the passages the model was given (a softer flag)
Clauses are checked against the whole section, not only the subsection named, so a clause that exists elsewhere
in the section passes. Directives, the Finance Act and rate sheets are named by page or row and are not checked.
Standard library only; nothing here calls a model.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NE_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
NE_LETTERS = "क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल व श ष स ह".split()
# Romanized clause letters, as models write them: "(kha)", "(kh)", "(gh)"
ROMAN = {"ka": 0, "kha": 1, "kh": 1, "ga": 2, "gha": 3, "gh": 3, "nga": 4, "cha": 5, "ch": 5, "chha": 6, "chh": 6,
         "ja": 7, "jha": 8, "jh": 8, "nya": 9, "yan": 9, "ta": 10, "tha": 11, "da": 12, "dha": 13, "na": 14}
ACTS = {"ITA": "income-tax-act-2058", "VAT": "vat-act-2052"}
ROMAN_NUM = "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv".split()
# Not the word "India" alone: Nepali tax answers name Indian banks, rupees and firms.
FOREIGN = re.compile(r"Income[- ]?tax Act,? 1961|\b(?:C|I|S|U)?GST\b|\b194[A-Z]{1,2}\b|\b80(?:C|CC|CCD|D|E|G|TTA)\b|"
                     r"\bCBDT\b|\bAssessment Year\b", re.I)
AFTER = re.compile(r"^[^\n.;]{0,12}?\bof (?:the )?(?P<act>VAT Rules|Income[- ]Tax Rules|VAT Act|Value Added Tax Act|"
                   r"Income[- ]Tax Act)", re.I)
# "Income Tax Act 2058, section 92(1)(f)", "sections 87 and 88(1)", "rule 21(1)(ख)", "Schedule-2/para-1", "दफा ८८"
CITE = re.compile(r"(?P<word>[Ss]ections?|[Ss]ecs?\.?|\bs\.?(?=\s?[0-9])|[Rr]ules?|[Ss]chedule|दफा|नियम|अनुसूची)"
                  r"\s*[-–]?\s*(?P<first>[0-9०-९]+[A-Za-z]?(?:\s?\([^()\s]{1,7}\))*(?:\s*/\s*(?:para|group)-?\s*[0-9]+)?)")
MORE = re.compile(r"^\s*(?:,|and|&|or|/)\s*(?P<n>[0-9०-९]+[A-Za-z]?(?:\s?\([^()\s]{1,7}\))*)")
ACT_WORDS = [("VATR", re.compile(r"VAT Rules|Value Added Tax Rules|मूल्य अभिवृद्धि कर नियमावली", re.I)),
             ("ITR", re.compile(r"Income[- ]Tax Rules|आयकर नियमावली", re.I)),
             ("VAT", re.compile(r"VAT Act|Value Added Tax Act|मूल्य अभिवृद्धि कर ऐन", re.I)),
             ("ITA", re.compile(r"Income[- ]Tax Act|आयकर ऐन", re.I)),
             ("SKIP", re.compile(r"Finance Act|Directive|निर्देशिका|आर्थिक ऐन|rate sheet|booklet", re.I))]


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def markers(text):
    """Every (x) marker in a text, normalized: Nepali digits to ASCII, Latin letters lower-cased."""
    return {m.translate(NE_DIGITS).lower() for m in re.findall(r"\(([^()\s]{1,7})\)", text or "")}


_law = None


def law():
    """{key: {"ne": text, "en": text, "marks": set}} for Act sections ("ITA 88", "VAT Schedule-1/group-3"), rules
    ("ITR 21", "VATR 6") and every other library record (rate sheets, directives, Finance Act, rule cards)."""
    global _law
    if _law is not None:
        return _law
    _law = {}
    for short, doc in ACTS.items():
        for r in read_jsonl(ROOT / f"data/clean-corrected/{doc}.ne.jsonl"):
            _law.setdefault(f"{short} {r['section']}", {"ne": "", "en": ""})["ne"] += r.get("text") or ""
        en_file = ROOT / f"data/clean-en-2083/{doc}.jsonl"  # optional English translation
        for r in read_jsonl(en_file) if en_file.exists() else []:
            if r.get("section"):
                e = _law.setdefault(f"{short} {r['section']}", {"ne": "", "en": ""})
                e["en"] += (r.get("text") or "") + "\n"
    for path in sorted((ROOT / "data/library").glob("*.jsonl")):
        for r in read_jsonl(path):
            key = r["key"].translate(NE_DIGITS)
            _law.setdefault(key, {"ne": "", "en": ""})["ne"] += r.get("text") or ""
    for v in _law.values():
        v["marks"] = markers(v["ne"]) | markers(v["en"])
    return _law


def clause_ok(token, marks):
    """Is a cited (x) in the section? Accepts the Nepali letter, its Latin position letter (क=a, ख=b) or its
    romanized name (ka, kha), and digits written either way."""
    t = token.translate(NE_DIGITS).lower()
    if t in marks:
        return True
    if token in NE_LETTERS or token[:1] in NE_LETTERS:
        i = NE_LETTERS.index(token[:1])
        return chr(ord("a") + i) in marks if i < 26 else False
    if t in ROMAN:
        i = ROMAN[t]
        if NE_LETTERS[i] in marks or chr(ord("a") + i) in marks:
            return True
    if len(t) == 1 and t.isalpha():
        i = ord(t) - ord("a")
        if i < len(NE_LETTERS) and NE_LETTERS[i] in marks:
            return True
    if t in ROMAN_NUM:  # "(b)(ii)" for the law's "(b)(2)"
        return str(ROMAN_NUM.index(t) + 1) in marks
    return False


def act_for(text, pos, word, end=None):
    """(law, named_here) for a citation at `pos`: the act named right after it ("section 5(3) of the VAT Act"),
    else the last act named earlier on the same line, else earlier in the answer. "rule" alone means the Rules of
    that act. named_here is False when the act came from earlier lines, so the passages may overrule it."""
    rule = word.lower().startswith("rule") or word == "नियम"
    after = AFTER.match(text[end:]) if end is not None else None
    if after:
        a = after.group("act").lower()
        name = ("VATR" if "vat" in a else "ITR") if "rules" in a else ("VAT" if "v" in a[:2] else "ITA")
        return name, True
    line_start = text.rfind("\n", 0, pos) + 1
    named_here = True
    for start in (max(line_start, pos - 120), 0):
        window = text[start:pos]
        best = None
        for name, rx in ACT_WORDS:
            for m in rx.finditer(window):
                if best is None or m.start() > best[1]:
                    best = (name, m.start())
        if best:
            name = best[0]
            break
        named_here = False
    else:
        name = None
    if name == "SKIP":
        return "SKIP", True
    if rule:
        return ("VATR" if name in ("VAT", "VATR") else "ITR"), named_here
    if word.lower().startswith("schedule") and name in ("ITR", "VATR"):
        return name, named_here
    return (name if name in ("ITA", "VAT") else ("ITA" if name in (None, "ITR") else "VAT")), named_here


def parse(token):
    """'92(1)(f)' -> ('92', ['1', 'f']); 'Schedule-2/para-1' parts come in as '2/para-1'."""
    token = token.translate(NE_DIGITS).replace(" ", "")
    m = re.match(r"([0-9]+[A-Za-z]?)((?:\([^()]+\))*)(?:/(para|group)-?([0-9]+))?", token)
    sec, parts, sub, subn = m.group(1), re.findall(r"\(([^()]+)\)", m.group(2)), m.group(3), m.group(4)
    if sec[-1].isalpha():
        sec = sec[:-1] + sec[-1].upper()
    return sec, parts, (f"{sub}-{subn}" if sub else None)


def citations(text):
    """(law, written form, section, [subsection/clause parts], act named on this line?) for every citation."""
    out = []
    for m in CITE.finditer(text):
        word, tokens = m.group("word"), [m.group("first")]
        rest = text[m.end():]
        if word.lower().endswith("s") and not word.lower().startswith("s."):
            while True:
                mm = MORE.match(rest)
                if not mm:
                    break
                tokens.append(mm.group("n"))
                rest = rest[mm.end():]
        act, named_here = act_for(text, m.start(), word, end=len(text) - len(rest))
        schedule = word.lower().startswith("schedule") or word == "अनुसूची"
        for tok in tokens:
            sec, parts, sched_part = parse(tok)
            if schedule and act in ("ITR", "VATR"):
                sec, parts = f"schedule {sec}", []
            elif schedule:
                sec, parts = f"Schedule-{sec}" + (f"/{sched_part}" if sched_part else ""), []
            out.append((act, f"{word} {tok}".strip(), sec, parts, named_here))
    return out


def check(text, retrieved=None):
    """Flags for every citation in an answer. `retrieved`: the passage keys the model was given (run["retrieved"])."""
    L = law()
    given = {r["key"] if isinstance(r, dict) else r for r in (retrieved or [])}
    given |= {k for r in (retrieved or []) if isinstance(r, dict) for k in r.get("sources", [])}  # a rule card's law
    found = []
    for act, written, sec, parts, named_here in citations(text):
        if act == "SKIP" or re.fullmatch(r"(?:Schedule-|schedule )?20[0-9]{2}", sec):  # "Rules 2059": a year
            continue
        key = f"{act} {sec}"
        rec = L.get(key)
        if act in ("ITA", "VAT") and not sec.startswith("Schedule"):
            other = f"{'VAT' if act == 'ITA' else 'ITA'} {sec}"
            # The act was not named on this line, or does not have this section: the passages show which act
            if other in L and in_given(other, given) and (rec is None or not named_here and not in_given(key, given)):
                key, rec = other, L[other]
        if rec is None and sec.startswith("Schedule-"):  # paragraphs and groups are not all separate records
            base = f"{act} {sec.split('/')[0]}"
            if base in L or any(k.startswith(base + "/") for k in L):
                rec = L.get(base) or {"marks": set()}
        if rec is None and act in ("ITR", "VATR") and re.fullmatch(r"\d+[A-Z]+", sec):  # "rule 16k" is rule १६क
            num, suf = re.match(r"(\d+)([A-Z]+)", sec).groups()
            for i in {ROMAN.get(suf.lower(), 0 if suf == "K" else None),
                      ord(suf[0]) - ord("A") if len(suf) == 1 else None} - {None}:
                if i < len(NE_LETTERS) and f"{act} {num}{NE_LETTERS[i]}" in L:
                    key = f"{act} {num}{NE_LETTERS[i]}"
                    rec = L[key]
        flag = None
        if rec is None:
            flag = "no_section"
        else:
            for i, part in enumerate(parts):
                if part.translate(NE_DIGITS).isdigit():
                    n = part.translate(NE_DIGITS)
                    if n not in rec["marks"] and not (i == 0 and f"{key}({n})" in L):  # "VAT 25C(1)" is its own record
                        flag = "no_subsection" if i == 0 else "no_clause"
                        break
                elif not clause_ok(part, rec["marks"]):
                    flag = "no_clause"
                    break
        if flag is None and given and key.split()[0] in ("ITA", "VAT") and not in_given(key, given):
            flag = "not_in_passages"
        found.append({"cited": written, "key": key, "parts": parts, "flag": flag})
    for m in FOREIGN.finditer(text):
        found.append({"cited": m.group(0), "key": None, "parts": [], "flag": "foreign"})
    return found


def in_given(key, given):
    """Was this section (or one of its parts, "VAT 25C(2)", "ITA Schedule-1/para-2") among the passages?"""
    return any(g == key or g.startswith(key + "/") or g.startswith(key + "(") for g in given)


HARD = {"no_section", "no_subsection", "no_clause", "foreign"}


def problems(text, retrieved=None, soft=False):
    """Only the flagged citations; `soft` also returns not_in_passages."""
    keep = HARD | ({"not_in_passages"} if soft else set())
    return [c for c in check(text, retrieved) if c["flag"] in keep]


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "text":
        for c in check(" ".join(sys.argv[2:])):
            print(c)
    elif cmd == "run":
        rows = read_jsonl(sys.argv[2])
        n_flag = 0
        for r in rows:
            p = problems(r.get("answer", ""), r.get("retrieved"))
            n_flag += bool(p)
            if p:
                print(r["id"], [f"{c['cited']}: {c['flag']}" for c in p])
        print(f"{n_flag} of {len(rows)} answers have made-up or foreign law")
    elif cmd == "show":
        key = " ".join(sys.argv[2:]).translate(NE_DIGITS)
        rec = law().get(key)
        if rec is None:
            near = [k for k in law() if k.startswith(key.split()[0] + " ")][:40]
            sys.exit(f"no record {key!r}. Keys look like: {near}")
        print(f"=== {key} (Nepali)\n{rec['ne'].strip()}\n")
        if rec["en"].strip():
            print(f"=== {key} (English, unofficial, through Finance Act 2083)\n{rec['en'].strip()}")
    elif cmd == "grep":
        words = [w.lower() for w in sys.argv[2:]]
        for key, rec in law().items():
            for lang in ("en", "ne"):
                t = rec[lang]
                if t and all(w in t.lower() for w in words):
                    i = t.lower().find(words[0])
                    print(f"{key} [{lang}]: ...{t[max(0, i - 80):i + 160].replace(chr(10), ' ')}...")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
