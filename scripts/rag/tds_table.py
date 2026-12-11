"""The TDS table: code, not the model, picks the TDS rule (run_exam.py --tds-table).

    python3 -I scripts/rag/tds_table.py check                 # check every row of data/rag/tds-table.jsonl
    python3 -I scripts/rag/tds_table.py lookup '{"payment_type": "rent_land_building", "amount": 600000}'
    python3 -I scripts/rag/tds_table.py test                  # tests of the lookup on a small made-up table
    python3 -I scripts/rag/tds_table.py gold FORMS.jsonl      # check hand-labelled forms and show their lookup
    python3 -I scripts/rag/tds_table.py types                 # the form's fields and the values each can take

How it works: the model reads the question and fills a short form (FORM_FIELDS): the payment type, and a few
facts about the payer and the payee, each "yes", "no" or "unknown". Code finds the table rows that fit. If a fact
the rows depend on is unknown, code works out each case and names the fact that decides. Code also does the sum.
The model then writes the answer with that result in front of it. A payment type that is not in the table
("not_listed") goes down the normal path.

Each table row is checked like a rule card: quotes found word for word in the law the
row cites, every number in the row found in its quotes, and every citation passes the citation checker.
"""
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rag"))
import calculator  # noqa: E402

TABLE = ROOT / "data/rag/tds-table.jsonl"
# The facts a row can depend on, with the values each can take. "unknown" is always allowed in a form.
CONDITIONS = {
    "payer_resident": ["yes", "no"],
    "payer_kind": ["individual", "bank_or_financial_institution", "listed_company", "cooperative", "government",
                   "other_entity"],
    "payee_kind": ["individual", "private_firm", "entity"],  # private_firm: a sole proprietorship
    "payee_resident": ["yes", "no"],
    "payee_vat_registered": ["yes", "no"],
    "payee_in_business": ["yes", "no"],  # the payment is part of the payee's business
}
# Payment types whose tax base is not the whole payment (a gain, a profit, a benefit, or a prize with an exempt first
# part), so code gives the rate but does not multiply it by the amount.
NO_SUM = {"windfall_gain", "retirement_payment", "retirement_payment_other", "unapproved_retirement_fund_benefit",
          "commodity_future_profit", "investment_insurance_profit"}
DEFAULT_YEAR = "2083/84"  # when the question names no fiscal year: the current law
LAW_YEARS = {"2083/84": "Finance Act 2083", "2082/83": "Finance Act 2082"}


def law_year(fiscal_year):
    """Which law a fiscal year falls under: '2083/84' (Finance Act 2083 and later) or '2082/83' (Finance Act 2082,
    used for that year and earlier ones, the closest law we hold)."""
    m = re.match(r"(20\d\d)", fiscal_year or "")
    if not m:
        return DEFAULT_YEAR
    return "2083/84" if int(m.group(1)) >= 2083 else "2082/83"


def load(path=TABLE):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def payment_types(rows=None):
    return sorted({r["payment_type"] for r in (rows if rows is not None else load())})


def form_schema(rows=None):
    """JSON schema for the form (Ollama's `format`)."""
    props = {"payment_type": {"type": "string", "enum": payment_types(rows) + ["not_listed"]},
             "amount": {"type": ["number", "null"]},
             "fiscal_year": {"type": ["string", "null"]}}
    for f, values in CONDITIONS.items():
        props[f] = {"type": "string", "enum": values + ["unknown"]}
    return {"type": "object", "properties": props, "required": list(props)}


FACTS_PROMPT = ("Read the tax question below. In a few short lines, list: (1) the payment it is about, who pays it "
                "and who receives it; (2) the facts the question gives about them (resident or not, individual or "
                "company, VAT-registered or not, in business or not, the amount, the fiscal year); (3) the facts it "
                "does not give that could change the tax withheld. Don't answer the question.\n\nQuestion: ")


def form_prompt(question, facts, rows=None):
    kinds = ", ".join(payment_types(rows))
    return (f"Question: {question}\n\nFacts noted:\n{facts}\n\nFill in the form about the main payment in the question. "
            f"payment_type must be one of: {kinds}. Use not_listed if the question is not about tax withheld on a "
            "payment, or the payment is not in the list. For every other field, use unknown when the question does "
            "not say. amount: the payment in rupees, or null. fiscal_year: like 2083/84, or null if not named.")


def _fits(row, form):
    """False if a known fact in the form contradicts the row's conditions."""
    for f, allowed in row.get("when", {}).items():
        v = form.get(f, "unknown")
        if v not in (None, "unknown") and v not in allowed:
            return False
    return True


def lookup(form, rows=None):
    """{'covered': bool, 'cases': [{'given': {field: value}, 'rows': [row, ...]}], 'deciding': [fields]}."""
    rows = load() if rows is None else rows
    year = law_year(form.get("fiscal_year"))
    cand = [r for r in rows if r["payment_type"] == form.get("payment_type") and year in r["fy"] and _fits(r, form)]
    if not cand:
        return {"covered": False, "year": year, "cases": [], "deciding": []}
    open_fields = sorted({f for r in cand for f in r.get("when", {}) if form.get(f, "unknown") in (None, "unknown")})
    by_outcome = {}
    for values in itertools.product(*[CONDITIONS[f] for f in open_fields]):
        scenario = {**form, **dict(zip(open_fields, values))}
        fit = [r for r in cand if _fits(r, scenario)]
        if not fit:
            continue
        top = max(len(r.get("when", {})) for r in fit)  # the most specific rows win
        chosen = tuple(sorted(r["id"] for r in fit if len(r.get("when", {})) == top))
        by_outcome.setdefault(chosen, []).append(dict(zip(open_fields, values)))
    cases = []
    for ids, scenarios in by_outcome.items():
        # describe the case by the facts that are the same in all its scenarios
        given = {f: scenarios[0][f] for f in open_fields if len({s[f] for s in scenarios}) == 1}
        cases.append({"given": given, "rows": [r for r in cand if r["id"] in ids]})
    deciding = sorted({f for c in cases for f in c["given"]}) if len(cases) > 1 else []
    for c in cases:
        c["given"] = {f: v for f, v in c["given"].items() if f in deciding}
    return {"covered": bool(cases), "year": year, "cases": cases, "deciding": deciding}


FIELD_TEXT = {"payer_resident": "the payer is resident in Nepal", "payee_resident": "the payee is resident in Nepal",
              "payee_vat_registered": "the payee is VAT-registered", "payee_in_business": "the payment is part of the payee's business",
              "payer_kind": "the payer is", "payee_kind": "the payee is"}


def _case_text(given):
    parts = []
    for f, v in given.items():
        if f in ("payer_kind", "payee_kind"):
            parts.append(f"{FIELD_TEXT[f]} {v.replace('_', ' ')}")
        else:
            parts.append(FIELD_TEXT[f] if v == "yes" else "not: " + FIELD_TEXT[f])
    return "; ".join(parts)


def render(result, form):
    """The block of text the model gets with the passages."""
    if not result["covered"]:
        return None
    amount = form.get("amount")
    lines = [f"TDS lookup (done by code from AskDafa's TDS table, law for FY {result['year']}, "
             f"{LAW_YEARS[result['year']]}):", f"Payment: {form['payment_type'].replace('_', ' ')}"
             + (f", Rs {amount:,.0f}" if isinstance(amount, (int, float)) else "")]
    for c in result["cases"]:
        head = f"- If {_case_text(c['given'])}:" if c["given"] else "-"
        for r in c["rows"]:
            sum_text = ""
            no_sum = r["payment_type"] in NO_SUM or r["payment_type"].startswith("gain_on_")
            if no_sum and r.get("rate") is not None:
                sum_text = " Work out the base from this rule before applying the rate."
            elif isinstance(amount, (int, float)) and r.get("rate") is not None:
                sum_text = " Tax: Rs " + calculator.calculate(f"{amount}*{r['rate']}/100").split(" = ")[-1]
            lines.append(f"{head} {r['rule']} Withholding is {r['final']}.{sum_text} Law: {r['law']}.")
    if result["deciding"]:
        lines.append("The answer depends on: " + ", ".join(FIELD_TEXT[f].replace("the payer is", "the kind of payer")
                     .replace("the payee is", "the kind of payee") for f in result["deciding"])
                     + ". The question does not say, so give each case and say which fact decides it.")
    lines.append("Use these rates, sections and amounts as given: they come from the law. "
                 "Still check that the payment type fits the question.")
    return "\n".join(lines)


def form_problems(form, rows=None):
    """What is wrong with a filled-in form (an empty list if nothing)."""
    schema, p = form_schema(rows), []
    for f, spec in schema["properties"].items():
        v = form.get(f)
        if f not in form:
            p.append(f"missing {f}")
        elif "enum" in spec and v not in spec["enum"]:
            p.append(f"{f}={v!r} is not one of the allowed values")
        elif f == "amount" and not (v is None or isinstance(v, (int, float))):
            p.append("amount must be a number or null")
        elif f == "fiscal_year" and v is not None and not re.fullmatch(r"20\d\d/\d\d", str(v)):
            p.append("fiscal_year must look like 2081/82, or be null")
    p += [f"unknown field {f}" for f in form if f not in schema["properties"]]
    return p


def check_rows(path=TABLE):
    import cite_check
    import rule_cards
    L = cite_check.law()

    def found(q, lang):
        rec = L.get(q.get("key", "").translate(cite_check.NE_DIGITS))
        return rec is not None and rule_cards.norm(q.get("quote")) in rule_cards.norm(rec[lang])

    rows, bad, seen = load(path), 0, set()
    for r in rows:
        p = []
        for k in ("id", "payment_type", "fy", "rule", "final", "law", "row", "quotes"):
            if not r.get(k):
                p.append(f"missing {k}")
        if r.get("id") in seen:
            p.append("duplicate id")
        seen.add(r.get("id"))
        for f, allowed in r.get("when", {}).items():
            if f not in CONDITIONS or not set(allowed) <= set(CONDITIONS[f]):
                p.append(f"bad condition {f}={allowed}")
        if set(r.get("fy", [])) - set(LAW_YEARS):
            p.append(f"bad fy {r.get('fy')}")
        qs = r.get("quotes", [])
        if "2082/83" in r.get("fy", []) and not any(q.get("key", "").split()[0] in ("ITA", "ITR") and found(q, "ne")
                                                    for q in qs):
            p.append("a 2082/83 row needs a quote from the Nepali Act or Rules text (the Finance Act 2082 law)")
        if "2083/84" in r.get("fy", []) and not any(
                q.get("key", "").startswith(("RATES-", "FA2083", "ITR-AMD")) or found(q, "en") for q in qs):
            p.append("a 2083/84 row needs a quote from the English Act text, a FY 2083/84 rate sheet or Finance Act 2083")
        if r.get("final") not in ("final", "advance (not final)", "not withheld"):
            p.append(f"final must be 'final', 'advance (not final)' or 'not withheld', not {r.get('final')!r}")
        if r.get("rate") is not None and not re.search(rf"(?<![\d.]){r['rate']:g}%", r.get("row", "")):
            p.append(f"rate {r.get('rate')} is not in the row text")
        if r.get("law", "") not in r.get("row", ""):
            p.append("the row text must contain its law, written as in `law`")
        card = {"card_id": r.get("id"), "heading": "", "text": r.get("row", ""),
                "rows": [{"row": r.get("row", ""), "quotes": r.get("quotes", [])}]}
        p += rule_cards.check_card(card)
        bad += bool(p)
        print(f"{'FAIL' if p else 'ok  '} {r.get('id')}")
        for x in p:
            print(f"       - {x}")
    # two rows with the same conditions for the same payment and year would make the lookup ambiguous
    for a, b in itertools.combinations(rows, 2):
        if a["payment_type"] == b["payment_type"] and set(a["fy"]) & set(b["fy"]) and a.get("when", {}) == b.get("when", {}):
            print(f"FAIL {a['id']} and {b['id']}: same payment, year and conditions")
            bad += 1
    print(f"{len(rows)} rows, {len(payment_types(rows))} payment types, {bad} failing")
    return bad


def test():
    rows = [
        {"id": "rent", "payment_type": "rent_land_building", "fy": ["2083/84"], "when": {}, "rate": 10,
         "rule": "10% of the rent.", "final": "advance (not final)", "law": "[Income Tax Act s88(1)(5)]"},
        {"id": "rent-indiv", "payment_type": "rent_land_building", "fy": ["2083/84"],
         "when": {"payee_kind": ["individual"], "payee_in_business": ["no"]}, "rate": 10,
         "rule": "10% of the rent.", "final": "final", "law": "[Income Tax Act s88(1)(5), s92(1)(b)]"},
        {"id": "truck-vat", "payment_type": "carrier_vehicle_hire", "fy": ["2083/84"],
         "when": {"payee_vat_registered": ["yes"]}, "rate": 1.5, "rule": "1.5%.", "final": "advance (not final)",
         "law": "[Income Tax Act s88(1)(8)]"},
        {"id": "truck", "payment_type": "carrier_vehicle_hire", "fy": ["2083/84"], "when": {}, "rate": 2.5,
         "rule": "2.5%.", "final": "advance (not final)", "law": "[Income Tax Act s88(1)(8)]"},
        {"id": "old-truck", "payment_type": "carrier_vehicle_hire", "fy": ["2082/83"], "when": {}, "rate": 2.5,
         "rule": "2.5%.", "final": "advance (not final)", "law": "[Income Tax Act s88(1)(8)]"},
    ]
    r = lookup({"payment_type": "carrier_vehicle_hire", "payee_vat_registered": "unknown", "amount": 200000}, rows)
    assert r["deciding"] == ["payee_vat_registered"] and len(r["cases"]) == 2, r
    text = render(r, {"payment_type": "carrier_vehicle_hire", "amount": 200000})
    assert "Rs 3,000" in text and "Rs 5,000" in text and "depends on" in text, text
    r = lookup({"payment_type": "carrier_vehicle_hire", "payee_vat_registered": "yes"}, rows)
    assert [c["rows"][0]["id"] for c in r["cases"]] == ["truck-vat"] and not r["deciding"], r
    r = lookup({"payment_type": "carrier_vehicle_hire", "payee_vat_registered": "no", "fiscal_year": "2081/82"}, rows)
    assert r["year"] == "2082/83" and r["cases"][0]["rows"][0]["id"] == "old-truck", r
    prize = [{"id": "prize", "payment_type": "windfall_gain", "fy": ["2083/84"], "when": {}, "rate": 25, "rule": "25%.",
              "final": "final", "law": "[Income Tax Act s88A(1)]"}]
    text = render(lookup({"payment_type": "windfall_gain", "amount": 700000}, prize), {"payment_type": "windfall_gain", "amount": 700000})
    assert "Tax: Rs" not in text and "Work out the base" in text, text
    r = lookup({"payment_type": "rent_land_building", "payee_kind": "individual", "payee_in_business": "no"}, rows)
    assert [x["id"] for x in r["cases"][0]["rows"]] == ["rent-indiv"], r
    r = lookup({"payment_type": "rent_land_building", "payee_kind": "entity"}, rows)
    assert [x["id"] for x in r["cases"][0]["rows"]] == ["rent"] and not r["deciding"], r
    r = lookup({"payment_type": "rent_land_building"}, rows)
    assert len(r["cases"]) == 2 and r["deciding"] == ["payee_in_business", "payee_kind"], r
    assert not lookup({"payment_type": "not_listed"}, rows)["covered"]
    assert law_year(None) == "2083/84" and law_year("2084/85") == "2083/84" and law_year("2080/81") == "2082/83"
    schema = form_schema(rows)
    assert schema["properties"]["payment_type"]["enum"][-1] == "not_listed"
    print("tds_table: lookup tests pass")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        sys.exit(1 if check_rows(Path(sys.argv[2]) if len(sys.argv) > 2 else TABLE) else 0)
    elif cmd == "lookup":
        f = json.loads(sys.argv[2])
        print(render(lookup(f), f) or "not covered: the normal path")
    elif cmd == "test":
        test()
    elif cmd == "gold":
        bad = 0
        for l in open(sys.argv[2], encoding="utf-8"):
            g = json.loads(l)
            p = form_problems(g["form"])
            bad += bool(p)
            print(f"=== {g['id']}" + "".join(f"\n  FORM PROBLEM: {x}" for x in p))
            print(render(lookup(g["form"]), g["form"]) or "not covered: the normal path", end="\n\n")
        sys.exit(1 if bad else 0)
    elif cmd == "types":
        for f, spec in form_schema()["properties"].items():
            print(f"{f}: {', '.join(map(str, spec['enum'])) if 'enum' in spec else spec['type']}")
    else:
        sys.exit(__doc__)
