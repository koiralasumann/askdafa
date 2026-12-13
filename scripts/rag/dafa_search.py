"""Search the दफा library: the Income Tax Act 2058 and VAT Act 2052, one record per section.

The current law is the Nepali text in data/clean-corrected (consolidated through Finance Act 2082).
Optional: an English translation of the Acts in data/clean-en-2083 (one JSONL file per Act, records with "section",
"heading" and "text"). It helps English and Romanized questions find the right section, and is shown to the model as
a labelled aid. The published results used an unofficial English translation that is not part of this repository;
without it, search uses the Nepali text only (see README.md).

    python3 -I scripts/rag/dafa_search.py build            # embed the library -> data/rag/index.json
    python3 -I scripts/rag/dafa_search.py query "TDS rate on rent paid to an individual"

Needs Ollama running with the embedding model pulled (ollama pull qwen3-embedding:8b). Standard library only.
"""
import json
import math
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data/rag/index.json"
LIBRARY = ROOT / "data/library"
EMBED_URL = "http://127.0.0.1:11434/api/embed"
# qwen3-embedding:8b beat bge-m3 at matching English and Romanized questions to Nepali law in our tests
EMBED_MODEL = "qwen3-embedding:8b"
DIMS = 1024           # vectors are cut to this many numbers (qwen3-embedding gives 4096; its first ones carry the meaning)
# qwen3-embedding is trained to read a task line in front of the query (not in front of the documents)
QUERY_PREFIX = ("Instruct: Given a question about Nepal's income tax or VAT law, retrieve the law passage that "
                "answers it\nQuery: ")
ACTS = [("income-tax-act-2058", "Income Tax Act 2058", "ITA"), ("vat-act-2052", "VAT Act 2052", "VAT")]
CHUNK = 1200          # characters per indexed piece
EN_DIR = "data/clean-en-2083"  # English next to each Act section (the IRD translations in data/clean stop at 2077/78)
EN_LABEL = ("English translation (unofficial; includes the Finance Act 2083 changes, so for FY 2083/84 its rates and "
            "limits can be newer than the Nepali text above)")
SHOW_NE = 2500        # characters of current Nepali text shown to the model per section
SHOW_EN = CHUNK       # characters of the English translation shown per section: its best-matching piece
MAX_LIBRARY = 3       # most of the k results that may come from data/library (Rules, directives, rate sheets)
MAX_DIRECTIVE = 1     # of those, most that may be directive pages
MAX_CARDS = 2         # rule cards (data/library/rule-cards-2083.jsonl) added on top of the k results, when asked for


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def chunks(text, size=CHUNK):
    """Split at line breaks into pieces of at most about `size` characters."""
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        if cur and len(cur) + len(line) > size:
            out.append(cur)
            cur = ""
        while len(line) > size:  # a single very long line
            out.append(line[:size])
            line = line[size:]
        cur += line
    if cur.strip():
        out.append(cur)
    return out


def _embed_batch(texts, model):
    body = json.dumps({"model": model, "input": texts}).encode()
    req = urllib.request.Request(EMBED_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["embeddings"]


def embed(texts, model=EMBED_MODEL):
    """Unit vectors for texts. Ollama's bge-m3 sometimes returns NaN for a text (HTTP 500); such a
    batch is retried one text at a time, and a text that still fails gets None."""
    vecs = []
    for i in range(0, len(texts), 16):
        batch = texts[i:i + 16]
        try:
            out = _embed_batch(batch, model)
        except urllib.error.HTTPError:
            out = []
            for t in batch:
                try:
                    out.append(_embed_batch([t], model)[0])
                except urllib.error.HTTPError:
                    try:  # small changes to the text usually avoid the NaN
                        out.append(_embed_batch([t.strip() + " ."], model)[0])
                    except urllib.error.HTTPError:
                        out.append(None)
        for v in out:
            if v is None:
                vecs.append(None)
                continue
            v = v[:DIMS]
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            vecs.append([x / n for x in v])
    return vecs


def no_law(unit, text):
    """True for a record with nothing to show, which would only take one of the k slots: a schedule's title record
    ("अनुसूची-१ (दफा ४ सँग सम्बन्धित) करका दरहरू"), a repealed section or rule ("४. .........."), or a repealed rule
    followed only by the next chapter's title. A repealed section's older English text is old law, so it goes too."""
    if re.fullmatch(r"Schedule-\d+", unit):
        return True
    t = re.sub(r"परिच्छेद\s*[-–]\s*[०-९0-9]+\s*[^\n।]*$", "", text.strip())  # a chapter title glued at the end
    t = re.sub(r"^[०-९0-9]+[क-ह]?\s*\.", "", t)  # the rule's own number
    return len(re.sub(r"[.\s…]", "", t)) < 20


def build():
    sections, pieces = [], []
    for doc, act, short in ACTS:
        ne = read_jsonl(ROOT / f"data/clean-corrected/{doc}.ne.jsonl")
        en = {}
        en_file = ROOT / EN_DIR / f"{doc}.jsonl"
        for r in read_jsonl(en_file) if en_file.exists() else []:
            if r.get("section"):
                e = en.setdefault(r["section"], {"heading": r.get("heading") or "", "text": ""})
                e["text"] += (r.get("text") or "") + "\n"
        for r in ne:
            sec = r["section"]
            if sec == "preamble" or no_law(sec, r.get("text") or ""):
                continue
            e = en.get(sec, {"heading": "", "text": ""})
            key = f"{short} {sec}"
            sections.append({"key": key, "act": act, "section": sec, "chapter": r.get("chapter") or "",
                             "heading_ne": r.get("heading") or "", "heading_en": e["heading"],
                             "text_ne": r.get("text") or "", "text_en": e["text"].strip()})
            label = f"{act}, section {sec}: {e['heading']} / {r.get('heading') or ''}\n"
            for c in chunks(r.get("text") or ""):
                pieces.append({"key": key, "lang": "ne", "text": c, "embed_text": label + c})
            for c in chunks(e["text"]):
                pieces.append({"key": key, "lang": "en", "text": c, "embed_text": label + c})
    # Everything else (rate sheets, Rules, directives, Finance Acts) comes from data/library/, built by
    # the library build. These records carry their own document title and fiscal year.
    # English headings for the Rules (scripts/rag/translate_headings.py); used only in the text embedded for search.
    heads_en = json.loads((LIBRARY / "headings_en.json").read_text(encoding="utf-8")) \
        if (LIBRARY / "headings_en.json").exists() else {}
    for path in sorted(LIBRARY.glob("*.jsonl")):
        for r in read_jsonl(path):
            if r["unit"].startswith("footnotes") or no_law(r["unit"], r["text"]):
                continue  # amendment history (kept in the library) and repealed rules: left out of search
            head_en = heads_en.get(r["key"], "")
            sections.append({"key": r["key"], "act": r["title"], "section": r["unit"], "chapter": "",
                             "heading_ne": r.get("heading") or "", "heading_en": head_en, "text_ne": r["text"],
                             "text_en": "", "kind": r["kind"], "fiscal_year": r.get("fiscal_year") or "",
                             **({"sources": r["sources"]} if r.get("sources") else {})})
            label = f"{r['title']}, {r['unit']}: {head_en} / {r.get('heading') or ''}\n"
            for c in chunks(r["text"]):
                pieces.append({"key": r["key"], "lang": "ne", "text": c, "embed_text": label + c})
    print(f"{len(sections)} sections, {len(pieces)} pieces; embedding with {EMBED_MODEL}...", flush=True)
    vecs = embed([p.pop("embed_text") for p in pieces])
    failed = sum(v is None for v in vecs)
    if failed:
        print(f"warning: {failed} pieces could not be embedded and are left out")
    pieces = [p for p, v in zip(pieces, vecs) if v is not None]
    for p, v in zip(pieces, [v for v in vecs if v is not None]):
        p["vec"] = [round(x, 5) for x in v]
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps({"model": EMBED_MODEL, "sections": sections, "pieces": pieces},
                                ensure_ascii=False), encoding="utf-8")
    print(f"wrote {INDEX}")


_index = None


def load():
    global _index
    if _index is None:
        _index = json.loads(INDEX.read_text(encoding="utf-8"))
        if _index["model"] != EMBED_MODEL:  # an old index: its vectors cannot be compared with this model's
            sys.exit(f"{INDEX} was built with {_index['model']}; rebuild it: python3 -I scripts/rag/dafa_search.py build")
        _index["by_key"] = {s["key"]: s for s in _index["sections"]}
    return _index


# The examples are made up, not from the exam.
REWRITE_PROMPT = """You help search Nepal's Income Tax Act 2058 and VAT Act 2052.
The question may be in English or Romanized Nepali. Output exactly:
English: <the question translated into plain English>
Topic: <a legal topic the answer depends on>
Topic: <another legal topic, if there is one>
Topic: <a third, if there is one>

Example question: Mero pasal le VAT darta nagari 13% VAT lagauna milcha?
English: Can my shop charge 13% VAT without being registered for VAT?
Topic: unregistered person not allowed to collect VAT
Topic: VAT registration requirement

Example question: We pay Rs 50,000 a month rent for our office to a landlord who is an individual. What do we deduct?
English: We pay Rs 50,000 a month office rent to an individual landlord. What tax do we withhold?
Topic: tax withholding on rent payments
Topic: final withholding on rent paid to individuals

Question: """


def rewrite(question, model="qwen3:8b"):
    body = {"model": model, "stream": False, "think": False,
            # num_ctx must match the answer call (OPEN_OPTIONS in scripts/eval/run_exam.py): when the same model
            # gets two context sizes, Ollama reloads it on every call (about 14 s per exam question).
            "options": {"temperature": 0, "seed": 2082, "num_predict": 160, "num_ctx": 40960},
            "messages": [{"role": "user", "content": REWRITE_PROMPT + question}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["message"]["content"].strip()


FY_RE = re.compile(r"(20[6-9][0-9])\s*[/।-]\s*0?([0-9]{2})(?![0-9])")


def question_year(text):
    """The fiscal year a question names, as '2081/82', or None. Devanagari digits are accepted."""
    m = FY_RE.search(text.translate(str.maketrans("०१२३४५६७८९", "0123456789")))
    return f"{m.group(1)}/{m.group(2)}" if m else None


def _query_vecs(query, rewritten):
    """Vectors for the question and for the rewrite (from rewrite(), its labels removed and lines joined)."""
    extra = "\n".join(l.split(":", 1)[-1].strip() for l in (rewritten or "").splitlines() if l.strip())
    return [q for q in embed([QUERY_PREFIX + t for t in [query] + ([extra] if extra else [])]) if q], extra


def search(query, k=5, rewritten=None, cards=False, max_library=None):
    """Return the top k sections, each with the pieces that matched best.

    The question and the rewrite (from rewrite(), its labels removed and lines joined) are
    embedded; a piece scores by its best match against either. If the question names a fiscal year,
    records tied to a different fiscal year (such as another year's rate sheet) are left out.
    cards=True adds the best MAX_CARDS rule cards after the k results. With cards=False they are left out
    completely, so the k results are the same as before the cards existed.
    """
    idx = load()
    year = question_year(query)
    qs, _ = _query_vecs(query, rewritten)
    best = {}
    for p in idx["pieces"]:
        fy = idx["by_key"][p["key"]].get("fiscal_year")
        if year and fy and fy != year or not cards and idx["by_key"][p["key"]].get("kind") == "rule_card":
            continue
        s = max(sum(a * b for a, b in zip(q, p["vec"])) for q in qs)
        hit = best.setdefault(p["key"], {"score": -1.0, "pieces": []})
        hit["pieces"].append((s, p))
        hit["score"] = max(hit["score"], s)
    ranked = sorted(best.items(), key=lambda kv: -kv[1]["score"])
    # The Acts are the law itself; Rules, directives, rate sheets and booklets explain or supplement them.
    # Keep at most MAX_LIBRARY of the k slots for those, so they cannot crowd out the Act sections.
    # Directives explain the same topics at length, so they tend to outrank the one Rule or rate row that matters;
    # allow at most MAX_DIRECTIVE of them.
    picked, n_lib, n_dir = [], 0, 0
    for key, hit in ranked:
        kind = idx["by_key"][key].get("kind")
        if kind == "rule_card":
            continue
        if kind and n_lib >= (max_library or MAX_LIBRARY) or kind == "directive" and n_dir >= MAX_DIRECTIVE:
            continue
        picked.append((key, hit))
        n_lib += bool(kind)
        n_dir += kind == "directive"
        if len(picked) == k:
            break
    if cards:
        picked += [(key, hit) for key, hit in ranked if idx["by_key"][key].get("kind") == "rule_card"][:MAX_CARDS]
    ranked = picked
    out = []
    for key, hit in ranked:
        sec = idx["by_key"][key]
        by_score = [p for _, p in sorted(hit["pieces"], key=lambda t: -t[0])]
        out.append({**sec, "score": round(hit["score"], 4), "best_ne": [p["text"] for p in by_score if p["lang"] == "ne"],
                    "best_en": [p["text"] for p in by_score if p["lang"] == "en"]})
    return out


def ranked_pieces(query, key, rewritten=None, lang="ne"):
    """The pieces of one record in one language, best match to the question first, as search() gives them in
    best_ne / best_en. For a record added without search (a training seed), so its passage shows the part that
    matters too."""
    qs, _ = _query_vecs(query, rewritten)
    pieces = [p for p in load()["pieces"] if p["key"] == key and p["lang"] == lang]
    return [p["text"] for p in sorted(pieces, key=lambda p: -max(sum(a * b for a, b in zip(q, p["vec"])) for q in qs))]


def best_part(query, prefix, rewritten=None):
    """The record under `prefix` whose best piece matches the question best ("ITA Schedule-1" -> "ITA
    Schedule-1/para-2"): for a training seed that names a whole schedule, which the index holds in parts."""
    qs, _ = _query_vecs(query, rewritten)
    score = {}
    for p in load()["pieces"]:
        if p["key"].startswith(prefix + "/"):
            s = max(sum(a * b for a, b in zip(q, p["vec"])) for q in qs)
            score[p["key"]] = max(score.get(p["key"], -1.0), s)
    return max(score, key=score.get) if score else None


def excerpt(text, best, limit=SHOW_NE):
    """A long text cut to `limit` characters: the best-matching pieces (`best`, best first), in their original order.
    With no ranking, the text from the top."""
    if len(text) <= limit:
        return text
    keep, size = [], 0
    for c in best or chunks(text):
        if size + len(c) > limit:
            keep = keep or [c[:limit]]
            break
        keep.append(c)
        size += len(c)
    order = {c: i for i, c in enumerate(chunks(text))}
    return "\n[...]\n".join(sorted(keep, key=lambda c: order.get(c, 0))) + "\n[...]"


AMENDMENTS = ROOT / "data/rag/amendments-2083.json"  # built by scripts/rag/build_amendments.py
_amend = None


def amendment(key):
    """The Finance Act 2083 text that amends this Act section, word for word, or None."""
    global _amend
    if _amend is None:
        _amend = json.loads(AMENDMENTS.read_text(encoding="utf-8"))
    return _amend.get(key)


def passage(hit, amend=False):
    """Text shown to the model for one section: current Nepali law first, then the English translation.
    amend=True adds the Finance Act 2083 text that amends the section, if any (the Nepali text stops at 2082)."""
    if hit.get("kind") == "rule_card":  # shown whole: a short table that joins rules from several sections
        return f"### Rule card: {hit['heading_ne']} (a summary of the law it cites)\n{hit['text_ne'].strip()}"
    ne = excerpt(hit["text_ne"], hit.get("best_ne"))
    if hit.get("kind"):  # a library record: rate sheet, rule, directive, Finance Act
        fy = f", applies to FY {hit['fiscal_year']}" if hit.get("fiscal_year") else ""
        return f"### {hit['act']}, {hit['section']}{fy}\n{ne.strip()}"
    en = excerpt(hit["text_en"], hit.get("best_en"), SHOW_EN).strip()
    head = f"### {hit['act']}, section {hit['section']}: {hit['heading_en'] or hit['heading_ne']}"
    body = f"{head}\nCurrent law (Nepali, as amended by Finance Act 2082):\n{ne.strip()}"
    if en:
        body += f"\n\n{EN_LABEL}:\n{en}"
    a = amendment(hit["key"]) if amend else None
    if a:
        body += (f"\n\nChanged from FY 2083/84 by Finance Act 2083, section {a['item']} (official text; for FY 2083/84 "
                 f"and later it overrides the Nepali text above):\n{a['text']}")
    return body


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "query":
        for h in search(" ".join(sys.argv[2:])):
            print(h["score"], h["key"], h["heading_en"], "/", h["heading_ne"])
    else:
        print(__doc__)
