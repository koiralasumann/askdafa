"""Give each Rule record a short English heading, used only to help English and Romanized questions find it.

The Acts have English headings from the 2077 translation; the Rules have none. qwen3:8b translates each Nepali rule
heading once (thinking off) and the result is saved in data/library/headings_en.json. The model never sees these
headings as law: dafa_search.py adds them only to the text it embeds for search.

    python3 -I scripts/rag/translate_headings.py
"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/library/headings_en.json"
PROMPT = ("Translate the heading of this Nepali tax rule into a short plain-English heading of at most 12 words, "
          "using standard tax terms. In the VAT Rules, कर कट्टी means input tax credit; in the Income Tax Rules it "
          "means tax withholding. अवकाश means retirement. Output only the English heading.\n\n"
          "Document: {doc}\nRule heading: {head}\nStart of the rule: {start}")


def translate(doc, head, start):
    body = {"model": "qwen3:8b", "stream": False, "think": False,
            "options": {"temperature": 0, "seed": 2082, "num_predict": 40},
            "messages": [{"role": "user", "content": PROMPT.format(doc=doc, head=head, start=start)}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["message"]["content"].strip().strip('"')


def main():
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() and "--redo" not in sys.argv else {}
    for path in sorted((ROOT / "data/library").glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["kind"] != "rules" or r["unit"].startswith("footnotes") or r["key"] in done:
                continue
            # The heading is the text after the rule number up to the first sub-rule or colon.
            head = r["heading"].split("(१)")[0].split("ः")[0].split(":")[0].strip()[:100]
            done[r["key"]] = translate(r["title"], head or r["text"][:100], r["text"][:200].replace("\n", " "))
    OUT.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(done)} headings -> {OUT}")


if __name__ == "__main__":
    main()
