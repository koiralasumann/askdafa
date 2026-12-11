"""Split a run into marking batches: each item gets its question, answer key and the model's answer.

python3 -I scripts/eval/prep_marking.py --exam data/eval/exam-public-v1.jsonl \
    --run data/eval/runs/exam-public-v1__qwen3-8b__pub-search.jsonl --batches 4
Writes data/eval/marking/<run name>/batch-N.jsonl. The marker never sees the model's thinking.
"""
import argparse, json, os

MAX_ANSWER = 6000  # a looping answer is cut here; the marker is told it was cut


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exam", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--batches", type=int, default=4)
    args = p.parse_args()

    exam = {}
    for line in open(args.exam, encoding="utf-8"):
        r = json.loads(line)
        exam[r["id"]] = r
    run = [json.loads(line) for line in open(args.run, encoding="utf-8")]

    items = []
    for r in run:
        q = exam[r["id"]]
        answer = r.get("answer", "")
        note = ""
        if r.get("done_reason") == "length":
            note = "The model hit the 8,192-token limit and was cut off mid-answer."
        if len(answer) > MAX_ANSWER:
            note += f" Answer shortened from {len(answer)} to {MAX_ANSWER} characters for marking; the rest repeats."
            answer = answer[:MAX_ANSWER]
        items.append({
            "id": q["id"], "tax_area": q["tax_area"], "kind": q["kind"], "language": q["language"],
            "fiscal_year": q.get("fiscal_year", ""), "question": q["question"],
            "key_answer": q["answer"], "key_section": q.get("section", ""),
            "key_quote": q.get("key_quote", ""), "key_clarity": q.get("key_clarity", ""),
            "model_answer": answer, "run_note": note.strip(),
        })

    name = os.path.splitext(os.path.basename(args.run))[0]
    out_dir = os.path.join("data", "eval", "marking", name)
    os.makedirs(out_dir, exist_ok=True)
    size = -(-len(items) // args.batches)
    for b in range(args.batches):
        chunk = items[b * size:(b + 1) * size]
        path = os.path.join(out_dir, f"batch-{b + 1}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for it in chunk:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(path, len(chunk))


if __name__ == "__main__":
    main()
