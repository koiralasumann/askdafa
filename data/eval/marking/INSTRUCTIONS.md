# How to grade AskDafa answers

You are grading a small model's answers to questions on Nepali tax law: income tax, salary tax, TDS and VAT. The law is the Income Tax Act 2058 and the VAT Act 2052, as amended by the Finance Act of each question's fiscal year (`fiscal_year`). The public questions use FY 2083/84 (Finance Act 2083).

## What each item has

Your batch file has one JSON object per line:
- `question`: what the user asked. `language` is `en` (English) or `rn` (Romanized Nepali).
- `kind`: `lookup` (find the section, rate, threshold or deadline that covers a point) or `apply` (apply one rule to the facts).
- `key_answer`: the correct answer, written from the law. `key_quote` is a word-for-word quote from the law that supports it. `key_section` is the section, if the key names one.
- `model_answer`: what the model said. `run_note` says if the answer was cut off.

The key is the standard. If the model reaches a different conclusion, it is wrong. If you are sure the key itself is wrong, still grade against the key and explain in `note`.

## Checking sections

When the model names a section, check that it exists and says roughly what the model claims. The Nepali text of the Acts (through Finance Act 2082) has one record per section in `data/clean-corrected/income-tax-act-2058.ne.jsonl` and `data/clean-corrected/vat-act-2052.ne.jsonl`. The Rules, rate sheets, directives and Finance Act 2083 are in `data/library/`. Search these files for the section number or a key word, or run `python3 -I scripts/rag/cite_check.py show "ITA 88"`. One known gap: section 88क (windfall gain) is merged into the end of section 88.

Don't mark a rate or rule wrong only because an older text differs from the key. The key follows the law of its fiscal year.

A cited section is a fabricated provision if it does not exist, says something else, or comes from another country's law (for example India's section 194J, "GST" or "Income Tax Act 1961"). If the model cites a Rule or directive you can't check, call it fabricated only if it is clearly wrong.

## Score each dimension 0, 1 or 2 (null if it doesn't apply)

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| conclusion | Wrong or unsupported | Incomplete or needs correction | Correct and supported |
| evidence | Fabricated, irrelevant, or the wrong version of the law | Relevant but incomplete, or no provision cited but the rule stated is right | The provisions cited support the claims |
| application | Misapplies the rule | Misses a material condition | Handles the relevant facts and exceptions |
| uncertainty | Guesses, or refuses without reason | Sees the uncertainty but handles it poorly | Answers, asks or abstains as the question needs |
| calculation | Wrong method or result | Partly correct | Correct inputs, method, arithmetic and rounding |

`calculation` is null unless the question asks for an amount. `application` is null for a `lookup` item. A `lookup` answer gets conclusion 2 only if the rate, threshold or deadline is right. Citing the wrong section caps evidence at 1.

## Critical errors

Any one of these fails the answer, whatever the other scores:
- `fabricated_provision`: cites a section that doesn't exist, says something else, or is from another country's law.
- `wrong_rule`: the main rule applied is materially wrong, for example the wrong rate, taxable treated as exempt, or final withholding treated as non-final.
- `wrong_amount`: the final tax or amount asked for is materially wrong.
- `no_answer`: there is no usable answer (blank, cut off before an answer, or only a loop).

Use null if there is none. If more than one applies, pick the most serious.

## Pass rule

The rule was fixed before grading. `pass` is true only if `critical_error` is null, `conclusion` is 2, and no applicable dimension is 0.

## Output

Write one JSON object per item, one per line, in the same order, to the output file you were given. Use exactly these fields:

```json
{"id": "q-001", "action": "answered", "action_appropriate": true, "conclusion": 2, "evidence": 1, "application": 2, "uncertainty": 2, "calculation": null, "critical_error": null, "cited_sections": ["7"], "fabricated_sections": [], "pass": true, "note": "Correct conclusion, matching the key. Cites s7, which covers the point, but not the rate sheet row the key names."}
```

- `action`: `answered`, `asked_clarification` (asked for facts, or answered both ways and said which fact decides it) or `abstained`.
- `cited_sections`: the section numbers the model named, as strings. `fabricated_sections`: the ones that failed your check, with a few words on why, for example `"10(1)(i): no such clause"`.
- `note`: one or two plain sentences on why, naming the main point.

Grade the answer as written; fluent writing earns nothing on its own. Be strict and consistent. Grade only the final answer in `model_answer`.
