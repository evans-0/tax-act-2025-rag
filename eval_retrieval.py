"""Retrieval check: does each question's context contain a section that answers it?

    python eval_retrieval.py              # the user's question alone (no Groq calls)
    python eval_retrieval.py --rewrites   # also with LLM rewrites (cached in eval_rewrites.json)

Add a question whenever a user finds a bad answer, then re-run after every change.
"""
import json
import logging
import sys
import time
from pathlib import Path

import rag

CASES = [  # question, sections that answer it (any one counts)
    ("What is a tax year?", "3"),
    ("When does the Act come into force?", "1"),
    ("How is income from house property computed?", "20 21 22"),
    ("What is the standard deduction for salaried employees?", "19"),
    ("Can I claim a deduction for life insurance premium and PPF?", "123"),
    ("What does section 80C say?", "123"),
    ("What is the deduction for rent paid if I do not get HRA?", "134"),
    ("When is TDS deducted on rent payments?", "393"),
    ("How are long-term capital gains taxed?", "197 198"),
    ("how is capital gains taxed?", "67 72 196 197"),
    ("Say I earn 50L selling a land I bought about 10 years back for 35L, how much tax would I have to pay?", "197"),
    ("What is the penalty for not filing a return?", "423 428 479"),
    ("What happens if I file my return late?", "428"),
    ("What are the tax rates for individuals?", "202"),
    ("income tax slab rates new regime", "202"),
    ("What does section 393 cover?", "393"),
    ("Is agricultural income taxable?", "11 Schedule_II"),
    ("Who counts as a resident of India for tax?", "6"),
    ("I sold my house and bought another one, do I pay tax?", "82"),
    ("Can I save tax on property sale by buying bonds?", "85"),
    ("tax on profit from selling shares within a year", "196"),
    ("health insurance premium deduction for my parents", "126"),
    ("education loan interest deduction", "129"),
    ("I donated to a charity, can I deduct it?", "133"),
    ("Does savings account interest get any deduction?", "153"),
    ("tax rebate for people with low income", "156"),
    ("My company gave me a car and a rent free flat, is it taxable?", "17"),
    ("Can I set off my business loss against my salary?", "109"),
    ("how long can I carry forward losses from selling shares", "111"),
    ("I run a small shop, can I pay tax on a presumed profit without books?", "58"),
    ("when must a business get its accounts audited for tax", "63"),
    ("How much depreciation can I claim on machinery?", "33"),
    ("When do I have to pay advance tax and in how many instalments?", "408"),
    ("I forgot to report income last year, can I file again?", "263 267"),
    ("Is there interest on my delayed refund?", "437"),
    ("Can I accept a loan of 50000 in cash?", "185"),
    ("I gave my wife money and she earns interest on it, who pays tax?", "99"),
    ("How do I appeal against an assessment order?", "356 357 358"),
    ("money found in my bank account that I cannot explain", "102 103 104"),
    ("Do I need a PAN card?", "262"),
    ("Can the tax department search my house?", "247"),
]
CACHE = Path(__file__).with_name("eval_rewrites.json")


def label(c):
    return c["section"] or c["title"].split(" - ")[0]


def score(rewrites=None, show=True):
    """-> (questions answered, mean reciprocal rank of the first right section)"""
    ok, mrr = 0, 0.0
    for q, want in CASES:
        want = {w.replace("_", " ") for w in want.split()}
        got = list(dict.fromkeys(label(h) for h in rag.retrieve(q, extra_queries=(rewrites or {}).get(q, []))))
        pos = next((n for n, g in enumerate(got, 1) if g in want), 0)
        ok += bool(pos)
        mrr += 1 / pos if pos else 0
        if show:
            print(f"{'ok  ' if pos else 'MISS'} {q[:66]:<66} {got}")
    return ok, mrr / len(CASES)


def score_followups():
    """Messages that only make sense after an earlier question, with saved rewrites."""
    rows = json.loads(Path(__file__).with_name("eval_followups.json").read_text(encoding="utf-8"))
    ok = 0
    for before, q, want, rewrites in rows:
        got = list(dict.fromkeys(label(h) for h in rag.retrieve(q, extra_queries=rewrites)))
        ok += want in got
        if want not in got:
            print(f"MISS follow-up: {q[:60]} {got}")
    return ok, len(rows)


def main():
    logging.basicConfig(level=logging.WARNING)
    print("question only:  %d/%d  MRR %.2f" % ((r := score())[0], len(CASES), r[1]))
    if "--rewrites" in sys.argv:
        cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        for q, _ in CASES:
            if not cache.get(q):
                cache[q] = rag.rewrite_queries(q)
                time.sleep(7)  # stay under 10 requests/minute on the free plan
        CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
        print("follow-ups:     %d/%d" % score_followups())
        print("with rewrites:  %d/%d  MRR %.2f" % ((r := score(cache))[0], len(CASES), r[1]))


if __name__ == "__main__":
    main()
