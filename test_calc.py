"""Checks for the coded tax sums and the fact check. Run: python test_calc.py  (no Groq calls)"""
import json
import re

import config
import rag
import tax_calc as t


def sale(*a, **k):
    return t.compute(t.Sale(*a, **k))


def final(salary):
    return round(t.salary_tax(salary)["final"])


# land: expected values worked out by hand
assert round(sale(5e6, 3.5e6, 2016, 6)["a"]) == 187500 and sale(5e6, 3.5e6, 2016, 6)["options"][0]["final"] == 0
assert round(sale(9e6, 2e6, 2010, 6, other_income=4e6)["options"][0]["final"]) == 1046500
r = sale(1e7, 4e6, 2015, 1)["options"][0]                       # Jan 2015 is FY 2014-15; 60L gain -> 10% surcharge
assert r["fy"] == 2014 and round(r["tax"]) == 720000 and round(r["final"]) == 823680
assert round(sale(5e6, 3.5e6, 2016, 6, resident=False)["options"][0]["final"]) == 195000
assert [t.surcharge_rate(x) for x in (5e6, 5000001, 1e7, 10000001, 9e8)] == [0, .1, .1, .15, .15]

# Cost Inflation Index, typed separately from the Income Tax Department's table
assert list(t.CII.values()) == [100, 105, 109, 113, 117, 122, 129, 137, 148, 167, 184, 200, 220, 240, 254, 264, 272, 280, 289, 301, 317, 331, 348, 363, 376, 384]
assert list(t.CII) == list(range(2001, 2027))

# salary
assert final(1_275_000) == 0                                    # taxable exactly 12L: full rebate
assert final(1_285_000) == 10400                                # 10,000 above 12L: tax capped at 10,000 + cess
assert final(1_800_000) == 150800                               # 1,45,000 + 4%
assert final(5_075_000) == 1_123_200                            # taxable exactly 50L: 10,80,000 + 4%, no surcharge
assert final(5_085_000) == round((1_080_000 + 10_000) * 1.04)   # just above 50L: marginal relief
assert final(6_075_000) == round(1_380_000 * 1.1 * 1.04)
pays = [final(s) for s in range(300_000, 25_000_000, 25_000)]
assert pays == sorted(pays)                                     # earning more never lowers tax
assert all(b - a <= 25_000 * 1.04 + 1 for a, b in zip(pays, pays[1:]))  # and never costs more than the raise + cess

# the constants match the text in the index
text = {}
for c in json.loads((config.INDEX_DIR / "chunks.json").read_text(encoding="utf-8")):
    text[c["section"] or c["title"]] = re.sub(r"\s+", " ", text.get(c["section"] or c["title"], "") + " " + c["text"])
rows = re.findall(r"(?:Upto|to|Above) ₹(\d+) (Nil|\d+%)", text["202"])
want = [(str(h), "Nil" if not p else f"{p:.0%}") for h, p in t.SLABS[:-1]] + [("2400000", "30%")]
assert rows[:7] == want, rows
assert "₹75000 or the salary" in text["19"] and "twelve lakh" in text["156"] and "₹60000" in text["156"]
assert "at the rate of 12.5%" in text["197"] and "taking the rate as 20%" in text["197"]
new = text["Surcharge rates for individuals under the new regime (section 202), tax year 2026-27"]
assert all(x in new for x in ("exceeds ₹ 5000000", "exceeds ₹ 10000000", "exceeds ₹ 20000000, at the rate of 25%", "shall not exceed 15%"))
assert "at the rate of 4%" in text["Health and Education Cess rate, tax year 2026-27"]
old = text["Surcharge rates for individuals under the old regime, tax year 2026-27"]
assert all(x in old for x in ("exceeds ₹ 20000000 but does not exceed ₹ 50000000, at the rate of 25%", "exceeds ₹ 50000000, at the rate of 37%"))
assert "| Above ₹5 crore | 25% | 37% |" in rag.rates_answer("What is the surcharge and cess for individuals?")
assert rag.rates_answer("surcharge for a company?") is None

# reading amounts, and flagging figures that aren't in the sources
assert rag.amounts("sold for 50L, paid 35 lakh, 1.2 crore and 35,00,000") == {5000000, 3500000, 12000000}
E = "taxed at 12.5% if held twenty-four months. exceeds ₹ 5000000. section 197 applies"
assert rag.unsupported("12.5% after 24 months over ₹50 lakh (Section 197)", E, "how taxed?") == []
assert rag.unsupported("20% after 12 months, limit ₹2.5 lakh, section 112", E, "how taxed?") == ["20%", "12 month", "section 112", "₹250000"]
assert rag.unsupported("> 5\u202f,000,000 | > 15\u202f,000,000", E, "surcharge?") == ["₹15000000"]
W = "exceeds ten lakh rupees but does not exceed\nfifty lakh rupees; twenty-five crore; one hundred crore; ten thousand; hundred days"
assert rag.word_amounts(W) == {1000000, 5000000, 250000000, 1000000000, 10000}
assert rag.unsupported("over \u20b910 lakh, up to \u20b950\u00a0lakh, not \u20b930 lakh", W, "late?") == ["\u20b93000000"]

# <br> tags, whole or split between streamed pieces, never reach the page; other text is untouched
for pieces in (["| jail<br>\u2013 Fine | x |"], ["| jail<", "b", "r>", "\u2013", " Fine | x |"], ["| jail", " <br/>", "Fine | x |"]):
    assert "".join(rag._checked(iter(pieces), "", "q")) == "| jail; Fine | x |", pieces
assert "".join(rag._checked(iter(["one<br>two, a <", " b, x <"]), "", "q")) == "one\ntwo, a < b, x <"

# late returns always search for the fee; other late things don't
for q in ("What happens if I file my return late?", "I missed the ITR deadline", "What is the penalty for not filing a return?",
          "I forgot to file my tax return", "can I file my taxes after the due date", "didn't file ITR last year"):
    assert rag.rewrite_queries(q) == rag.LATE_RETURN_QUERIES, q
for q in ("Is there interest on my delayed refund?", "late TDS return fee", "How do I file a return?", "What if I pay advance tax late?",
          "return on my late father's shares"):
    late = rag.LATE_RE.search(q) and rag.RETURN_RE.search(q) and not rag.OTHER_LATE_RE.search(q)
    assert not late, q
assert rag.salary_answer("My salary is 1.5 lakh per month, how much tax?").startswith("**Tax on a salary of ₹18,00,000: ₹1,50,800**")
assert rag.salary_answer("My salary is 18 lakh and rent is 2 lakh, how much tax?") is None

# land sales: the questions asked don't depend on the helper model being careful
FACTS = {"about_this_sale": True, "sale_price": 5e6, "purchase_price": 3.5e6, "land_type": "non_agricultural"}


def ask(message, history=(), **facts):
    rag._small_model = lambda *a: json.dumps({**FACTS, **facts})
    return rag.sale_answer(message, list(history))


first = "I sold a plot for 50 lakh that I bought for 35 lakh, how much tax?"
got = ask(first)
assert "rural or urban" in got and "month and year" in got and "resident" in got
then = [{"role": "user", "content": first}, {"role": "assistant", "content": got}]
assert "₹41,600" in ask("Residential plot, bought June 2018, I am a resident", then, purchase_year=2018, purchase_month=6, resident=True)
assert "rural or urban" in ask("Bought June 2018, I am a resident", then, purchase_year=2018, purchase_month=6, resident=True)
assert ask("rural farm land", then, land_type="rural_agricultural") == t.RURAL
assert ask(first, sale_price=9e6) is None                       # an amount the user never typed is ignored

# years before the 2025 Act
assert "2024-25" in rag.old_year_answer("What was the tax rate in FY 2024-25?")
assert "income earned in 2025-26" in rag.old_year_answer("slab rates for AY 2026-27")
for q in ("tax rates for 2026-27", "I bought a plot in 2016-17, how much tax?", "cost inflation index for 2016-17", "What is 80C?"):
    assert rag.old_year_answer(q) is None, q
print("all checks pass")
