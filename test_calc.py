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

assert rag.unsupported("see Sections 202(4), 130, 131, 221", "section 202 section 130", "loan?") == []        # a list, not an amount
assert rag.unsupported("up to 1,50,000 or 2,000,000", "limit \u20b9150000", "loan?") == ["\u20b92000000"]
assert rag.unsupported("the seven-year rule, 5 years, 9 years", "seven tax years; five successive tax\nyears", "loan?") == ["9 year"]

# deductions the default regime takes away: the constants match the Act, and the answer always says so
flat = text["202"]
for x in ("without any exemption or deduction under", "Schedule III (Table: Sl. No. 5 or 6 or 7 or 8 or 11 or 17)",
          "(v) section 22(1)(b), in respect of properties referred to in section 21(6)",
          "Chapter VIII other than the provisions of section 124(1) and 124(2), or 125(2) or 146", "(ii) any loss under the head \u201cIncome from house property\u201d with any other head"):
    assert x in flat, x
chapter = {c["section"]: "| Chapter VIII " in c["header"] for c in rag.load_index()[1]}
assert all(chapter[s] for s in rag.REGIME_NOTES if s != "22")


def hit(section, title="x"):
    return {"section": section, "title": title, "header": f"{config.ACT_NAME} | Section {section}: {title}"}


loan = rag.regime_notes("education loan?", [hit("129")])
assert "not allowed under the new tax regime" in loan["129"]
assert rag.regime_notes("slabs?", [hit("202"), hit("156"), hit("19"), hit("123")]) == {}   # weak match: no note
assert "Sl. No. 11" in rag.regime_notes("Is my HRA exempt?", [hit("11")])[""]
said = lambda text, notes=loan: "".join(rag._checked(iter([text]), "Section 129", "q", notes))
assert "**New tax regime:**" in said("You can deduct it (Section 129(1)).")
assert "**New tax regime:**" not in said("Not in the new regime, which is the default (Section 129).")  # already said
assert "**New tax regime:**" in said("Not if you opted for the new regime (Section 129).")               # said misleadingly
assert list(rag.regime_notes("Can I claim home loan interest on my flat?", [hit("130")])) == ["22"]
assert "\u20b9200000, subject to" in text["22"] and "\u20b930000 in any other case" in text["22"]
assert "New tax regime" not in said("That is not covered here.") and "New tax regime" not in said("Which bank (Section 129)?")

assert "".join(rag._checked(iter(["Section 123 \u30101\u2020L1", "-L4\u3011\u301011\u2020L1\u3011.", " Done"]), "section 123", "q")) == "Section 123. Done"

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
# "month" only multiplies the salary when it belongs to the salary
YEAR18 = "**Tax on a salary of ₹18,00,000: ₹1,50,800**"
for q in ("My salary is 18 lakh per annum, how much tax per month?", "My salary is 18 lakh. How much tax should be cut every month?",
          "salary 18 lakh a year, how much monthly tax?", "salary is 18 lakh, how much monthly tax?", "My salary is 18 lakh, how much monthly tax do I pay?"):
    assert rag.salary_answer(q).startswith(YEAR18) and "₹12,567 a month" in rag.salary_answer(q), q
for q in ("My monthly salary is 1.5 lakh, how much tax?", "salary 1,50,000 per month tax how much", "My salary is 150000 pm how much income tax",
          "How much tax on 1.5 lakh salary per month?", "my salary is ₹1.5 lakh/month, how much tax", "salary is 150k a month how much tax",
          "My salary is 1.5 lakh per month, how much tax per year?"):
    assert rag.salary_answer(q).startswith(YEAR18) and "a month × 12" in rag.salary_answer(q), q
# not a plain full-year gross salary earned in India: the shortcut must stay out
for q in ("I earn a salary of 18 lakh, how much is my take home after tax?", "I joined in October with a salary of 18 lakh per year, how much tax will I pay?",
          "I work in Dubai with a salary of 30 lakh, how much tax do I pay in India?", "I get 2 months salary as notice pay, 3 lakh, how much tax?",
          "My salary went up by 5 lakh, how much more tax?", "my in hand salary is 90000 per month, how much tax was paid?",
          "salary 18 lakh from October, how much tax?", "My salary is 1.5 lakh per month or 18 lakh a year, how much tax?",
          "My monthly salary is 18 lakh per annum, how much tax?"):
    assert rag.salary_answer(q) is None, q
for q in ("What is the surcharge rate?", "What is the cess on income tax?", "How is surcharge calculated?"):
    assert rag.rates_answer(q), q
for q in ("Do farmers pay cess?", "Is there a surcharge if I pay my tax late?", "What surcharge applies if I pay late?"):
    assert rag.rates_answer(q) is None, q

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

# an empty answer moves on to the fallback model, and a cut-off one says so
from types import SimpleNamespace as NS


def fake_groq(*answers):
    left = list(answers)
    part = lambda text, finish=None: NS(choices=[NS(delta=NS(content=text), finish_reason=finish)])
    rag._client = lambda: NS(chat=NS(completions=NS(create=lambda **k: iter([part(left[0][0]), part(None, left.pop(0)[1])]))))
    return "".join(rag._groq_stream([]))


assert fake_groq(("fine", "stop")) == "fine"
assert fake_groq((None, "length"), ("from the fallback", "stop")) == "from the fallback"
assert "cut short" in fake_groq(("half an ans", "length"))
assert "try again" in fake_groq((None, "length"), (None, "length"))

# a slow, unreachable or failing model hands over to the fallback, unless part of the answer is already shown
import groq
import httpx

REQ = httpx.Request("POST", "http://test")
TIMEOUT = groq.APITimeoutError(request=REQ)
DOWN = groq.InternalServerError("down", response=httpx.Response(503, request=REQ), body=None)
BUSY = groq.RateLimitError("busy", response=httpx.Response(429, request=REQ), body=None)
BAD_KEY = groq.AuthenticationError("bad key", response=httpx.Response(401, request=REQ), body=None)


def failing_groq(*plans):
    """Each model's plan: an error raised at once, or a list of text pieces and errors that arrive in turn."""
    left, used = list(plans), []

    def create(**k):
        used.append(k["model"])
        plan = left.pop(0)
        if isinstance(plan, Exception):
            raise plan

        def parts():
            for x in plan:
                if isinstance(x, Exception):
                    raise x
                yield NS(choices=[NS(delta=NS(content=x), finish_reason=None)])
        return parts()

    rag._client = lambda: NS(chat=NS(completions=NS(create=create)))
    try:
        return "".join(rag._groq_stream([])), len(used)
    except Exception as e:
        return type(e).__name__, len(used)


for err in (TIMEOUT, DOWN, BUSY, groq.APIConnectionError(request=REQ)):
    assert failing_groq(err, ["backup"]) == ("backup", 2), err
for err in (httpx.ReadTimeout("slow"), BUSY):  # fails after connecting, before any text
    assert failing_groq([err], ["backup"]) == ("backup", 2), err
text, used = failing_groq(["half an ans", httpx.ReadTimeout("slow")], ["backup"])
assert text.startswith("half an ans") and "incomplete" in text and "backup" not in text and used == 1
assert failing_groq(TIMEOUT, TIMEOUT) == ("APITimeoutError", 2)
assert failing_groq(TIMEOUT, BUSY) == ("RateLimited", 2)
assert failing_groq(BAD_KEY, ["backup"]) == ("AuthenticationError", 1)  # a wrong key is not hidden by the fallback

# years before the 2025 Act
assert "2024-25" in rag.old_year_answer("What was the tax rate in FY 2024-25?")
assert "income earned in 2025-26" in rag.old_year_answer("slab rates for AY 2026-27")
for q in ("tax rates for 2026-27", "I bought a plot in 2016-17, how much tax?", "cost inflation index for 2016-17", "What is 80C?"):
    assert rag.old_year_answer(q) is None, q
print("all checks pass")
