"""Tax on selling land or a building, worked out in code so no figure can come from an LLM's memory.

Scope: a resident or non-resident INDIVIDUAL who bought before 2024 and sells in tax year 2026-27.
Anything else returns None and is left to the normal question-answering path.
"""
from __future__ import annotations

from dataclasses import dataclass

# Cost Inflation Index, base year 2001-02. Key 2016 means financial/tax year 2016-17.
#   Source: Income Tax Department, incometaxindia.gov.in/cost-inflation-index ("View All CII"), all 26 values
#   compared on 23 December 2026. 2001-2017 also match the Gazette (Notification 44/2017, S.O. 1790(E)).
CII = {2001: 100, 2002: 105, 2003: 109, 2004: 113, 2005: 117, 2006: 122, 2007: 129, 2008: 137, 2009: 148,
       2010: 167, 2011: 184, 2012: 200, 2013: 220, 2014: 240, 2015: 254, 2016: 264, 2017: 272, 2018: 280,
       2019: 289, 2020: 301, 2021: 317, 2022: 331, 2023: 348, 2024: 363, 2025: 376, 2026: 384}
TAX_YEAR = 2026         # the only year whose surcharge and cess rates are loaded (Finance Act, 2026)
LTCG_RATE = 0.125       # s.197(1)(b)
INDEXED_RATE = 0.20     # s.197(3), item B
CESS_RATE = 0.04        # Finance Act, 2026, s.3(15)
FA = "Finance Act, 2026"


def surcharge_rate(total_income: float) -> float:
    """On tax on capital gains of an individual. Same under both regimes, because surcharge on this part of
    income can't exceed 15% (Finance Act, 2026: s.3(4) Table Sl. No. 10; First Schedule Part I-B, Para F)."""
    return 0.0 if total_income <= 5_000_000 else 0.10 if total_income <= 10_000_000 else 0.15


def rupees(x: float) -> str:
    """1875000 -> ₹18,75,000"""
    n = str(int(round(abs(x))))
    head, tail = n[:-3], n[-3:]
    while len(head) > 2:
        head, tail = head[:-2], head[-2:] + "," + tail
    return ("-" if round(x) < 0 else "") + "₹" + (f"{head},{tail}" if head else tail)


def fy(y: int) -> str:
    return f"{y}-{(y + 1) % 100:02d}"


@dataclass
class Sale:
    sale_price: float
    purchase_price: float
    purchase_year: int
    purchase_month: int | None = None
    resident: bool = True
    other_income: float | None = None  # income for the year apart from this gain

    def purchase_fys(self) -> list[int]:
        """Jan-Mar belongs to the previous financial year; without a month both are possible."""
        if self.purchase_month:
            ys = [self.purchase_year - (self.purchase_month < 4)]
        else:
            ys = [self.purchase_year - 1, self.purchase_year]
        return sorted({max(y, 2001) for y in ys})  # s.72(8)(b): not earlier than 2001-02


def compute(s: Sale) -> dict:
    gain = s.sale_price - s.purchase_price
    a = max(gain, 0) * LTCG_RATE
    options = []
    for y in s.purchase_fys():
        indexed = s.purchase_price * CII[TAX_YEAR] / CII[y]
        b = max(s.sale_price - indexed, 0) * INDEXED_RATE
        options.append({"fy": y, "indexed_cost": indexed, "indexed_gain": s.sale_price - indexed, "b": b,
                        "tax": min(a, b) if s.resident else a})
    total = max(gain, 0) + (s.other_income or 0)
    rate = surcharge_rate(total)
    for o in options:
        o["surcharge"] = o["tax"] * rate
        o["cess"] = (o["tax"] + o["surcharge"]) * CESS_RATE
        o["final"] = o["tax"] + o["surcharge"] + o["cess"]
    return {"gain": gain, "a": a, "options": options, "total_income": total, "surcharge_rate": rate}


def explain(s: Sale, land: str) -> str:
    r = compute(s)
    if r["gain"] <= 0:
        return (f"**No tax on this sale.** You sold for {rupees(s.sale_price)} and paid {rupees(s.purchase_price)}, so there "
                "is no capital gain to tax (s.72(1)). A loss may be set off or carried forward: ask me about section 111.")
    finals = sorted({round(o["final"]) for o in r["options"]})
    head = rupees(finals[0]) if len(finals) == 1 else f"{rupees(finals[0])} to {rupees(finals[-1])}"
    L = [f"**Tax on this sale: {head}**" + ("" if len(finals) == 1 else ", depending on the month you bought it"), "",
         f"**1. Gain:** {rupees(s.sale_price)} − {rupees(s.purchase_price)} = **{rupees(r['gain'])}** (s.72(1))", "",
         f"**2. Main method:** 12.5% × {rupees(r['gain'])} = **{rupees(r['a'])}** (s.197(1)(b))", ""]
    if s.resident:
        L += ["**3. Indexed method:** 20% of the gain after raising your cost for inflation. It is allowed because the "
              "property was bought before 23 July 2024 (s.197(3), s.72(8))"]
        for o in r["options"]:
            when = "" if len(r["options"]) == 1 else (
                f"bought Jan–Mar {s.purchase_year}: " if o["fy"] < s.purchase_year else f"bought Apr–Dec {s.purchase_year}: ")
            g = (f"{rupees(s.sale_price)} − that = {rupees(o['indexed_gain'])}; 20% = **{rupees(o['b'])}**" if o["indexed_gain"] > 0
                 else "more than your sale price, so there is no indexed gain and the tax is **₹0**")
            L.append(f"- {when}indexed cost = {rupees(s.purchase_price)} × {CII[TAX_YEAR]} ÷ {CII[o['fy']]} = "
                     f"{rupees(o['indexed_cost'])}; {g}")
        t = sorted({round(o["tax"]) for o in r["options"]})
        L += ["", "**4. You pay the lower of the two:** " + " or ".join(f"**{rupees(x)}**" for x in t) + " (s.197(3))", ""]
    else:
        L += ["**3. Indexed method:** not available, as s.197(3) covers only residents.", ""]
    pct = f"{r['surcharge_rate']:.0%}"
    n = 5 if s.resident else 4
    known = s.other_income is not None
    L += [f"**{n}. Surcharge:** {pct}. " + (
              f"Your total income is {rupees(r['total_income'])}." if known else
              f"You haven't told me your other income, so this counts only the gain ({rupees(r['gain'])}).")
          + f" It is 0% up to ₹50 lakh, 10% up to ₹1 crore, then 15% for capital gains ({FA}, s.3(4))", ""]
    parts = [f"{rupees(o['tax'])} + surcharge {rupees(o['surcharge'])} + 4% cess {rupees(o['cess'])} = **{rupees(o['final'])}**"
             for o in r["options"]]
    L += [f"**{n + 1}. Health and Education Cess, 4% of tax + surcharge** ({FA}, s.3(15)): " + " or ".join(dict.fromkeys(parts)), ""]
    L += ["**What I assumed:** you are an individual who bought it (not inherited or received as a gift), held it as an "
          f"investment, sold it in tax year {fy(TAX_YEAR)}, and had no improvement or selling costs. Those costs would lower the gain."]
    more = ["investing in specified bonds (s.85)", "buying or building a house (s.86, or s.82 if you sold a house)"]
    if land == "urban_agricultural":
        more.append("buying other agricultural land (s.83)")
    if finals[-1] > 0:
        L += ["", "**Could reduce it further:** " + "; ".join(more)
              + ("; or low other income, which can leave part of your basic exemption unused (s.197(2))." if s.resident else ".")]
    if r["total_income"] > 5_000_000:
        L.append("\n*Marginal relief just above a surcharge limit is not included.*")
    if s.purchase_year <= 2001:
        L.append("\n*Bought before 1 April 2001? You may use the market value on that date as your cost instead (s.90(9)).*")
    L.append("\n*Index values: Income Tax Department, incometaxindia.gov.in/cost-inflation-index.*")
    return "\n".join(L)


RURAL = """**No capital gains tax, if the land really counts as rural.**

The Act leaves agricultural land in India out of "capital asset" (s.2(22)(iii)), so selling it creates no taxable capital gain. That applies only if the land is **outside** both of these:

- the limits of a municipality or cantonment board with a population of 10,000 or more
- this distance from its limits, measured in a straight line:
  - 2 km, if its population is over 10,000 and up to 1 lakh
  - 6 km, if over 1 lakh and up to 10 lakh
  - 8 km, if over 10 lakh

If the land is inside any of these, it is urban agricultural land and the gain is taxable. Tell me and I'll work it out."""


SURCHARGE_AND_CESS = f"""**Surcharge and cess for an individual, tax year {fy(TAX_YEAR)}**

You work out income tax first, then add surcharge if your income is high, then add cess.

**Surcharge** (a percentage of the *tax*, not of your income)

| Total income | New regime | Old regime |
|---|---|---|
| Up to ₹50 lakh | None | None |
| Above ₹50 lakh, up to ₹1 crore | 10% | 10% |
| Above ₹1 crore, up to ₹2 crore | 15% | 15% |
| Above ₹2 crore, up to ₹5 crore | 25% | 25% |
| Above ₹5 crore | 25% | 37% |

- On the tax for **dividends and capital gains** under sections 196, 197 and 198, surcharge is never more than 15%. That income is also left
  out when checking the ₹2 crore and ₹5 crore limits.
- **Marginal relief:** just above a limit, tax plus surcharge can't rise by more than the income above that limit.

**Health and Education Cess:** 4% of tax plus surcharge, at every income level.

*Sources: {FA}: s.3(4) Table Sl. No. 10 and s.3(5) (new regime); First Schedule, Part I-B, Paragraph F (old regime); s.3(15) (cess).*"""


# --------------------------------------------------------------------------- salary, new regime
SLABS = [(400_000, 0), (800_000, .05), (1_200_000, .10), (1_600_000, .15), (2_000_000, .20), (2_400_000, .25),
         (float("inf"), .30)]                                    # s.202(1) Table
STANDARD_DEDUCTION = 75_000                                      # s.19(1) Table Sl. No. 2(a)
REBATE_LIMIT = 1_200_000                                         # s.156(2)
SURCHARGE_NEW = [(5_000_000, .10), (10_000_000, .15), (20_000_000, .25)]  # Finance Act, 2026, s.3(4) Table Sl. No. 10


def slab_tax(income: float) -> float:
    tax, low = 0.0, 0
    for high, rate in SLABS:
        tax += max(min(income, high) - low, 0) * rate
        low = high
    return tax


def _with_surcharge(income: float) -> tuple[float, float, float]:
    """(tax, surcharge, rate), with marginal relief: Finance Act, 2026, s.3(5), Tn = Rn + Sn."""
    tax, rate, limit = slab_tax(income), 0.0, 0
    for threshold, r in SURCHARGE_NEW:
        if income > threshold:
            rate, limit = r, threshold
    surcharge = tax * rate
    if limit:
        t, sc, _ = _with_surcharge(limit)
        surcharge = max(min(surcharge, t + sc + (income - limit) - tax), 0)
    return tax, surcharge, rate


def salary_tax(salary: float) -> dict:
    deduction = min(STANDARD_DEDUCTION, salary)
    income = salary - deduction
    tax, surcharge, rate = _with_surcharge(income)
    if income <= REBATE_LIMIT:
        rebate = min(tax, 60_000)                                # s.156(2)(a)
    else:
        rebate = max(tax - (income - REBATE_LIMIT), 0)           # s.156(2)(b)
    after = tax - rebate
    cess = (after + surcharge) * CESS_RATE
    return {"deduction": deduction, "income": income, "tax": tax, "rebate": rebate, "after": after, "rate": rate,
            "surcharge": surcharge, "relief": tax * rate - surcharge, "cess": cess, "final": after + surcharge + cess}


def explain_salary(salary: float, monthly: float | None = None) -> str:
    r = salary_tax(salary)
    L = [f"**Tax on a salary of {rupees(salary)}: {rupees(r['final'])}** for tax year {fy(TAX_YEAR)}, new tax regime", ""]
    if monthly:
        L += [f"*{rupees(monthly)} a month × 12 = {rupees(salary)}*", ""]
    L += [f"**1. Taxable income:** {rupees(salary)} − {rupees(r['deduction'])} standard deduction = **{rupees(r['income'])}** "
          "(s.19(1))", "", "**2. Tax by slab** (s.202(1))"]
    low = 0
    for high, rate in SLABS:
        part = min(r["income"], high) - low
        if part <= 0:
            break
        L.append(f"- {'first' if not low else 'next'} {rupees(part)} at {rate:.0%} = {rupees(part * rate)}")
        low = high
    L += [f"- total = **{rupees(r['tax'])}**", ""]
    if r["rebate"]:
        why = ("your taxable income is not above ₹12 lakh" if r["income"] <= REBATE_LIMIT else
               "just above ₹12 lakh, tax can't be more than the income above ₹12 lakh")
        L += [f"**3. Rebate:** − {rupees(r['rebate'])}, because {why} (s.156(2)). Tax left: **{rupees(r['after'])}**", ""]
    else:
        L += ["**3. Rebate:** none, as your taxable income is above ₹12 lakh (s.156(2))", ""]
    if r["rate"]:
        relief = f", after marginal relief of {rupees(r['relief'])} (s.3(5))" if r["relief"] >= 1 else ""
        L += [f"**4. Surcharge:** {r['rate']:.0%} of tax = **{rupees(r['surcharge'])}**{relief} ({FA}, s.3(4))", ""]
    else:
        L += [f"**4. Surcharge:** none, as your income is not above ₹50 lakh ({FA}, s.3(4))", ""]
    L += [f"**5. Health and Education Cess:** 4% × {rupees(r['after'] + r['surcharge'])} = **{rupees(r['cess'])}** ({FA}, s.3(15))", "",
          f"**Total: {rupees(r['final'])}**", "",
          "**What I assumed:** you are a resident individual, this is your full taxable salary before deductions, and you have "
          "no other income. The old regime may give a different figure; it depends on the deductions you can claim."]
    return "\n".join(L)
