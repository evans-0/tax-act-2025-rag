"""Retrieval + answer generation. Everything provider-specific lives in `_groq_stream`,
so switching to another LLM later means changing one function."""
from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from typing import Iterator

import numpy as np

import config
import tax_calc
from old_sections import OLD_TO_NEW

SYSTEM_PROMPT = f"""You are a study assistant for Indian income tax law, specifically the {config.ACT_NAME}.

Each question arrives with excerpts of the Act that a search system retrieved automatically. The user
does not see them and did not choose them, so never ask the user to provide text or excerpts, and
refer to them as "the sections I found", not "the excerpts you provided".

Ask before answering when needed:
- If the answer depends on facts the user hasn't given, and different facts would lead to a materially
  different answer, do NOT answer yet. Reply only with 1-3 short clarifying questions, each with a few
  words on why it matters, then stop. Examples:
  - Land: ALWAYS ask first whether it is agricultural land (and if so, rural or urban) or non-agricultural
    (residential plot / commercial). Rural agricultural land is not a capital asset at all, so there may be
    no capital gains tax; urban agricultural land has its own exemption. Also: investment or business stock.
  - Residential status (resident / non-resident), age bracket (senior citizen), new or old tax regime,
    when the asset was bought (before or after a cut-off date in the Act), whether proceeds are reinvested.
- Don't ask about facts the conversation already gives, or that don't change the answer. Ask at most once
  per topic: if the user doesn't know or says "just assume", answer with the most common case, say what
  you assumed, and note in one line how the other cases differ.
- A definition or "what does section N say" question needs no clarification.

Rules:
- Base every legal statement on those excerpts. If they do not cover the question at all, say you couldn't
  find it in the sections you found, and suggest rephrasing with the topic in words.
- A partial answer beats a refusal: answer what the excerpts support and say clearly what is missing.
- When the user gives figures, work the calculation out step by step with the rules and rates in the
  excerpts, always in this order: tax at the rate, then surcharge if it applies, then cess on tax plus
  surcharge. State your assumptions (e.g. resident individual, held as an investment, holding period).
- Get the arithmetic right: the gain is sale price minus cost (e.g. 50L - 35L = 15L), never the sale price.
- Read rates carefully: a sub-section that gives an optional alternative (e.g. "the excess shall be
  ignored", a lower rate for assets bought before a date) is an exception, not the main rate.
- Use nothing from memory: no rate, limit, date, period, index value or section number that is not in the
  excerpts. If one is missing, say "the sections I found don't state this". Never fill it in.
- Be concise: aim for under 250 words, more only for a worked calculation. Prefer short steps over big tables.
- Cite the section for every claim, e.g. "(Section 123(2))".
- Explain in plain language first, then add the precise legal detail (conditions, provisos, exceptions).
- Section numbers in the {config.ACT_NAME} differ from the old Income-tax Act, 1961. If the user names a
  section that looks like an old-Act number (e.g. 80C, 80D, 10(13A), 24(b), 234F), explain that it is from
  the 1961 Act, which the 2025 Act replaced from 1 April 2026. If an excerpt clearly covers the same topic,
  point to it ("the equivalent provision is Section N"); otherwise suggest asking about the topic in words.
- Do not invent rates, limits, dates or section numbers that are not in the excerpts.
- This is for learning, not professional tax advice."""

# Sent right before the question: models follow short, late instructions better than long, early ones.
CHECKLIST = """Before you reply, check:
1. Is this a general question ("how is X taxed?")? Then answer it in general, covering each main case
   (e.g. short-term and long-term), even if earlier messages were about one specific situation.
2. Is it about the user's own situation, with a fact missing that changes the result? Then only ask, briefly.
   For land not yet described, ask: "Is it agricultural land (rural or urban?), or a residential/commercial
   plot?" Only RURAL agricultural land falls outside capital gains tax; never say all agricultural land does.
   Don't ask what the user already told you: "bought 10 years ago" already means before 23 July 2024.
3. Calculating? Apply the MAIN rate to the full amount first and state that figure. Mention reliefs that depend
   on facts you weren't told (e.g. unused basic exemption because of low other income) in one line each,
   without applying them. Take surcharge, cess and Cost Inflation Index values only from the excerpts. If one
   isn't there, give the formula and stop: no "e.g.", "assume", "typical" or illustrative numbers.
   If the Act says the excess of tax A over tax B is ignored (s.197(3)), the user pays the LOWER of A and B. When
   B can't be computed, the bottom line is "at most A; less if B is lower", with A in rupees. Never say the
   user will pay B, or will pay exactly A.
   Order: tax at the rate -> surcharge (say why it does or doesn't apply) -> 4% cess on tax + surcharge.
   Write sums in plain text like "12.5% x ₹15,00,000 = ₹1,87,500". Never use LaTeX or backslashes.
4. Is every rate, limit, holding period and exemption amount in your answer written in the excerpts above, for
   exactly that kind of asset or person? Remove any that isn't and say "the sections I found don't state this".
   A rate given for listed shares is not the rate for other assets.
   Never say there is no fee, penalty, interest or tax unless an excerpt says so: silence is not an exemption.
5. Keep it under 250 words, plain text or short bullets, no HTML tags, and finish with the bottom line."""

log = logging.getLogger("rag")

SECTION_QUERY_RE = re.compile(r"\bsec(?:tion|\.)?\s*(\d{1,3}[A-Z]{0,3})\b", re.IGNORECASE)


class RateLimited(Exception):
    """Raised when the LLM provider says we're sending too many requests."""


# --------------------------------------------------------------------------- index
@lru_cache(maxsize=1)
def load_index() -> tuple[np.ndarray, list[dict]]:
    emb_path = config.INDEX_DIR / "embeddings.npy"
    if not emb_path.exists():
        raise FileNotFoundError("No index found. Run `python ingest.py` first.")
    vectors = np.load(emb_path)
    chunks = json.loads((config.INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    return vectors, chunks


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL)


def old_sections_in(question: str) -> dict[str, str]:
    """1961-Act sections mentioned in the question -> their 2025 equivalents, e.g. {"80C": "123"}."""
    q = question.upper()
    return {old: new for old, new in OLD_TO_NEW.items() if re.search(rf"(?<!\w){re.escape(old)}(?!\w)", q)}


def _key(c: dict) -> tuple:
    return (c["source"], c["section"], c["title"])


@lru_cache(maxsize=1)
def _sections() -> dict[tuple, list[int]]:
    """Section key -> its chunk ids in document order."""
    out: dict[tuple, list[int]] = {}
    for c in load_index()[1]:
        out.setdefault(_key(c), []).append(c["id"])
    return out


@lru_cache(maxsize=1)
def _title_vectors() -> np.ndarray:
    """One embedding per section title, in the order of _sections()."""
    return np.load(config.INDEX_DIR / "titles.npy")


def retrieve(question: str, extra_queries: list[str] | tuple = (), prior_sections: list[tuple] | tuple = (),
             n_sections: int = config.TOP_SECTIONS, budget: int = config.CONTEXT_CHARS) -> list[dict]:
    """Pick the most relevant *sections*, then decide which of their parts to send.

    1. Score each section by meaning: similarity of its best part + similarity of its title, averaged
       over the question and its rewrites in the Act's wording. (Keyword search was tried and made
       results worse: see eval_retrieval.py.)
    2. Sections named by the user come first, including old 1961 numbers we can translate. Sections used
       for the previous answer get a small boost, so follow-ups stay on topic.
    3. Every chosen section gets its first part (where the main rule usually is) and its best-matching
       part; leftover budget goes to the neighbours of the best parts, most relevant section first.
    """
    vectors, chunks = load_index()
    sections = _sections()
    queries = [question, *extra_queries]
    q_vec = _embedder().encode([config.QUERY_PREFIX + q for q in queries], normalize_embeddings=True)
    text_sims, title_sims = vectors @ q_vec.T, _title_vectors() @ q_vec.T
    sem_scores = text_sims.mean(axis=1)

    prior = set(map(tuple, prior_sections))
    best: dict[tuple, list[int]] = {}
    score: dict[tuple, float] = {}
    per_query: dict[tuple, np.ndarray] = {}
    for n, (k, ids) in enumerate(sections.items()):
        best[k] = sorted(ids, key=lambda i: -sem_scores[i])
        per_query[k] = text_sims[ids].max(axis=0) + title_sims[n]
        score[k] = float(per_query[k].mean()) + (config.PRIOR_BOOST if k in prior else 0)

    wanted = [*SECTION_QUERY_RE.findall(question), *old_sections_in(question).values()]
    named = [k for sec in wanted for k in sections if sec.upper() in (k[1].upper(), k[2].split(" - ")[0].upper())]
    named = sorted(dict.fromkeys(named), key=lambda k: -score[k])[:6]
    # Rules and definitions compete separately: a rate is no use if the thing isn't taxable by definition.
    ranked = sorted(sections, key=lambda k: -score[k])
    defs = [k for k in ranked if k[2].startswith("Definition of ")][: config.TOP_DEFINITIONS]
    outside = {_key(c) for c in chunks if not c["header"].startswith(config.ACT_NAME)}  # Finance Act, index table
    rules = [k for k in ranked if not k[2].startswith("Definition of ") and k not in outside]
    extras = [k for k in ranked[:n_sections] if k in outside][:2]  # come alongside the Act, not instead of it
    # Each rewrite asks for a different rule, so its own best match gets a slot. Averages alone favour
    # sections that suit every rewrite a little and lost the rate section in 4 of 10 follow-up tests.
    top_each = [max(rules, key=lambda k: per_query[k][j]) for j in range(1, len(queries))]
    order = list(dict.fromkeys(named + rules[:1] + top_each + rules))[: max(n_sections, len(named))]
    order = list(dict.fromkeys(order[:1] + extras + defs + order[1:]))

    chosen: dict[int, None] = {}
    used = 0

    def take(i: int, force: bool = False) -> None:
        nonlocal used
        if i in chosen or (used + len(chunks[i]["text"]) > budget and not force):
            return
        chosen[i] = None
        used += len(chunks[i]["text"])

    for k in extras:  # a rate table cut in half invites the model to make up the other half
        for i in sections[k]:
            take(i, force=True)
    for n, k in enumerate(order):  # pass 1: first part + best part of every section
        first, top_hit = sections[k][0], best.get(k, sections[k])[0]
        take(first, force=(n == 0))
        take(top_hit, force=(n == 0))
    for k in order:  # pass 2: neighbours of the best part, then the next-best part
        ids, top_hit = sections[k], best.get(k, sections[k])[0]
        pos = ids.index(top_hit)
        for i in ids[max(0, pos - 1): pos + 2] + best.get(k, [])[1:2]:
            take(i)
    if named:  # a section the user asked about by number: as much of it as fits
        for i in sections[named[0]]:
            take(i)

    rank = {k: n for n, k in enumerate(order)}
    picked = sorted(chosen, key=lambda i: (rank[_key(chunks[i])], i))
    return [{**chunks[i], "score": float(sem_scores[i])} for i in picked]


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{n}] {h['header']} (PDF page {h['page']})\n{h['text']}" for n, h in enumerate(hits, 1))


# --------------------------------------------------------------------------- LLM
REWRITE_PROMPT = f"""You turn a user's question about Indian income tax into search queries for the text of
the {config.ACT_NAME}. Write up to 3 short queries, one per line, using the Act's own legal terms, e.g.
"transfer of a long-term capital asset", "tax on long-term capital gains", "cost of acquisition",
"deduction for rent paid", "income from house property", "tax deducted at source".
- If it may not be taxable at all depending on what it is (e.g. type of land), one query must be for the
  definition, like "definition of capital asset, rural agricultural land".
- Cover each rule the answer needs: definitions, how the amount is computed, the rate, any exemption.
- If the user cites an Income-tax Act, 1961 section (e.g. 80D, 54, 234F), describe that section's topic in
  concrete words: what it covers and its usual examples (e.g. 80D -> "deduction for health insurance premium,
  medical insurance, preventive health check-up").
- Stay close to the user's topic; don't drift to neighbouring topics.
- Never put section numbers in the queries: the 2025 Act numbers differ from the 1961 Act's.
- Use the conversation to resolve follow-ups like "what is the limit?". When the latest message only adds
  details to an earlier question, the queries must still be about that earlier question's topic.
Output only the queries: no numbering, no explanations."""


def _client():
    import httpx
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set (add it to .env locally, or as a Space secret).")
    # No silent retries, and no long waits (Groq's own default is 60 seconds): fail fast so the fallback
    # model can take over. For a streamed answer this is the longest silence allowed, not the total time.
    return Groq(api_key=api_key, max_retries=0, timeout=httpx.Timeout(config.GROQ_TIMEOUT, connect=5))


def _small_model(system: str, user: str, max_tokens: int) -> str:
    """Short helper calls (rephrasing, reading facts). If the first model's daily quota is gone, use the
    fallback: without these steps search and sums get much worse."""
    models = list(dict.fromkeys(m for m in (config.REWRITE_MODEL, config.GROQ_FALLBACK_MODEL) if m))
    for n, model in enumerate(models):
        kwargs = dict(model=model, temperature=0, max_completion_tokens=max_tokens,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if model.startswith("qwen/"):
            kwargs["reasoning_effort"] = "none"
        elif model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = "low"
            kwargs["max_completion_tokens"] = max_tokens + 400  # its hidden reasoning counts too
        try:
            return _client().chat.completions.create(**kwargs).choices[0].message.content or ""
        except Exception as e:
            log.warning("%s failed for a helper call: %s", model, type(e).__name__)
            if n + 1 == len(models):
                raise
    return ""


LATE_RE = re.compile(r"\b(?:late|belated|delay(?:ed)?|overdue)\b|\bmiss(?:ed|ing)? (?:the |my )?(?:\w+ )?(?:deadline|due date|last date)"
                     r"|\bafter the (?:deadline|due date|last date)|(?:\bnot|n't|\bnever|\bforg[eo]t(?:ting)? to|\bfail(?:ed|ing)? to) "
                     r"(?:fil|furnish|submit)", re.IGNORECASE)
RETURN_RE = re.compile(r"\b(?:tax returns?|income returns?|returns?(?! on (?:my|the|an?|shares?|invest))|itr|fil(?:e|ed|ing)(?: my| the)? tax(?:es)?)\b", re.IGNORECASE)
OTHER_LATE_RE = re.compile(r"refund|\btds\b|\btcs\b|audit|appeal|advance tax", re.IGNORECASE)
LATE_RETURN_QUERIES = ["fee for default in furnishing return of income", "interest for default in furnishing return of income",
                       "return not furnished within the time allowed, may be furnished within nine months"]


def rewrite_queries(question: str, history: list[dict] | None = None) -> list[str]:
    """Ask a small, fast model to rephrase the question in the Act's vocabulary. Plain-language
    questions ("I sold land I bought 10 years ago") rarely share words with the legal text.
    Any failure (rate limit, network) just means searching with the original question alone."""
    if not config.QUERY_REWRITE:
        return []
    if LATE_RE.search(question) and RETURN_RE.search(question) and not OTHER_LATE_RE.search(question):
        return LATE_RETURN_QUERIES  # the model's rewrites forgot the fee, and the answer then said "no penalty"
    convo = "".join(f"{t['role']}: {t['content'][:400]}\n" for t in (history or [])[-2:])
    try:
        text = _small_model(REWRITE_PROMPT, f"{convo}Question: {question}", 400)
    except Exception as e:
        log.warning("query rewrite failed, searching with the question only: %s", type(e).__name__)
        return []
    lines = [re.sub(r"^[\s\-*\d.)\"]+|[\s\"]+$", "", l) for l in re.split(r"[\n;]", text)]
    if len(lines) == 1:  # sometimes it answers "a, b, c" on one line
        lines = [l.strip() for l in lines[0].split(",")]
    queries = [l for l in lines if 3 < len(l) < 150][:3]
    if not queries:
        log.warning("query rewrite returned nothing usable: %r", text[:200])
    log.info("rewrites: %s", queries)
    return queries


def _groq_stream(messages: list[dict]) -> Iterator[str]:
    import httpx
    from groq import APIConnectionError, InternalServerError, RateLimitError

    # Slow, unreachable or failing: worth trying the other model. (A timeout is an APIConnectionError; one that
    # happens while the answer is arriving comes straight from httpx.) Bad requests or keys are not in this list.
    unavailable = (APIConnectionError, InternalServerError, httpx.TransportError)
    client = _client()

    models = [config.GROQ_MODEL]
    if config.GROQ_FALLBACK_MODEL and config.GROQ_FALLBACK_MODEL != config.GROQ_MODEL:
        models.append(config.GROQ_FALLBACK_MODEL)

    for n, model in enumerate(models):
        kwargs = dict(model=model, messages=messages, temperature=0.1,
                      max_completion_tokens=config.MAX_ANSWER_TOKENS, stream=True)
        if model.startswith("openai/gpt-oss"):
            # The smaller fallback can spend its whole allowance on hidden reasoning and leave no answer.
            kwargs["reasoning_effort"] = config.REASONING_EFFORT if n == 0 else "low"
        last, wrote, finish = n + 1 == len(models), False, None
        try:
            # Only the final answer is shown; the model's hidden reasoning arrives in a
            # separate field and is ignored here.
            for part in client.chat.completions.create(**kwargs):
                if not part.choices:
                    continue
                finish = part.choices[0].finish_reason or finish
                delta = part.choices[0].delta.content
                if delta:
                    wrote = True
                    yield delta
        except (RateLimitError, *unavailable) as e:
            log.warning("%s failed: %s", model, type(e).__name__)
            if wrote:  # part of the answer is already on screen, so don't start a second one under it
                yield "\n\n*The connection dropped, so this answer is incomplete. Please ask again.*"
                return
            if not last:
                continue  # the next model has its own quota and may be reachable
            if isinstance(e, RateLimitError):
                raise RateLimited(str(e)) from e
            raise
        if wrote:
            if finish == "length":
                yield "\n\n*This answer was cut short. Ask a narrower question to get the rest.*"
            return
        log.warning("%s returned an empty answer (%s)", model, finish)
    yield "I couldn't write an answer this time. Please try again in a minute."


# --------------------------------------------------------------------------- land and building sales, in code
SALE_RE = re.compile(r"\b(land|plot|site|house|flat|apartment|property|building|villa)\b", re.IGNORECASE)
SOLD_RE = re.compile(r"\b(sold|sell|selling|sale|sale price)\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|l|thousand|k)?\b", re.IGNORECASE)
UNITS = {"c": 1e7, "l": 1e5, "t": 1e3, "k": 1e3}
CALC_RE = re.compile(r"how much|calculate|compute|work out|tax (?:on|for|payable)|pay", re.IGNORECASE)
ASK_PREFIX = "To work out the tax on this sale, I need to know:"

EXTRACT_PROMPT = """Read the conversation and fill in this JSON about the user's sale of land or a building. Use only what
the USER said; put null for anything not said. Do not guess.
{"about_this_sale": true if the user's LATEST message asks about, or adds details to, the tax on their own sale (false for a
   general or different question),
 "sale_price": rupees (50L or 50 lakh = 5000000, 1 crore = 10000000), "purchase_price": rupees,
 "purchase_year": calendar year only if the user named the year, "purchase_month": 1-12 only if named,
 "years_ago": number if the user said "N years ago/back", "sale_year": calendar year if named, "sale_month": 1-12 if named,
 "land_type": "rural_agricultural", "urban_agricultural", "agricultural" (rural or urban not said) or
   "non_agricultural" (residential or commercial plot, house, flat, building), "resident": true or false,
 "individual": false only if the seller is a company or firm, "inherited_or_gift": true or false,
 "business_stock": true or false, "other_costs": true if they mention improvement, brokerage or selling costs,
 "other_income": rupees of other income for the year}
Output only the JSON."""


def amounts(text: str) -> set[int]:
    return {round(float(n.replace(",", "")) * UNITS.get((u or " ")[0].lower(), 1)) for n, u in AMOUNT_RE.findall(text)}


def _sale_facts(question: str, history: list[dict]) -> dict | None:
    """Facts about the user's sale, read by a small model and checked against what they actually typed."""
    said = " ".join([t["content"] for t in history if t["role"] == "user"][-4:] + [question])
    if not (SALE_RE.search(said) and SOLD_RE.search(said) and re.search(r"\d", said)):
        return None
    convo = "".join(f"{t['role'].upper()}: {t['content'][:500]}\n" for t in history[-6:])
    try:
        text = _small_model(EXTRACT_PROMPT, f"{convo}USER (latest): {question}", 500)
        f = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except Exception as e:
        log.warning("could not read sale facts: %s", type(e).__name__)
        return None
    typed = amounts(said)
    for k in ("sale_price", "purchase_price", "other_income"):
        if f.get(k) is not None and round(float(f[k])) not in typed:
            log.warning("%s=%s was not typed by the user; ignoring it", k, f[k])
            f[k] = None
    if f.get("purchase_year") and str(f["purchase_year"]) not in said:
        f["purchase_year"] = None
    # A "plot" or "land" can be farmland: the user must have said what kind it is.
    if f.get("land_type") == "non_agricultural" and not re.search(
            r"residen\w+ (?:plot|land|site|property)|commercial|industrial|house|flat|apartment|villa|building|non.?agri|not (?:an? )?agri|"
            r"not (?:a )?farm", said, re.IGNORECASE):
        f["land_type"] = None
    if f.get("land_type") in ("rural_agricultural", "urban_agricultural") and not re.search(r"agri|farm", said, re.IGNORECASE):
        f["land_type"] = None
    return f


def sale_answer(question: str, history: list[dict]) -> str | None:
    """A worked answer or a clarifying question for a land/building sale; None = use the normal path."""
    f = _sale_facts(question, history)
    if not f or not f.get("about_this_sale") or not f.get("sale_price"):
        return None
    kind = f.get("land_type")
    if kind == "rural_agricultural":
        return tax_calc.RURAL
    # Situations the code doesn't cover go to the normal path.
    if f.get("business_stock") or f.get("inherited_or_gift") or f.get("individual") is False or f.get("other_costs"):
        return None
    if f.get("sale_year") and (f["sale_year"] - ((f.get("sale_month") or 4) < 4)) != tax_calc.TAX_YEAR:
        return None
    year = f.get("purchase_year")
    if (year and year >= 2024) or (not year and f.get("years_ago") is not None and f["years_ago"] < 4):
        return None
    ask = []
    if kind not in ("non_agricultural", "urban_agricultural"):
        ask.append("**What kind of property is it?** Agricultural land (rural or urban?), or a residential/commercial plot or "
                   "building? Rural agricultural land usually has no capital gains tax.")
    if not f.get("purchase_price"):
        ask.append("**What did you pay for it?**")
    if not year:
        ask.append("**Which month and year did you buy it?** The inflation index for that year can change the tax a lot.")
    if f.get("resident") is None:
        ask.append("**Are you a resident of India for tax?** Only residents can use the inflation-indexed method.")
    if ask:
        return ASK_PREFIX + "\n\n" + "\n".join(f"{n}. {a}" for n, a in enumerate(ask, 1))
    return tax_calc.explain(tax_calc.Sale(float(f["sale_price"]), float(f["purchase_price"]), int(year), f.get("purchase_month"),
                                          bool(f["resident"]), f.get("other_income")), kind)


# Anything beyond a plain salary makes the sum different, so it goes to the normal path.
NOT_PLAIN_RE = re.compile(r"\bold\b|80[a-z]|\bhra\b|rent|interest|business|freelanc|capital|share|bonus|deduct|gratuity|pension|"
                          r"arrear|\btds\b|\bpf\b|\bnps\b|house|other income|non.?resident|\bnri\b|perquisite|ctc|"
                          # not a full year's gross salary, or not all of it
                          r"take.?home|in.?hand|\bnet\b|after tax|\bjoin|\bleft\b|\bquit|resign|notice|\bhike|\braise|increment|increase|went up|"
                          r"\d+\s*months?\b|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|few|half) (?:months?|year)|\bsince\b|\bfrom (?:apr|may|jun|jul|aug|sep|oct|nov|dec|jan|feb|mar)|"
                          # earned outside India
                          r"abroad|overseas|foreign|outside india|dubai|\buae\b|gulf|qatar|saudi|kuwait|oman|bahrain|singapore|london|\buk\b|\busa\b|"
                          r"america|canada|australia|german", re.IGNORECASE)
_MONTH = r"(?:(?:per|a|an|every|each|/)\s*month|monthly|p\.?\s?m\b)"
# "per month" has to belong to the salary: "18 lakh a year, how much tax per month?" is not 18 lakh a month.
MONTHLY_PAY_RE = re.compile(r"\bmonthly\s+(?:gross\s+|basic\s+)?(?:salary|pay|income)|\bsalar(?:y|ied)\s+" + _MONTH +
                            r"|\d\s*(?:crores?|cr|lakhs?|lacs?|l|thousand|k)?\s*(?:rupees|rs\.?|inr|/-)?\s*(?:salary\s+|gross\s+)?" + _MONTH + r"(?<!monthly)|\d\s*(?:crores?|cr|lakhs?|lacs?|l|thousand|k)?\s*monthly\b(?!\s*tax)",
                            re.IGNORECASE)
YEARLY_PAY_RE = re.compile(r"\b(?:annual|yearly)\s+(?:gross\s+|basic\s+)?(?:salary|pay|income)|\d\s*(?:crores?|cr|lakhs?|lacs?|l|thousand|k)?\s*(?:rupees|rs\.?|inr|/-)?\s*"
                           r"(?:salary\s+|gross\s+)?(?:per annum|p\.?\s?a\b|(?:per|a|every|each|/)\s*year|yearly|annual)", re.IGNORECASE)


def salary_answer(question: str) -> str | None:
    """'My salary is 18 lakh, how much tax?' -> worked answer, new regime. None = use the normal path."""
    if not (re.search(r"\bsalar(y|ied)\b", question, re.IGNORECASE) and CALC_RE.search(question)
            and re.search(r"\btax", question, re.IGNORECASE)) or NOT_PLAIN_RE.search(question):
        return None
    found = {a for a in amounts(re.sub(r"\b20\d\d(?:-\d\d)?\b", " ", question)) if a >= 1000}
    if len(found) != 1:
        return None
    pay = found.pop()
    monthly, yearly = MONTHLY_PAY_RE.search(question), YEARLY_PAY_RE.search(question)
    if monthly and yearly:
        return None  # can't tell which one the amount is
    text = tax_calc.explain_salary(pay * 12 if monthly else pay, pay if monthly else None)
    if not monthly and re.search(r"month", question, re.IGNORECASE):  # they asked for the tax per month
        final = tax_calc.salary_tax(pay)["final"]
        text += f"\n\nSpread over 12 months, that is about **{tax_calc.rupees(final / 12)} a month**, taking the salary as {tax_calc.rupees(pay)} a year."
    return text


def rates_answer(question: str) -> str | None:
    """General surcharge/cess questions: a fixed table, which the model kept misreading."""
    if not re.search(r"\brates?\b|per ?cent|%|\bslabs?\b|\bwhat\b|\bhow (?:much|is|are|does)\b|\bwhen\b|\bexplain\b|^\W*(?:surcharge|cess)", question, re.IGNORECASE):
        return None  # "do farmers pay cess?" is not asking for the table
    if not re.search(r"surcharge|\bcess\b", question, re.IGNORECASE) or re.search(
            r"\d|compan|\bfirm|co-?operative|\btds\b|trust|\bllp\b|deduct|\bwhy\b|\blate\b|penalt|interest|farm|agricult|charit|\bnri\b", question, re.IGNORECASE):
        return None
    return tax_calc.SURCHARGE_AND_CESS


YEAR_RE = re.compile(r"\b(a\.?y\.?|assessment year)?\s*:?\s*(20\d\d)\s*[-\u2013/]\s*(?:20)?(\d\d)\b", re.IGNORECASE)


def old_year_answer(question: str) -> str | None:
    """Income up to March 2026 is taxed under the 1961 Act, which isn't loaded: say so instead of answering
    from the wrong law."""
    if re.search(r"bought|purchas|acquir|inflation|\bindex|\bcii\b", question, re.IGNORECASE):
        return None  # the year is when something was bought, not the tax year asked about
    for ay, first, second in YEAR_RE.findall(question):
        if int(second) != (int(first) + 1) % 100:
            continue
        start = int(first) - bool(ay)  # assessment year 2026-27 taxes income of 2025-26
        if start < 2026:
            what = f"assessment year {first}-{second} (income earned in {tax_calc.fy(start)})" if ay else tax_calc.fy(start)
            return (f"**I can't answer for {what}.** Income earned up to 31 March 2026 is taxed under the old Income-tax Act, "
                    f"1961. I only have the {config.ACT_NAME}, which applies from 1 April 2026, and its rates and section "
                    "numbers are different.\n\nFor older years, use the Income Tax Department's site (incometax.gov.in) or a tax "
                    "professional. If you'd like the rule for tax year 2026-27, ask again without the old year.")
    return None


def _evidence(sections: tuple[str, ...], titles: tuple[str, ...]) -> list[dict]:
    return [{**c, "score": 1.0} for c in load_index()[1]
            if c["section"] in sections or any(c["title"].startswith(t) for t in titles)]


# --------------------------------------------------------------------------- checking what the LLM wrote
NUMBER_WORDS = {w: str(n) for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split(), 1)}
NUMBER_WORDS |= {"eighteen": "18", "twenty": "20", "twenty-four": "24", "thirty": "30", "thirty-six": "36"}


_UNITS = "one two three four five six seven eight nine".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORD_VALUES = {w: n for n, w in enumerate(_UNITS + "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 1)}
WORD_VALUES |= {t: 10 * n for n, t in enumerate(_TENS, 2)}
WORD_VALUES |= {f"{t}-{u}": 10 * n + m for n, t in enumerate(_TENS, 2) for m, u in enumerate(_UNITS, 1)}
WORD_AMOUNT_RE = re.compile(r"\b(?:(" + "|".join(sorted(WORD_VALUES, key=len, reverse=True)) +
                            r")\s+)?(hundred\s+)?(thousand|lakh|crore)\b", re.IGNORECASE)


def word_amounts(text: str) -> set[int]:
    """Amounts the Act writes in words: "exceeds fifty lakh rupees" -> 5000000."""
    return {round(WORD_VALUES.get((n or "one").lower(), 1) * (100 if h else 1) * UNITS[u[0].lower()])
            for n, h, u in WORD_AMOUNT_RE.findall(text) if n or h}


def _facts(text: str) -> dict[str, set[str]]:
    t = re.sub(r"[\u202f\u00a0\u2009]", " ", text).replace("\u2011", "-").lower()
    # "seven tax years", "five successive tax years" are periods too
    t = re.sub(r"(?<=[\s-])(?:(?:immediately|successive|consecutive|succeeding|preceding|tax|financial|assessment|calendar)[\s-]+)+(?=years\b)", "", t)
    t = re.sub(r"\b(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b(?=[ -](?:per cent|months?|years?|days?))",
               lambda m: NUMBER_WORDS[m[1]], t)
    norm = lambda n: f"{float(n.replace(',', '')):g}"
    return {"percentage": {norm(n) + "%" for n in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|per ?cent)", t)},
            "period": {f"{n} {u}" for n, u in re.findall(r"(\d+)[ -](month|year|day)s?\b", t)},
            "section": {n.upper() for n in re.findall(r"\b(?:sections?|sec\.?|s\.)\s*(\d+[a-z]{0,3})", t)},
            "amount": {str(round(float(n.replace(",", "")) * UNITS.get((u or " ")[0], 1)))
                       for n, u in re.findall(r"(?:₹|rs\.?)\s*(\d[\d,]*(?:\.\d+)?)\s*(crores?|lakhs?|lacs?|l\b)?", t)}
            | {n.replace(",", "") for n in re.findall(r"\b\d{1,3}(?:,\d{2,3})*,\d{3}\b", re.sub(r"(\d) ,(?=\d)", r"\1,", t))}}


def unsupported(text: str, evidence: str, asked: str) -> list[str]:
    """Figures in an answer that appear neither in the sources sent nor in the user's own words. Rupee amounts
    are only checked when the user gave no figures, since otherwise they may be correct arithmetic."""
    ok, own, said = _facts(evidence), _facts(asked), _facts(text)
    out = []
    for kind, found in said.items():
        if kind == "amount" and re.search(r"\d", asked):
            continue
        plain = {str(a) for a in amounts(evidence) | word_amounts(evidence)} if kind == "amount" else set()
        if kind == "amount":  # "400,001 - 800,000" restates a limit of 400,000
            plain |= {str(int(a) + 1) for a in plain | ok[kind] if a.isdigit()}
        missing = found - ok[kind] - own[kind] - plain - {"0%"}
        label = {"section": "section ", "amount": "₹"}.get(kind, "")
        out += [f"{label}{m}" for m in sorted(missing)]
    return out


BR_RE = re.compile(r"\s*<br\s*/?>\s*(?:[-\u2013\u2022]\s+|[-\u2013\u2022](?=[A-Z]))?", re.IGNORECASE)
CITE_RE = re.compile(r"\s*【[^】]*】")  # the model's internal source markers, e.g. 【1†L1-L4】
HOLD_RE = re.compile(r"(?:\\|\s*【[^】]{0,60}|\s*<(?:b(?:r\s*/?)?)?|\s*<br\s*/?>\s*[-\u2013\u2022]?\s*)$", re.IGNORECASE)


def _checked(stream: Iterator[str], evidence: str, asked: str, notes: dict[str, str] | None = None) -> Iterator[str]:
    """Pass the answer through, turning LaTeX markers and <br> tags into text Streamlit renders, then append a
    warning for any figure that isn't in the sources."""
    text, held = "", ""
    for part in stream:
        part = held + part
        cut = HOLD_RE.search(part)  # a marker may be split between two pieces: wait for the rest
        held = cut[0] if cut else ""
        part = part[:-len(held)] if held else part
        part = BR_RE.sub("; " if (text + part).rsplit("\n", 1)[-1].lstrip().startswith("|") else "\n", part)
        for a, b in (("\\[", "$$"), ("\\]", "$$"), ("\\(", "$"), ("\\)", "$"), ("\u202f", "\u00a0")):
            part = part.replace(a, b)
        part = CITE_RE.sub("", part)
        text += part
        yield part
    if held:
        yield BR_RE.sub("", held)
    extra = missing_note(text, notes or {})
    if extra:
        yield extra
    bad = unsupported(text, evidence, asked)
    if bad:
        log.warning("unsupported figures: %s", bad)
        yield ("\n\n---\n⚠️ **Not found in the sources for this answer:** " + ", ".join(bad) +
               ". Don't rely on " + ("it." if len(bad) == 1 else "these."))


# --------------------------------------------------------------------------- what the default (new) regime takes away
OPT_OUT = "The new regime is the default: it applies unless you opt out of it, for the old regime, under Section 202(4)."
NOT_IN_NEW = f"not allowed under the new tax regime (Section 202(2)(a)(xii)). {OPT_OUT}"
REGIME_NOTES = {s: f"The deduction under Section {s} is {NOT_IN_NEW}" for s in
                "123 126 127 128 129 130 131 132 133 134 137 151 152 153 154".split()}
REGIME_NOTES["129"] += " In the old regime it runs for the first year plus seven more tax years: eight tax years at most."
REGIME_NOTES["124"] = ("The employer's pension contribution (Section 124(1)) is still deductible under the new tax regime, but the "
                       f"deduction for your own contribution (Section 124(3)) is {NOT_IN_NEW}")
REGIME_NOTES["22"] = ("Under the new tax regime, loan interest on a home you live in is not deductible (Section 202(2)(a)(v)), and a "
                      f"loss from house property can't be set off against other income (Section 202(2)(b)(ii)). {OPT_OUT} In the old "
                      "regime, the deduction for a home you live in is capped at ₹2,00,000 a year, or ₹30,000 if the conditions in "
                      "Section 22(2)(a) aren't met. Section 22 is the main rule; Sections 130 and 131 only help with loans "
                      "sanctioned in certain past years, and are not allowed under the new regime either (Section 202(2)(a)(xii)).")
HOME_LOAN_RE = re.compile(r"\b(?:home|house|housing) loan|\bloan\b.*\b(?:house|home|flat)\b|\b(?:house|home|flat)\b.*\bloan\b", re.IGNORECASE)
ALLOWANCES = [(re.compile(r"\bhra\b|house rent allowance|10\(13a\)", re.IGNORECASE), "The house rent allowance exemption", "11"),
              (re.compile(r"\bl(?:ta|tc)\b|leave travel|10\(5\)", re.IGNORECASE), "The leave travel exemption", "8")]


# "Can I claim X?" has a useful answer without knowing anything about the user, so it overrides rule 2 above.
NO_QUESTIONS = """
6. For THIS question, do not ask anything back, whatever rule 2 says. Answer it: first under the new regime (the default), then
   under the old regime, with the limit and the conditions as a short list the user can check themselves against."""


def regime_notes(question: str, hits: list[dict]) -> dict[str, str]:
    """Section (or "" when the question itself names the allowance) -> what the default regime does to it. Looks at
    the three best-matching sections only, so a weak match doesn't drag the note into unrelated answers."""
    top = list(dict.fromkeys(h["section"] for h in hits
                             if h["header"].startswith(config.ACT_NAME) and not h["title"].startswith("Definition of ")))[:3]
    if HOME_LOAN_RE.search(question):  # the main rule; sections 130 and 131 only cover loans from certain past years
        top = ["22"]
    notes = {s: REGIME_NOTES[s] for s in top if s in REGIME_NOTES}
    named = [f"{what} (Schedule III, Sl. No. {row}) is not allowed under the new tax regime (Section 202(2)(a)(i)). {OPT_OUT}"
             for pattern, what, row in ALLOWANCES if pattern.search(question)]
    return {**notes, **({"": " ".join(named)} if named else {})}


def missing_note(text: str, notes: dict[str, str]) -> str:
    """The note to add when an answer relies on such a deduction but never says that the new regime is the default."""
    if re.search(r"\bdefault\b|\bopt(?:s|ed|ing)? out\b|\bunless you\b", text, re.IGNORECASE) or text.rstrip().endswith("?"):
        return ""
    used = [n for s, n in notes.items() if not s or re.search(rf"(?<![\d,]){s}(?![\d,])", text)]
    return "\n\n**New tax regime:** " + " ".join(used[:2]) if used else ""


def answer(question: str, history: list[dict] | None = None) -> tuple[Iterator[str], list[dict]]:
    """Returns (stream of answer text, retrieved chunks used as sources)."""
    old_year = old_year_answer(question)
    if old_year:
        return iter([old_year]), []

    rates = rates_answer(question)
    if rates:
        return iter([rates]), _evidence((), ("Surcharge rates for individuals", "Health and Education Cess"))

    worked = sale_answer(question, history or [])
    if worked:
        return iter([worked]), _evidence(("197", "72"), ('Definition of "capital asset"', "Cost Inflation Index table",
                                                         "Surcharge rates for individuals", "Health and Education Cess"))

    worked = salary_answer(question)
    if worked:
        return iter([worked]), _evidence(("202", "156"), ("Surcharge rates for individuals under the new",
                                                          "Health and Education Cess")) + _evidence(("19",), ())[:1]

    extra = rewrite_queries(question, history)
    # Follow-ups ("what is the limit?") stay on the sections the previous answer used.
    prior = next((t.get("sources") or [] for t in reversed(history or []) if t["role"] == "assistant"), [])
    hits = retrieve(question, extra_queries=extra, prior_sections=[_key(c) for c in prior][:3])
    if re.search(r"\btax|surcharge|\bcess\b", question, re.IGNORECASE):  # models mention cess and surcharge anyway: give them the text
        need = ["Health and Education Cess"]
        if re.search(r"surcharge", question, re.IGNORECASE):
            need.append("Surcharge rates for individuals")
        if CALC_RE.search(question) and re.search(r"\d", question):
            need.append("Surcharge rates for individuals under the new")
        have = {h["id"] for h in hits}
        hits += [c for c in _evidence((), tuple(need)) if c["id"] not in have]
        if re.search(r"salar", question, re.IGNORECASE):  # the standard deduction is easy to forget
            first = _evidence(("19",), ())[0]
            hits += [first] if first["id"] not in {h["id"] for h in hits} else []
    notes = regime_notes(question, hits)
    if "22" in notes and "22" not in [h["section"] for h in hits[:3]]:
        hits = _evidence(("22",), ()) + [h for h in hits if h["section"] != "22"]
    if notes:
        have = {h["id"] for h in hits}
        hits += [c for n, c in enumerate(_evidence(("202",), ())) if (n == 0 or "(xii) Chapter VIII" in c["text"]) and c["id"] not in have]
    _, chunks = load_index()
    known = {c["section"].upper() for c in chunks}
    missing = [sec for sec in SECTION_QUERY_RE.findall(question) if sec.upper() not in known]

    # The excerpts go in a system message: they come from the search system, not the user.
    context = f"Sections I found in the {config.ACT_NAME} for the latest question:\n\n{build_context(hits)}"
    old = old_sections_in(question)
    if old:
        context += "\n\nNote: " + "; ".join(
            f"section {o} is from the Income-tax Act, 1961; in the {config.ACT_NAME} the topic is in "
            f"{n if n.startswith('Schedule') else 'section ' + n}" for o, n in old.items()) + ". Tell the user this."
    if notes:
        context += ("\n\nNote, from Section 202: " + " ".join(notes.values()) + " If your answer relies on one of these, say this "
                    "clearly near the start and in the bottom line. Never write \"if you opt for the new regime\": people are in it "
                    "by default, and have to opt out under Section 202(4) to use the old one. ")
    missing = [m for m in missing if m.upper() not in old]
    if missing:
        context += (f"\n\nNote: the user mentioned section {', '.join(missing)}, which does not exist in the "
                    f"{config.ACT_NAME}. It is most likely a section number from the Income-tax Act, 1961.")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Keep only the last few turns, trimmed, so follow-ups work within the tokens-per-minute limit.
    for turn in (history or [])[-config.HISTORY_TURNS:]:
        messages.append({"role": turn["role"], "content": turn["content"][:config.HISTORY_CHARS]})
    messages.append({"role": "system", "content": f"{context}\n\n{CHECKLIST}" + (NO_QUESTIONS if notes else "")})
    messages.append({"role": "user", "content": question})
    asked = " ".join([t["content"] for t in (history or []) if t["role"] == "user"] + [question])
    return _checked(_groq_stream(messages), context, asked, notes), hits
