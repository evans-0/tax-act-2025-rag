# Income Tax Act 2025 Assistant

**[Try it live: tax-act-2025.streamlit.app](https://tax-act-2025.streamlit.app)** (if it is asleep, wake it and give it a minute)

India replaced its 1961 income tax law on **1 April 2026**. Section numbers people had used for decades, like 80C, no longer
exist. This chatbot explains the new **Income-tax Act, 2025** in plain language, cites the sections it used and shows their text.

*For learning only, not tax or legal advice.*

Try: *What replaced section 80C?* · *My salary is 18 lakh, how much tax do I pay?* · *I sold a plot for 50 lakh that I bought for
35 lakh, how much tax?*

## Results

41 test questions, each with the section(s) that answer it, written from the Act's headings. A question passes if a right section
is among those sent to the model.

| Search version | Right section found |
|---|---|
| Embeddings + BM25 keyword search (before the late-return question was added) | 28 / 40 |
| Cleaned text, larger embedding model, section titles, question rephrased by an LLM, one slot per rephrasing | **40 / 41** |
| Follow-up messages ("and for health insurance?"): 5 conversations, 2 runs each | 10 / 10 |

The search was tuned on these same questions, so expect somewhat less on new ones. This measures **search**, not whether the
written answer is right; answers were only checked by hand on a small number of questions.

### Unseen questions: a harder test

The 41 questions above were used while building, and they only check the search. These were not used for building, were run once with
no tuning, and grade the **written answer** against the Act. The answer key was saved before the run.

| Set | Right | Partly right | Wrong |
|---|---|---|---|
| 20 detailed questions in legal wording (24 December 2026) | **8** | 7 | 5 |
| 20 everyday questions, new topics | not run yet | | |
| 20 everyday questions, same topics as the first set | not run yet | | |

The search found every expected section for 12 of the 15 questions in the first set that have one. The worst answer said a
deduction scheme from the 1961 Act still exists; the 2025 Act never mentions it. Grades are a first pass by Claude, which helped
build the app; the project owner reviewed 5 of the 20 and agreed. Questions and keys are in `eval_heldout.json`; every answer and the reason for its grade is in
`eval_heldout_results.json`.

## What went wrong, and what fixed it

1. **The PDF mixed in repealed law.** Footnotes quoting replaced text had been indexed in 65 sections. The parser now reads *fonts*:
   bold numbers start sections, and 8pt footnotes are dropped.
2. **Keyword search made results worse.** Embeddings alone found 29/40; adding BM25 gave 28/40. It was removed.
3. **People don't speak like the law.** "I sold land" shares few words with "transfer of a long-term capital asset", so a small LLM
   rephrases each question first. Each rephrasing gets its own search slot, which took follow-ups from 6/10 to 10/10.
4. **Definitions were buried.** Section 2 is one 59,000-character list. Each definition is now its own entry, so the bot can find that
   rural farmland isn't a "capital asset" at all.
5. **The LLM couldn't be trusted with sums.** On one land sale it gave a different answer almost every run. Common sums are now done in
   code, and the LLM only reads the facts from the message. Missing facts are asked for, not assumed.

6. **"No penalty" was wrong.** Testing the live app, "What happens if I file my return late?" missed the section 428 fee, because no
   rephrasing asked about a fee. Late-return questions now always search for the fee, the interest and the late-filing window, and the
   model is told that silence in the sources is not an exemption.

7. **Deductions left out the default regime.** "Can I deduct my education loan interest?" was answered yes, without saying the new
   regime (the default) doesn't allow it. That rule sits in another section, so it is now always sent along with these deductions, and
   code adds the line if the model leaves it out.

## How it works

| Step | File | What happens |
|---|---|---|
| Ingest (once) | `ingest.py` | PDF -> sections and definitions -> ~1,200-character pieces -> `BAAI/bge-base-en-v1.5` vectors in `index/` |
| Route | `rag.py` | Old tax years are declined; surcharge/cess questions, land/building sales and plain salaries go to `tax_calc.py` |
| Rephrase | `rag.py` | `qwen3.8-27b` on Groq (fallback `gpt-oss-20b`) rewrites the question in the Act's wording |
| Search | `rag.py` | 5 sections by meaning (text + title), plus 2 definitions. Popular 1961 numbers are mapped by `old_sections.py` |
| Answer | `rag.py` | `gpt-oss-120b` on Groq (fallback `gpt-oss-20b`) answers from those sections only |
| Check | `rag.py` | Any rate, period, section or amount not found in the sources gets a warning |

## Limits

- **AI-written answers can be wrong.** The check catches figures that aren't in the sources, not a rule that was misread.
- **Sums done in code:** tax on a plain salary (new regime), and an individual's sale of land or a building bought before 2024. Any
  other sum is worked out by the model and is less reliable.
- **Tax year 2026-27 only.** Not covered: income before April 2026 (1961 Act), the Income-tax Rules, circulars and court rulings.
- **The Cost Inflation Index** (2001-02 to 2026-27) matches the Income Tax Department's table as of 23 December 2026.
- `old_sections.py` is hand-made for about 40 sections. It is not the official concordance.
- **Groq's free plan** allows 100 requests a day per model, and tokens run out sooner: very roughly 30 AI-written answers a day.
  Sums done in code use little or none of it.

## Run it locally (Windows / PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env    # then paste your Groq key into .env
streamlit run app.py
```

The built `index/` is included. To rebuild it, put these in `data/` and run `python ingest.py`:
- the Income-tax Act, 2025 as amended by the Finance Act, 2026 (Income Tax Department)
- `Finance_Act_2026.pdf` from the e-Gazette, for surcharge, cess and old-regime slabs

Checks: `python test_calc.py` (sums, no API calls) and `python eval_retrieval.py --rewrites` (search).

Every year: update the index, slabs, surcharge and cess in `tax_calc.py`, the page numbers in `ingest.py`, and re-run both checks.

## Deploy free on Streamlit Community Cloud

1. Push this folder to a GitHub repository. Never commit `.env`.
2. At <https://share.streamlit.io>, sign in with GitHub, choose **Create app** and pick the repository, branch `main`, file `app.py`.
3. In **Advanced settings**, choose Python 3.13 and add this under **Secrets**:
   ```toml
   GROQ_API_KEY = "your key"
   ```
4. Deploy. The app needs about 1.2 GB of memory. It sleeps when nobody visits for a while, and the next visitor wakes it.

The `Dockerfile` is for any host that runs containers. It has not been built yet.
