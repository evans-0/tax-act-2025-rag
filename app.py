"""Streamlit chat UI.   Run locally:  streamlit run app.py"""
import logging
import os
import re
import time

import streamlit as st

import config
import rag

st.set_page_config(page_title="Income Tax Act 2025 Assistant", page_icon=":material/account_balance:", layout="centered")

# Hugging Face Spaces exposes secrets as env vars; Streamlit Cloud uses st.secrets. Support both.
if not os.getenv("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

REPO_URL = "https://github.com/evans-0/tax-act-2025-rag"
AVATARS = {"user": ":material/person:", "assistant": ":material/account_balance:"}
EXAMPLES = [
    (":material/payments:", "My salary is 18 lakh, how much tax do I pay?"),
    (":material/landscape:", "I sold a plot for 50 lakh that I bought for 35 lakh, how much tax?"),
    (":material/swap_horiz:", "What replaced section 80C?"),
    (":material/event_busy:", "What happens if I file my return late?"),
]
MAX_QUESTIONS_PER_MINUTE = 5  # per browser session; protects the shared Groq quota

st.html("""<style>
.block-container {padding-top: 4rem;}
[class*="st-key-example"] button {justify-content: flex-start; text-align: left; height: 100%; min-height: 4.75rem; padding: .8rem 1rem;}
[class*="st-key-example"] button > div {justify-content: flex-start;}
[class*="st-key-example"] button * {white-space: normal !important; text-align: left;}
@media (max-width: 640px) {.block-container {padding-top: 3.5rem;} .block-container h1 {font-size: 2rem;} [class*="st-key-example"] button {min-height: 3rem; padding: .5rem .8rem;}}
</style>""")


def new_chat():
    st.session_state.messages = []


def ask(text):
    st.session_state.pending = text


with st.sidebar:
    st.button("New chat", icon=":material/add_comment:", on_click=new_chat, width="stretch")
    st.subheader("About")
    st.markdown(f"Explains the **{config.ACT_NAME}**, in force from 1 April 2026, using the text of the Act.")
    st.subheader("How it works")
    st.markdown("1. Rephrases your question in legal wording\n2. Finds the matching sections\n"
                "3. Answers from those sections and cites them\n\n"
                "Tax on a plain salary or a land sale is calculated in code, not by the AI.")
    st.subheader("Limits")
    st.markdown("- Tax year 2026-27 only\n- No rules, circulars or court rulings\n"
                "- Section numbers differ from the 1961 Act")
    st.subheader("Privacy")
    st.markdown("Questions are sent to Groq, an AI provider, to write the answer. Don't enter your name, PAN, Aadhaar or bank details.")
    st.link_button("View the code", REPO_URL, icon=":material/code:", width="stretch")

st.title("Income Tax Act 2025 Assistant")
st.markdown("Ask about India's new income tax law in plain language. Answers cite the sections they use.")
st.caption(":material/info: For learning only, not tax or legal advice. Answers can be wrong, so check the cited "
           "sections and consult a professional before acting.")

try:
    rag.load_index()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.ask_times = []


def tidy(text):
    """Undo the PDF's line breaks, keeping one line per numbered clause."""
    return re.sub(r"\n(?!\(\w{1,5}\)|\d+\.|\[)", " ", text.strip())


def show_sources(sources):
    groups = {}
    for s in sources:
        groups.setdefault(re.sub(r"\s*\(part \d+/\d+\)$", "", s["header"]), []).append(s)
    with st.expander(f"Sources ({len(groups)})", icon=":material/menu_book:"):
        for n, (header, parts) in enumerate(groups.items()):
            if n:
                st.divider()
            law, _, rest = header.partition(" | ")
            title, _, chapter = rest.partition(" | ")
            pages = ", ".join(dict.fromkeys(str(p["page"]) for p in parts))
            st.markdown(f"**{title or law}**")
            st.caption(" · ".join(x for x in (law if title else "", chapter, f"PDF page {pages}") if x))
            for p in parts:
                st.text(tidy(p["text"]))


for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

question = st.chat_input("Ask about the Income-tax Act, 2025…", max_chars=600) or st.session_state.pop("pending", None)

if not st.session_state.messages and not question:
    st.markdown("**Try one of these**")
    columns = st.columns(2)
    for n, (icon, text) in enumerate(EXAMPLES):
        columns[n % 2].button(text, icon=icon, key=f"example{n}", on_click=ask, args=(text,), width="stretch")

if question:  # never send ID numbers to the AI provider
    question = re.sub(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b", "[PAN removed]", question)
    question = re.sub(r"\b[2-9]\d{3}[ -]\d{4}[ -]\d{4}\b", "[Aadhaar removed]", question)
    now = time.time()
    st.session_state.ask_times = [t for t in st.session_state.ask_times if now - t < 60]
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    if len(st.session_state.ask_times) >= MAX_QUESTIONS_PER_MINUTE:
        st.info("You're asking quickly! Please wait a minute before the next question.")
        st.stop()
    st.session_state.ask_times.append(now)

    history = [{"role": m["role"], "content": m["content"], "sources": m.get("sources")}
               for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Searching the Act…"):
                stream, sources = rag.answer(question, history)
            text = st.write_stream(stream)
        except rag.RateLimited:
            text, sources = ("The assistant has used up its free quota for now. Please try again in a minute, or "
                             "tomorrow if it keeps happening."), []
            st.warning(text)
        except Exception:  # details go to the log: provider errors can contain account IDs
            logging.getLogger("app").exception("answer failed")
            text, sources = "Something went wrong while answering. Please try again.", []
            st.error(text)
        if sources:
            show_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources})
