"""Streamlit chat UI.   Run locally:  streamlit run app.py"""
import logging
import os
import time

import streamlit as st

import config
import rag

st.set_page_config(page_title="Income Tax Act 2025 Assistant", page_icon="📘", layout="centered")

# Hugging Face Spaces exposes secrets as env vars; Streamlit Cloud uses st.secrets. Support both.
if not os.getenv("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

MAX_QUESTIONS_PER_MINUTE = 5  # per browser session; protects the shared Groq quota

with st.sidebar:
    st.header("📘 About")
    st.markdown(
        f"Ask questions about the **{config.ACT_NAME}** (in force from 1 April 2026). "
        "Answers are generated from the text of the Act and cite the sections they rely on. "
        "It does not cover income earned before April 2026."
    )
    st.warning(
        "For learning only, not tax or legal advice. The model can make mistakes, so check the "
        "cited sections, and consult a qualified professional before acting on anything.",
        icon="⚠️",
    )
    st.caption("Section numbers differ from the old Income-tax Act, 1961 (e.g. old 80C is not section 80 here).")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("Income Tax Act 2025 Assistant")

try:
    rag.load_index()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.ask_times = []


def show_sources(sources):
    with st.expander(f"Sources ({len(sources)} excerpts)"):
        for s in sources:
            st.markdown(f"**{s['header']}**  \n*PDF page {s['page']}*")
            st.text(s["text"][:1500] + ("…" if len(s["text"]) > 1500 else ""))


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"])

if not st.session_state.messages:
    st.caption("Try: *What replaced section 80C?*  ·  *My salary is 18 lakh, how much tax do I pay?*  ·  "
               "*I sold a plot for 50 lakh that I bought for 35 lakh, how much tax?*")

question = st.chat_input("Ask about the Income-tax Act, 2025…")
if question:
    now = time.time()
    st.session_state.ask_times = [t for t in st.session_state.ask_times if now - t < 60]
    with st.chat_message("user"):
        st.markdown(question)

    if len(st.session_state.ask_times) >= MAX_QUESTIONS_PER_MINUTE:
        st.info("You're asking quickly! Please wait a minute before the next question.")
        st.stop()
    st.session_state.ask_times.append(now)

    history = [{"role": m["role"], "content": m["content"], "sources": m.get("sources")}
               for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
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
