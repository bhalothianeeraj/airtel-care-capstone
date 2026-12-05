"""Part E4 — Streamlit care console using the input guard and chosen RAG configuration."""

import json

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_chunks


@st.cache_resource
def load_rag_resources():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    kb_df = pd.read_csv("data/kb_articles.csv")
    strategy = str(choice["strategy"])
    k = int(choice["k"])
    threshold = float(choice["threshold"])
    chunks = build_chunks(kb_df, strategy)
    return chunks, k, threshold


def main() -> None:
    st.title("Airtel Care Assistant Console")

    if "history" not in st.session_state:
        st.session_state.history = []

    chunks, k, threshold = load_rag_resources()

    question = st.text_input("Ask the care desk", key="question")
    ask_clicked = st.button("Ask", key="ask")

    if ask_clicked:
        q_text = "" if question is None else str(question)
        decision = guard(q_text)

        if decision != "allow":
            msg = f"Blocked: {decision}"
            st.warning(msg)
            st.session_state.history.append({"question": q_text, "outcome": msg})
        else:
            reply = answer_question(q_text, chunks, k=k, threshold=threshold)
            if reply in (FALLBACK, REFUSAL):
                st.error(reply)
            else:
                st.success(reply)
            st.session_state.history.append({"question": q_text, "outcome": reply})

    st.sidebar.markdown("### Session History")
    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()