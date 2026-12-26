import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL, hash_embed
from rag import answer_question, build_chunks, rank_chunks


ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_chunk_store():
    articles = pd.read_csv(ROOT / "data" / "kb_articles.csv")
    choice = json.loads(
        (ROOT / "outputs" / "rag_choice.json").read_text(encoding="utf-8")
    )
    chunks = build_chunks(articles, choice["strategy"])
    vectors = np.vstack(
        [hash_embed(chunk["text"], dim=256) for chunk in chunks]
    )
    return chunks, vectors, choice


def main() -> None:
    st.title("Airtel Care Desk")
    question = st.text_input("Ask the care desk", key="question")
    if "history" not in st.session_state:
        st.session_state.history = []

    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
        else:
            chunks, vectors, choice = load_chunk_store()
            ranking, similarities = rank_chunks(chunks, vectors, question)
            answer = answer_question(
                question,
                chunks,
                ranking,
                similarities,
                k=choice["k"],
                threshold=choice["threshold"],
            )
            if answer in (FALLBACK, REFUSAL):
                outcome = answer
                st.error(answer)
            else:
                outcome = answer
                st.success(answer)
        st.session_state.history.append(
            {"question": question, "outcome": outcome}
        )

    st.sidebar.markdown("### Question history")
    for item in st.session_state.history:
        st.sidebar.markdown(
            f"**Question:** {item['question']}  \n**Outcome:** {item['outcome']}"
        )
    st.sidebar.divider()


if __name__ == "__main__":
    main()
