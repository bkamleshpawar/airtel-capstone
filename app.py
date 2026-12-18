"""E4: the care console. A small Streamlit page: guard, then grounded answer."""
import json

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store


@st.cache_resource
def load_store():
    """Build the chunk store ONCE (chunking and embedding is the slow part)."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)                       # the configuration chosen in E2
    kb = pd.read_csv("data/kb_articles.csv", dtype=str, keep_default_na=False)
    return build_store(kb, choice["strategy"]), choice


store, choice = load_store()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("Airtel Care Desk")
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "blocked (" + decision + ")"
    else:
        reply = answer(question, store, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "no answer"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append((question, outcome))

st.sidebar.markdown("### Question history")
for past_question, past_outcome in st.session_state.history:
    st.sidebar.markdown("**%s** : %s" % (past_question, past_outcome))
    st.sidebar.divider()