"""Chat interface.

Run:  streamlit run app/streamlit_app.py
"""
import anthropic
import streamlit as st

from finsight.agent.agent import FinSightAgent

st.set_page_config(page_title="FinSight AI", layout="centered")
st.title("FinSight AI")
st.caption("Answers come only from indexed annual reports, with page citations. Not investment advice.")

mode = st.sidebar.selectbox("Retrieval", ["hybrid", "hybrid_rerank", "bm25", "vector", "none"])
tools_on = st.sidebar.checkbox("Finance tools", value=True)

if "chat" not in st.session_state:
    st.session_state.chat, st.session_state.history = [], []

for role, text in st.session_state.chat:
    st.chat_message(role).markdown(text)

if q := st.chat_input("Ask about a company's annual report"):
    st.chat_message("user").markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching filings..."):
            try:
                r = FinSightAgent(retrieval_mode=mode, tools_enabled=tools_on).ask(q, st.session_state.history)
            except anthropic.AuthenticationError:
                st.error("Not signed in: run `ant auth login` or set ANTHROPIC_API_KEY in .env")
                st.stop()
            except anthropic.APIError as e:
                st.error(f"API error: {e}")
                st.stop()
        st.markdown(r.answer)
        with st.expander(f"{len(r.tool_calls)} tool calls · {r.latency_s}s · ~${r.cost_usd}"):
            for c in r.tool_calls:
                st.write(f"**{c['name']}** `{c['input']}`  ({c['seconds']}s)")
    st.session_state.chat += [("user", q), ("assistant", r.answer)]
    st.session_state.history = r.messages
