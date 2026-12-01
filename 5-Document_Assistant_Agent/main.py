
from uuid import uuid4

import streamlit as st

from backend.core import clear_conversation, get_conversation_history, run_llm


WELCOME = (
    "Ask me anything about LangChain docs. "
    "I can remember earlier questions within this conversation."
)


def _format_sources(context_docs):
    return list(
        dict.fromkeys(
            str(doc.metadata["source"])
            for doc in (context_docs or [])
            if getattr(doc, "metadata", None) and doc.metadata.get("source")
        )
    )


def _initial_messages():
    return [{"role": "assistant", "content": WELCOME, "sources": []}]


st.set_page_config(page_title="LangChain Documentation Helper", layout="centered")
st.title("LangChain Documentation Helper")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())

# When the thread ID changes, reconstruct history from SQLite rather than
# expecting Streamlit session_state to be the canonical memory store.
if st.session_state.get("loaded_thread_id") != st.session_state.thread_id:
    history = get_conversation_history(st.session_state.thread_id)
    st.session_state.messages = history if history else _initial_messages()
    st.session_state.loaded_thread_id = st.session_state.thread_id

with st.sidebar:
    st.subheader("Conversations")
    st.caption("Save this ID if you want to resume the chat later.")
    st.code(st.session_state.thread_id, language=None)

    if st.button("New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid4())
        st.rerun()

    if st.button("Clear current conversation", use_container_width=True):
        clear_conversation(st.session_state.thread_id)
        st.session_state.messages = _initial_messages()
        st.rerun()

    resume_id = st.text_input("Resume conversation by ID", placeholder="Paste conversation ID")
    if st.button("Resume", use_container_width=True):
        if resume_id.strip():
            st.session_state.thread_id = resume_id.strip()
            st.rerun()
        else:
            st.warning("Enter a conversation ID first.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for source in msg["sources"]:
                    st.markdown(f"- {source}")

prompt = st.chat_input("Ask a question about LangChain…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving docs and generating answer…"):
                result = run_llm(prompt, thread_id=st.session_state.thread_id)
                answer = str(result.get("answer", "")).strip() or "(No answer returned.)"
                sources = _format_sources(result.get("context", []))

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"- {source}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        except Exception as exc:
            st.error("Failed to generate a response.")
            st.exception(exc)
