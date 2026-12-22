"""Minimal, client-facing Streamlit chat UI for the Kubernetes Docs RAG API.

This file has NO RAG or database logic — it only calls the FastAPI backend.
Run (while API is running):  uv run streamlit run ui/app.py
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = os.getenv("API_PORT", "8000")
API_URL = os.getenv("API_URL", f"http://{API_HOST}:{API_PORT}")

st.set_page_config(page_title="Kubernetes Docs Assistant", page_icon=":books:", layout="centered")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

# --- Header with Clear Chat button ---
header_col, action_col = st.columns([4, 1], vertical_alignment="center")
with header_col:
    st.title("Kubernetes Docs Assistant")
with action_col:
    if st.button("Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

st.caption("Ask questions answered strictly from the official indexed Kubernetes documentation.")


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    st.markdown("**Sources**")
    for i, src in enumerate(sources, start=1):
        title = (src.get("title") or "").strip()
        section = (src.get("section") or "").strip()
        # Avoid repeating "Workloads — Workloads" when section equals page title.
        label = f"{title} — {section}" if section and section.lower() != title.lower() else (title or section)
        st.markdown(f"{i}. [{label}]({src['url']})")


# --- Render chat history ---
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg.get("error"):
            st.error(msg["content"])
        elif msg.get("refused"):
            st.warning(msg["content"])
        else:
            st.markdown(msg["content"])
            render_sources(msg.get("sources", []))

# --- New question input (auto-clears after submit) ---
question = st.chat_input("Ask a question about Kubernetes (e.g. How do I roll back a Deployment?)")

if question:
    clean_question = question.strip()
    if not clean_question:
        st.warning("Please enter a question.")
        st.stop()

    st.session_state["messages"].append({"role": "user", "content": clean_question})
    with st.chat_message("user"):
        st.markdown(clean_question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documentation..."):
            try:
                resp = requests.post(f"{API_URL}/ask", json={"question": clean_question}, timeout=90)
                data = resp.json()
            except requests.RequestException:
                err_msg = "Unable to reach the service right now. Please try again."
                st.error(err_msg)
                st.session_state["messages"].append({"role": "assistant", "content": err_msg, "error": True})
                st.stop()
            except ValueError:
                err_msg = "Received an unexpected response from the service."
                st.error(err_msg)
                st.session_state["messages"].append({"role": "assistant", "content": err_msg, "error": True})
                st.stop()

        if resp.status_code != 200:
            err_msg = data.get("message", "Something went wrong. Please try again.")
            st.error(err_msg)
            st.session_state["messages"].append({"role": "assistant", "content": err_msg, "error": True})
        elif data.get("refused"):
            refusal_text = data.get("answer", "I don't know based on the provided Kubernetes documentation.")
            st.warning(refusal_text)
            st.session_state["messages"].append({"role": "assistant", "content": refusal_text, "refused": True})
        else:
            answer_text = data.get("answer", "")
            sources = data.get("sources") or []
            st.markdown(answer_text)
            render_sources(sources)
            st.session_state["messages"].append({
                "role": "assistant",
                "content": answer_text,
                "sources": sources,
                "refused": False,
            })
