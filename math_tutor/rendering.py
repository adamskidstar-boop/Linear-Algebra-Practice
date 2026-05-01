from __future__ import annotations

import re

import streamlit as st


BLOCK_PATTERN = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)


def render_message(text: str, latex: str | None = None) -> None:
    stripped = text.strip()
    if stripped:
        st.markdown(stripped)
    if latex and latex.strip():
        st.latex(latex.strip())


def render_context_sources(chunks: list[dict]) -> None:
    if not chunks:
        return
    with st.expander("Retrieved sources", expanded=False):
        for idx, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})
            source = metadata.get("source_name", "unknown source")
            page = metadata.get("page_label", "n/a")
            st.caption(f"{idx}. {source} | {page}")
            st.write(chunk.get("text", ""))
