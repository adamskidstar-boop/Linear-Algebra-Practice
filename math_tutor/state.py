from __future__ import annotations

import uuid

import streamlit as st


def initialize_state() -> None:
    defaults = {
        "messages": [],
        "concepts": [],
        "current_concept_index": 0,
        "current_problem": None,
        "current_problem_context": [],
        "accepted_steps": [],
        "streak": 0,
        "flawless_sequences": 0,
        "current_sequence_flawless": True,
        "awaiting_correction": False,
        "last_ingestion_summary": None,
        "ingestion_complete": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def current_concept() -> dict | None:
    concepts = st.session_state["concepts"]
    idx = st.session_state["current_concept_index"]
    if not concepts or idx >= len(concepts):
        return None
    return concepts[idx]


def set_concepts(concepts: list[dict]) -> None:
    st.session_state["concepts"] = concepts
    st.session_state["current_concept_index"] = 0
    reset_mastery()
    reset_problem()


def add_message(role: str, text: str, latex: str | None = None) -> None:
    st.session_state["messages"].append(
        {
            "id": str(uuid.uuid4()),
            "role": role,
            "text": text,
            "latex": latex or "",
        }
    )


def start_problem(problem: dict, retrieved_context: list[dict]) -> None:
    st.session_state["current_problem"] = problem
    st.session_state["current_problem_context"] = retrieved_context
    st.session_state["accepted_steps"] = []
    st.session_state["awaiting_correction"] = False
    st.session_state["current_sequence_flawless"] = True


def reset_problem() -> None:
    st.session_state["current_problem"] = None
    st.session_state["current_problem_context"] = []
    st.session_state["accepted_steps"] = []
    st.session_state["awaiting_correction"] = False
    st.session_state["current_sequence_flawless"] = True


def record_correct_step(student_step: str) -> None:
    st.session_state["accepted_steps"].append(student_step)
    st.session_state["streak"] += 1
    st.session_state["awaiting_correction"] = False


def record_incorrect_step() -> None:
    st.session_state["streak"] = 0
    st.session_state["flawless_sequences"] = 0
    st.session_state["current_sequence_flawless"] = False
    st.session_state["awaiting_correction"] = True


def record_hint_used() -> None:
    st.session_state["streak"] = 0
    st.session_state["flawless_sequences"] = 0
    st.session_state["current_sequence_flawless"] = False


def record_needs_clarification() -> None:
    st.session_state["awaiting_correction"] = True


def finalize_problem_sequence() -> int:
    if st.session_state["current_sequence_flawless"]:
        st.session_state["flawless_sequences"] += 1
    else:
        st.session_state["flawless_sequences"] = 0
    return st.session_state["flawless_sequences"]


def can_advance_concept() -> bool:
    return st.session_state["flawless_sequences"] >= 3


def advance_concept() -> bool:
    if not can_advance_concept():
        return False
    if st.session_state["current_concept_index"] + 1 >= len(st.session_state["concepts"]):
        return False
    st.session_state["current_concept_index"] += 1
    reset_mastery()
    reset_problem()
    return True


def reset_mastery() -> None:
    st.session_state["streak"] = 0
    st.session_state["flawless_sequences"] = 0
    st.session_state["current_sequence_flawless"] = True
