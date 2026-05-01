from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from math_tutor.config import DEFAULT_CHAT_MODEL, REQUIRED_SYSTEM_PROMPT


def get_openai_client(api_key: str | None) -> OpenAI:
    if api_key:
        return OpenAI(api_key=api_key)
    return OpenAI()


def context_block(chunks: list[dict]) -> str:
    if not chunks:
        return "No retrieved context is available."
    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        source_name = metadata.get("source_name", "unknown source")
        page_label = metadata.get("page_label", "n/a")
        lines.append(f"[Context {idx} | {source_name} | {page_label}]\n{chunk['text']}")
    return "\n\n".join(lines)


def responses_json(
    client: OpenAI,
    *,
    model: str,
    system_instructions: str,
    user_message: str,
    schema_name: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_instructions},
            {"role": "user", "content": user_message},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": schema,
            }
        },
    )
    return json.loads(response.output_text)


def build_concepts(client: OpenAI, corpus_text: str, model: str = DEFAULT_CHAT_MODEL) -> list[dict]:
    schema = {
        "type": "object",
        "properties": {
            "concepts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "readiness_check": {"type": "string"},
                    },
                    "required": ["title", "description", "readiness_check"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["concepts"],
        "additionalProperties": False,
    }
    system = (
        f"{REQUIRED_SYSTEM_PROMPT}\n\n"
        "You are organizing uploaded course material into concept modules. "
        "Use only the provided context. If the context is thin, return a short list "
        "of high-confidence concepts only. Output JSON."
    )
    user = (
        "Build a sequence of single-concept modules from the uploaded material.\n\n"
        f"Uploaded context:\n{corpus_text}"
    )
    payload = responses_json(
        client,
        model=model,
        system_instructions=system,
        user_message=user,
        schema_name="concept_modules",
        schema=schema,
    )
    return payload["concepts"]


def generate_problem(
    client: OpenAI,
    *,
    concept: dict,
    concept_chunks: list[dict],
    homework_chunks: list[dict],
    model: str = DEFAULT_CHAT_MODEL,
) -> dict:
    schema = {
        "type": "object",
        "properties": {
            "problem_statement": {"type": "string"},
            "latex_problem": {"type": "string"},
            "starter_prompt": {"type": "string"},
            "expected_skill": {"type": "string"},
        },
        "required": [
            "problem_statement",
            "latex_problem",
            "starter_prompt",
            "expected_skill",
        ],
        "additionalProperties": False,
    }
    system = (
        f"{REQUIRED_SYSTEM_PROMPT}\n\n"
        "Generate exactly one practice problem. It must mirror the uploaded homework "
        "style and stay inside the retrieved context. Do not reveal a solution or answer. Output JSON."
    )
    user = (
        f"Current concept: {concept['title']}\n"
        f"Concept description: {concept['description']}\n\n"
        f"Concept context:\n{context_block(concept_chunks)}\n\n"
        f"Homework style context:\n{context_block(homework_chunks)}"
    )
    return responses_json(
        client,
        model=model,
        system_instructions=system,
        user_message=user,
        schema_name="practice_problem",
        schema=schema,
    )


def evaluate_student_step(
    client: OpenAI,
    *,
    concept: dict,
    problem: dict,
    retrieved_chunks: list[dict],
    prior_steps: list[str],
    student_step: str,
    awaiting_correction: bool,
    model: str = DEFAULT_CHAT_MODEL,
) -> dict:
    schema = {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["correct", "incorrect", "needs_clarification"],
            },
            "feedback": {"type": "string"},
            "socratic_prompt": {"type": "string"},
            "should_advance_step": {"type": "boolean"},
            "problem_complete": {"type": "boolean"},
            "next_expected_focus": {"type": "string"},
            "render_latex": {"type": "string"},
        },
        "required": [
            "verdict",
            "feedback",
            "socratic_prompt",
            "should_advance_step",
            "problem_complete",
            "next_expected_focus",
            "render_latex",
        ],
        "additionalProperties": False,
    }
    prior = "\n".join(f"- {step}" for step in prior_steps) if prior_steps else "- No accepted steps yet."
    system = (
        f"{REQUIRED_SYSTEM_PROMPT}\n\n"
        "Evaluate exactly one student step. Judge only against the retrieved context "
        "and the current problem state. If the step is incorrect, halt progress and "
        "require correction. Never provide the missing solution. Output JSON."
    )
    user = (
        f"Current concept: {concept['title']}\n"
        f"Current problem: {problem['problem_statement']}\n"
        f"Accepted prior steps:\n{prior}\n"
        f"Awaiting correction: {awaiting_correction}\n"
        f"Student submitted step: {student_step}\n\n"
        f"Retrieved context:\n{context_block(retrieved_chunks)}"
    )
    return responses_json(
        client,
        model=model,
        system_instructions=system,
        user_message=user,
        schema_name="step_evaluation",
        schema=schema,
    )


def request_hint(
    client: OpenAI,
    *,
    concept: dict,
    problem: dict,
    retrieved_chunks: list[dict],
    prior_steps: list[str],
    model: str = DEFAULT_CHAT_MODEL,
) -> dict:
    schema = {
        "type": "object",
        "properties": {
            "hint": {"type": "string"},
            "render_latex": {"type": "string"},
        },
        "required": ["hint", "render_latex"],
        "additionalProperties": False,
    }
    prior = "\n".join(f"- {step}" for step in prior_steps) if prior_steps else "- No accepted steps yet."
    system = (
        f"{REQUIRED_SYSTEM_PROMPT}\n\n"
        "Provide one targeted Socratic hint only. Do not solve the problem, do not "
        "show a worked example, and do not reveal the final answer. Output JSON."
    )
    user = (
        f"Current concept: {concept['title']}\n"
        f"Current problem: {problem['problem_statement']}\n"
        f"Accepted prior steps:\n{prior}\n\n"
        f"Retrieved context:\n{context_block(retrieved_chunks)}"
    )
    return responses_json(
        client,
        model=model,
        system_instructions=system,
        user_message=user,
        schema_name="hint_response",
        schema=schema,
    )
