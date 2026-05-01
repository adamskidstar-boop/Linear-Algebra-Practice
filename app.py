from __future__ import annotations

import hashlib
import html
import io
import json
import os
import random
import re
from urllib.parse import quote
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from pypdf import PdfReader

from athlete_recovery import (
    DailyRecoveryRecord,
    RECOVERY_DB_PATH,
    build_grouped_summaries,
    fetch_daily_records,
    generate_insight_cards,
    initialize_recovery_db,
    latest_summary_metrics,
    records_to_frame,
    upsert_daily_record,
)
from math_tutor.browser_storage import browser_storage_bridge
from math_tutor.problem_player import render_problem_player
from math_tutor.problem_player import PROBLEM_PLAYER_COMPONENT_VERSION
from math_tutor.progress import (
    PROGRESS_STORAGE_VERSION,
    build_course_summary,
    derive_skill_status,
    mastery_points_from_counters,
    normalize_progress_payload,
    payload_has_meaningful_activity,
    progress_payload_activity_score,
    rebuild_unit_progress,
    serialize_progress_payload,
    skill_snapshot,
    trailing_perfect_runs,
)


APP_TITLE = "Linear Algebra Practice"
APP_TAGLINE = "A focused practice space for linear algebra students."
APP_DESCRIPTION = (
    "Work group by group, build mastery one skill at a time, and keep your progress "
    "on this device without creating an account."
)
PROGRESS_STORAGE_KEY = "linear-algebra-practice-progress"
VECTOR_DB_DIR = Path(".chroma")
COLLECTION_NAME = "math_tutor_documents_gemini"
PRACTICE_BANK_PATH = Path("math_tutor_data/practice_bank.json")
SECTION_CORPUS_PATH = Path("math_tutor_data/section_corpus.json")

DEFAULT_EMBEDDING_MODEL = "local-embedding-disabled"
EMBEDDING_DIMENSIONS = 768

CHUNK_SIZE = 1400
CHUNK_OVERLAP = 250
TOP_K = 6

REQUIRED_SYSTEM_PROMPT = (
    "Act as a rigorous instructional engine restricted entirely to the retrieved "
    "context. Dissect the text into single-concept modules and generate practice "
    "problems mirroring the uploaded homework. Require the user to input their "
    "solutions step-by-step, evaluating every mathematical operation immediately. "
    "If an error occurs, halt progress, flag the mistake, and require correction. "
    "Never provide a full solution, worked example, or final answer; provide only "
    "targeted Socratic prompts if the user is stuck."
)

try:
    import chromadb  # type: ignore
    _CHROMADB_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - only exercised in constrained deploy envs
    chromadb = None  # type: ignore[assignment]
    _CHROMADB_IMPORT_ERROR = exc


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source_name: str
    source_kind: str
    page_label: str


def get_chroma_client():
    if chromadb is None:
        raise RuntimeError("ChromaDB is unavailable in this environment.") from _CHROMADB_IMPORT_ERROR
    return chromadb.PersistentClient(path=str(VECTOR_DB_DIR))


def get_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def clear_collection() -> None:
    client = get_chroma_client()
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def decode_transport_math_text(text: str) -> str:
    if not text:
        return ""

    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\\n", "\n")
    cleaned = re.sub(r"\\{2,}(?=[A-Za-z\[\](){}])", r"\\", cleaned)
    cleaned = re.sub(r"\\{4,}", lambda match: "\\" * max(2, len(match.group(0)) // 2), cleaned)
    return cleaned


def polish_problem_text(text: str) -> str:
    if not text:
        return ""
    cleaned = decode_transport_math_text(text)
    # Fix JSON escape artifact where `\times` can degrade into tab + `imes`.
    cleaned = re.sub(r"(?<=\d)\s*\t\s*imes\b", " \\\\times ", cleaned)
    cleaned = re.sub(r"\t\s*imes\b", " \\\\times ", cleaned)
    cleaned = cleaned.replace("\t", " ")
    # Convert quoted option lists into cleaner inline lists.
    cleaned = re.sub(
        r"\((\s*'[^']+'\s*(?:,\s*'[^']+'\s*){1,})\)",
        lambda match: "(" + match.group(1).replace("'", "") + ")",
        cleaned,
    )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def polished_accepted_values(values: list[Any]) -> list[str]:
    cleaned_values: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = polish_problem_text(str(value))
        if not cleaned:
            continue
        key = re.sub(r"\s+", " ", _plain_choice_text(cleaned)).strip().lower()
        if key and key not in seen:
            seen.add(key)
            cleaned_values.append(cleaned)
    return cleaned_values


def _chapter_two_inline_math_segments(text: str) -> list[str]:
    return [segment.strip() for segment in re.findall(r"\$(?!\$)(.+?)(?<!\$)\$", text, flags=re.S)]


def _chapter_two_math_block(lines: list[str]) -> str:
    cleaned_lines = [line.strip().rstrip(",.") for line in lines if line and line.strip()]
    if not cleaned_lines:
        return ""
    return "$$\n" + r" \\ ".join(cleaned_lines) + "\n$$"


def _chapter_two_identity_note(text: str) -> str:
    if "identity matrix" not in text.lower():
        return ""
    for segment in _chapter_two_inline_math_segments(text):
        if re.fullmatch(r"[A-Za-z]_\d+", segment):
            return f"Here $${segment}$$ denotes the identity matrix."
    return ""


def _chapter_two_given_block(text: str) -> str:
    segments = [
        segment
        for segment in _chapter_two_inline_math_segments(text)
        if "=" in segment or "\\begin{bmatrix}" in segment
    ]
    if not segments:
        return ""
    block = _chapter_two_math_block(segments)
    note = _chapter_two_identity_note(text)
    if note:
        return f"{block}\n\n{note}"
    return block


def _chapter_two_prompt_header(assignments_text: str) -> str:
    return "Use the following matrices."


def _chapter_two_action_statement(verb: str, expression: str, *, note: str = "") -> str:
    parts = []
    if note:
        parts.append(note)
    parts.append(f"{verb}:")
    parts.append(_chapter_two_math_block([expression]))
    return "\n\n".join(part for part in parts if part)


def _rewrite_chapter_two_transformation_prompt(statement: str) -> str:
    map_match = re.match(
        r"^(?P<lead>.+?) from \$\$\\mathbb\{R\}\^(?P<domain>\d+)\$\$ to \$\$\\mathbb\{R\}\^(?P<codomain>\d+)\$\$ "
        r"(?P<link>defined|given) by \$\$(?P<formula>[^$]+)\$\$\.$",
        statement,
    )
    if map_match:
        lead = map_match.group("lead").strip()
        domain = map_match.group("domain")
        codomain = map_match.group("codomain")
        formula = map_match.group("formula").strip()
        return (
            f"{lead}\n\n"
            f"$$T : \\mathbb{{R}}^{domain} \\to \\mathbb{{R}}^{codomain}, \\quad {formula}$$"
        )

    same_space_match = re.match(
        r"^(?P<lead>.+?) in \$\$\\mathbb\{R\}\^(?P<space>\d+)\$\$, \$\$(?P<formula>[^$]+)\$\$\.$",
        statement,
    )
    if same_space_match:
        lead = same_space_match.group("lead").strip()
        space = same_space_match.group("space")
        formula = same_space_match.group("formula").strip()
        return (
            f"{lead}\n\n"
            f"$$T : \\mathbb{{R}}^{space} \\to \\mathbb{{R}}^{space}, \\quad {formula}$$"
        )

    return statement


def _rewrite_chapter_two_inline_matrix_prompt(statement: str) -> str:
    if "$$" in statement or "\\begin{bmatrix}" not in statement:
        return statement

    identity_matrix_match = re.match(
        r"^Is the identity matrix \$(?P<body>I_\d+\s*=\s*.+)\$ invertible\?$",
        statement,
    )
    if identity_matrix_match:
        return (
            "Consider the identity matrix.\n\n"
            f"{_chapter_two_math_block([identity_matrix_match.group('body').strip()])}\n\n"
            "Is it invertible?"
        )

    leading_clause_match = re.match(
        r"^(Let|Given|If) (?P<assignments>.+?)[\.,] (?P<verb>compute|evaluate|find) \$(?P<expr>.+?)\$(?P<tail>.*)$",
        statement,
        flags=re.I,
    )
    if leading_clause_match:
        given_block = _chapter_two_given_block(leading_clause_match.group("assignments"))
        action_note = _chapter_two_identity_note(leading_clause_match.group("tail"))
        if given_block:
            return "\n\n".join(
                part
                for part in [
                    _chapter_two_prompt_header(leading_clause_match.group("assignments")),
                    given_block,
                    _chapter_two_action_statement(
                        leading_clause_match.group("verb").capitalize(),
                        leading_clause_match.group("expr").strip(),
                        note=action_note,
                    ),
                ]
                if part
            )

    trailing_clause_match = re.match(
        r"^(?P<verb>Compute|Evaluate|Find) \$(?P<expr>.+?)\$ (?P<link>given|if|for) (?P<assignments>.+?)\.$",
        statement,
    )
    if trailing_clause_match:
        given_block = _chapter_two_given_block(trailing_clause_match.group("assignments"))
        if given_block:
            return "\n\n".join(
                [
                    _chapter_two_prompt_header(trailing_clause_match.group("assignments")),
                    given_block,
                    _chapter_two_action_statement(
                        trailing_clause_match.group("verb"),
                        trailing_clause_match.group("expr").strip(),
                    ),
                ]
            )

    assume_clause_match = re.match(
        r"^(?P<verb>Compute|Evaluate|Find) \$(?P<expr>.+?)\$ for .+? Assume (?P<assignments>.+?)\.$",
        statement,
    )
    if assume_clause_match:
        given_block = _chapter_two_given_block(assume_clause_match.group("assignments"))
        if given_block:
            return "\n\n".join(
                [
                    "Use the following 2 x 2 matrices.",
                    given_block,
                    _chapter_two_action_statement(
                        assume_clause_match.group("verb"),
                        assume_clause_match.group("expr").strip(),
                    ),
                ]
            )

    return statement


def polish_unit_two_problem_statement(statement: str, *, unit_id: str) -> str:
    if unit_id != "chapter_02":
        return statement
    polished = _rewrite_chapter_two_transformation_prompt(statement)
    polished = _rewrite_chapter_two_inline_matrix_prompt(polished)
    return polished


def polish_unit_two_starter_prompt(problem: dict, starter_prompt: str, *, unit_id: str) -> str:
    if unit_id != "chapter_02":
        return starter_prompt
    if starter_prompt.strip().lower() != "enter your answer below.":
        return starter_prompt
    if str(problem.get("input_type", "")).startswith("matrix_"):
        return "Enter the matrix in the answer grid."
    return starter_prompt


def _normalize_bmatrix_latex(content: str) -> str:
    raw_rows = [row.strip().rstrip("\\").strip() for row in re.split(r"\\{2,}", content) if row.strip()]
    rows = []
    for row in raw_rows:
        cells = [cell.strip() for cell in row.split("&") if cell.strip()]
        if cells:
            rows.append(" & ".join(cells))
    if not rows:
        return r"\begin{bmatrix}\end{bmatrix}"
    return r"\begin{bmatrix} " + r" \\ ".join(rows) + r" \end{bmatrix}"


def _normalize_display_latex(text: str) -> str:
    if not text:
        return ""

    normalized = decode_transport_math_text(text).replace("\x08", "").replace("\t", " ")
    normalized = re.sub(
        r"\\+begin\{bmatrix\}(.*?)\\+end\{bmatrix\}",
        lambda match: _normalize_bmatrix_latex(match.group(1)),
        normalized,
        flags=re.S,
    )
    normalized = re.sub(r"\\{2,}(?=[A-Za-z\[\](){}])", r"\\", normalized)
    return normalized.strip()


def _rewrite_chapter_three_basis_set_prompt(statement: str) -> str:
    set_match = re.match(
        r"^Is the set \$\$(?P<set_body>.+?)\$\$ (?P<question>a basis for .+)\?$",
        statement,
        flags=re.S,
    )
    if not set_match:
        return statement
    return (
        "Consider the set\n\n"
        f"$${set_match.group('set_body').strip()}$$\n\n"
        f"Is it {set_match.group('question').strip()}?"
    )


def _rewrite_chapter_three_coordinate_prompt(statement: str) -> str:
    coordinate_match = re.match(
        r"^Let \$\\+mathfrak\{B\} = (?P<basis>.+?)\$ be a basis for (?P<space>\$\\+mathbb\{R\}\^\d+\$)\. "
        r"Find the coordinate vector \$\[\\+vec\{x\}\]_\\+mathfrak\{B\}\$ if \$\\+vec\{x\} = (?P<vector>.+?)\$\.$",
        statement,
        flags=re.S,
    )
    if not coordinate_match:
        return statement

    basis = _normalize_display_latex(coordinate_match.group("basis").strip())
    vector = _normalize_display_latex(coordinate_match.group("vector").strip())
    return (
        f"Use the following basis for {coordinate_match.group('space').strip()}.\n\n"
        f"$$\\mathfrak{{B}} = {basis}$$\n\n"
        f"Let $$\\vec{{x}} = {vector}$$.\n\n"
        "Find $$[\\vec{x}]_{\\mathfrak{B}}$$."
    )


def _rewrite_chapter_three_transformation_matrix_prompt(statement: str) -> str:
    matrix_match = re.match(
        r"^(?P<lead>.+?)\s+Let \$\\+mathfrak\{B\} = (?P<basis>.+?)\$\. "
        r"Find the matrix \$B\$ of \$T\$ with respect to the basis \$\\+mathfrak\{B\}\$\.$",
        statement,
        flags=re.S,
    )
    if not matrix_match:
        return statement
    lead = matrix_match.group("lead").strip()
    basis = _normalize_display_latex(matrix_match.group("basis").strip())
    if lead and not lead.endswith("."):
        lead += "."

    return "\n\n".join(
        [
            lead,
            "Use the basis",
            f"$$\\mathfrak{{B}} = {basis}$$",
            "Find the matrix of $$T$$ with respect to this basis.",
        ]
    )


def polish_unit_three_problem_statement(statement: str, *, unit_id: str, source_skill_id: str) -> str:
    if unit_id != "chapter_03":
        return statement

    polished = statement
    if source_skill_id == "chapter_03_skill_08":
        polished = _rewrite_chapter_three_coordinate_prompt(polished)
    elif source_skill_id == "chapter_03_skill_09":
        polished = _rewrite_chapter_three_transformation_matrix_prompt(polished)
    return polished


def polish_unit_three_starter_prompt(
    problem: dict,
    starter_prompt: str,
    *,
    unit_id: str,
    source_skill_id: str,
) -> str:
    if unit_id != "chapter_03":
        return starter_prompt
    if starter_prompt.strip().lower() != "enter your answer below.":
        return starter_prompt

    input_type = str(problem.get("input_type", ""))
    checker = str(problem.get("checker", ""))
    if input_type.startswith("vector"):
        return "Enter the coordinate vector in the answer grid."
    if input_type.startswith("matrix"):
        return "Enter the matrix in the answer grid."
    if checker == "scalar_exact":
        return "Enter the dimension as a single number."
    return starter_prompt


def _unit_four_statement_overrides() -> dict[str, str]:
    return {
        "skill3_14": (
            "Consider the transformation T: P_2 -> R^2 defined by "
            "T(p) = [p(0), p(1)]. Is T linear?"
        ),
        "skill4_14": (
            "Consider the transformation T: P_2 -> R^3 defined by "
            "T(p) = [p(0), p(1), p(2)]. What is the dimension of the kernel?"
        ),
        "skill4_15": (
            "Consider the transformation T: P_2 -> R^3 defined by "
            "T(p) = [p(0), p(1), p(2)]. What is the dimension of the image?"
        ),
        "skill4_16": (
            "Consider the transformation on 2 x 2 real matrices defined by "
            "T(A) = [1, 0; 0, 0] A. What is the dimension of the image?"
        ),
        "skill4_17": (
            "Consider the transformation on 2 x 2 real matrices defined by "
            "T(A) = [1, 0; 0, 0] A. What is the dimension of the kernel?"
        ),
        "skill5_06": (
            "Is the transformation T: P_2 -> R^3 defined by "
            "T(a + bt + ct^2) = [a, b, c] an isomorphism?"
        ),
        "skill5_15": (
            "Is the transformation on 2 x 2 real matrices defined by "
            "T(A) = [1, 0; 0, 0] A an isomorphism?"
        ),
        "skill7_17": (
            "Let T(M) = M^T on the space of 2 x 2 real matrices. "
            "The standard transformation matrix A has trace 2. "
            "What is the trace of the transformation matrix B with respect to any valid basis?"
        ),
    }


def polish_unit_four_problem_statement(statement: str, *, unit_id: str, raw_problem_id: str) -> str:
    if unit_id != "chapter_04":
        return statement
    override = _unit_four_statement_overrides().get(raw_problem_id)
    if override:
        return override
    return statement.replace("ANY valid basis", "any valid basis")


def polish_unit_four_starter_prompt(problem: dict, starter_prompt: str, *, unit_id: str) -> str:
    if unit_id != "chapter_04":
        return starter_prompt
    if starter_prompt.strip().lower() != "enter your answer below.":
        return starter_prompt

    checker = str(problem.get("checker", ""))
    input_type = str(problem.get("input_type", ""))
    if checker == "multiple_choice":
        return "Choose the correct option."
    if input_type.startswith("matrix"):
        return "Enter the matrix in the answer grid."
    if checker == "scalar_exact":
        rendered_prompt = _plainify_latex_text(
            str(problem.get("question") or problem.get("problem_statement") or "")
        ).lower()
        if "dimension" in rendered_prompt:
            return "Enter the dimension as a single number."
        return "Enter the value as a single number."
    return starter_prompt


def polish_unit_five_starter_prompt(problem: dict, starter_prompt: str, *, unit_id: str) -> str:
    if unit_id != "chapter_05":
        return starter_prompt
    if starter_prompt.strip().lower() != "enter your answer below.":
        return starter_prompt

    answer_mode = detect_answer_mode(problem)
    if answer_mode == "multiple_choice":
        return "Choose the correct option."
    if answer_mode == "vector":
        return "Enter the vector in the answer grid."
    if answer_mode == "matrix":
        return "Enter the matrix in the answer grid."
    if problem.get("checker") == "scalar_exact":
        return "Enter the value as a single number."
    return starter_prompt


def polish_unit_six_starter_prompt(problem: dict, starter_prompt: str, *, unit_id: str) -> str:
    if unit_id != "chapter_06":
        return starter_prompt
    if starter_prompt.strip().lower() != "enter your answer below.":
        return starter_prompt

    answer_mode = detect_answer_mode(problem)
    if answer_mode == "multiple_choice":
        return "Choose the correct option."
    if answer_mode == "matrix":
        return "Enter the matrix in the answer grid."
    if problem.get("checker") == "scalar_exact":
        rendered_prompt = _plainify_latex_text(
            str(problem.get("question") or problem.get("problem_statement") or "")
        ).lower()
        if "determinant" in rendered_prompt:
            return "Enter the determinant as a single number."
        return "Enter the value as a single number."
    return starter_prompt


def polish_unit_seven_problem_statement(statement: str, *, unit_id: str, raw_problem_id: str) -> str:
    if unit_id != "chapter_07":
        return statement

    overrides = {
        "skill1_13": (
            "A transformation uniformly scales all vectors in "
            "$$\\mathbb{R}^3$$ by a factor of 7. What is the eigenvalue for any non-zero vector in this space?"
        ),
        "skill7_17": (
            "A $$3 \\times 3$$ matrix has exactly two distinct eigenvalues. "
            "One has an algebraic multiplicity of 2 and a geometric multiplicity of 1. "
            "The matrix is not diagonalizable. What is the geometric multiplicity of the other eigenvalue?"
        ),
    }
    override = overrides.get(raw_problem_id)
    if override:
        return override
    return statement.replace("ANY non-zero vector", "any non-zero vector")


def polish_unit_seven_starter_prompt(problem: dict, starter_prompt: str, *, unit_id: str) -> str:
    if unit_id != "chapter_07":
        return starter_prompt
    if starter_prompt.strip().lower() != "enter your answer below.":
        return starter_prompt

    answer_mode = detect_answer_mode(problem)
    if answer_mode == "multiple_choice":
        return "Choose the correct option."
    if answer_mode == "vector":
        return "Enter the vector in the answer grid."
    if answer_mode == "matrix":
        return "Enter the matrix in the answer grid."
    if problem.get("checker") == "scalar_exact":
        return "Enter the value as a single number."
    return starter_prompt


def _unit_one_text_exact_overrides() -> dict[str, dict[str, Any]]:
    return {
        "skill1_03": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {
                "accepted": [
                    "x=3-t; y=t",
                    "x=t; y=3-t",
                    "x=3-y",
                    "y=3-x",
                    "infinitely many solutions with x+y=3",
                ]
            },
            "starter_prompt": "Type a valid solution family, for example `x=3-t; y=t`.",
        },
        "skill1_10": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {
                "accepted": [
                    "x=t; y=2t+3",
                    "y=2x+3",
                    "x=(y-3)/2",
                    "x=y/2-3/2",
                    "infinitely many solutions with 4x-2y=-6",
                ]
            },
            "starter_prompt": "Type a valid solution family, for example `x=t; y=2t+3`.",
        },
        "skill1_18": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {
                "accepted": [
                    "x=(t+7)/3; y=t",
                    "y=3x-7",
                    "x=(y+7)/3",
                    "x=y/3+7/3",
                    "infinitely many solutions with 3x-y=7",
                ]
            },
            "starter_prompt": "Type a valid solution family, for example `x=(t+7)/3; y=t`.",
        },
        "skill3_04": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {"accepted": ["x=2; y=-3", "x=2,y=-3", "x=2 and y=-3"]},
            "starter_prompt": "Type the system in a compact form such as `x=2; y=-3`.",
        },
        "skill8_14": {
            "checker": "scalar_exact",
            "input_type": "scalar",
            "answer_key": {"value": "5"},
            "computable_solution": 5,
            "answer": "5",
            "starter_prompt": "Enter the scalar value of `c`.",
        },
        "skill9_03": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {
                "accepted": [
                    "x[1,2]+y[-1,5]",
                    "x(1,2)+y(-1,5)",
                    "[x-y,2x+5y]",
                ]
            },
            "starter_prompt": "Type the column combination, for example `x[1,2] + y[-1,5]`.",
        },
        "skill10_03": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {
                "accepted": [
                    "x_1-2x_2=4; 3x_1+x_2=5",
                    "x_1-2x_2=4, 3x_1+x_2=5",
                ]
            },
            "starter_prompt": "Type the system like `x_1-2x_2=4; 3x_1+x_2=5`.",
        },
        "skill10_08": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {"accepted": ["2x=4; 3y=9", "2x=4, 3y=9"]},
            "starter_prompt": "Type the system like `2x=4; 3y=9`.",
        },
        "skill10_10": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {"accepted": ["x=a; y=b", "x=a, y=b"]},
            "starter_prompt": "Type the system like `x=a; y=b`.",
        },
        "skill10_13": {
            "checker": "text_exact",
            "input_type": "text",
            "answer_key": {"accepted": ["x+2y=5; 3x+4y=6", "x+2y=5, 3x+4y=6"]},
            "starter_prompt": "Type the system like `x+2y=5; 3x+4y=6`.",
        },
    }


def _normalized_unit_one_matrix_rows(rows: Any) -> list[list[str]]:
    if not isinstance(rows, list):
        return []
    normalized: list[list[str]] = []
    for row in rows:
        if not isinstance(row, list):
            continue
        cleaned_row: list[str] = []
        for cell in row:
            token = polish_problem_text(str(cell)).strip()
            if not token or token == "|":
                continue
            cleaned_row.append(token)
        if cleaned_row:
            normalized.append(cleaned_row)
    return normalized


def _coerce_unit_one_solution_token(token: Any) -> Any:
    if isinstance(token, (int, float, Fraction)):
        return token
    cleaned = polish_problem_text(str(token)).strip()
    numeric = parse_number(cleaned)
    return numeric if numeric is not None else cleaned


def _unit_one_matrix_solution_from_rows(rows: list[list[str]]) -> list[list[Any]]:
    return [[_coerce_unit_one_solution_token(cell) for cell in row] for row in rows]


def _matrix_dimensions_from_rows(rows: list[list[Any]]) -> tuple[int, int]:
    if not rows:
        return 0, 0
    return len(rows), len(rows[0]) if rows[0] else 0


def _input_type_dimensions(input_type: str) -> tuple[int, int]:
    matrix_match = re.match(r"^matrix_(\d+)x(\d+)$", input_type)
    if matrix_match:
        return int(matrix_match.group(1)), int(matrix_match.group(2))
    vector_match = re.match(r"^vector_(\d+)$", input_type)
    if vector_match:
        return int(vector_match.group(1)), 1
    return 0, 0


def apply_unit_one_problem_corrections(prepared: dict, raw_problem_id: str) -> dict:
    if prepared.get("unit_id") != "chapter_01":
        return prepared

    overrides = _unit_one_text_exact_overrides().get(raw_problem_id)
    if overrides:
        prepared.update({key: value for key, value in overrides.items() if key != "answer_key"})
        if "answer_key" in overrides:
            prepared["answer_key"] = dict(overrides["answer_key"])

    if prepared.get("checker") == "matrix_exact":
        answer_key = prepared.get("answer_key")
        if isinstance(answer_key, dict):
            rows = _normalized_unit_one_matrix_rows(answer_key.get("rows"))
            if rows:
                answer_key_copy = dict(answer_key)
                answer_key_copy["rows"] = rows
                prepared["answer_key"] = answer_key_copy

                expected_dims = _matrix_dimensions_from_rows(rows)
                current_input_type = str(prepared.get("input_type", ""))
                current_dims = _input_type_dimensions(current_input_type)
                desired_input_type = (
                    f"vector_{expected_dims[0]}"
                    if expected_dims[1] == 1
                    else f"matrix_{expected_dims[0]}x{expected_dims[1]}"
                )
                if current_dims != expected_dims or current_input_type != desired_input_type:
                    prepared["input_type"] = desired_input_type

                solution = prepared.get("computable_solution")
                if not isinstance(solution, list):
                    prepared["computable_solution"] = _unit_one_matrix_solution_from_rows(rows)
                else:
                    solution_dims = _matrix_dimensions_from_rows(
                        [row for row in solution if isinstance(row, list)]
                    )
                    if solution_dims != expected_dims:
                        prepared["computable_solution"] = _unit_one_matrix_solution_from_rows(rows)

    return prepared


def extract_pdf_pages(file_bytes: bytes, filename: str, source_kind: str) -> list[dict]:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        normalized = normalize_text(text)
        if normalized:
            pages.append(
                {
                    "text": normalized,
                    "source_name": filename,
                    "source_kind": source_kind,
                    "page_label": f"page {idx}",
                }
            )
    return pages


def extract_text_file(file_bytes: bytes, filename: str, source_kind: str) -> list[dict]:
    decoded = file_bytes.decode("utf-8", errors="ignore")
    normalized = normalize_text(decoded)
    if not normalized:
        return []
    return [
        {
            "text": normalized,
            "source_name": filename,
            "source_kind": source_kind,
            "page_label": "full text",
        }
    ]


def sliding_slices(text: str, chunk_size: int, overlap: int) -> list[str]:
    slices = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        slices.append(text[start : start + chunk_size].strip())
        start += step
    return [slice_text for slice_text in slices if slice_text]


def build_chunk(record: dict, chunk_text: str) -> DocumentChunk:
    fingerprint = hashlib.sha256(
        f'{record["source_name"]}:{record["page_label"]}:{chunk_text}'.encode("utf-8")
    ).hexdigest()
    return DocumentChunk(
        chunk_id=fingerprint,
        text=chunk_text,
        source_name=record["source_name"],
        source_kind=record["source_kind"],
        page_label=record["page_label"],
    )


def chunk_records(records: list[dict]) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for record in records:
        paragraphs = [p.strip() for p in record["text"].split("\n\n") if p.strip()]
        buffer = ""

        for paragraph in paragraphs:
            candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
            if len(candidate) <= CHUNK_SIZE:
                buffer = candidate
                continue

            if buffer:
                chunks.append(build_chunk(record, buffer))

            if len(paragraph) <= CHUNK_SIZE:
                buffer = paragraph
                continue

            slices = sliding_slices(paragraph, CHUNK_SIZE, CHUNK_OVERLAP)
            for slice_text in slices[:-1]:
                chunks.append(build_chunk(record, slice_text))
            buffer = slices[-1]

        if buffer:
            chunks.append(build_chunk(record, buffer))

    return chunks


def add_chunks(collection, client, chunks: list[DocumentChunk], embedding_model: str) -> None:
    if not chunks:
        return

    payload = collection.get(ids=[chunk.chunk_id for chunk in chunks], include=[])
    existing_ids = set(payload.get("ids", []))
    new_chunks = [chunk for chunk in chunks if chunk.chunk_id not in existing_ids]
    if not new_chunks:
        return

    if not new_chunks:
        return
    embeddings = [[0.0] * EMBEDDING_DIMENSIONS for _ in new_chunks]
    collection.add(
        ids=[chunk.chunk_id for chunk in new_chunks],
        documents=[chunk.text for chunk in new_chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "source_name": chunk.source_name,
                "source_kind": chunk.source_kind,
                "page_label": chunk.page_label,
            }
            for chunk in new_chunks
        ],
    )


def ingest_files(client, uploaded_files: list, source_kind: str, embedding_model: str) -> dict:
    collection = get_collection()
    all_chunks: list[DocumentChunk] = []
    ingested_sources: list[str] = []

    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.getvalue()
        suffix = uploaded_file.name.lower().rsplit(".", maxsplit=1)[-1]

        if suffix == "pdf":
            records = extract_pdf_pages(file_bytes, uploaded_file.name, source_kind)
        else:
            records = extract_text_file(file_bytes, uploaded_file.name, source_kind)

        chunks = chunk_records(records)
        if not chunks:
            continue

        add_chunks(collection, client, chunks, embedding_model)
        all_chunks.extend(chunks)
        ingested_sources.append(uploaded_file.name)

    return {
        "sources": ingested_sources,
        "chunk_count": len(all_chunks),
        "document_count": len(ingested_sources),
    }


def corpus_excerpt(limit: int = 16) -> str:
    collection = get_collection()
    if collection.count() == 0:
        return ""

    payload = collection.get(limit=limit, include=["documents", "metadatas"])
    documents = payload.get("documents", [])
    metadatas = payload.get("metadatas", [])
    blocks = []

    for document, metadata in zip(documents, metadatas):
        label = f'{metadata.get("source_name", "unknown")} ({metadata.get("page_label", "n/a")})'
        blocks.append(f"[{label}]\n{document}")

    return "\n\n".join(blocks)


def collection_stats() -> dict:
    collection = get_collection()
    return {"chunk_count": collection.count()}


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


def build_local_hint(problem: dict, answer_mode: str, format_hint: str) -> dict[str, str]:
    concept_tags = problem.get("concept_tags", [])
    expected_skill = problem.get("expected_skill", "")
    cues = []
    if expected_skill:
        cues.append(expected_skill)
    cues.extend(concept_tags[:2])

    if answer_mode == "matrix":
        hint = f"Focus on the matrix structure first. {format_hint}"
    elif answer_mode == "vector":
        hint = f"Check the number of entries and their order. {format_hint}"
    elif answer_mode == "variables":
        hint = f"Solve for each requested variable, then enter the assignments clearly. {format_hint}"
    elif answer_mode == "set_or_span":
        hint = "List the required vectors or values in a consistent bracketed format."
    else:
        hint = "Check the operation carefully and make sure your final form matches the requested answer format."

    if cues:
        hint += " Key skill: " + ", ".join(cues) + "."

    return {"hint": hint, "render_latex": ""}


def hint_answer_text(problem: dict) -> str:
    checker = str(problem.get("checker", ""))
    answer_key = problem.get("answer_key", {})

    if checker == "variable_assignment":
        variables = answer_key.get("variables", {})
        if isinstance(variables, dict) and variables:
            return ", ".join(f"{name}={value}" for name, value in variables.items())
    if checker == "scalar_exact":
        value = answer_key.get("value", problem.get("computable_solution", ""))
        return str(value)
    if checker in {"free_text", "text_exact", "boolean_keyword"}:
        accepted = answer_key.get("accepted", [])
        if accepted:
            return _plainify_latex_text(str(accepted[0])).strip()
    if checker == "line_parameters":
        return f"m={answer_key.get('m', '')}, b={answer_key.get('b', '')}"
    if checker == "pair_values":
        labels = answer_key.get("labels", ["x", "y"])
        first = answer_key.get("first", "")
        second = answer_key.get("second", "")
        return f"{labels[0]}={first}, {labels[1]}={second}"
    if checker == "scalar_set":
        values = answer_key.get("values", [])
        if values:
            return "[" + ", ".join(str(value) for value in values) + "]"
    if checker in {"vector_exact", "matrix_exact"}:
        rows = answer_key.get("rows")
        if isinstance(rows, list) and rows:
            normalized_rows = _normalized_unit_one_matrix_rows(rows)
            if normalized_rows:
                if len(normalized_rows[0]) == 1:
                    return "[" + ", ".join(row[0] for row in normalized_rows) + "]"
                return "[" + "; ".join(", ".join(row) for row in normalized_rows) + "]"
        values = answer_key.get("values")
        if isinstance(values, list) and values:
            flattened = values
            if all(isinstance(value, list) and len(value) == 1 for value in values):
                flattened = [value[0] for value in values]
            return "[" + ", ".join(str(value) for value in flattened) + "]"

    solution = problem.get("computable_solution")
    flattened = flatten_vector_solution(solution)
    if flattened is not None:
        return "[" + ", ".join(str(value) for value in flattened) + "]"
    if isinstance(solution, list) and solution and all(isinstance(row, list) for row in solution):
        return "[" + "; ".join(", ".join(str(value) for value in row) for row in solution) + "]"
    if solution not in (None, ""):
        return str(solution)
    return "the completed answer"


def build_unit_one_hint_steps(problem: dict) -> list[str]:
    if problem.get("unit_id") != "chapter_01":
        return []

    skill_id = str(problem.get("source_skill_id", ""))
    final_answer = hint_answer_text(problem)
    final_action = (
        f"Choose `{final_answer}`."
        if detect_answer_mode(problem) == "multiple_choice"
        else f"Enter `{final_answer}`."
    )

    steps_by_skill = {
        "chapter_01_skill_01": [
            "Write the system one equation under the other and look for the fastest elimination or substitution move.",
            "Eliminate one variable. If one equation is a multiple of the other, compare the constants to decide between no solution and infinitely many solutions.",
            "Solve for the remaining variable, then back-substitute. If a free variable remains, name it with a parameter such as `t`.",
            final_action,
        ],
        "chapter_01_skill_02": [
            "Translate each equation into its geometric object: a line in 2D or a plane in 3D.",
            "Compare the coefficients to decide whether the objects intersect once, never meet, or overlap completely.",
            "If the question asks for an actual point or line, solve the reduced system after you classify the geometry.",
            final_action,
        ],
        "chapter_01_skill_03": [
            "Decide whether the prompt is asking for a matrix-vector product, a dot product, a norm, or a vector equation.",
            "If a matrix-vector product appears, treat it as a linear combination of the matrix columns using the vector entries as weights.",
            "If the prompt asks about orthogonality or length, use the dot product and norm formulas carefully before simplifying.",
            final_action,
        ],
        "chapter_01_skill_04": [
            "Compare the rank of the coefficient matrix with the rank of the augmented matrix before deciding anything about solutions.",
            "If the ranks are different, the system is inconsistent. If the ranks match, the system is consistent.",
            "Once consistency is settled, compare the common rank with the number of variables to decide between a unique solution and infinitely many solutions.",
            final_action,
        ],
        "chapter_01_skill_05": [
            "Ask whether the set spans a space, stays free of redundancy, or satisfies both conditions at once.",
            "A scalar multiple, a zero vector, or too many vectors for the ambient dimension all force linear dependence.",
            "To test span or basis questions, check whether a target vector can be written as a combination of the given vectors and remove any redundant vectors.",
            final_action,
        ],
        "chapter_01_skill_06": [
            "Read the pivots and free columns from the rref matrix before solving anything.",
            "Turn each nonzero row into an equation and solve the pivot variables in terms of any free variables.",
            "If the matrix is inconsistent, notice the impossible row; otherwise describe the full solution set clearly.",
            final_action,
        ],
        "chapter_01_skill_07": [
            "Compare the rank of the coefficient matrix with the rank of the augmented matrix.",
            "If the ranks are different, the system is inconsistent. If the ranks match, compare that rank with the number of variables.",
            "Equal rank and variable count means a unique solution; equal rank but smaller than the variable count means infinitely many solutions.",
            final_action,
        ],
        "chapter_01_skill_08": [
            "Line up corresponding entries before doing any arithmetic.",
            "For matrix addition, add matching entries. For scalar multiplication, multiply every entry by the scalar.",
            "If a scalar like `c` is unknown, compare any matching entry from both sides and solve that small equation first.",
            final_action,
        ],
        "chapter_01_skill_09": [
            "Match the shape first so you know whether the result should be a vector, a row matrix, or a linear combination statement.",
            "For a matrix-vector product, compute each output entry as a row-by-column dot product.",
            "If the prompt asks for a column-combination view, use the input scalars as weights on the matrix columns.",
            final_action,
        ],
        "chapter_01_skill_10": [
            "Identify the coefficient matrix, the variable vector, and the constants on the right-hand side.",
            "Translate one row at a time so each row becomes one equation in the system or one piece of the matrix form.",
            "Keep the variable order consistent as you convert between system, vector, and matrix notation.",
            final_action,
        ],
    }
    return list(steps_by_skill.get(skill_id, [final_action]))


def build_unit_two_hint_steps(problem: dict) -> list[str]:
    if problem.get("unit_id") != "chapter_02":
        return []

    skill_id = str(problem.get("source_skill_id", ""))
    final_answer = hint_answer_text(problem)
    final_action = (
        f"Choose `{final_answer}`."
        if detect_answer_mode(problem) == "multiple_choice"
        else f"Enter `{final_answer}`."
    )

    steps_by_skill = {
        "chapter_02_skill_01": [
            "Check whether the problem is asking for entrywise arithmetic, a matrix product, a transpose, or an algebraic property.",
            "For matrix products, match inner dimensions first and then use row-by-column dot products for each entry.",
            "For transpose or algebraic identities, keep track of row-column swaps and remember that matrix multiplication does not usually commute.",
            final_action,
        ],
        "chapter_02_skill_02": [
            "Decide whether the problem is asking for a direct 2 x 2 inverse formula, an invertibility condition, or an inverse property such as reversing product order.",
            "For a 2 x 2 inverse, compute the determinant first and stop immediately if it is zero.",
            "For Gauss-Jordan or inverse-property questions, track the row operations or algebraic order carefully because inverses and transposes interact in specific ways.",
            final_action,
        ],
        "chapter_02_skill_03": [
            "Decide whether the question is asking about the kernel, the image, or a basis for one of those spaces.",
            "The kernel comes from solving $$A\\vec{x} = \\vec{0}$$, while the image is the span of the pivot columns from the original matrix.",
            "When a reduced row-echelon form is given, use it to find pivots and free variables, but pull image-basis vectors from the original matrix, not the rref.",
            final_action,
        ],
        "chapter_02_skill_04": [
            "Start with the rank-nullity equation: $$\\text{rank}(A) + \\dim(\\ker(A)) = n$$, where $$n$$ is the number of columns or the dimension of the domain.",
            "Translate words like image, rank, free variables, and kernel dimension into the matching quantity in that equation.",
            "If the problem gives a maximum possible rank or says the image spans the whole codomain, use that information before solving for the missing dimension.",
            final_action,
        ],
        "chapter_02_skill_05": [
            "Start by checking whether the subset contains the zero vector and whether the condition being imposed is linear or nonlinear.",
            "For dimension questions, count the truly independent parameters or basis vectors rather than the total amount of notation in the object.",
            "For coordinate vectors, match each coefficient to the ordered basis exactly and keep the basis order fixed from start to finish.",
            final_action,
        ],
        "chapter_02_skill_06": [
            "Write a matrix for each transformation in the composition.",
            "Remember the order: the transformation applied first goes on the right, and the later one goes on the left.",
            "Multiply the matrices in that order to get the single composite matrix.",
            final_action,
        ],
        "chapter_02_skill_07": [
            "Simplify the expression structure first using parentheses, powers, and the identity matrix.",
            "Apply the distributive or associative rule that matches the prompt, then combine like matrices when possible.",
            "Once the algebra is simplified, finish the remaining matrix multiplication or addition carefully entry-by-entry.",
            final_action,
        ],
        "chapter_02_skill_08": [
            "Decide whether the matrix has full rank.",
            "For a 2 x 2 matrix, a nonzero determinant means invertible; a zero determinant means not invertible.",
            "For larger matrices, look for dependent rows or columns, repeated structure, or a row-reduction argument showing a missing pivot.",
            final_action,
        ],
        "chapter_02_skill_09": [
            "Start with the augmented matrix $$[A\\mid I]$$.",
            "Use row operations until the left block becomes the identity matrix.",
            "When the left block is $$I$$, the right block is $$A^{-1}$$. If you cannot create a pivot in every column, the matrix is not invertible.",
            final_action,
        ],
    }
    return list(steps_by_skill.get(skill_id, [final_action]))


def build_unit_three_hint_steps(problem: dict) -> list[str]:
    if problem.get("unit_id") != "chapter_03":
        return []

    skill_id = str(problem.get("source_skill_id", ""))
    final_answer = hint_answer_text(problem)
    final_action = (
        f"Choose `{final_answer}`."
        if detect_answer_mode(problem) == "multiple_choice"
        else f"Enter `{final_answer}`."
    )

    steps_by_skill = {
        "chapter_03_skill_01": [
            "First decide what the problem is asking about: linearity, evaluating a transformation, a composition, the image, or the kernel.",
            "To test linearity, check addition and scalar multiplication. To evaluate a linear map, rewrite the input using basis vectors or substitute directly into the rule.",
            "For a composition, work from the inside out. For a kernel, solve $T(\\vec{x}) = \\vec{0}$. For an image question, describe all possible outputs or the span of the output vectors.",
            final_action,
        ],
        "chapter_03_skill_02": [
            "Decide whether you are converting a vector into coordinates, converting coordinates back to standard form, or switching between two bases.",
            "To find a coordinate vector, solve $c_1\\vec{b}_1 + c_2\\vec{b}_2 + \\cdots = \\vec{x}$. To go back to standard coordinates, multiply the basis matrix or change-of-coordinates matrix by the coordinate vector.",
            "For a transition matrix, track the direction carefully: its columns or its inverse depend on which basis you start in and which basis you end in.",
            final_action,
        ],
        "chapter_03_skill_03": [
            "Decide whether the problem is asking you to compute an inner product, a norm, an orthogonality condition, or a general theorem about inner product spaces.",
            "For a norm, use $\\|\\vec{v}\\| = \\sqrt{\\langle \\vec{v}, \\vec{v} \\rangle}$. For orthogonality, set the inner product equal to zero. For inequalities, compare against the theorem's bound.",
            "For definition questions, match the exact condition: orthonormal means pairwise orthogonal and each vector has norm $1$, and the inner-product axioms are symmetry, additivity, homogeneity, and positivity.",
            final_action,
        ],
        "chapter_03_skill_04": [
            "Decide whether the problem is asking for a definition, a dimension, a fundamental-subspace relationship, or a direct orthogonality check.",
            "For $W^{\\perp}$, require the dot product with every vector in $W$ to be zero. For dimensions, use $\\dim(W) + \\dim(W^{\\perp}) = n$ inside the parent space.",
            "For matrix questions, remember: row space is orthogonal to the null space, and column space is orthogonal to the null space of $A^T$.",
            final_action,
        ],
        "chapter_03_skill_05": [
            "Decide whether the problem is asking about the geometry of least squares, the normal equations, the residual, or the design matrix.",
            "Least squares minimizes the length of the error vector from the target to the column space. The normal equations come from multiplying by the transpose on the left.",
            "The residual is orthogonal to the column space, and a unique least-squares solution requires the columns of the design matrix to be linearly independent.",
            final_action,
        ],
        "chapter_03_skill_06": [
            "Rewrite the subspace using free parameters or an independent spanning set.",
            "Remove duplicate directions, scalar multiples, or redundant vectors before counting.",
            "The dimension is the number of independent parameters or independent spanning vectors.",
            final_action,
        ],
        "chapter_03_skill_07": [
            "Use the Rank-Nullity Theorem: `dim(domain) = rank + nullity`.",
            "The domain dimension is the number of columns of the matrix, or the dimension of the input space for a transformation.",
            "Plug in the known quantity and solve for the missing one.",
            final_action,
        ],
        "chapter_03_skill_08": [
            "Write the target vector as a linear combination of the basis vectors: $\\vec{x} = c_1\\vec{b}_1 + c_2\\vec{b}_2 + \\cdots$.",
            "Match coordinates and solve for the coefficients $c_1, c_2, \\ldots$.",
            "Those coefficients become the entries of the coordinate vector with respect to the basis.",
            final_action,
        ],
        "chapter_03_skill_09": [
            "Apply the transformation to each basis vector: compute $T(\\vec{b}_1), T(\\vec{b}_2)$, and so on.",
            "Rewrite each transformed vector as a linear combination of the basis vectors.",
            "Use those coordinate vectors as the columns of the matrix of $T$ in that basis.",
            final_action,
        ],
    }
    return list(steps_by_skill.get(skill_id, [final_action]))


def build_unit_four_hint_steps(problem: dict) -> list[str]:
    if problem.get("unit_id") != "chapter_04":
        return []

    skill_id = str(problem.get("source_skill_id", ""))
    final_answer = hint_answer_text(problem)
    final_action = (
        f"Choose `{final_answer}`."
        if detect_answer_mode(problem) == "multiple_choice"
        else f"Enter `{final_answer}`."
    )

    steps_by_skill = {
        "chapter_04_skill_01": [
            "Identify whether the question is asking for a standard matrix, a matrix relative to bases, or the geometry represented by a matrix.",
            "For a matrix representation, apply the transformation to each domain basis vector and use the resulting coordinate vectors as the columns.",
            "For a geometric interpretation, read the columns to see where the standard basis vectors move, then match that motion to the correct description.",
            final_action,
        ],
        "chapter_04_skill_02": [
            "Decide whether the fastest path is a determinant property, a row-operation rule, a triangular-matrix shortcut, or a Laplace expansion.",
            "Track determinant changes carefully: row swaps flip the sign, scaling one row scales the determinant, and adding a multiple of one row to another leaves it unchanged.",
            "For triangular matrices, multiply the diagonal entries; for products, transpose, and inverses, use the standard determinant identities instead of recomputing from scratch.",
            final_action,
        ],
        "chapter_04_skill_03": [
            "Decide whether the problem is using a special matrix type, a determinant identity, or an invertibility consequence.",
            "For orthogonal, skew-symmetric, idempotent, and similar matrices, translate the defining equation into an equation involving determinants.",
            "For products, transpose, inverse, and similarity expressions, apply determinant rules first and simplify before doing any arithmetic.",
            final_action,
        ],
        "chapter_04_skill_04": [
            "Decide whether the problem is asking for an eigenvalue, an eigenspace, or a consequence of the eigenvalue rules.",
            "Use the core relationships first: eigenvectors satisfy `Av = \\lambda v`, triangular matrices have diagonal eigenvalues, and trace/determinant give the sum and product of eigenvalues.",
            "For eigenspaces, rewrite the problem as `(A - \\lambda I)v = 0` and think in terms of the null space of `A - \\lambda I`.",
            final_action,
        ],
        "chapter_04_skill_05": [
            "Decide whether the question is about a similarity invariant, a diagonalization condition, or the spectral theorem for symmetric matrices.",
            "Similarity preserves determinant, trace, and eigenvalues, while diagonalization uses a basis of linearly independent eigenvectors collected in the columns of `P`.",
            "For powers of diagonalizable matrices, let the middle diagonal matrix absorb the power and keep the outer change-of-basis matrices in place.",
            final_action,
        ],
        "chapter_04_skill_06": [
            "Apply the transformation to each basis vector in the domain basis.",
            "Rewrite each output in coordinates relative to the codomain basis.",
            "Place those coordinate vectors as the columns of the matrix of the transformation.",
            final_action,
        ],
        "chapter_04_skill_07": [
            "The columns of `S_{B->E}` are the basis vectors of `B` written in the standard basis `E`.",
            "To reverse direction, invert the change-of-basis matrix. To relate transformation matrices, use similarity such as `B = S^{-1}AS` or `A = SBS^{-1}`.",
            "Similar matrices keep the same trace and determinant.",
            final_action,
        ],
    }
    return list(steps_by_skill.get(skill_id, [final_action]))


def build_unit_five_hint_steps(problem: dict) -> list[str]:
    if problem.get("unit_id") != "chapter_05":
        return []

    skill_id = str(problem.get("source_skill_id", ""))
    final_answer = hint_answer_text(problem)
    final_action = (
        f"Choose `{final_answer}`."
        if detect_answer_mode(problem) == "multiple_choice"
        else f"Enter `{final_answer}`."
    )

    steps_by_skill = {
        "chapter_05_skill_01": [
            "Compute the dot product first: orthogonal vectors have dot product 0.",
            "Then check the length of each vector. An orthonormal set must be orthogonal and every vector must have norm 1.",
            "If the dot product is not 0, the answer is `Neither`. If the dot product is 0 but some norm is not 1, the answer is `Orthogonal`.",
            final_action,
        ],
        "chapter_05_skill_02": [
            "For a line spanned by `v`, use `proj_v(x) = (<x, v> / <v, v>) v`.",
            "For an orthogonal basis of a subspace, project onto each basis vector separately and add the results.",
            "Keep the final answer in vector form with the same dimension as the original vector.",
            final_action,
        ],
        "chapter_05_skill_03": [
            "Start with `u_1 = v_1 / ||v_1||` after normalizing the first nonzero vector.",
            "For each later vector, subtract its projections onto the earlier orthonormal vectors before normalizing.",
            "Place the orthonormal vectors as the columns of the final basis matrix.",
            final_action,
        ],
        "chapter_05_skill_04": [
            "In a QR factorization, the columns of `Q` are orthonormal and span the columns of `A`.",
            "Once you know `Q`, compute `R = Q^T A`, or use `r_ij = q_i · a_j` with zeros below the diagonal.",
            "The final matrix `R` should be upper triangular with the same number of columns as `A`.",
            final_action,
        ],
        "chapter_05_skill_05": [
            "An orthogonal matrix satisfies `A^T A = I`, so its columns form an orthonormal set.",
            "Orthogonal transformations preserve lengths and angles; reflections and rotations are standard examples.",
            "If a condition breaks orthonormality or `A^T A != I`, the answer is `No`.",
            final_action,
        ],
        "chapter_05_skill_06": [
            "Transpose swaps rows and columns, so the `(i, j)` entry of `A` becomes the `(j, i)` entry of `A^T`.",
            "Use the standard rules: `(A + B)^T = A^T + B^T`, `(AB)^T = B^T A^T`, and `(A^T)^T = A`.",
            "For symmetry questions, compare `A` with `A^T`; for skew-symmetry, compare `A^T` with `-A`.",
            final_action,
        ],
        "chapter_05_skill_07": [
            "The normal equations come from multiplying `A x = b` on the left by `A^T`.",
            "Compute the matrix `A^T A` by dotting columns of `A`, and compute `A^T b` by dotting each column of `A` with `b`.",
            "Write the result in the exact matrix or vector shape requested by the problem.",
            final_action,
        ],
        "chapter_05_skill_08": [
            "Least-squares solutions satisfy the normal equations `A^T A x^* = A^T b`.",
            "If `A^T A` and `A^T b` are already given, solve that smaller system directly.",
            "Return the least-squares solution as a scalar or vector with the same number of entries as the unknown coefficients.",
            final_action,
        ],
        "chapter_05_skill_09": [
            "Translate the model into a design matrix: for `y = c_0 + c_1 x`, each row is `[1, x_i]`; for `y = c_1 x`, each row is `[x_i]`.",
            "Use the normal equations `X^T X c = X^T y` to solve for the coefficient vector `c`.",
            "If the problem asks for the fitted line, read the solved coefficients back into the model form.",
            final_action,
        ],
        "chapter_05_skill_10": [
            "Use the inner product definition given in the problem, not the standard dot product unless the problem says so.",
            "For norms, remember `||v||^2 = <v, v>`. For matrix inner products, compute `tr(A^T B)` carefully.",
            "Simplify the integral, trace, or evaluation formula all the way to a single scalar before answering.",
            final_action,
        ],
        "chapter_05_skill_11": [
            "A Fourier coefficient along a basis vector `u` is `<f, u> / <u, u>`, and it simplifies to `<f, u>` when `u` is orthonormal.",
            "For an orthogonal projection onto a span, compute each coefficient first and then rebuild the projected vector or matrix.",
            "Keep track of whether the problem wants just one coefficient or the full projection.",
            final_action,
        ],
    }
    return list(steps_by_skill.get(skill_id, [final_action]))


def build_unit_six_hint_steps(problem: dict) -> list[str]:
    if problem.get("unit_id") != "chapter_06":
        return []

    skill_id = str(problem.get("source_skill_id", ""))
    final_answer = hint_answer_text(problem)
    final_action = (
        f"Choose `{final_answer}`."
        if detect_answer_mode(problem) == "multiple_choice"
        else f"Enter `{final_answer}`."
    )

    steps_by_skill = {
        "chapter_06_skill_01": [
            "For a 2 x 2 matrix, use `ad - bc`.",
            "For a 3 x 3 matrix, expand along a convenient row or column, or use triangular structure when possible.",
            "Watch the alternating signs in cofactor expansion: `+ - +` across the first row.",
            final_action,
        ],
        "chapter_06_skill_02": [
            "The absolute value of the determinant gives area or volume scaling.",
            "A positive determinant preserves orientation, while a negative determinant reverses orientation.",
            "For triangles, remember the area is half the corresponding parallelogram area.",
            final_action,
        ],
        "chapter_06_skill_03": [
            "Use determinant rules instead of recomputing from scratch whenever possible.",
            "Key facts: `det(AB) = det(A)det(B)`, `det(A^T) = det(A)`, and `det(A^{-1}) = 1/det(A)` when `A` is invertible.",
            "For powers, `det(A^k) = det(A)^k`, and scalar factors in an `n x n` matrix contribute `c^n`.",
            final_action,
        ],
        "chapter_06_skill_04": [
            "Use row operations to reduce the matrix to triangular form when that is faster than direct expansion.",
            "Track determinant changes: row swaps flip the sign, scaling a row scales the determinant, and row replacement leaves it unchanged.",
            "Once the matrix is triangular, multiply the diagonal entries and then undo any sign or scaling adjustments.",
            final_action,
        ],
        "chapter_06_skill_05": [
            "For Cramer's rule, the main denominator is the determinant `D` of the coefficient matrix.",
            "Replace the relevant column with the constants vector to form `D_x`, `D_y`, or `D_z`, then divide by `D`.",
            "If the coefficient matrix is the identity or diagonal, use that structure to compute the answer quickly.",
            final_action,
        ],
        "chapter_06_skill_06": [
            "A cofactor is `C_ij = (-1)^(i+j)` times the determinant of the minor obtained by deleting row `i` and column `j`.",
            "The adjugate matrix is the transpose of the cofactor matrix.",
            "If the problem asks for an inverse, use `A^{-1} = (1/det(A)) adj(A)` once the determinant is nonzero.",
            final_action,
        ],
    }
    return list(steps_by_skill.get(skill_id, [final_action]))


def build_unit_seven_hint_steps(problem: dict) -> list[str]:
    if problem.get("unit_id") != "chapter_07":
        return []

    skill_id = str(problem.get("source_skill_id", ""))
    final_answer = hint_answer_text(problem)
    final_action = (
        f"Choose `{final_answer}`."
        if detect_answer_mode(problem) == "multiple_choice"
        else f"Enter `{final_answer}`."
    )

    steps_by_skill = {
        "chapter_07_skill_01": [
            "Check whether the vector keeps its direction under the transformation and is only scaled.",
            "If `A v = lambda v`, compare corresponding entries to read off the eigenvalue `lambda`.",
            "For projections, reflections, and uniform scalings, use the geometric effect directly instead of solving a full system.",
            final_action,
        ],
        "chapter_07_skill_02": [
            "Write the state in eigenbasis form: `x_t = c_1 lambda_1^t v_1 + c_2 lambda_2^t v_2 + ...`.",
            "Apply the power to each eigenvalue separately and then combine the scaled eigenvectors.",
            "For long-term behavior, the terms with `|lambda| < 1` decay and the dominant surviving term controls the limit.",
            final_action,
        ],
        "chapter_07_skill_03": [
            "The characteristic polynomial is `det(A - lambda I)`.",
            "For a 2 x 2 matrix, the coefficient of `lambda` is tied to the trace and the constant term is tied to the determinant.",
            "Match the requested coefficient to the standard characteristic-polynomial pattern instead of expanding more than necessary.",
            final_action,
        ],
        "chapter_07_skill_04": [
            "Find the roots of the characteristic polynomial or read them directly if the matrix is diagonal or triangular.",
            "For 2 x 2 matrices, use trace and determinant or solve the quadratic when needed.",
            "If the problem asks for the largest or smallest eigenvalue, compare the roots after finding them.",
            final_action,
        ],
        "chapter_07_skill_05": [
            "For a 2 x 2 matrix, `lambda_1 + lambda_2 = tr(A)` and `lambda_1 lambda_2 = det(A)`.",
            "Use those two invariants to verify, compare, or reconstruct candidate eigenvalues.",
            "When the answer is requested as a vector, place the sum first and the product second.",
            final_action,
        ],
        "chapter_07_skill_06": [
            "Solve `(A - lambda I) v = 0` for the requested eigenvalue.",
            "Use the form the problem gives you, such as `[1, y]` or `[x, y, 1]`, to reduce the unknowns.",
            "Any nonzero scalar multiple is an eigenvector, so match the requested normalized form exactly.",
            final_action,
        ],
        "chapter_07_skill_07": [
            "The algebraic multiplicity is how many times the eigenvalue appears as a root of the characteristic polynomial.",
            "The geometric multiplicity is the dimension of the eigenspace, or nullity of `A - lambda I`.",
            "Remember that geometric multiplicity is at least 1 and at most algebraic multiplicity.",
            final_action,
        ],
        "chapter_07_skill_08": [
            "A matrix is diagonalizable when it has enough linearly independent eigenvectors to form a basis.",
            "Distinct eigenvalues automatically give independent eigenvectors, but repeated eigenvalues can fail to do so.",
            "Over the reals, a matrix with non-real eigenvalues is not diagonalizable by a real basis.",
            final_action,
        ],
        "chapter_07_skill_09": [
            "Compare eigenvalue magnitudes: the term with the largest absolute value dominates the long-term behavior.",
            "If every eigenvalue has magnitude less than 1, the system decays toward the origin.",
            "If a closed form is given, evaluate or take the limit component by component using the dominant term.",
            final_action,
        ],
        "chapter_07_skill_10": [
            "For a real 2 x 2 matrix with complex eigenvalues, solve the characteristic polynomial and write the roots as `a ± bi`.",
            "The real part comes from the trace, and the product comes from the determinant.",
            "If the problem asks for only the real part, imaginary part, or product, extract just that quantity from the roots.",
            final_action,
        ],
        "chapter_07_skill_11": [
            "A complex eigenvalue `a + bi` corresponds to rotation-scaling with scale factor `r = sqrt(a^2 + b^2)`.",
            "The rotation angle comes from `cos(theta) = a / r` and `sin(theta) = b / r`.",
            "Use the requested geometric quantity directly once you identify `a`, `b`, and `r`.",
            final_action,
        ],
        "chapter_07_skill_12": [
            "For discrete systems, stability depends on eigenvalue magnitudes relative to 1.",
            "If all magnitudes are less than 1, the origin is stable; if all are greater than 1, it is unstable.",
            "If some magnitudes are less than 1 and others are greater than 1, the origin is a saddle.",
            final_action,
        ],
        "chapter_07_skill_13": [
            "Real eigenvalues lead to nodal or saddle behavior, while complex eigenvalues lead to spirals or centers.",
            "Magnitude less than 1 means spiral in or nodal sink; magnitude greater than 1 means spiral out or nodal source.",
            "Magnitude exactly 1 with pure rotation gives a center or ellipses.",
            final_action,
        ],
    }
    return list(steps_by_skill.get(skill_id, [final_action]))


def authored_hint_steps(problem: dict) -> list[str]:
    hints = problem.get("hints", [])
    if not isinstance(hints, list):
        return []

    steps: list[str] = []
    for hint in hints:
        cleaned = normalize_text(_plainify_latex_text(str(hint)))
        if cleaned:
            steps.append(cleaned)
    return steps


def authored_hint_display_steps(problem: dict) -> list[str]:
    hints = problem.get("hints", [])
    if not isinstance(hints, list):
        return []

    steps: list[str] = []
    for hint in hints:
        cleaned = normalize_text(polish_problem_text(str(hint)))
        if cleaned:
            steps.append(cleaned)
    return steps


def reset_stepwise_hint_state() -> None:
    st.session_state["unit_one_hint_revealed_steps_by_problem_id"] = {}
    st.session_state["unit_one_hint_used_by_problem_id"] = {}
    st.session_state["unit_two_hint_revealed_steps_by_problem_id"] = {}
    st.session_state["unit_two_hint_used_by_problem_id"] = {}
    st.session_state["unit_three_hint_revealed_steps_by_problem_id"] = {}
    st.session_state["unit_three_hint_used_by_problem_id"] = {}
    st.session_state["unit_four_hint_revealed_steps_by_problem_id"] = {}
    st.session_state["unit_four_hint_used_by_problem_id"] = {}
    st.session_state["unit_five_hint_revealed_steps_by_problem_id"] = {}
    st.session_state["unit_five_hint_used_by_problem_id"] = {}
    st.session_state["unit_six_hint_revealed_steps_by_problem_id"] = {}
    st.session_state["unit_six_hint_used_by_problem_id"] = {}
    st.session_state["unit_seven_hint_revealed_steps_by_problem_id"] = {}
    st.session_state["unit_seven_hint_used_by_problem_id"] = {}


def _stepwise_hint_state_keys(problem: dict) -> tuple[str, str] | None:
    unit_id = str(problem.get("unit_id", ""))
    if unit_id == "chapter_01":
        return (
            "unit_one_hint_revealed_steps_by_problem_id",
            "unit_one_hint_used_by_problem_id",
        )
    if unit_id == "chapter_02":
        return (
            "unit_two_hint_revealed_steps_by_problem_id",
            "unit_two_hint_used_by_problem_id",
        )
    if unit_id == "chapter_03":
        return (
            "unit_three_hint_revealed_steps_by_problem_id",
            "unit_three_hint_used_by_problem_id",
        )
    if unit_id == "chapter_04":
        return (
            "unit_four_hint_revealed_steps_by_problem_id",
            "unit_four_hint_used_by_problem_id",
        )
    if unit_id == "chapter_05":
        return (
            "unit_five_hint_revealed_steps_by_problem_id",
            "unit_five_hint_used_by_problem_id",
        )
    if unit_id == "chapter_06":
        return (
            "unit_six_hint_revealed_steps_by_problem_id",
            "unit_six_hint_used_by_problem_id",
        )
    if unit_id == "chapter_07":
        return (
            "unit_seven_hint_revealed_steps_by_problem_id",
            "unit_seven_hint_used_by_problem_id",
        )
    return None


def _stepwise_hint_steps(problem: dict) -> list[str]:
    provided_hints = authored_hint_steps(problem)
    if provided_hints:
        return provided_hints

    unit_id = str(problem.get("unit_id", ""))
    if unit_id == "chapter_01":
        return build_unit_one_hint_steps(problem)
    if unit_id == "chapter_02":
        return build_unit_two_hint_steps(problem)
    if unit_id == "chapter_03":
        return build_unit_three_hint_steps(problem)
    if unit_id == "chapter_04":
        return build_unit_four_hint_steps(problem)
    if unit_id == "chapter_05":
        return build_unit_five_hint_steps(problem)
    if unit_id == "chapter_06":
        return build_unit_six_hint_steps(problem)
    if unit_id == "chapter_07":
        return build_unit_seven_hint_steps(problem)
    return []


def reveal_stepwise_hint_step(problem: dict) -> None:
    state_keys = _stepwise_hint_state_keys(problem)
    if state_keys is None:
        return

    problem_id = str(problem.get("problem_id", ""))
    if not problem_id:
        return

    steps = _stepwise_hint_steps(problem)
    if not steps:
        return

    revealed_key, used_key = state_keys
    used_by_problem = st.session_state.setdefault(used_key, {})
    revealed_steps = st.session_state.setdefault(revealed_key, {})

    if not used_by_problem.get(problem_id):
        used_by_problem[problem_id] = True
        first_attempt_outcomes = st.session_state.setdefault("current_session_first_attempt_outcomes", {})
        if problem_id not in first_attempt_outcomes:
            first_attempt_outcomes[problem_id] = False
        record_hint_used()

    revealed_steps[problem_id] = min(len(steps), max(1, int(revealed_steps.get(problem_id, 0)) + 1))
    st.session_state["result_feedback"] = {
        "status": "hint",
        "icon": "?",
        "title": "Hint used",
        "body": "Hint used. This problem no longer counts for first-attempt credit.",
        "latex": "",
    }


def render_stepwise_hint_controls(problem: dict) -> None:
    state_keys = _stepwise_hint_state_keys(problem)
    if state_keys is None:
        return

    problem_id = str(problem.get("problem_id", ""))
    steps = _stepwise_hint_steps(problem)
    if not problem_id or not steps:
        return

    revealed_key, _used_key = state_keys
    revealed_steps = st.session_state.setdefault(revealed_key, {})
    shown_count = int(revealed_steps.get(problem_id, 0))

    if use_streamlit_multiple_choice_renderer(problem) and shown_count > 0:
        with st.container(border=True):
            st.markdown("**Hint**")
            for idx, step in enumerate(steps[:shown_count], start=1):
                number_col, body_col = st.columns([0.08, 0.92])
                with number_col:
                    st.markdown(f"**{idx}.**")
                with body_col:
                    st.markdown(step)

    st.markdown("**Hint**")
    st.caption("Revealing a hint marks this problem incorrect for first-attempt scoring.")

    if shown_count == 0:
        if st.button("Show Hint", key=f"show_hint_{problem_id}", use_container_width=False):
            reveal_stepwise_hint_step(problem)
            st.rerun()
        return

    if shown_count < len(steps):
        if st.button("Next Step", key=f"next_hint_{problem_id}", use_container_width=False):
            reveal_stepwise_hint_step(problem)
            st.rerun()


def reset_unit_one_hint_state() -> None:
    reset_stepwise_hint_state()


def reset_unit_three_hint_state() -> None:
    reset_stepwise_hint_state()


def reveal_unit_one_hint_step(problem: dict) -> None:
    if problem.get("unit_id") == "chapter_01":
        reveal_stepwise_hint_step(problem)


def reveal_unit_three_hint_step(problem: dict) -> None:
    if problem.get("unit_id") == "chapter_03":
        reveal_stepwise_hint_step(problem)


def render_unit_one_hint_controls(problem: dict) -> None:
    if problem.get("unit_id") == "chapter_01":
        render_stepwise_hint_controls(problem)


def render_unit_three_hint_controls(problem: dict) -> None:
    if problem.get("unit_id") == "chapter_03":
        render_stepwise_hint_controls(problem)


def initialize_state() -> None:
    defaults = {
        "concepts": [],
        "current_concept_index": 0,
        "current_problem": None,
        "current_problem_context": [],
        "accepted_steps": [],
        "streak": 0,
        "flawless_sequences": 0,
        "current_sequence_flawless": True,
        "awaiting_correction": False,
        "answer_buffer": "",
        "answer_choice": "",
        "answer_choice_problem_id": None,
        "clear_answer_buffer_pending": False,
        "show_keypad": False,
        "current_session_correct_problem_ids": [],
        "current_session_first_attempt_outcomes": {},
        "result_feedback": None,
        "session_summary": None,
        "last_ingestion_summary": None,
        "ingestion_complete": False,
        "saved_progress_loaded": False,
        "saved_resume_session": None,
        "pending_progress_clear": False,
        "storage_bridge_value": "",
        "just_restored_session": False,
        "problem_player_draft_by_id": {},
        "problem_player_last_nonce": None,
        "unit_one_hint_revealed_steps_by_problem_id": {},
        "unit_one_hint_used_by_problem_id": {},
        "unit_two_hint_revealed_steps_by_problem_id": {},
        "unit_two_hint_used_by_problem_id": {},
        "unit_three_hint_revealed_steps_by_problem_id": {},
        "unit_three_hint_used_by_problem_id": {},
        "unit_four_hint_revealed_steps_by_problem_id": {},
        "unit_four_hint_used_by_problem_id": {},
        "unit_five_hint_revealed_steps_by_problem_id": {},
        "unit_five_hint_used_by_problem_id": {},
        "unit_six_hint_revealed_steps_by_problem_id": {},
        "unit_six_hint_used_by_problem_id": {},
        "unit_seven_hint_revealed_steps_by_problem_id": {},
        "unit_seven_hint_used_by_problem_id": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_data(show_spinner=False)
def load_practice_bank(cache_buster: str | None = None) -> dict:
    if not PRACTICE_BANK_PATH.exists():
        return {}
    return json.loads(PRACTICE_BANK_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_section_corpus(cache_buster: str | None = None) -> dict:
    if not SECTION_CORPUS_PATH.exists():
        return {}
    return json.loads(SECTION_CORPUS_PATH.read_text(encoding="utf-8"))


def file_cache_buster(path: Path) -> str:
    if not path.exists():
        return "missing"
    stat = path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def course_units(practice_bank: dict) -> dict:
    return practice_bank.get("chapters") or practice_bank.get("units", {})


def ordered_units(practice_bank: dict) -> list[dict]:
    items = list(course_units(practice_bank).values())

    def sort_key(item: dict) -> tuple[int, str]:
        match = re.search(r"(\d+)$", item.get("unit_id", ""))
        number = int(match.group(1)) if match else 999
        return number, item.get("display_label", "")

    return sorted(items, key=sort_key)


def chapter_label(unit: dict) -> str:
    display = str(unit.get("display_label", "")).strip()
    if display:
        return display
    match = re.search(r"(\d+)$", unit.get("unit_id", ""))
    if match:
        return f"Unit {int(match.group(1))}"
    return "Unit"


def stable_problem_id(
    session_kind: str,
    unit_id: str,
    source_skill_id: str,
    raw_problem_id: str,
    index: int,
) -> str:
    return f"{session_kind}:{unit_id}:{source_skill_id}:{raw_problem_id}:{index}"


def _difficulty_rank(problem: dict) -> int:
    difficulty = str(problem.get("difficulty_tier", "medium")).strip().lower()
    return {"easy": 0, "medium": 1, "hard": 2}.get(difficulty, 1)


def prepare_problem_record(
    problem: dict,
    *,
    unit_id: str,
    source_skill_id: str,
    source_skill_title: str,
    session_kind: str,
    index: int,
) -> dict:
    prepared = dict(problem)
    raw_problem_id = str(problem.get("problem_id") or f"{source_skill_id}_problem_{index + 1}")
    prepared["raw_problem_id"] = raw_problem_id
    prepared["problem_statement"] = polish_problem_text(str(problem.get("problem_statement", "")))
    prepared["question"] = polish_problem_text(str(problem.get("question", "")))
    prepared["starter_prompt"] = polish_problem_text(str(problem.get("starter_prompt", "Enter your answer below.")))
    prepared["expected_skill"] = polish_problem_text(str(problem.get("expected_skill", "")))
    prepared["problem_statement"] = polish_unit_two_problem_statement(prepared["problem_statement"], unit_id=unit_id)
    prepared["starter_prompt"] = polish_unit_two_starter_prompt(
        problem,
        prepared["starter_prompt"],
        unit_id=unit_id,
    )
    prepared["problem_statement"] = polish_unit_three_problem_statement(
        prepared["problem_statement"],
        unit_id=unit_id,
        source_skill_id=source_skill_id,
    )
    prepared["starter_prompt"] = polish_unit_three_starter_prompt(
        problem,
        prepared["starter_prompt"],
        unit_id=unit_id,
        source_skill_id=source_skill_id,
    )
    prepared["problem_statement"] = polish_unit_four_problem_statement(
        prepared["problem_statement"],
        unit_id=unit_id,
        raw_problem_id=raw_problem_id,
    )
    prepared["starter_prompt"] = polish_unit_four_starter_prompt(
        problem,
        prepared["starter_prompt"],
        unit_id=unit_id,
    )
    prepared["starter_prompt"] = polish_unit_five_starter_prompt(
        problem,
        prepared["starter_prompt"],
        unit_id=unit_id,
    )
    prepared["starter_prompt"] = polish_unit_six_starter_prompt(
        problem,
        prepared["starter_prompt"],
        unit_id=unit_id,
    )
    prepared["problem_statement"] = polish_unit_seven_problem_statement(
        prepared["problem_statement"],
        unit_id=unit_id,
        raw_problem_id=raw_problem_id,
    )
    prepared["starter_prompt"] = polish_unit_seven_starter_prompt(
        problem,
        prepared["starter_prompt"],
        unit_id=unit_id,
    )
    answer_key = prepared.get("answer_key")
    if isinstance(answer_key, dict) and isinstance(answer_key.get("accepted"), list):
        answer_key_copy = dict(answer_key)
        answer_key_copy["accepted"] = polished_accepted_values(answer_key.get("accepted", []))
        prepared["answer_key"] = answer_key_copy

    prepared = apply_unit_one_problem_corrections(prepared, raw_problem_id)
    prepared["problem_id"] = stable_problem_id(session_kind, unit_id, source_skill_id, raw_problem_id, index)
    prepared["source_skill_id"] = source_skill_id
    prepared["source_skill_title"] = source_skill_title
    prepared["problem_statement"] = normalize_text(prepared["problem_statement"])
    prepared["starter_prompt"] = normalize_text(prepared["starter_prompt"])
    prepared["question"] = normalize_text(prepared.get("question", ""))
    prepared["expected_skill"] = normalize_text(prepared.get("expected_skill", ""))
    return prepared


def build_unit_test_problem(unit_id: str, skill: dict, problem: dict, index: int) -> dict:
    prepared = dict(problem)
    prepared["problem_id"] = stable_problem_id(
        "unit_test",
        unit_id,
        skill["skill_id"],
        prepared.get("raw_problem_id") or prepared.get("problem_id", f"unit_test_{index + 1}"),
        index,
    )
    prepared["source_skill_id"] = skill["skill_id"]
    prepared["source_skill_title"] = skill["skill_title"]
    return prepared


def select_unit_test_problem(skill: dict) -> dict:
    problems = list(skill.get("problems", []))
    if not problems:
        return {}

    answer_mode_priority = {
        "multiple_choice": 0,
        "basic_numeric": 1,
        "variables": 2,
        "vector": 3,
        "matrix": 4,
        "expression": 5,
        "set_or_span": 6,
    }

    def sort_key(problem: dict) -> tuple[int, int, int, str]:
        answer_mode = detect_answer_mode(problem)
        statement_length = len(_plainify_latex_text(problem.get("problem_statement", "")))
        return (
            _difficulty_rank(problem),
            answer_mode_priority.get(answer_mode, 99),
            statement_length,
            problem.get("problem_id", ""),
        )

    return min(problems, key=sort_key)


def prepare_practice_bank(practice_bank: dict) -> dict:
    if not practice_bank or practice_bank.get("_prepared_linear_algebra_practice"):
        return practice_bank

    for unit in ordered_units(practice_bank):
        prepared_skills = []
        for skill in unit.get("skills", []):
            skill_copy = dict(skill)
            skill_copy["skill_title"] = normalize_text(str(skill.get("skill_title", skill.get("skill_id", "Skill"))))
            skill_copy["problems"] = [
                prepare_problem_record(
                    problem,
                    unit_id=unit["unit_id"],
                    source_skill_id=skill["skill_id"],
                    source_skill_title=skill_copy["skill_title"],
                    session_kind="skill",
                    index=index,
                )
                for index, problem in enumerate(skill.get("problems", []))
            ]
            prepared_skills.append(skill_copy)
        unit["skills"] = prepared_skills

        unit_test = dict(unit.get("unit_test", {}))
        unit_test_problems = []
        for index, skill in enumerate(unit["skills"]):
            representative = select_unit_test_problem(skill)
            if representative:
                unit_test_problems.append(build_unit_test_problem(unit["unit_id"], skill, representative, index))
        unit_test["problem_count"] = len(unit_test_problems)
        unit_test["covered_skill_ids"] = [skill["skill_id"] for skill in unit["skills"]]
        unit_test["title"] = unit_test.get("title") or f"{chapter_label(unit)} Test"
        unit_test["problems"] = unit_test_problems
        unit["unit_test"] = unit_test

    course_challenge = dict(practice_bank.get("course_challenge", {}))
    if isinstance(course_challenge.get("problems"), list):
        challenge_problems: list[dict] = []
        for index, problem in enumerate(course_challenge.get("problems", [])):
            challenge_problems.append(
                prepare_problem_record(
                    problem,
                    unit_id="course_challenge",
                    source_skill_id="course_challenge",
                    source_skill_title="Course Challenge",
                    session_kind="course_challenge",
                    index=index,
                )
            )
        course_challenge["problems"] = challenge_problems
        practice_bank["course_challenge"] = course_challenge

    practice_bank["_prepared_linear_algebra_practice"] = True
    return practice_bank


def initialize_bank_state(practice_bank: dict) -> None:
    units = course_units(practice_bank)
    if "selected_unit_id" not in st.session_state:
        st.session_state["selected_unit_id"] = next(iter(units), None)
    if "selected_mode" not in st.session_state:
        st.session_state["selected_mode"] = None
    if "selected_skill_id" not in st.session_state:
        st.session_state["selected_skill_id"] = None
    if "selected_quiz_id" not in st.session_state:
        st.session_state["selected_quiz_id"] = None
    if "current_session_kind" not in st.session_state:
        st.session_state["current_session_kind"] = None
    if "current_session_id" not in st.session_state:
        st.session_state["current_session_id"] = None
    if "current_session_problems" not in st.session_state:
        st.session_state["current_session_problems"] = []
    if "current_session_score" not in st.session_state:
        st.session_state["current_session_score"] = 0
    if "current_session_correct_problem_ids" not in st.session_state:
        st.session_state["current_session_correct_problem_ids"] = []
    if "current_session_first_attempt_outcomes" not in st.session_state:
        st.session_state["current_session_first_attempt_outcomes"] = {}
    if "session_summary" not in st.session_state:
        st.session_state["session_summary"] = None
    if "current_problem_id" not in st.session_state:
        st.session_state["current_problem_id"] = None
    if "current_problem_index" not in st.session_state:
        st.session_state["current_problem_index"] = 0
    if "unit_progress" not in st.session_state:
        st.session_state["unit_progress"] = {}
    if "course_challenge_scores" not in st.session_state:
        st.session_state["course_challenge_scores"] = []

    if st.session_state["selected_unit_id"] not in units:
        st.session_state["selected_unit_id"] = next(iter(units), None)

    for unit_id, unit in units.items():
        progress = st.session_state["unit_progress"].setdefault(
            unit_id,
            {
                "skills": {},
                "quizzes": {},
                "unit_test_scores": [],
            },
        )
        progress["unit_test_scores"] = list(progress.get("unit_test_scores", []))
        for skill in unit["skills"]:
            existing = progress["skills"].get(skill["skill_id"], {})
            progress["skills"][skill["skill_id"]] = skill_snapshot(
                attempt_scores=list(existing.get("attempt_scores", [])),
                flawless_skill_challenge_runs=int(existing.get("flawless_skill_challenge_runs", 0)),
                unit_test_correct_count=int(existing.get("unit_test_correct_count", 0)),
                unit_test_attempt_count=int(existing.get("unit_test_attempt_count", 0)),
                challenge_problem_count=int(skill.get("challenge_problem_count", 5)),
                familiar_score_threshold=int(skill.get("familiar_score_threshold", 3)),
            )
        for quiz in unit.get("quizzes", []):
            quiz_progress = progress["quizzes"].setdefault(
                quiz["quiz_id"],
                {
                    "attempt_scores": [],
                },
            )
            quiz_progress["attempt_scores"] = list(quiz_progress.get("attempt_scores", []))


def apply_saved_progress_to_state(practice_bank: dict, payload: dict) -> None:
    normalized = normalize_progress_payload(payload, practice_bank)
    st.session_state["unit_progress"] = rebuild_unit_progress(
        practice_bank,
        normalized["skill_status_by_id"],
        normalized["attempt_history_by_skill"],
        normalized.get("flawless_skill_challenge_runs_by_skill"),
        normalized.get("unit_test_correct_by_skill"),
        normalized.get("unit_test_attempts_by_skill"),
    )
    st.session_state["selected_unit_id"] = normalized.get("last_active_unit_id") or st.session_state.get(
        "selected_unit_id"
    )
    st.session_state["selected_skill_id"] = normalized.get("last_active_skill_id")
    st.session_state["saved_resume_session"] = normalized.get("last_session_state")
    st.session_state["saved_progress_loaded"] = True


def storage_progress_string(practice_bank: dict) -> str:
    return json.dumps(serialize_progress_payload(st.session_state, practice_bank), separators=(",", ":"))


def should_keep_in_memory_progress(practice_bank: dict, browser_payload: dict[str, Any]) -> bool:
    current_payload = serialize_progress_payload(st.session_state, practice_bank)
    if not payload_has_meaningful_activity(current_payload):
        return False
    if not payload_has_meaningful_activity(browser_payload):
        return True
    return progress_payload_activity_score(current_payload) > progress_payload_activity_score(browser_payload)


def sync_progress_from_browser(practice_bank: dict) -> None:
    save_value = None
    if st.session_state.get("saved_progress_loaded"):
        save_value = storage_progress_string(practice_bank)

    bridge_payload = browser_storage_bridge(
        storage_key=PROGRESS_STORAGE_KEY,
        save_value=save_value,
        clear_requested=st.session_state.get("pending_progress_clear", False),
        key="linear_algebra_progress_bridge",
    )
    st.session_state["storage_bridge_value"] = bridge_payload.get("value", "")

    if st.session_state.get("pending_progress_clear"):
        st.session_state["pending_progress_clear"] = False
        st.session_state["saved_resume_session"] = None
        st.session_state["saved_progress_loaded"] = True
        return

    if st.session_state.get("saved_progress_loaded"):
        return

    if not bridge_payload.get("ready"):
        return

    raw_value = bridge_payload.get("value", "")
    if not raw_value:
        st.session_state["saved_progress_loaded"] = True
        return

    try:
        payload = json.loads(raw_value)
    except json.JSONDecodeError:
        st.session_state["saved_progress_loaded"] = True
        return

    normalized = normalize_progress_payload(payload, practice_bank)
    if should_keep_in_memory_progress(practice_bank, normalized):
        st.session_state["saved_progress_loaded"] = True
        st.rerun()
        return

    apply_saved_progress_to_state(practice_bank, payload)
    st.rerun()


def clear_persisted_progress() -> None:
    st.session_state["unit_progress"] = {}
    st.session_state["course_challenge_scores"] = []
    st.session_state["saved_resume_session"] = None
    st.session_state["pending_progress_clear"] = True
    st.session_state["saved_progress_loaded"] = True
    st.session_state["storage_bridge_value"] = ""


def resume_saved_session(corpus: dict) -> bool:
    saved = st.session_state.get("saved_resume_session")
    if not isinstance(saved, dict):
        return False

    problems = saved.get("problems") or []
    if not problems:
        return False

    st.session_state["selected_unit_id"] = saved.get("unit_id")
    st.session_state["selected_skill_id"] = saved.get("skill_id")
    st.session_state["selected_quiz_id"] = None
    st.session_state["current_session_kind"] = saved.get("session_kind")
    st.session_state["current_session_id"] = saved.get("session_id")
    st.session_state["current_session_problems"] = problems
    st.session_state["current_problem_index"] = max(0, min(int(saved.get("problem_index", 0)), len(problems) - 1))
    st.session_state["current_session_score"] = int(saved.get("score", 0))
    st.session_state["current_session_correct_problem_ids"] = list(saved.get("correct_problem_ids", []))
    saved_outcomes = saved.get("first_attempt_outcomes")
    if isinstance(saved_outcomes, dict):
        st.session_state["current_session_first_attempt_outcomes"] = {
            str(problem_id): bool(value)
            for problem_id, value in saved_outcomes.items()
            if isinstance(problem_id, str)
        }
    else:
        st.session_state["current_session_first_attempt_outcomes"] = {
            str(problem_id): True for problem_id in st.session_state["current_session_correct_problem_ids"]
        }
    st.session_state["selected_mode"] = saved.get("session_kind")
    st.session_state["show_keypad"] = False
    st.session_state["answer_choice"] = ""
    st.session_state["answer_choice_problem_id"] = None
    st.session_state["just_restored_session"] = True
    reset_unit_one_hint_state()
    load_current_session_problem(corpus)
    return True


def reset_tutor_problem_flow() -> None:
    st.session_state["current_problem"] = None
    st.session_state["current_problem_context"] = []
    st.session_state["accepted_steps"] = []
    st.session_state["awaiting_correction"] = False
    st.session_state["current_sequence_flawless"] = True
    st.session_state["current_problem_id"] = None
    st.session_state["current_problem_index"] = 0
    st.session_state["current_session_kind"] = None
    st.session_state["current_session_id"] = None
    st.session_state["current_session_problems"] = []
    st.session_state["current_session_score"] = 0
    st.session_state["current_session_correct_problem_ids"] = []
    st.session_state["current_session_first_attempt_outcomes"] = {}
    st.session_state["selected_mode"] = None
    st.session_state["selected_skill_id"] = None
    st.session_state["selected_quiz_id"] = None
    reset_unit_one_hint_state()
    reset_answer_ui_state(st.session_state)


def reset_group_session_metrics() -> None:
    st.session_state["streak"] = 0
    st.session_state["flawless_sequences"] = 0
    st.session_state["current_sequence_flawless"] = True
    st.session_state["awaiting_correction"] = False


def unit_progress(unit_id: str) -> dict:
    return st.session_state["unit_progress"][unit_id]


def skill_progress(unit_id: str, skill_id: str) -> dict:
    progress = unit_progress(unit_id)
    skills = progress.setdefault("skills", {})
    if skill_id not in skills:
        # Older browser-saved progress can be missing newer skill ids; recover lazily
        # so finishing a session never crashes at the scoring step.
        skills[skill_id] = skill_snapshot()
    return skills[skill_id]


def quiz_progress(unit_id: str, quiz_id: str) -> dict:
    return unit_progress(unit_id)["quizzes"][quiz_id]


def get_unit(practice_bank: dict, unit_id: str | None = None) -> dict | None:
    chosen = unit_id or st.session_state.get("selected_unit_id")
    if not chosen:
        return None
    return course_units(practice_bank).get(chosen)


def get_skill(unit: dict, skill_id: str | None = None) -> dict | None:
    if not unit:
        return None
    selected = skill_id or st.session_state.get("selected_skill_id")
    if not selected:
        return None
    for skill in unit["skills"]:
        if skill["skill_id"] == selected:
            return skill
    return None


def get_quiz(unit: dict, quiz_id: str | None = None) -> dict | None:
    if not unit:
        return None
    selected = quiz_id or st.session_state.get("selected_quiz_id")
    if not selected:
        return None
    for quiz in unit.get("quizzes", []):
        if quiz["quiz_id"] == selected:
            return quiz
    return None


def problem_context(problem: dict, corpus: dict) -> list[dict]:
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in corpus.get("chunks", [])}
    contexts = []
    for chunk_id in problem.get("source_chunk_ids", []):
        chunk = chunks_by_id.get(chunk_id)
        if not chunk:
            continue
        contexts.append(
            {
                "text": chunk["text"],
                "metadata": {
                    "source_name": corpus.get("textbook_title", "Textbook"),
                    "page_label": chunk["section"],
                    "section_title": chunk["section_title"],
                },
            }
        )
    return contexts


def load_current_session_problem(corpus: dict) -> None:
    problems = st.session_state.get("current_session_problems", [])
    index = st.session_state.get("current_problem_index", 0)
    if not problems or index >= len(problems):
        st.session_state["current_problem"] = None
        st.session_state["current_problem_context"] = []
        st.session_state["current_problem_id"] = None
        reset_answer_ui_state(st.session_state)
        return
    problem = problems[index]
    start_problem(problem, problem_context(problem, corpus))
    st.session_state["current_problem_id"] = problem["problem_id"]
    st.session_state["clear_answer_buffer_pending"] = True


def start_session(session_kind: str, session_id: str, problems: list[dict], corpus: dict, *, skill_id: str | None = None) -> None:
    reset_group_session_metrics()
    reset_unit_one_hint_state()
    st.session_state["current_session_kind"] = session_kind
    st.session_state["current_session_id"] = session_id
    st.session_state["current_session_problems"] = problems
    st.session_state["current_session_score"] = 0
    st.session_state["current_session_correct_problem_ids"] = []
    st.session_state["current_session_first_attempt_outcomes"] = {}
    st.session_state["current_problem_index"] = 0
    st.session_state["selected_mode"] = session_kind
    st.session_state["selected_skill_id"] = skill_id
    st.session_state["selected_quiz_id"] = session_id if session_kind == "quiz" else None
    st.session_state["result_feedback"] = None
    st.session_state["just_restored_session"] = False
    load_current_session_problem(corpus)


def _stable_problem_order(problems: list[dict], *, seed: str) -> list[dict]:
    ordered = list(problems)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered


def _cycled_problem_selection(pool: list[dict], count: int, *, start_index: int) -> list[dict]:
    if not pool or count <= 0:
        return []

    size = len(pool)
    selection: list[dict] = []
    for offset in range(size):
        selection.append(pool[(start_index + offset) % size])
        if len(selection) == min(count, size):
            break
    return selection


def skill_attempt_problems(skill: dict, attempt_index: int) -> list[dict]:
    problems = skill["problems"]
    challenge_problem_count = max(1, int(skill.get("challenge_problem_count", 5)))
    configured_windows = skill.get("challenge_problem_windows", [])
    if isinstance(configured_windows, list) and configured_windows:
        window = configured_windows[attempt_index % len(configured_windows)]
        if isinstance(window, list):
            selected = [
                dict(problems[index])
                for index in window
                if isinstance(index, int) and 0 <= index < len(problems)
            ]
            if len(selected) == min(challenge_problem_count, len(problems)):
                return selected

    if len(problems) <= challenge_problem_count:
        return [dict(problem) for problem in problems]

    skill_id = str(skill.get("skill_id", ""))
    if challenge_problem_count != 5:
        ordered = _stable_problem_order(
            problems,
            seed=f"{skill_id}:challenge:{tuple(problem.get('problem_id', '') for problem in problems)}",
        )
        start_index = (attempt_index * challenge_problem_count) % len(ordered)
        return [
            dict(problem)
            for problem in _cycled_problem_selection(
                ordered,
                challenge_problem_count,
                start_index=start_index,
            )
        ]

    difficulty_groups: dict[str, list[dict]] = {"easy": [], "medium": [], "hard": []}
    for problem in problems:
        difficulty = str(problem.get("difficulty_tier", "medium")).strip().lower()
        difficulty_groups.setdefault(difficulty, []).append(problem)

    selected: list[dict] = []
    used_ids: set[str] = set()
    target_mix = [("easy", 2), ("medium", 2), ("hard", 1)]

    for difficulty, take in target_mix:
        pool = _stable_problem_order(
            difficulty_groups.get(difficulty, []),
            seed=(
                f"{skill_id}:{difficulty}:"
                f"{tuple(problem.get('problem_id', '') for problem in difficulty_groups.get(difficulty, []))}"
            ),
        )
        if not pool:
            continue
        start_index = (attempt_index * take) % len(pool)
        rotated = _cycled_problem_selection(pool, take, start_index=start_index)
        pool = [problem for problem in rotated if problem.get("problem_id") not in used_ids]
        if not pool:
            continue
        for problem in pool[:take]:
            selected.append(dict(problem))
            used_ids.add(problem.get("problem_id", ""))

    remaining = _stable_problem_order(
        [problem for problem in problems if problem.get("problem_id") not in used_ids],
        seed=(
            f"{skill_id}:remaining:"
            f"{tuple(problem.get('problem_id', '') for problem in problems)}"
        ),
    )
    if len(selected) < challenge_problem_count and remaining:
        remaining_start = (attempt_index * challenge_problem_count) % len(remaining)
        for problem in _cycled_problem_selection(
            remaining,
            challenge_problem_count - len(selected),
            start_index=remaining_start,
        ):
            selected.append(dict(problem))
            used_ids.add(problem.get("problem_id", ""))

    if len(selected) < challenge_problem_count:
        fallback = _stable_problem_order(
            [problem for problem in problems if problem.get("problem_id") not in used_ids],
            seed=f"{skill_id}:fallback:{attempt_index}",
        )
        for problem in fallback[: challenge_problem_count - len(selected)]:
            selected.append(dict(problem))

    final_rng = random.Random(f"{skill_id}:attempt:{attempt_index}:final-order")
    final_rng.shuffle(selected)
    return selected[:challenge_problem_count]


def start_skill_session(unit: dict, skill: dict, corpus: dict) -> None:
    attempts = len(skill_progress(unit["unit_id"], skill["skill_id"])["attempt_scores"])
    start_session("skill", skill["skill_id"], skill_attempt_problems(skill, attempts), corpus, skill_id=skill["skill_id"])


def start_quiz_session(unit: dict, quiz: dict, corpus: dict) -> None:
    start_session("quiz", quiz["quiz_id"], [dict(problem) for problem in quiz["problems"]], corpus)


def start_unit_test_session(unit: dict, corpus: dict) -> None:
    problems = [dict(problem) for problem in unit["unit_test"]["problems"]]
    start_session("unit_test", unit["unit_test"]["unit_test_id"], problems, corpus)


def start_course_challenge_session(practice_bank: dict, corpus: dict) -> None:
    course = practice_bank.get("course_challenge", {})
    problems = [dict(problem) for problem in course.get("problems", [])]
    if problems:
        st.session_state["selected_unit_id"] = None
        start_session("course_challenge", course["course_challenge_id"], problems, corpus)


def skill_mastery_points(unit_id: str, skill_id: str) -> int:
    progress = skill_progress(unit_id, skill_id)
    status = derive_skill_status(progress)
    return {
        "Not started": 0,
        "Attempted": 0,
        "Familiar": 1,
        "Proficient": 2,
        "Mastered": 3,
    }.get(status, 0)


def refresh_skill_status(unit_id: str, skill_id: str) -> str:
    progress = skill_progress(unit_id, skill_id)
    progress["consecutive_perfect_runs"] = trailing_perfect_runs(
        progress.get("attempt_scores", []),
        int(progress.get("challenge_problem_count", 5)),
    )
    progress["best_status"] = derive_skill_status(progress)
    return progress["best_status"]


def apply_skill_attempt_result(unit_id: str, skill_id: str, score: int) -> str:
    progress = skill_progress(unit_id, skill_id)
    progress["attempt_scores"].append(score)
    if score >= active_session_total():
        progress["flawless_skill_challenge_runs"] = int(progress.get("flawless_skill_challenge_runs", 0)) + 1
    return refresh_skill_status(unit_id, skill_id)


def record_unit_test_score(unit_id: str, score: int, completed_problems: list[dict], correct_problem_ids: list[str]) -> None:
    unit_progress(unit_id)["unit_test_scores"].append(score)
    correct_set = set(correct_problem_ids)
    for problem in completed_problems:
        source_skill_id = problem.get("source_skill_id")
        if not source_skill_id or source_skill_id not in unit_progress(unit_id)["skills"]:
            continue
        progress = skill_progress(unit_id, source_skill_id)
        progress["unit_test_attempt_count"] = int(progress.get("unit_test_attempt_count", 0)) + 1
        if problem.get("problem_id") in correct_set:
            progress["unit_test_correct_count"] = int(progress.get("unit_test_correct_count", 0)) + 1
        refresh_skill_status(unit_id, source_skill_id)


def record_quiz_score(unit_id: str, quiz_id: str, score: int) -> None:
    quiz_progress(unit_id, quiz_id)["attempt_scores"].append(score)


def record_course_challenge_score(score: int) -> None:
    st.session_state["course_challenge_scores"].append(score)


def best_unit_test_score(unit_id: str) -> int | None:
    scores = unit_progress(unit_id)["unit_test_scores"]
    if not scores:
        return None
    return max(scores)


def active_session_total() -> int:
    return len(st.session_state.get("current_session_problems", []))


def current_session_label(practice_bank: dict) -> str:
    unit = get_unit(practice_bank)
    current_problem = st.session_state.get("current_problem") or {}
    if st.session_state.get("current_session_kind") == "skill":
        source_skill_id = current_problem.get("source_skill_id")
        skill = get_skill(unit, source_skill_id) if source_skill_id else get_skill(unit)
        return skill["skill_title"] if skill else "Skill Challenge"
    if st.session_state.get("current_session_kind") == "quiz":
        quiz = get_quiz(unit)
        return quiz["title"] if quiz else "Quiz"
    if st.session_state.get("current_session_kind") == "unit_test":
        return unit.get("unit_test", {}).get("title", "Unit Test") if unit else "Unit Test"
    if st.session_state.get("current_session_kind") == "course_challenge":
        return "Course Challenge"
    return ""


def finalize_current_session(practice_bank: dict) -> str:
    unit = get_unit(practice_bank)
    score = int(st.session_state.get("current_session_score", 0))
    session_kind = st.session_state.get("current_session_kind")
    session_id = st.session_state.get("current_session_id")
    session_label = current_session_label(practice_bank)
    total = active_session_total()
    completed_problems = list(st.session_state.get("current_session_problems", []))
    completed_correct_ids = list(st.session_state.get("current_session_correct_problem_ids", []))

    reset_problem()
    st.session_state["selected_mode"] = None
    st.session_state["selected_skill_id"] = None
    st.session_state["selected_quiz_id"] = None
    st.session_state["current_session_kind"] = None
    st.session_state["current_session_id"] = None
    st.session_state["current_session_problems"] = []
    st.session_state["current_session_score"] = 0
    st.session_state["current_session_correct_problem_ids"] = []
    st.session_state["current_session_first_attempt_outcomes"] = {}
    st.session_state["saved_resume_session"] = None

    if session_kind == "skill" and unit and session_id:
        status = apply_skill_attempt_result(unit["unit_id"], session_id, score)
        points = skill_mastery_points(unit["unit_id"], session_id)
        st.session_state["session_summary"] = (
            f"Finished {session_label} with {score}/{total}. "
            f"Current status: {status}. Mastery credit: {points}/3."
        )
        st.session_state["selected_unit_id"] = unit["unit_id"]
    elif session_kind == "quiz" and unit and session_id:
        record_quiz_score(unit["unit_id"], session_id, score)
        st.session_state["session_summary"] = f"Quiz: {score}/{total}"
        st.session_state["selected_unit_id"] = unit["unit_id"]
    elif session_kind == "unit_test" and unit:
        record_unit_test_score(unit["unit_id"], score, completed_problems, completed_correct_ids)
        st.session_state["session_summary"] = (
            f"{unit['unit_test']['title']}: {score}/{total}. "
            "Each correct skill check adds one mastery credit to that skill."
        )
        st.session_state["selected_unit_id"] = unit["unit_id"]
    else:
        record_course_challenge_score(score)
        st.session_state["session_summary"] = f"Course Challenge: {score}/{total}"

    st.session_state["result_feedback"] = {
        "status": "summary",
        "icon": "✓" if score == total else "•",
        "title": "",
        "body": st.session_state["session_summary"],
        "latex": "",
    }
    return st.session_state["session_summary"]


def current_concept() -> dict | None:
    concepts = st.session_state["concepts"]
    idx = st.session_state["current_concept_index"]
    if not concepts or idx >= len(concepts):
        return None
    return concepts[idx]


def reset_mastery() -> None:
    st.session_state["streak"] = 0
    st.session_state["flawless_sequences"] = 0
    st.session_state["current_sequence_flawless"] = True


def reset_answer_ui_state(state: dict[str, Any], *, clear_buffer: bool = True) -> None:
    state["answer_choice"] = ""
    state["answer_choice_problem_id"] = None
    state["show_keypad"] = False
    if clear_buffer:
        state["clear_answer_buffer_pending"] = True


def reset_problem() -> None:
    st.session_state["current_problem"] = None
    st.session_state["current_problem_context"] = []
    st.session_state["accepted_steps"] = []
    st.session_state["awaiting_correction"] = False
    st.session_state["current_sequence_flawless"] = True
    st.session_state["current_problem_id"] = None
    st.session_state["current_problem_index"] = 0
    reset_unit_one_hint_state()
    reset_answer_ui_state(st.session_state)


def reset_all_session_state() -> None:
    st.session_state["concepts"] = []
    st.session_state["current_concept_index"] = 0
    st.session_state["last_ingestion_summary"] = None
    st.session_state["ingestion_complete"] = False
    st.session_state["result_feedback"] = None
    reset_mastery()
    reset_problem()


def set_concepts(concepts: list[dict]) -> None:
    st.session_state["concepts"] = concepts
    st.session_state["current_concept_index"] = 0
    reset_mastery()
    reset_problem()


def start_problem(problem: dict, retrieved_context: list[dict]) -> None:
    st.session_state["current_problem"] = problem
    st.session_state["current_problem_context"] = retrieved_context
    st.session_state["accepted_steps"] = []
    st.session_state["awaiting_correction"] = False
    st.session_state["current_sequence_flawless"] = True
    reset_answer_ui_state(st.session_state, clear_buffer=False)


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
    st.session_state["awaiting_correction"] = True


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


def _replace_fractions(text: str) -> str:
    pattern = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    while True:
        updated = pattern.sub(r"(\1/\2)", text)
        if updated == text:
            return updated
        text = updated


def _plainify_matrix_block(content: str) -> str:
    raw_rows = [row.strip().rstrip("\\").strip() for row in re.split(r"\\\\", content)]
    rows = []
    for row in raw_rows:
        if not row:
            continue
        cells = [_plainify_latex_text(cell).strip() for cell in row.split("&")]
        rows.append([cell for cell in cells if cell])

    if not rows:
        return "[]"

    has_augmented_bar = any("|" in row for row in rows)
    non_bar_lengths = [len([cell for cell in row if cell != "|"]) for row in rows]

    if not has_augmented_bar and rows and all(length == 1 for length in non_bar_lengths):
        return "[" + ", ".join(row[0] for row in rows) + "]"
    if not has_augmented_bar and len(rows) == 1:
        return "[" + ", ".join(rows[0]) + "]"

    cleaned_rows = []
    for row in rows:
        segments: list[str] = []
        current_segment: list[str] = []
        for cell in row:
            if cell == "|":
                if current_segment:
                    segments.append(", ".join(current_segment))
                    current_segment = []
                segments.append("|")
            else:
                current_segment.append(cell)
        if current_segment:
            segments.append(", ".join(current_segment))
        cleaned_rows.append(" ".join(segment for segment in segments if segment))
    return "[" + "; ".join(cleaned_rows) + "]"


def _plainify_cases_block(content: str) -> str:
    rows = [row.strip().rstrip("\\").strip() for row in re.split(r"\\+", content) if row.strip()]
    cleaned_rows = [_plainify_latex_text(row) for row in rows]
    return "\n".join(cleaned_rows)


def _plainify_latex_text(text: str) -> str:
    if not text:
        return ""

    text = decode_transport_math_text(text)
    text = re.sub(r"(?<=\d)\s*\t\s*imes\b", r" \\times ", text)
    text = re.sub(r"\t\s*imes\b", r" \\times ", text)
    text = text.replace("\t", " ").replace("\x08", "")
    # JSON-sourced prompts often over-escape command backslashes such as `\\vec{x}`.
    # Collapse those runs before we interpret row separators like `\\\\`.
    text = re.sub(r"\\{2,}(?=[A-Za-z\[\](){}])", r"\\", text)
    text = re.sub(r"\$\$(.*?)\$\$", lambda match: _plainify_latex_text(match.group(1)), text, flags=re.S)
    text = re.sub(r"\$(.*?)\$", lambda match: _plainify_latex_text(match.group(1)), text, flags=re.S)
    text = re.sub(
        r"\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}",
        lambda match: _plainify_matrix_block(match.group(1)),
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\begin\{cases\}(.*?)\\end\{cases\}",
        lambda match: _plainify_cases_block(match.group(1)),
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\mathbb\{([A-Za-z])\}\^\{([^{}]+)\}",
        lambda match: f"{match.group(1)}^({_plainify_latex_text(match.group(2))})",
        text,
    )
    text = re.sub(
        r"([A-Za-z])\^\{([^{}]+)\}",
        lambda match: f"{match.group(1)}^({_plainify_latex_text(match.group(2))})",
        text,
    )
    text = _replace_fractions(text)
    replacements = [
        (r"\\+leftrightarrow", "<->"),
        (r"\\+rightarrow", "->"),
        (r"\\+to", "->"),
        (r"\\+mapsto", "->"),
        (r"\\+left\b", ""),
        (r"\\+right\b", ""),
        (r"\\+cdot", "·"),
        (r"\\+times\b", "×"),
        (r"\\+ge\b", ">="),
        (r"\\+le\b", "<="),
        (r"\\+neq\b", "!="),
        (r"\\+ne\b", "!="),
        (r"\\+approx", "approx"),
        (r"\\+pm", "+/-"),
        (r"\\+langle", "<"),
        (r"\\+rangle", ">"),
        (r"\\+quad", " "),
        (r"\\+pi", "pi"),
        (r"\\+theta", "theta"),
        (r"\\+lambda", "lambda"),
        (r"\\+circ", "o"),
        (r"\\+infty", "infinity"),
        (r"\\+det", "det"),
        (r"\\+ker", "ker"),
        (r"\\+dim", "dim"),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)

    text = re.sub(r"\\(?:text|mathrm|mathsf)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\mathbb\{([A-Za-z])\}", r"\1", text)
    text = re.sub(r"\\mathfrak\{([A-Za-z])\}", r"\1", text)
    text = re.sub(r"\\vec\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\begin\{[^{}]+\}", "", text)
    text = re.sub(r"\\end\{[^{}]+\}", "", text)
    text = text.replace(r"\[", "[").replace(r"\]", "]")
    text = text.replace("\\\\", "\n")
    text = text.replace("&", " ")
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\\([A-Za-z]+)", r"\1", text)
    text = re.sub(r"\\(?=[^A-Za-z])", "", text)
    text = re.sub(r"\bcdot\b", "·", text)
    text = re.sub(r"\^\s*o\b", " degrees", text)
    text = re.sub(r"\s*<->\s*", " <-> ", text)
    text = re.sub(r"(?<!<)\s*->\s*(?!>)", " -> ", text)
    text = re.sub(r"\s*>=\s*", " >= ", text)
    text = re.sub(r"\s*<=\s*", " <= ", text)
    text = re.sub(r"\s*!=\s*", " != ", text)
    text = re.sub(r"\s*\|\s*", " | ", text)
    text = re.sub(r"\[\s+", "[", text)
    text = re.sub(r"\s+\]", "]", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    return text.strip()


def _render_problem_text(text: str) -> None:
    if not text.strip():
        return

    position = 0
    for match in re.finditer(r"\$\$(.*?)\$\$", text, flags=re.S):
        prefix = _plainify_latex_text(text[position : match.start()])
        if prefix:
            st.markdown(prefix)
        math_block = _normalize_display_latex(match.group(1).strip())
        if math_block:
            st.latex(math_block)
        position = match.end()

    suffix = _plainify_latex_text(text[position:])
    if suffix:
        st.markdown(suffix)


def render_message(text: str, latex: str | None = None) -> None:
    if text.strip():
        _render_problem_text(text.strip())
    if latex and latex.strip():
        st.latex(latex.strip())


def render_refresher_panel(chunks: list[dict]) -> None:
    if not chunks:
        return
    with st.expander("Refresher", expanded=False):
        st.caption("Use these textbook snippets to refresh the exact concept behind the current problem.")
        for idx, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata", {})
            section_title = metadata.get("section_title") or metadata.get("page_label", "Section")
            section_ref = metadata.get("page_label", "n/a")
            excerpt = re.sub(r"\s+", " ", chunk.get("text", "")).strip()
            if len(excerpt) > 280:
                excerpt = excerpt[:277].rstrip() + "..."
            st.markdown(f"**{idx}. {section_title}**")
            st.caption(section_ref)
            st.write(excerpt)


def build_sidebar(practice_bank: dict) -> bool:
    summary = build_course_summary(practice_bank, st.session_state["unit_progress"])
    st.sidebar.title(APP_TITLE)
    st.sidebar.caption("A linear algebra practice course for steady, chapter-by-chapter mastery.")
    st.sidebar.metric("Skills started", summary["skills_started"])
    st.sidebar.metric("Skills mastered", summary["mastered_skills"])
    if st.session_state.get("current_session_kind"):
        if st.sidebar.button("Back to course map", use_container_width=True):
            reset_group_session_metrics()
            reset_tutor_problem_flow()
            st.session_state["result_feedback"] = None
            st.session_state["session_summary"] = None
            st.rerun()
    clear_progress = st.sidebar.button("Reset saved progress", use_container_width=True)
    st.sidebar.caption("Progress stays on this device only. Resetting clears the saved course record in this browser.")
    return clear_progress


def metrics_row(practice_bank: dict):
    summary = build_course_summary(practice_bank, st.session_state["unit_progress"])
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Chapters", summary["chapters"])
    col2.metric("Skills started", f"{summary['skills_started']}/{summary['total_skills']}")
    col3.metric("Skills completed", summary["skills_completed"])
    col4.metric("Mastered skills", summary["mastered_skills"])


def render_home_hero() -> None:
    st.markdown(
        f"""
        <div style="padding:1.35rem 1.4rem;border:1px solid #d9e1ec;border-radius:22px;
             background:linear-gradient(135deg,#f8fbff 0%,#eef4ff 55%,#fdf7ef 100%);
             margin-bottom:1rem;">
          <div style="font-size:0.82rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#5b6b82;">
            Classroom-ready practice
          </div>
          <div style="font-size:2rem;font-weight:800;line-height:1.1;color:#102033;margin-top:0.3rem;">
            {APP_TITLE}
          </div>
          <div style="font-size:1rem;line-height:1.55;color:#334155;margin-top:0.55rem;max-width:46rem;">
            {APP_DESCRIPTION}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_session_summary() -> None:
    summary = st.session_state.get("session_summary")
    if summary:
        st.success(summary)
        st.session_state["session_summary"] = None


def skill_status(unit_id: str, skill_id: str) -> str:
    return refresh_skill_status(unit_id, skill_id)


def skill_progress_caption(unit_id: str, skill_id: str) -> str:
    progress = skill_progress(unit_id, skill_id)
    points = skill_mastery_points(unit_id, skill_id)
    flawless_runs = int(progress.get("flawless_skill_challenge_runs", 0))
    unit_hits = int(progress.get("unit_test_correct_count", 0))
    return (
        f"Mastery credit {points}/3 • "
        f"Flawless challenges {flawless_runs} • "
        f"Correct chapter-test checks {unit_hits}"
    )


def skill_color(status: str) -> tuple[str, str]:
    colors = {
        "Mastered": ("#e8f7ef", "#146c43"),
        "Proficient": ("#e8f0ff", "#2758c7"),
        "Familiar": ("#fff1d6", "#a85e00"),
        "Attempted": ("#fde8dc", "#a04300"),
        "Not started": ("#f8fafc", "#64748b"),
    }
    return colors.get(status, colors["Not started"])


def render_status_badge(status: str) -> str:
    background, foreground = skill_color(status)
    return (
        f"<span style='display:inline-flex;align-items:center;padding:0.18rem 0.58rem;border-radius:999px;"
        f"background:{background};color:{foreground};font-size:0.8rem;font-weight:700;'>{status}</span>"
    )


def recommended_skill(unit: dict) -> dict | None:
    skills = unit.get("skills", [])
    if not skills:
        return None
    for desired_status in ("Not started", "Attempted", "Familiar", "Proficient", "Mastered"):
        for skill in skills:
            if skill_status(unit["unit_id"], skill["skill_id"]) == desired_status:
                return skill
    return skills[0]


def skill_tile_meta(status: str) -> tuple[str, str]:
    if status == "Mastered":
        return "ka-tile-mastered", ""
    if status == "Proficient":
        return "ka-tile-proficient", ""
    if status == "Familiar":
        return "ka-tile-familiar", ""
    if status == "Attempted":
        return "ka-tile-attempted", ""
    return "ka-tile-not-started", ""


def skill_short_description(skill: dict) -> str:
    description = polish_problem_text(str(skill.get("skill_description", "")))
    if not description:
        description = polish_problem_text(str(skill.get("skill_title", "")))
    description = normalize_text(description)
    if len(description) > 180:
        description = description[:177].rstrip() + "..."
    return description


def map_action_href(action: str, unit_id: str, skill_id: str | None = None) -> str:
    params = [("map_action", action), ("unit_id", unit_id)]
    if skill_id:
        params.append(("skill_id", skill_id))
    query = "&".join(f"{quote(str(key), safe='')}={quote(str(value), safe='')}" for key, value in params)
    return "?" + query


def course_map_tile_link(href: str, tile_class: str, symbol: str, title: str) -> str:
    escaped_href = html.escape(href, quote=True)
    escaped_title = html.escape(title, quote=True)
    escaped_symbol = html.escape(symbol)
    return (
        f"<a class='ka-tile-link' href='{escaped_href}' target='_self' title='{escaped_title}' aria-label='{escaped_title}'>"
        f"<span class='ka-tile {tile_class}'>{escaped_symbol}</span></a>"
    )


def handle_course_map_link_action(practice_bank: dict, corpus: dict) -> None:
    params: dict[str, str] = {}
    try:
        params = st.query_params.to_dict()
    except Exception:
        try:
            params = dict(st.query_params)
        except Exception:
            params = {}

    action = str(params.get("map_action", "")).strip()
    if not action:
        return

    unit_id = str(params.get("unit_id", "")).strip()
    skill_id = str(params.get("skill_id", "")).strip()
    unit = course_units(practice_bank).get(unit_id)
    launched = False

    if action == "start_skill" and unit and skill_id:
        for skill in unit.get("skills", []):
            if skill.get("skill_id") == skill_id:
                st.session_state["selected_unit_id"] = unit["unit_id"]
                st.session_state["saved_resume_session"] = None
                start_skill_session(unit, skill, corpus)
                launched = True
                break
    elif action == "start_unit_test" and unit:
        st.session_state["selected_unit_id"] = unit["unit_id"]
        st.session_state["saved_resume_session"] = None
        start_unit_test_session(unit, corpus)
        launched = True

    try:
        st.query_params.clear()
    except Exception:
        pass

    if launched:
        st.rerun()


def inject_app_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --ka-navy: #0f2546;
          --ka-muted: #5f6f86;
          --ka-border: #d6dfeb;
          --ka-panel: #ffffff;
          --ka-blue: #1865f2;
          --ka-lilac: #9f96d8;
          --ka-orange: #c26a1b;
          --ka-purple: #5440a8;
          --ka-gray-tile: #f1f5fb;
        }
        .stApp {
          background: radial-gradient(1200px 600px at 10% -10%, #eef4ff 0%, #f8fbff 38%, #ffffff 72%);
        }
        .main .block-container {
          max-width: 1200px;
          padding-top: 1.25rem;
          padding-bottom: 2.5rem;
        }
        [data-testid="stMetric"] {
          background: #ffffff;
          border: 1px solid var(--ka-border);
          border-radius: 16px;
          padding: 0.65rem 0.8rem;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
          color: var(--ka-navy);
        }
        .ka-map-shell {
          display: grid;
          gap: 1rem;
          margin-top: 0.55rem;
        }
        .ka-unit-card {
          border: 1px solid var(--ka-border);
          border-radius: 20px;
          background: var(--ka-panel);
          padding: 1rem 1rem 0.95rem 1rem;
          box-shadow: 0 8px 22px rgba(15, 37, 70, 0.04);
        }
        .ka-unit-card-highlight {
          background: linear-gradient(180deg, #f3f8ff 0%, #eef4ff 100%);
          border-color: #c8d9f8;
          box-shadow: 0 10px 24px rgba(24, 101, 242, 0.1);
        }
        .ka-unit-head {
          display: grid;
          grid-template-columns: auto 1fr auto;
          gap: 0.8rem;
          align-items: baseline;
          margin-bottom: 0.65rem;
        }
        .ka-unit-label {
          font-size: 1.65rem;
          font-weight: 800;
          color: var(--ka-navy);
          line-height: 1;
          white-space: nowrap;
        }
        .ka-unit-title {
          color: #334155;
          font-size: 1.1rem;
          font-weight: 700;
          line-height: 1.2;
        }
        .ka-unit-meta {
          color: var(--ka-muted);
          font-size: 0.9rem;
          font-weight: 700;
          white-space: nowrap;
        }
        .ka-grid {
          display: flex;
          flex-wrap: wrap;
          gap: 0.45rem;
          margin: 0.45rem 0 0.2rem 0;
        }
        .ka-tile {
          width: 34px;
          height: 34px;
          border-radius: 9px;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          font-size: 0.98rem;
          font-weight: 800;
          user-select: none;
          border: 2px solid #c9d4e4;
          color: #4c5d77;
          background: #ffffff;
        }
        .ka-tile-link {
          display: inline-flex;
          text-decoration: none !important;
          outline: none;
        }
        .ka-tile-link:hover .ka-tile {
          transform: translateY(-1px);
          box-shadow: 0 2px 8px rgba(24, 101, 242, 0.16);
        }
        .ka-tile-link:focus-visible .ka-tile {
          box-shadow: 0 0 0 3px rgba(24, 101, 242, 0.35);
        }
        .ka-tile-not-started {
          border-color: #b8c4d6;
          background: #ffffff;
          color: #8a97ab;
        }
        .ka-tile-attempted {
          border-color: #d07a25;
          color: transparent;
          background: linear-gradient(180deg, #ffffff 0%, #ffffff 67%, #e38a2e 67%, #e38a2e 100%);
        }
        .ka-tile-familiar {
          border-color: #c7a32b;
          color: transparent;
          background: linear-gradient(180deg, #ffffff 0%, #ffffff 34%, #f1cc58 34%, #f1cc58 100%);
        }
        .ka-tile-proficient {
          border-color: #9a8ce0;
          background: #c8b9ff;
          color: transparent;
        }
        .ka-tile-mastered {
          border-color: #5642a9;
          background: #5642a9;
          color: transparent;
        }
        .ka-tile-chapter-test {
          border-color: #a9b6ca;
          background: var(--ka-gray-tile);
          color: #425a84;
        }
        .ka-unit-divider {
          height: 1px;
          background: #e4ebf5;
          margin: 0.95rem 0 0.2rem 0;
        }
        .ka-section-caption {
          color: var(--ka-muted);
          font-size: 0.88rem;
          font-weight: 700;
          letter-spacing: 0.02em;
        }
        .ka-action-row {
          margin: 0.55rem 0 0.2rem 0;
        }
        @media (max-width: 820px) {
          .ka-unit-head {
            grid-template-columns: 1fr;
            gap: 0.25rem;
          }
          .ka-unit-label {
            font-size: 1.4rem;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_course_map(practice_bank: dict, corpus: dict) -> None:
    st.subheader("Course Map")
    st.caption("First-attempt scoring is active: a point is awarded only when the first graded attempt is correct.")

    units = ordered_units(practice_bank)
    recommended_unit_id = None
    for unit in units:
        mastered_count = sum(1 for skill in unit["skills"] if skill_status(unit["unit_id"], skill["skill_id"]) == "Mastered")
        if mastered_count < len(unit["skills"]):
            recommended_unit_id = unit["unit_id"]
            break

    st.markdown("<div class='ka-map-shell'>", unsafe_allow_html=True)
    for unit in units:
        skill_states = []
        for skill in unit["skills"]:
            status = skill_status(unit["unit_id"], skill["skill_id"])
            skill_states.append((skill, status))

        mastered_count = sum(1 for _, status in skill_states if status == "Mastered")
        progress_pct = int(round((mastered_count / len(skill_states)) * 100)) if skill_states else 0
        highlight = " ka-unit-card-highlight" if unit["unit_id"] == recommended_unit_id else ""
        tile_markup = []
        for skill, status in skill_states:
            tile_class, symbol = skill_tile_meta(status)
            description = skill_short_description(skill)
            hover_text = f"{skill['skill_title']} • {status}"
            if description:
                hover_text += f" \u2022 {description}"
            tile_markup.append(
                course_map_tile_link(
                    map_action_href("start_skill", unit["unit_id"], skill["skill_id"]),
                    tile_class,
                    symbol,
                    hover_text,
                )
            )

        test_score = best_unit_test_score(unit["unit_id"])
        test = unit.get("unit_test", {})
        test_total = len(test.get("problems", []))
        test_title = test.get("title", "Unit Test")
        test_meta = (
            f"Best {test_score}/{test_total}" if test_score is not None and test_total else "Not started"
        )
        tile_markup.append(
            course_map_tile_link(
                map_action_href("start_unit_test", unit["unit_id"]),
                "ka-tile-chapter-test",
                "⚡",
                f"{test_title} • {test_meta}",
            )
        )
        unit_description = str(unit.get("description", "")).strip()
        description_markup = (
            f"<div class='ka-unit-description'>{html.escape(unit_description)}</div>"
            if unit_description
            else ""
        )

        st.markdown(
            f"""
            <div class='ka-unit-card{highlight}'>
              <div class='ka-unit-head'>
                <div class='ka-unit-label'>{html.escape(chapter_label(unit))}</div>
                {description_markup}
                <div class='ka-unit-title'>{html.escape(unit['title'])}</div>
                <div class='ka-unit-meta'>{mastered_count}/{len(skill_states)} mastered • {progress_pct}%</div>
              </div>
              <div class='ka-grid'>{''.join(tile_markup)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        next_skill = recommended_skill(unit)
        action_col, test_col = st.columns([1.7, 1.0])
        if next_skill:
            next_status = skill_status(unit["unit_id"], next_skill["skill_id"])
            cta = "Start next skill" if next_status == "Not started" else "Continue next skill"
            with action_col:
                if st.button(f"{cta}: {next_skill['skill_title']}", key=f"map_next_skill_{unit['unit_id']}", use_container_width=True):
                    st.session_state["selected_unit_id"] = unit["unit_id"]
                    st.session_state["saved_resume_session"] = None
                    start_skill_session(unit, next_skill, corpus)
                    st.rerun()
        with test_col:
            if st.button("Take group test", key=f"map_unit_test_{unit['unit_id']}", use_container_width=True):
                st.session_state["selected_unit_id"] = unit["unit_id"]
                st.session_state["saved_resume_session"] = None
                start_unit_test_session(unit, corpus)
                st.rerun()

        with st.expander(f"View {chapter_label(unit)} skills", expanded=False):
            sections = ", ".join(unit.get("section_refs", []))
            if sections:
                st.markdown(f"<div class='ka-section-caption'>Sections: {html.escape(sections)}</div>", unsafe_allow_html=True)
            for skill, status in skill_states:
                label_col, badge_col, action_col = st.columns([4.8, 1.2, 1.4])
                with label_col:
                    st.markdown(f"**{skill['skill_title']}**")
                    st.caption(skill_progress_caption(unit["unit_id"], skill["skill_id"]))
                with badge_col:
                    st.markdown(render_status_badge(status), unsafe_allow_html=True)
                with action_col:
                    button_text = "Practice" if status == "Not started" else "Continue"
                    if st.button(button_text, key=f"map_skill_{unit['unit_id']}_{skill['skill_id']}", use_container_width=True):
                        st.session_state["selected_unit_id"] = unit["unit_id"]
                        st.session_state["saved_resume_session"] = None
                        start_skill_session(unit, skill, corpus)
                        st.rerun()
                st.markdown("<div class='ka-unit-divider'></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_result_feedback() -> None:
    feedback = st.session_state.get("result_feedback")
    if not feedback:
        return

    status = feedback["status"]
    message = feedback.get("body") or feedback.get("title") or ""
    if status == "correct":
        st.success(message or "Correct. Keep going.")
    elif status == "incorrect":
        st.error(message or "Not quite. Try another answer.")
    elif status == "summary":
        st.success(message or "Session complete.")
    else:
        st.info(message or "Review the prompt and try again.")
    if feedback.get("latex"):
        st.latex(feedback["latex"])


def find_skill_title(practice_bank: dict, skill_id: str | None) -> str:
    if not skill_id:
        return "Saved practice"
    for unit in ordered_units(practice_bank):
        for skill in unit.get("skills", []):
            if skill["skill_id"] == skill_id:
                return skill["skill_title"]
    return skill_id


def find_unit_label(practice_bank: dict, unit_id: str | None) -> str:
    if not unit_id:
        return "Course"
    unit = course_units(practice_bank).get(unit_id)
    if not unit:
        return unit_id
    return chapter_label(unit)


def render_resume_card(practice_bank: dict, corpus: dict) -> None:
    saved = st.session_state.get("saved_resume_session")
    if not isinstance(saved, dict):
        return

    if saved.get("session_kind") == "unit_test":
        unit = course_units(practice_bank).get(saved.get("unit_id"))
        skill_name = unit.get("unit_test", {}).get("title", "Unit Test") if unit else "Unit Test"
    else:
        skill_name = find_skill_title(practice_bank, saved.get("skill_id"))
    unit_name = find_unit_label(practice_bank, saved.get("unit_id"))
    problem_index = int(saved.get("problem_index", 0)) + 1
    total = len(saved.get("problems") or [])
    with st.container(border=True):
        st.markdown("**Resume practice**")
        st.caption(f"{unit_name} | {skill_name} | Problem {problem_index}/{total}")
        if st.button("Resume saved session", key="resume_saved_session", use_container_width=True):
            if resume_saved_session(corpus):
                st.rerun()


def render_active_session(practice_bank: dict) -> None:
    unit = get_unit(practice_bank)
    current_problem = st.session_state["current_problem"]
    source_skill_id = current_problem.get("source_skill_id")
    skill = get_skill(unit, source_skill_id) if source_skill_id else get_skill(unit)
    badge = ""
    if unit and skill:
        badge = render_status_badge(skill_status(unit["unit_id"], skill["skill_id"]))

    st.markdown(
        f"""
        <div style="padding:1.1rem 1.2rem;border:1px solid #d9e1ec;border-radius:20px;background:#ffffff;">
          <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#64748b;">
            {find_unit_label(practice_bank, st.session_state.get("selected_unit_id"))}
          </div>
          <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-top:0.35rem;">
            <div style="font-size:1.4rem;font-weight:800;color:#0f172a;">
              {current_session_label(practice_bank)}
            </div>
            {badge}
          </div>
          <div style="font-size:0.95rem;color:#475569;margin-top:0.45rem;">
            Problem {st.session_state['current_problem_index'] + 1} of {active_session_total()} ·
            Current score {st.session_state['current_session_score']}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("just_restored_session"):
        st.info("Saved progress restored. You can continue where you left off.")
        st.session_state["just_restored_session"] = False

    render_result_feedback()
    render_session_progress_strip()
    if st.session_state.get("current_session_kind") == "unit_test" and current_problem.get("source_skill_title"):
        st.caption(f"Skill check: {current_problem['source_skill_title']}")
    render_answer_input(practice_bank)
    render_stepwise_hint_controls(current_problem)
    render_refresher_panel(st.session_state["current_problem_context"])


def render_session_progress_strip() -> None:
    total = active_session_total()
    if total <= 0:
        return

    current_index = st.session_state.get("current_problem_index", 0)
    problems = st.session_state.get("current_session_problems", [])
    first_attempt_outcomes = st.session_state.get("current_session_first_attempt_outcomes", {})
    dots = []
    for idx in range(total):
        if idx < current_index:
            problem_id = problems[idx].get("problem_id") if idx < len(problems) and isinstance(problems[idx], dict) else None
            if first_attempt_outcomes.get(problem_id, True):
                dots.append("<span class='lap-dot lap-dot-complete'></span>")
            else:
                dots.append("<span class='lap-dot lap-dot-recovered'></span>")
        elif idx == current_index:
            dots.append("<span class='lap-dot lap-dot-current'></span>")
        else:
            dots.append("<span class='lap-dot'></span>")

    st.markdown(
        f"""
        <style>
        .lap-progress {{
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:1rem;
            padding:0.95rem 0.25rem 0.2rem 0.25rem;
        }}
        .lap-progress-copy {{
            color:#5f6f83;
            font-size:0.95rem;
            font-weight:600;
        }}
        .lap-dot-row {{
            display:flex;
            align-items:center;
            gap:0.45rem;
        }}
        .lap-dot {{
            width:11px;
            height:11px;
            border-radius:999px;
            background:#d7e1ee;
        }}
        .lap-dot-current {{
            background:#1865f2;
            transform:scale(1.12);
        }}
        .lap-dot-complete {{
            background:#22a447;
        }}
        .lap-dot-recovered {{
            background:#d97706;
        }}
        </style>
        <div class="lap-progress">
          <div class="lap-progress-copy">Problem {current_index + 1} of {total}</div>
          <div class="lap-dot-row">{''.join(dots)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def append_answer_symbol(symbol: str) -> None:
    st.session_state["answer_buffer"] = st.session_state.get("answer_buffer", "") + symbol


def backspace_answer_symbol() -> None:
    st.session_state["answer_buffer"] = st.session_state.get("answer_buffer", "")[:-1]


def clear_answer_buffer() -> None:
    st.session_state["answer_buffer"] = ""


def set_answer_choice(choice: str) -> None:
    st.session_state["answer_choice"] = choice


def clear_answer_choice() -> None:
    st.session_state["answer_choice"] = ""


def insert_matrix_example() -> None:
    st.session_state["answer_buffer"] = "[1,2;3,4]"


def toggle_answer_sign() -> None:
    current = st.session_state.get("answer_buffer", "")
    st.session_state["answer_buffer"] = current[1:] if current.startswith("-") else f"-{current}"


def detect_answer_mode(problem: dict) -> str:
    if is_textual_multiple_choice_problem(problem):
        return "multiple_choice"

    checker = problem.get("checker", "")
    if checker in {"variable_assignment", "line_parameters", "pair_values"}:
        return "variables"
    if checker in {"free_text", "text_exact"}:
        return "expression"
    if checker == "vector_exact":
        return "vector"
    if checker == "matrix_exact":
        input_type = str(problem.get("input_type", ""))
        if input_type.startswith("vector"):
            return "vector"
        solution = problem.get("computable_solution")
        flattened = flatten_vector_solution(solution)
        if flattened is not None:
            return "vector"
        return "matrix"
    if checker == "vector_multiple":
        return "vector"
    if checker == "boolean_keyword":
        return "expression"
    if checker == "scalar_set":
        return "set_or_span"
    if checker == "scalar_exact":
        return "basic_numeric"

    input_type = problem.get("input_type")
    if input_type == "scalar":
        return "basic_numeric"
    if isinstance(input_type, str) and input_type.startswith("vector"):
        return "vector"
    if isinstance(input_type, str) and input_type.startswith("matrix"):
        return "matrix"

    text = " ".join(
        [
            problem.get("problem_statement", ""),
            problem.get("latex_problem", ""),
            problem.get("expected_skill", ""),
            " ".join(problem.get("concept_tags", [])),
        ]
    ).lower()

    if "begin{bmatrix}" in text or "matrix" in text:
        return "matrix"
    if any(token in text for token in ["solve the system", "x +", "y =", "x=", " t(x, y)", "t(x,y)"]):
        return "variables"
    if any(token in text for token in ["vector", "proj_", "proj", "coordinates", "span", "v_1", "v1="]):
        return "vector"
    if any(token in text for token in ["sqrt", "pi", "lambda", "λ", "eigenvalue", "eigenvector", "polynomials"]):
        return "expression"
    if any(token in text for token in ["span\\{", "kernel", "set of all polynomials", "linear space"]):
        return "set_or_span"
    return "basic_numeric"


def expected_variables(problem: dict) -> list[str]:
    text = " ".join([problem.get("problem_statement", ""), problem.get("latex_problem", "")])
    variables = []
    for name in ["x", "y", "z", "x1", "x2", "x3", "x4", "x5", "x_1", "x_2", "x_3", "x_4", "x_5"]:
        if re.search(rf"(?<![A-Za-z_]){re.escape(name)}(?![A-Za-z0-9_])", text):
            variables.append(name)
    return variables or ["x", "y"]


def format_hint_for_mode(answer_mode: str, problem: dict) -> str:
    if problem.get("checker") == "text_exact":
        return "Follow the format shown in the prompt and keep each equation or statement compact."
    if problem.get("checker") == "boolean_keyword":
        accepted = problem.get("answer_key", {}).get("accepted", [])
        if any("no solution" in token.lower() for token in accepted):
            return "Type an answer like no solution or inconsistent."
        if any("infinitely many" in token.lower() for token in accepted):
            return "Type an answer like infinitely many solutions."
    if answer_mode == "variables":
        variables = expected_variables(problem)
        return "Type answers like " + ", ".join(f"{name}=..." for name in variables)
    if answer_mode == "matrix":
        return "Type matrices like [1,2;3,4] with commas between entries and semicolons between rows."
    if answer_mode == "vector":
        return "Type vectors or coordinates like [3,-1] or [1,2,3]."
    if answer_mode == "expression":
        return "Type a mathematical expression like sqrt(5), (3+2)/4, or lambda=3."
    if answer_mode == "set_or_span":
        return "Type the answer in plain text using brackets, commas, and semicolons when needed."
    return "Type your answer normally. You can also use the helper buttons below."


TEXTUAL_CHOICE_INPUT_TYPES = {"scalar", "multiple_choice"}
TEXTUAL_CHOICE_CHECKERS = {"multiple_choice", "free_text"}


def _plainify_choice_matrices(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        rows = [row.strip() for row in re.split(r"\\\\", body) if row.strip()]
        parsed_rows = [[cell.strip() for cell in row.split("&")] for row in rows]
        if not parsed_rows:
            return "[]"
        if len(parsed_rows) == 1:
            return "(" + ", ".join(parsed_rows[0]) + ")"
        if all(len(row) == 1 for row in parsed_rows):
            return "[" + ", ".join(row[0] for row in parsed_rows) + "]"
        return "[" + "; ".join(", ".join(row) for row in parsed_rows) + "]"

    return re.sub(r"\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}", replace, text, flags=re.DOTALL)


def _plain_choice_text(value: Any) -> str:
    text = _plainify_choice_matrices("" if value is None else str(value))
    text = _plainify_latex_text(text)
    text = text.replace("$", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" .")


def _choice_key(value: str) -> str:
    normalized = value.lower()
    normalized = normalized.replace("<=", " le ").replace(">=", " ge ")
    normalized = normalized.replace("<", " lt ").replace(">", " gt ").replace("=", " eq ")
    return re.sub(r"[^a-z0-9]+", "", normalized)


def _strip_leading_choice_marker(value: str) -> str:
    return re.sub(r"^\s*[A-E]\)\s*", "", str(value)).strip()


def _canonical_choice_answer(problem: dict) -> str:
    accepted = problem.get("answer_key", {}).get("accepted", [])
    raw = ""
    for candidate in accepted:
        candidate_text = _plain_choice_text(candidate)
        if candidate_text:
            raw = candidate_text
            break
    if not raw:
        raw = _plain_choice_text(problem.get("computable_solution", ""))
    if not raw:
        raw = "No answer provided"

    lower = raw.lower()
    exact_map = {
        "yes": "Yes",
        "no": "No",
        "true": "True",
        "false": "False",
        "independent": "Independent",
        "dependent": "Dependent",
        "orthogonal": "Orthogonal",
        "orthonormal": "Orthonormal",
        "neither": "Neither",
        "stable": "Stable",
        "unstable": "Unstable",
        "saddle": "Saddle",
        "neutral": "Neutral",
        "spiral in": "Spiral In",
        "spiral out": "Spiral Out",
        "nodal sink": "Nodal Sink",
        "nodal source": "Nodal Source",
        "preserves": "Preserves",
        "reverse": "Reverses",
        "reverses": "Reverses",
        "invertible": "Invertible",
        "not invertible": "Not Invertible",
    }
    if lower.startswith("yes,"):
        return "Yes"
    if lower.startswith("no,"):
        return "No"
    if lower.startswith("true"):
        return "True"
    if lower.startswith("false"):
        return "False"
    if lower in exact_map:
        return exact_map[lower]
    if "not invertible" in lower:
        return "Not Invertible"
    if "no solution" in lower or "inconsistent" in lower:
        return "No solution"
    if "infinitely many" in lower:
        return "Infinitely many solutions"
    if "exactly one" in lower or "unique solution" in lower:
        return "Exactly one unique solution"
    if "coincident" in lower:
        return "Coincident / same object"
    if "entire r^3" in lower or "3d space" in lower:
        return "Entire R^3"
    if "no intersection" in lower:
        return "No intersection"
    if lower in {"point", "a point"}:
        return "A point"
    if lower in {"line", "a line"}:
        return "A line"
    if lower in {"plane", "a plane"}:
        return "A plane"
    if lower.startswith("a line in the xy-plane"):
        return "A line in the xy-plane"
    if lower.startswith("a plane parallel to the yz-plane"):
        return "A plane parallel to the yz-plane"
    dim_match = re.fullmatch(r"(-?\d+)\s*[×x]\s*(-?\d+)", lower.replace(" ", ""))
    if dim_match:
        return f"{dim_match.group(1)}x{dim_match.group(2)}"
    return raw


def _choice_family(problem: dict, correct: str) -> str:
    context = " ".join(
        [
            problem.get("question", ""),
            problem.get("problem_statement", ""),
            problem.get("expected_skill", ""),
            " ".join(problem.get("concept_tags", [])),
            correct,
        ]
    ).lower()

    if "row operation" in context or "r_" in context or "->" in correct or "<->" in correct:
        return "row_operation"
    if correct in {"Yes", "No"}:
        return "yes_no"
    if correct in {"True", "False"}:
        return "true_false"
    if correct in {"No solution", "Infinitely many solutions", "Exactly one unique solution"}:
        return "solution_count"
    matrix_identity_answers = {"A", "A^T", "I", "B^T A^T", "(A^T)^-1", "A^T A x = A^T b", "A^T b", "Skew-symmetric"}
    if correct in matrix_identity_answers or any(
        token in context
        for token in ["transpose", "normal equations", "(ab)^t", "a^t", "a^{-1}", "inverse", "skew-symmetric"]
    ):
        return "matrix_identity"
    if correct in {"Independent", "Dependent"} or "linearly independent" in context:
        return "independence"
    if correct in {"Orthogonal", "Orthonormal", "Neither"} or "orthogonal" in context or "orthonormal" in context:
        return "orthogonality"
    if correct in {"Preserves", "Reverses"} or "orientation" in context:
        return "orientation"
    if correct in {"Stable", "Unstable", "Saddle", "Neutral", "Spiral In", "Spiral Out", "Nodal Sink", "Nodal Source"}:
        return "stability"
    if correct.lower() in {"geometric", "algebraic"} or "multiplicity" in context:
        return "multiplicity"
    if correct in {"Center/Ellipses"} or "phase portrait" in context:
        return "phase_portrait"
    if re.fullmatch(r"-?\d+", correct) and any(
        token in context
        for token in [
            "dimension",
            "nullity",
            "rank",
            "free variable",
            "free variables",
            "how many",
            "number of",
            "rows",
            "columns",
        ]
    ):
        return "numeric"
    geometry_pattern = r"\b(intersection|intersect|parallel|coincident|point|line|plane)\b"
    if correct in {"A point", "A line", "A plane", "No intersection", "Entire R^3", "Coincident / same object"} or re.search(
        geometry_pattern, context
    ):
        return "geometry"
    if correct in {"Invertible", "Not Invertible"} or "invertible" in context:
        return "invertibility"
    if correct in {"tr(A)", "det(A)", "2a"} or "characteristic polynomial" in context or ("trace" in context and "matrix" in context):
        return "spectral_formula"
    if correct in {"< 1", "> 1", "= 1"} or "lambda_max" in context or "strictly stable" in context:
        return "stability_threshold"
    lower_correct = correct.lower()
    if re.match(r"^\d+\s+(rows?|variables?)\b", lower_correct) or re.match(r"^\d+\s+free variables?\b", lower_correct):
        return "numeric"
    variable_pair_pattern = r"\bx_?\d+\s*(?:,|and)\s*x_?\d+\b"
    if "=" not in correct and re.search(variable_pair_pattern, lower_correct):
        return "variable_names"
    if "->" in correct or "=" in correct or re.search(r"\bv_?\d+\b", lower_correct):
        return "symbolic_assignment"
    if re.fullmatch(r"-?\d+", correct) or re.fullmatch(r"-?\d+\s*[×x]\s*-?\d+", correct) or any(
        token in context for token in ["rank", "dimension", "how many", "free variable", "variables", "rows"]
    ):
        return "numeric"
    return "generic"


def _choice_bucket(option: str) -> str:
    text = _plain_choice_text(option)
    lower = text.lower()
    if "->" in text or "<->" in text:
        return "row_operation"
    if re.fullmatch(r"-?\d+", lower):
        return "numeric"
    if re.fullmatch(r"-?\d+\s*[×x]\s*-?\d+", lower):
        return "dimension"
    if "=" in text or re.search(r"\bx_?\d+\b", lower):
        return "symbolic"
    if len(text.split()) <= 3:
        return "short_text"
    return "phrase"


def _row_operation_distractors() -> list[str]:
    return [
        "R_1 <-> R_2",
        "R_1 -> R_1 + R_2",
        "R_1 -> R_1 - R_2",
        "R_2 -> R_2 + R_1",
        "R_2 -> R_2 - R_1",
        "R_1 -> (1/2)R_1",
        "R_2 -> (1/2)R_2",
        "R_2 -> R_2 - 3R_1",
    ]


def _numeric_distractor_pool(correct: str) -> list[str]:
    match = re.search(r"-?\d+", correct)
    if not match:
        return []
    value = int(match.group())
    allow_negative = "-" in correct
    prefix = correct[: match.start()].strip()
    suffix = correct[match.end() :].strip()
    options: list[str] = []
    for delta in (-2, -1, 1, 2):
        candidate = value + delta
        if candidate < 0 and not allow_negative:
            continue
        if suffix and "free variable" in suffix.lower() and candidate < 0:
            continue
        if suffix and ("row" in suffix.lower() or "variable" in suffix.lower()) and candidate < 0:
            continue
        rebuilt = f"{prefix} {candidate} {suffix}".strip()
        options.append(re.sub(r"\s+", " ", rebuilt))
    return options


def _symbolic_distractor_pool(correct: str) -> list[str]:
    options: list[str] = []
    first_number = re.search(r"-?\d+", correct)
    if first_number:
        value = int(first_number.group())
        for delta in (-1, 1):
            replacement = str(value + delta)
            options.append(correct[: first_number.start()] + replacement + correct[first_number.end() :])
    if "=" in correct:
        options.append(correct.replace(" + ", " - ", 1))
        options.append(correct.replace(" - ", " + ", 1))
    return options


def _variable_name_distractor_pool(correct: str) -> list[str]:
    indices = [int(match) for match in re.findall(r"\bx_?(\d+)\b", correct.lower())]
    upper = max(indices) if indices else 4
    upper = max(upper, 4)
    options: list[str] = []
    for first in range(1, upper + 1):
        for second in range(first + 1, upper + 1):
            options.append(f"x_{first} and x_{second}")
    options.append("No free variables")
    return options


def _family_distractor_pool(family: str, correct: str) -> list[str]:
    if family == "yes_no":
        return ["Yes", "No", "Cannot be determined", "Sometimes"]
    if family == "true_false":
        return ["True", "False", "Cannot be determined", "Both"]
    if family == "solution_count":
        return ["No solution", "Infinitely many solutions", "Exactly one unique solution", "Cannot be determined"]
    if family == "invertibility":
        return ["Invertible", "Not Invertible", "Singular", "Cannot be determined"]
    if family == "independence":
        return ["Independent", "Dependent", "Cannot be determined", "Neither"]
    if family == "orthogonality":
        return ["Orthogonal", "Orthonormal", "Neither", "Cannot be determined"]
    if family == "orientation":
        return ["Preserves", "Reverses", "Collapses the space", "Cannot be determined"]
    if family == "stability":
        return ["Stable", "Unstable", "Saddle", "Neutral", "Spiral In", "Spiral Out", "Nodal Sink", "Nodal Source"]
    if family == "multiplicity":
        return ["geometric", "algebraic", "arithmetic", "spectral"]
    if family == "phase_portrait":
        return ["Center/Ellipses", "Spiral In", "Spiral Out", "Saddle", "Nodal Sink", "Nodal Source"]
    if family == "geometry":
        return ["A point", "A line", "A plane", "No intersection", "Entire R^3", "Coincident / same object", "Parallel"]
    if family == "row_operation":
        return _row_operation_distractors()
    if family == "matrix_identity":
        return ["A", "A^T", "I", "B^T A^T", "(A^T)^-1", "A^T A x = A^T b", "A^T b"]
    if family == "variable_names":
        return _variable_name_distractor_pool(correct)
    if family == "spectral_formula":
        return ["tr(A)", "det(A)", "2a", "0", "1"]
    if family == "stability_threshold":
        return ["< 1", "> 1", "= 1", "Cannot be determined"]
    if family == "numeric":
        return _numeric_distractor_pool(correct) + ["Cannot be determined"]
    if family == "symbolic_assignment":
        return _symbolic_distractor_pool(correct)
    return [
        "Yes",
        "No",
        "No solution",
        "Infinitely many solutions",
        "Exactly one unique solution",
        "Cannot be determined",
    ]


@lru_cache(maxsize=1)
def _textual_choice_catalog() -> dict[str, Any]:
    by_skill: dict[str, list[str]] = {}
    by_skill_family: dict[str, dict[str, list[str]]] = {}
    by_family: dict[str, list[str]] = {}
    global_answers: list[str] = []

    if not PRACTICE_BANK_PATH.exists():
        return {"by_skill": by_skill, "by_skill_family": by_skill_family, "by_family": by_family, "global": global_answers}

    practice_bank = json.loads(PRACTICE_BANK_PATH.read_text(encoding="utf-8"))
    for unit in (practice_bank.get("chapters") or {}).values():
        for skill in unit.get("skills", []):
            skill_id = str(skill.get("skill_id", ""))
            for problem in skill.get("problems", []):
                if problem.get("input_type") not in TEXTUAL_CHOICE_INPUT_TYPES:
                    continue
                if problem.get("checker") not in TEXTUAL_CHOICE_CHECKERS:
                    continue
                answer = _canonical_choice_answer(problem)
                family = _choice_family(problem, answer)
                if skill_id not in by_skill:
                    by_skill[skill_id] = []
                if answer not in by_skill[skill_id]:
                    by_skill[skill_id].append(answer)

                if skill_id not in by_skill_family:
                    by_skill_family[skill_id] = {}
                if family not in by_skill_family[skill_id]:
                    by_skill_family[skill_id][family] = []
                if answer not in by_skill_family[skill_id][family]:
                    by_skill_family[skill_id][family].append(answer)

                if family not in by_family:
                    by_family[family] = []
                if answer not in by_family[family]:
                    by_family[family].append(answer)

                if answer not in global_answers:
                    global_answers.append(answer)

    return {"by_skill": by_skill, "by_skill_family": by_skill_family, "by_family": by_family, "global": global_answers}


def _unique_choice_list(items: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = _plain_choice_text(item)
        if not cleaned:
            continue
        key = _choice_key(cleaned)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(cleaned)
    return unique


def _build_choice_options(problem: dict, correct: str) -> list[str]:
    family = _choice_family(problem, correct)
    catalog = _textual_choice_catalog()
    by_skill = catalog.get("by_skill", {})
    by_skill_family = catalog.get("by_skill_family", {})
    by_family = catalog.get("by_family", {})
    skill_id = str(problem.get("skill_id", ""))
    skill_family_answers = by_skill_family.get(skill_id, {}).get(family, [])

    candidates: list[str] = []
    candidates.extend(_family_distractor_pool(family, correct))
    if family == "row_operation":
        candidates.extend(skill_family_answers)
        candidates.extend(by_family.get(family, []))
        candidates.extend(by_skill.get(skill_id, []))
    elif family == "symbolic_assignment":
        candidates.extend(skill_family_answers)
    elif family == "matrix_identity":
        candidates.extend(skill_family_answers)
        candidates.extend(by_family.get(family, []))
    elif family == "numeric":
        candidates.extend(skill_family_answers)
    elif family == "geometry":
        candidates.extend(skill_family_answers)
        candidates.extend(by_family.get(family, []))
    else:
        candidates.extend(by_family.get(family, []))

    deduped = _unique_choice_list([correct, *candidates])
    correct_clean = _plain_choice_text(correct) or "No answer provided"
    correct_key = _choice_key(correct_clean)
    distractors = [option for option in deduped if _choice_key(option) != correct_key]

    bucket = _choice_bucket(correct_clean)
    same_bucket = [option for option in distractors if _choice_bucket(option) == bucket]
    other_bucket = [option for option in distractors if _choice_bucket(option) != bucket]

    seed = f"{problem.get('problem_id', 'mc')}::{family}"
    rng = random.Random(seed)
    rng.shuffle(same_bucket)
    rng.shuffle(other_bucket)
    picked = same_bucket + other_bucket

    selected = [correct_clean, *picked[:3]]
    if len(selected) < 4:
        fallback = _unique_choice_list([*_family_distractor_pool(family, correct_clean), "Cannot be determined", "None of the above"])
        for option in fallback:
            if len(selected) >= 4:
                break
            if _choice_key(option) not in {_choice_key(existing) for existing in selected}:
                selected.append(option)

    while len(selected) < 4:
        selected.append(f"Option {len(selected) + 1}")

    final_options = _unique_choice_list(selected)
    while len(final_options) < 4:
        filler = f"Option {len(final_options) + 1}"
        if _choice_key(filler) not in {_choice_key(item) for item in final_options}:
            final_options.append(filler)

    rng = random.Random(problem.get("problem_id", "mc"))
    rng.shuffle(final_options)
    if correct_clean not in final_options:
        final_options[0] = correct_clean
    return final_options[:4]


def _explicit_choice_payload(problem: dict) -> dict[str, Any] | None:
    options = problem.get("options", [])
    if not isinstance(options, list) or not options:
        return None

    cleaned_options = []
    for option in options:
        cleaned = _plain_choice_text(_strip_leading_choice_marker(str(option)))
        cleaned_options.append(cleaned or normalize_text(str(option)))

    correct_index = problem.get("correct_option_index")
    if not isinstance(correct_index, int):
        correct_letter = str(problem.get("correct_answer_letter", "")).strip().upper()
        if re.fullmatch(r"[A-Z]", correct_letter):
            correct_index = ord(correct_letter) - ord("A")
    if not isinstance(correct_index, int) or not (0 <= correct_index < len(cleaned_options)):
        return None

    return {
        "correct": cleaned_options[correct_index],
        "options": cleaned_options,
    }


def problem_player_choice_items(problem: dict) -> list[dict[str, str]]:
    payload = textual_choice_payload(problem)
    explicit_options = problem.get("options", [])
    if isinstance(explicit_options, list) and explicit_options and len(explicit_options) == len(payload["options"]):
        return [
            {
                "label": polish_problem_text(_strip_leading_choice_marker(str(label))),
                "value": normalize_text(value),
            }
            for label, value in zip(explicit_options, payload["options"])
        ]

    return [
        {
            "label": option,
            "value": normalize_text(option),
        }
        for option in payload["options"]
    ]


def use_streamlit_multiple_choice_renderer(problem: dict) -> bool:
    if detect_answer_mode(problem) != "multiple_choice":
        return False

    problem_id = str(problem.get("problem_id", "") or "")
    source_skill_id = str(problem.get("source_skill_id") or problem.get("skill_id") or "")
    return source_skill_id in {
        "chapter_01_skill_01",
        "chapter_01_skill_02",
        "chapter_01_skill_03",
        "chapter_01_skill_04",
        "chapter_01_skill_05",
        "chapter_02_skill_01",
        "chapter_02_skill_02",
        "chapter_02_skill_03",
        "chapter_02_skill_04",
        "chapter_02_skill_05",
        "chapter_03_skill_01",
        "chapter_03_skill_02",
        "chapter_03_skill_03",
        "chapter_03_skill_04",
        "chapter_03_skill_05",
        "chapter_04_skill_01",
        "chapter_04_skill_02",
        "chapter_04_skill_03",
        "chapter_04_skill_04",
        "chapter_04_skill_05",
    } or problem_id.startswith(
        ("g1_s1_", "g1_s2_", "g1_s3_", "g1_s4_", "g1_s5_", "g2_s1_", "g2_s2_", "g2_s3_", "g2_s4_", "g2_s5_", "g3_s1_", "g3_s2_", "g3_s3_", "g3_s4_", "g3_s5_", "g4_s1_", "g4_s2_", "g4_s3_", "g4_s4_", "g4_s5_")
    )


def render_streamlit_multiple_choice_problem(practice_bank: dict, problem: dict) -> None:
    problem_id = str(problem.get("problem_id", "") or "")
    prompt = polish_problem_text(str(problem.get("problem_statement", "") or problem.get("question", "")))
    starter_prompt = str(problem.get("starter_prompt", "") or "Choose the correct option.").strip()
    choice_items = problem_player_choice_items(problem)
    letters = [chr(ord("A") + index) for index in range(len(choice_items))]
    selection_key = f"streamlit_mc_selection_{problem_id}"

    with st.container(border=True):
        st.markdown(prompt)
        if starter_prompt and starter_prompt.lower() != "enter your answer below.":
            st.caption(starter_prompt)

    current_draft = str(st.session_state.get("problem_player_draft_by_id", {}).get(problem_id, "") or "")
    default_letter = next(
        (
            letter
            for letter, item in zip(letters, choice_items)
            if normalize_text(item["value"]) == normalize_text(current_draft)
        ),
        None,
    )

    if selection_key not in st.session_state and default_letter is not None:
        st.session_state[selection_key] = default_letter

    st.markdown("**Choose 1 answer**")
    for letter, item in zip(letters, choice_items):
        with st.container(border=True):
            st.markdown(f"**{letter}.**")
            st.markdown(item["label"])
            if st.session_state.get(selection_key) == letter:
                st.caption("Selected")

    radio_index = letters.index(default_letter) if default_letter in letters else None
    st.radio(
        "Answer choice",
        options=letters,
        index=radio_index,
        key=selection_key,
        label_visibility="collapsed",
    )

    clear_col, submit_col = st.columns(2)
    with clear_col:
        if st.button("Clear", key=f"streamlit_mc_clear_{problem_id}", use_container_width=True):
            st.session_state["problem_player_draft_by_id"].pop(problem_id, None)
            st.session_state.pop(selection_key, None)
            st.rerun()

    with submit_col:
        if st.button("Check answer", key=f"streamlit_mc_submit_{problem_id}", use_container_width=True, type="primary"):
            selected_letter = st.session_state.get(selection_key)
            if not selected_letter:
                st.warning("Choose an option before checking it.")
                return

            selected_map = {letter: item["value"] for letter, item in zip(letters, choice_items)}
            st.session_state["problem_player_draft_by_id"][problem_id] = selected_map[selected_letter]
            handle_problem_submission_result(
                practice_bank=practice_bank,
                problem=problem,
                normalized_prompt=normalize_text(selected_map[selected_letter]),
                evaluation={
                    "verdict": "correct" if check_multiple_choice_answer(problem, selected_map[selected_letter]) else "incorrect",
                    "render_latex": "",
                    "socratic_prompt": "",
                },
            )


def is_textual_multiple_choice_problem(problem: dict) -> bool:
    input_type = problem.get("input_type")
    if input_type not in TEXTUAL_CHOICE_INPUT_TYPES:
        return False

    checker = str(problem.get("checker", ""))
    if checker == "multiple_choice":
        return True
    if checker == "free_text" and input_type == "scalar":
        # Free-text scalar prompts are fragile for equivalent wording; present these as multiple choice.
        return True

    solution = problem.get("computable_solution")
    if checker == "scalar_exact" and isinstance(solution, int):
        q = " ".join(
            [
                problem.get("question", ""),
                problem.get("problem_statement", ""),
                problem.get("expected_skill", ""),
                " ".join(problem.get("concept_tags", [])),
            ]
        ).lower()
        return "use this code" in q or any(
            phrase in q
            for phrase in [
                "true or false",
                "yes or no",
                "geometric object",
                "what geometric",
                "relationship between",
                "what must matrix",
                "can the system",
                "solution set",
            ]
        )

    return input_type == "multiple_choice"


def textual_choice_payload(problem: dict) -> dict[str, Any]:
    explicit = _explicit_choice_payload(problem)
    if explicit is not None:
        return explicit

    correct = _canonical_choice_answer(problem)
    options = _build_choice_options(problem, correct)
    if correct not in options:
        options[0] = correct
    return {"correct": correct, "options": options[:4]}


def check_multiple_choice_answer(problem: dict, selected_choice: str) -> bool:
    payload = textual_choice_payload(problem)
    return normalize_text(selected_choice) == normalize_text(payload["correct"])


def build_keyboard_layout(answer_mode: str, problem: dict) -> list[list[str]]:
    base_rows = [
        ["7", "8", "9", "+", "-", "="],
        ["4", "5", "6", "*", "/", "^"],
        ["1", "2", "3", "(", ")", "."],
        ["0"],
    ]
    adaptive_rows: list[list[str]] = []

    if answer_mode == "variables":
        vars_for_problem = expected_variables(problem)
        adaptive_rows.append(vars_for_problem + [","])
    elif answer_mode == "vector":
        adaptive_rows.append(["[", "]", ",", ";"])
    elif answer_mode == "matrix":
        adaptive_rows.append(["[", "]", ",", ";"])
        adaptive_rows.append(["matrix example"])
    elif answer_mode == "expression":
        adaptive_rows.append(["sqrt(", "pi", "λ"])
    elif answer_mode == "set_or_span":
        adaptive_rows.append(["{", "}", "[", "]", ",", ";"])

    layout = []
    for row in base_rows:
        if answer_mode == "basic_numeric" and row == ["0"]:
            layout.append(["0", ".", "(", ")", "+/-"])
        elif row == ["0"]:
            layout.append(row)
        else:
            layout.append(row)
    layout.extend(adaptive_rows)
    return layout


def normalize_answer(answer_mode: str, raw_text: str) -> str:
    text = raw_text.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"\s*;\s*", "; ", text)
    text = re.sub(r"\s*=\s*", "=", text)
    text = text.replace("pi", "π")
    if answer_mode in {"matrix", "vector"}:
        text = text.replace("( ", "(").replace(" )", ")")
        text = text.replace("[ ", "[").replace(" ]", "]")
    return text


def validate_answer_format(answer_mode: str, raw_text: str, problem: dict) -> str | None:
    text = raw_text.strip()
    if not text:
        return "Enter an answer before checking it."

    if answer_mode == "variables":
        variables = expected_variables(problem)
        assignments = [name for name in variables if re.search(rf"\b{name}\s*=", text)]
        if not assignments:
            return "Use variable assignments like " + ", ".join(f"{name}=..." for name in variables) + "."
    if answer_mode in {"matrix", "vector"}:
        if text.count("[") != text.count("]"):
            return "Make sure your brackets are balanced."
        if "[" not in text or "]" not in text:
            return "Use bracket notation like [1,2] or [1,2;3,4]."
        if answer_mode == "matrix" and "," not in text:
            return "Matrix entries should use commas, for example [1,2;3,4]."
    return None


def parse_number(token: str) -> Fraction | None:
    token = token.strip().replace("π", "pi")
    if not token:
        return None
    try:
        return Fraction(token)
    except Exception:
        pass
    try:
        return Fraction(str(float(token)))
    except Exception:
        return None


def parse_bracket_vector(text: str) -> list[Fraction] | None:
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        text = "[" + text[1:-1] + "]"
    if not (text.startswith("[") and text.endswith("]")):
        return None
    inner = text[1:-1]
    parts = [part.strip() for part in re.split(r"[;,]", inner) if part.strip()]
    values = [parse_number(part) for part in parts]
    if not values or any(value is None for value in values):
        return None
    return values


def parse_bracket_matrix(text: str) -> list[list[Fraction]] | None:
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    inner = text[1:-1]
    row_texts: list[str] = []
    if ";" in inner:
        row_texts = [row.strip() for row in inner.split(";") if row.strip()]
    elif "]," in inner or "]," in inner.replace(" ", ""):
        normalized = inner.strip()
        normalized = normalized[1:-1] if normalized.startswith("[") and normalized.endswith("]") else normalized
        row_texts = [row.strip().lstrip("[").rstrip("]") for row in re.split(r"\]\s*,\s*\[", normalized) if row.strip()]
    else:
        row_texts = [inner]
    if not row_texts:
        return None
    matrix = []
    width = None
    for row_text in row_texts:
        row_parts = [part.strip() for part in row_text.split(",") if part.strip()]
        row_values = [parse_number(part) for part in row_parts]
        if not row_values or any(value is None for value in row_values):
            return None
        if width is None:
            width = len(row_values)
        if len(row_values) != width:
            return None
        matrix.append(row_values)
    return matrix


def canonicalize_symbolic_token(token: Any) -> str:
    cleaned = _plainify_latex_text(polish_problem_text(str(token)))
    cleaned = cleaned.replace(" ", "").replace("−", "-")
    cleaned = cleaned.replace("{", "").replace("}", "")
    return cleaned.lower()


def parse_bracket_vector_tokens(text: str) -> list[str] | None:
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        text = "[" + text[1:-1] + "]"
    if not (text.startswith("[") and text.endswith("]")):
        return None
    inner = text[1:-1]
    parts = [part.strip() for part in re.split(r"[;,]", inner) if part.strip()]
    if not parts:
        return None
    return [canonicalize_symbolic_token(part) for part in parts]


def parse_bracket_matrix_tokens(text: str) -> list[list[str]] | None:
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    inner = text[1:-1]
    row_texts: list[str] = []
    if ";" in inner:
        row_texts = [row.strip() for row in inner.split(";") if row.strip()]
    elif "]," in inner or "]," in inner.replace(" ", ""):
        normalized = inner.strip()
        normalized = normalized[1:-1] if normalized.startswith("[") and normalized.endswith("]") else normalized
        row_texts = [row.strip().lstrip("[").rstrip("]") for row in re.split(r"\]\s*,\s*\[", normalized) if row.strip()]
    else:
        row_texts = [inner]
    if not row_texts:
        return None
    matrix: list[list[str]] = []
    width = None
    for row_text in row_texts:
        row_parts = [part.strip() for part in row_text.split(",") if part.strip()]
        if not row_parts:
            return None
        if width is None:
            width = len(row_parts)
        if len(row_parts) != width:
            return None
        matrix.append([canonicalize_symbolic_token(part) for part in row_parts])
    return matrix


def parse_assignments(text: str) -> dict[str, Fraction] | None:
    assignments = {}
    for name, value in re.findall(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*([^,]+)", text):
        parsed = parse_number(value.strip())
        if parsed is None:
            return None
        assignments[name.lower()] = parsed
    return assignments or None


def flatten_vector_solution(solution: Any) -> list[Any] | None:
    if not isinstance(solution, list):
        return None
    if not solution:
        return []
    if all(isinstance(item, list) and len(item) == 1 for item in solution):
        return [item[0] for item in solution]
    if all(not isinstance(item, list) for item in solution):
        return list(solution)
    return None


def canonicalize_text_exact_answer(text: str) -> str:
    cleaned = _plainify_latex_text(polish_problem_text(text))
    cleaned = cleaned.replace("\n", "; ")
    cleaned = re.sub(r"\band\b", ";", cleaned, flags=re.I)
    cleaned = re.sub(r"(?<=[0-9A-Za-z\]])\s*,\s*(?=[A-Za-z])", ";", cleaned)
    cleaned = re.sub(r";+", ";", cleaned)
    cleaned = cleaned.strip().rstrip(".;").lower()
    return cleaned.replace(" ", "")


def normalize_solution_scalar(solution: Any) -> Any:
    if isinstance(solution, Fraction):
        return solution
    if isinstance(solution, (int, float)):
        return parse_number(str(solution)) or solution
    if isinstance(solution, str):
        numeric = parse_number(solution)
        return numeric if numeric is not None else normalize_text(solution)
    return solution


def compare_computable_solution(problem: dict, normalized_answer: str) -> bool | None:
    if "computable_solution" not in problem:
        return None

    input_type = str(problem.get("input_type", "scalar"))
    solution = problem.get("computable_solution")
    checker = str(problem.get("checker", ""))

    if checker in {"variable_assignment", "line_parameters", "pair_values", "free_text", "text_exact"}:
        return None

    if input_type == "scalar":
        if isinstance(solution, (int, float, Fraction)):
            actual = parse_number(normalized_answer)
            if actual is not None and actual == parse_number(str(solution)):
                return True
            aliases = scalar_code_aliases(problem, solution)
            if aliases and normalize_text(normalized_answer) in aliases:
                return True
            return False
        if isinstance(solution, str):
            actual_numeric = parse_number(normalized_answer)
            expected_numeric = parse_number(solution)
            if actual_numeric is not None and expected_numeric is not None:
                return actual_numeric == expected_numeric
            return normalize_text(normalized_answer) == normalize_text(solution)
        return False

    if input_type.startswith("vector"):
        actual = parse_bracket_vector(normalized_answer)
        if actual is None:
          actual_matrix = parse_bracket_matrix(normalized_answer)
          if actual_matrix is not None:
              if len(actual_matrix) == 1:
                  actual = actual_matrix[0]
              elif all(len(row) == 1 for row in actual_matrix):
                  actual = [row[0] for row in actual_matrix]
        expected = flatten_vector_solution(solution)
        if expected is None:
            return False
        if actual is not None and all(parse_number(str(value)) is not None for value in expected):
            expected_values = [normalize_solution_scalar(value) for value in expected]
            actual_values = [normalize_solution_scalar(value) for value in actual]
            return actual_values == expected_values
        actual_tokens = parse_bracket_vector_tokens(normalized_answer)
        expected_tokens = [canonicalize_symbolic_token(value) for value in expected]
        return actual_tokens == expected_tokens

    if input_type.startswith("matrix"):
        solution_is_single_column = isinstance(solution, list) and all(
            isinstance(row, list) and len(row) == 1 for row in solution
        )
        if solution_is_single_column:
            actual_vector = parse_bracket_vector(normalized_answer)
            actual = [[value] for value in actual_vector] if actual_vector is not None else parse_bracket_matrix(
                normalized_answer
            )
        else:
            actual = parse_bracket_matrix(normalized_answer)
        if not isinstance(solution, list):
            return False
        if actual is not None and all(
            isinstance(row, list) and all(parse_number(str(value)) is not None for value in row)
            for row in solution
        ):
            expected_matrix = [
                [normalize_solution_scalar(value) for value in row]
                for row in solution
                if isinstance(row, list)
            ]
            actual_matrix = [[normalize_solution_scalar(value) for value in row] for row in actual]
            return actual_matrix == expected_matrix
        actual_tokens = parse_bracket_matrix_tokens(normalized_answer)
        if actual_tokens is None and solution_is_single_column:
            actual_vector_tokens = parse_bracket_vector_tokens(normalized_answer)
            if actual_vector_tokens is not None:
                actual_tokens = [[value] for value in actual_vector_tokens]
        expected_tokens = [
            [canonicalize_symbolic_token(value) for value in row]
            for row in solution
            if isinstance(row, list)
        ]
        return actual_tokens == expected_tokens

    return None


def scalar_code_aliases(problem: dict, solution: Any) -> set[str]:
    aliases: set[str] = set()
    try:
        code = int(solution)
    except Exception:
        return aliases

    prompt = " ".join(
        [
            problem.get("problem_statement", ""),
            problem.get("question", ""),
            problem.get("expected_skill", ""),
            " ".join(problem.get("concept_tags", [])),
        ]
    ).lower()

    if code == 0:
        aliases.update(
            {
                "0",
                "no",
                "no solution",
                "no solutions",
                "inconsistent",
                "inconsistent system",
                "not consistent",
            }
        )
        if "rank" in prompt or "consistent" in prompt:
            aliases.update({"0", "no", "no solution", "inconsistent"})
    elif code == 1:
        aliases.update(
            {
                "1",
                "yes",
                "true",
                "consistent",
                "one solution",
                "unique",
                "unique solution",
                "exactly one",
            }
        )
        if "how many solutions" in prompt or "unique solution" in prompt:
            aliases.update({"1", "exactly one unique solution", "unique solution", "one solution"})
    elif code == 2:
        aliases.update(
            {
                "2",
                "infinitely many",
                "infinitely many solutions",
                "infinitely many solution",
            }
        )
        if "free variable" in prompt or "parametric" in prompt:
            aliases.update({"2", "infinitely many solutions"})
    return aliases


def component_variable_names(problem: dict) -> list[str]:
    checker = problem.get("checker")
    if checker == "variable_assignment":
        variables = problem.get("answer_key", {}).get("variables", {})
        if isinstance(variables, dict) and variables:
            return [str(name) for name in variables.keys()]
    if checker == "line_parameters":
        return ["m", "b"]
    if checker == "pair_values":
        labels = problem.get("answer_key", {}).get("labels", [])
        if isinstance(labels, list) and labels:
            return [str(label) for label in labels]
    variables = expected_variables(problem)
    return [str(name) for name in variables]


def answer_shape(problem: dict, answer_mode: str) -> tuple[int, int]:
    input_type = str(problem.get("input_type", ""))
    matrix_match = re.match(r"^matrix_(\d+)x(\d+)$", input_type)
    if matrix_match:
        return int(matrix_match.group(1)), int(matrix_match.group(2))

    if answer_mode == "vector":
        vector_match = re.match(r"^vector_(\d+)$", input_type)
        if vector_match:
            return int(vector_match.group(1)), 1
        flattened = flatten_vector_solution(problem.get("computable_solution"))
        if flattened is not None and flattened:
            return len(flattened), 1
        rows = problem.get("answer_key", {}).get("rows")
        if isinstance(rows, list) and rows:
            return len(rows), len(rows[0]) if isinstance(rows[0], list) else 1
        return 2, 1

    if answer_mode == "matrix":
        rows = problem.get("answer_key", {}).get("rows")
        if isinstance(rows, list) and rows:
            first_row = rows[0] if isinstance(rows[0], list) else []
            return len(rows), len(first_row) if first_row else 1
        solution = problem.get("computable_solution")
        if isinstance(solution, list) and solution and isinstance(solution[0], list):
            return len(solution), len(solution[0])
        return 2, 2

    return 1, 1


def blank_grid(rows: int, cols: int) -> list[list[str]]:
    return [["" for _ in range(cols)] for _ in range(rows)]


def problem_player_initial_value(problem: dict, answer_mode: str) -> Any:
    problem_id = problem.get("problem_id")
    draft = st.session_state.get("problem_player_draft_by_id", {}).get(problem_id)
    if not isinstance(draft, str) or not draft.strip():
        if answer_mode == "variables":
            return {name: "" for name in component_variable_names(problem)}
        if answer_mode in {"vector", "matrix"}:
            rows, cols = answer_shape(problem, answer_mode)
            return blank_grid(rows, cols)
        return ""

    if answer_mode == "multiple_choice":
        return draft
    if answer_mode == "variables":
        parsed = parse_assignments(draft) or {}
        normalized = {name: "" for name in component_variable_names(problem)}
        for name, value in parsed.items():
            normalized[name] = str(value)
        return normalized
    if answer_mode == "vector":
        parsed_vector = parse_bracket_vector(draft)
        if parsed_vector is not None:
            return [[str(value)] for value in parsed_vector]
        parsed_matrix = parse_bracket_matrix(draft)
        if parsed_matrix is not None:
            if len(parsed_matrix) == 1:
                return [[str(value) for value in parsed_matrix[0]]]
            if all(len(row) == 1 for row in parsed_matrix):
                return [[str(row[0])] for row in parsed_matrix]
        rows, cols = answer_shape(problem, answer_mode)
        return blank_grid(rows, cols)
    if answer_mode == "matrix":
        parsed = parse_bracket_matrix(draft)
        if parsed is not None:
            return [[str(value) for value in row] for row in parsed]
        rows, cols = answer_shape(problem, answer_mode)
        return blank_grid(rows, cols)
    return draft


def problem_player_revealed_hint_steps(problem: dict) -> list[str]:
    state_keys = _stepwise_hint_state_keys(problem)
    if state_keys is None:
        return []

    problem_id = str(problem.get("problem_id", ""))
    if not problem_id:
        return []

    revealed_key, _used_key = state_keys
    shown_count = int(st.session_state.setdefault(revealed_key, {}).get(problem_id, 0))
    if shown_count <= 0:
        return []

    display_steps = authored_hint_display_steps(problem)
    if not display_steps:
        display_steps = _stepwise_hint_steps(problem)
    return display_steps[:shown_count]


def build_problem_player_spec(problem: dict) -> dict[str, Any]:
    answer_mode = detect_answer_mode(problem)
    rows, cols = answer_shape(problem, answer_mode)
    starter_prompt = normalize_text(str(problem.get("starter_prompt", "")))
    answer_guidance = format_hint_for_mode(answer_mode, problem)
    if starter_prompt.strip().lower() == answer_guidance.strip().lower():
        answer_guidance = ""
    kind_map = {
        "multiple_choice": "multiple_choice",
        "variables": "variables",
        "vector": "vector",
        "matrix": "matrix",
        "expression": "text",
        "set_or_span": "text",
        "basic_numeric": "text",
    }
    return {
        "problemId": problem.get("problem_id"),
        "kind": kind_map.get(answer_mode, "text"),
        "rows": rows,
        "cols": cols,
        "prompt": polish_problem_text(str(problem.get("problem_statement", "") or problem.get("question", ""))),
        "starterPrompt": starter_prompt,
        "answerGuidance": answer_guidance,
        "revealedHintSteps": problem_player_revealed_hint_steps(problem),
        "placeholder": "Enter your answer here",
        "options": problem_player_choice_items(problem) if answer_mode == "multiple_choice" else [],
        "variableNames": component_variable_names(problem) if answer_mode == "variables" else [],
        "initialValue": problem_player_initial_value(problem, answer_mode),
    }


def check_local_answer(problem: dict, normalized_answer: str) -> dict:
    computed = compare_computable_solution(problem, normalized_answer)
    if computed is True:
        return {
            "verdict": "correct",
            "feedback": "",
            "socratic_prompt": "",
            "render_latex": "",
        }
    if computed is False and "computable_solution" in problem:
        return {
            "verdict": "incorrect",
            "feedback": "",
            "socratic_prompt": "",
            "render_latex": "",
        }

    checker = problem.get("checker", "free_text")
    answer_key = problem.get("answer_key", {})

    if checker == "scalar_exact":
        expected = parse_number(answer_key["value"])
        actual = parse_number(normalized_answer)
        ok = expected is not None and actual == expected
    elif checker == "boolean_keyword":
        answer_text = normalized_answer.lower()
        ok = any(keyword.lower() in answer_text for keyword in answer_key.get("accepted", []))
    elif checker == "variable_assignment":
        actual = parse_assignments(normalized_answer)
        expected = {name: parse_number(value) for name, value in answer_key["variables"].items()}
        ok = actual is not None and all(actual.get(name) == value for name, value in expected.items())
    elif checker == "vector_exact":
        actual = parse_bracket_vector(normalized_answer)
        expected = [parse_number(value) for value in answer_key["values"]]
        ok = actual is not None and actual == expected
    elif checker == "matrix_exact":
        actual = parse_bracket_matrix(normalized_answer)
        expected = [[parse_number(value) for value in row] for row in answer_key["rows"]]
        ok = actual is not None and actual == expected
    elif checker == "vector_multiple":
        actual = parse_bracket_vector(normalized_answer)
        basis = [parse_number(value) for value in answer_key["basis_vector"]]
        ok = False
        if actual is not None and len(actual) == len(basis) and any(value != 0 for value in actual):
            ratio = None
            ok = True
            for actual_value, basis_value in zip(actual, basis):
                if basis_value == 0:
                    if actual_value != 0:
                        ok = False
                        break
                    continue
                current_ratio = actual_value / basis_value
                if ratio is None:
                    ratio = current_ratio
                elif current_ratio != ratio:
                    ok = False
                    break
            if ratio == 0:
                ok = False
    elif checker == "scalar_set":
        actual_values = parse_bracket_vector(normalized_answer)
        if actual_values is None:
            split_values = [parse_number(part) for part in re.split(r"[,\s]+", normalized_answer) if part.strip()]
            if split_values and all(value is not None for value in split_values):
                actual_values = split_values
        expected_tokens = [value.lower() for value in answer_key["values"]]
        if actual_values is not None:
            expected_values = [parse_number(value) for value in answer_key["values"] if parse_number(value) is not None]
            ok = len(expected_values) == len(actual_values) and sorted(actual_values) == sorted(expected_values)
        else:
            answer_text = normalized_answer.lower().replace(" ", "")
            ok = all(token.replace(" ", "") in answer_text for token in expected_tokens)
    elif checker == "line_parameters":
        actual = parse_assignments(normalized_answer)
        expected = {"m": parse_number(answer_key["m"]), "b": parse_number(answer_key["b"])}
        ok = actual is not None and all(actual.get(name) == value for name, value in expected.items())
    elif checker == "pair_values":
        actual = parse_assignments(normalized_answer)
        expected = {
            answer_key["labels"][0].lower(): parse_number(answer_key["first"]),
            answer_key["labels"][1].lower(): parse_number(answer_key["second"]),
        }
        if actual is not None:
            ok = all(actual.get(name) == value for name, value in expected.items())
        else:
            pieces = [parse_number(part) for part in re.split(r"[,\s]+", normalized_answer) if part.strip()]
            expected_values = [expected[label.lower()] for label in answer_key["labels"]]
            ok = len(pieces) == 2 and all(piece is not None for piece in pieces) and pieces == expected_values
    elif checker == "free_text":
        answer_text = re.sub(r"\s+", " ", normalized_answer).strip().lower()
        accepted = [re.sub(r"\s+", " ", value).strip().lower() for value in answer_key.get("accepted", [])]
        ok = any(option == answer_text or option.replace(" ", "") == answer_text.replace(" ", "") for option in accepted)
    elif checker == "text_exact":
        answer_text = canonicalize_text_exact_answer(normalized_answer)
        accepted = [
            canonicalize_text_exact_answer(str(value))
            for value in answer_key.get("accepted", [])
        ]
        ok = answer_text in accepted
    else:
        ok = False

    if ok:
        return {
            "verdict": "correct",
            "feedback": "",
            "socratic_prompt": "",
            "render_latex": "",
        }
    return {
        "verdict": "incorrect",
        "feedback": "",
        "socratic_prompt": "",
        "render_latex": "",
    }


def handle_problem_submission_result(
    *,
    practice_bank: dict,
    problem: dict,
    normalized_prompt: str,
    evaluation: dict,
) -> None:
    problem_id = problem.get("problem_id")
    verdict = evaluation["verdict"]
    first_attempt_outcomes = st.session_state.setdefault("current_session_first_attempt_outcomes", {})
    first_attempt_locked = problem_id in first_attempt_outcomes

    if verdict == "correct":
        record_correct_step(normalized_prompt)
        first_attempt_scored = False
        if not first_attempt_locked:
            first_attempt_outcomes[problem_id] = True
            first_attempt_scored = True
            st.session_state["current_session_score"] += 1
            if problem_id not in st.session_state["current_session_correct_problem_ids"]:
                st.session_state["current_session_correct_problem_ids"].append(problem_id)

        st.session_state["problem_player_draft_by_id"].pop(problem_id, None)
        if st.session_state["current_problem_index"] + 1 < active_session_total():
            st.session_state["current_problem_index"] += 1
            load_current_session_problem(load_section_corpus(file_cache_buster(SECTION_CORPUS_PATH)))
            st.session_state["result_feedback"] = {
                "status": "correct",
                "icon": "✓",
                "title": "",
                "body": (
                    "Correct. On to the next problem."
                    if first_attempt_scored
                    else "Correct. On to the next problem. This one does not increase score because the first attempt was incorrect."
                ),
                "latex": "",
            }
        else:
            finalize_current_session(practice_bank)
    elif verdict == "needs_clarification":
        record_needs_clarification()
        st.session_state["result_feedback"] = {
            "status": "hint",
            "icon": "?",
            "title": "Try again",
            "body": evaluation["socratic_prompt"],
            "latex": evaluation["render_latex"],
        }
    else:
        if not first_attempt_locked:
            first_attempt_outcomes[problem_id] = False
        record_incorrect_step()
        st.session_state["result_feedback"] = {
            "status": "incorrect",
            "icon": "✕",
            "title": "",
            "body": "Not quite. Revise your answer and try again.",
            "latex": "",
        }

    st.session_state["show_keypad"] = False
    st.session_state["clear_answer_buffer_pending"] = True
    st.rerun()


def render_answer_input(practice_bank: dict):
    if not st.session_state["current_problem"]:
        return

    problem = st.session_state["current_problem"]
    answer_mode = detect_answer_mode(problem)
    if use_streamlit_multiple_choice_renderer(problem):
        render_streamlit_multiple_choice_problem(practice_bank, problem)
        return

    problem_id = problem.get("problem_id")
    player_payload = render_problem_player(
        spec=build_problem_player_spec(problem),
        key=f"problem_player_{PROBLEM_PLAYER_COMPONENT_VERSION}_{problem_id}",
    )
    if not player_payload.get("submitted"):
        return

    submission_nonce = player_payload.get("nonce")
    if submission_nonce == st.session_state.get("problem_player_last_nonce"):
        return

    st.session_state["problem_player_last_nonce"] = submission_nonce
    st.session_state["result_feedback"] = None
    raw_answer = str(player_payload.get("rawAnswer", "")).strip()
    st.session_state["problem_player_draft_by_id"][problem_id] = raw_answer

    if answer_mode == "multiple_choice":
        if not raw_answer:
            st.warning("Choose an option before checking it.")
            return
        normalized_prompt = normalize_text(raw_answer)
        verdict = "correct" if check_multiple_choice_answer(problem, raw_answer) else "incorrect"
        evaluation = {"verdict": verdict, "render_latex": "", "socratic_prompt": ""}
    else:
        validation_error = validate_answer_format(answer_mode, raw_answer, problem)
        if validation_error:
            st.warning(validation_error)
            return
        normalized_prompt = normalize_answer(answer_mode, raw_answer)
        evaluation = check_local_answer(problem, normalized_prompt)
    handle_problem_submission_result(
        practice_bank=practice_bank,
        problem=problem,
        normalized_prompt=normalized_prompt,
        evaluation=evaluation,
    )


def athlete_sidebar() -> str:
    st.sidebar.subheader("Recovery Tracker")
    st.sidebar.caption(
        f"Data is stored locally in `{RECOVERY_DB_PATH}` on this laptop."
    )
    return st.sidebar.radio(
        "View",
        options=["Daily Entry", "History", "Insights"],
        index=0,
    )


def render_empty_recovery_state() -> None:
    st.info(
        "Start by adding a few daily entries. Once you have data, the app will show trends and careful association-based insights."
    )


def render_daily_entry_view() -> None:
    st.subheader("Daily Entry")
    st.write(
        "Log one day at a time. If you submit a date that already exists, the app updates that day instead of creating a duplicate."
    )

    existing_records = {record.date: record for record in fetch_daily_records()}
    selected_date = st.date_input("Entry date", value=date.today(), max_value=date.today())
    existing_record = existing_records.get(selected_date.isoformat())

    with st.form("daily_recovery_entry_form"):
        sleep_hours = st.number_input(
            "Sleep hours",
            min_value=0.0,
            max_value=24.0,
            value=float(existing_record.sleep_hours) if existing_record else 8.0,
            step=0.25,
            help="Use the total hours you slept the night before.",
        )
        resting_hr = st.number_input(
            "Resting heart rate",
            min_value=20,
            max_value=150,
            value=int(existing_record.resting_hr) if existing_record else 55,
            step=1,
            help="Enter your resting heart rate for that day.",
        )
        workout_minutes = st.number_input(
            "Workout minutes",
            min_value=0,
            max_value=600,
            value=int(existing_record.workout_minutes) if existing_record else 60,
            step=5,
        )
        default_intensity = existing_record.workout_intensity if existing_record else "moderate"
        workout_intensity = st.selectbox(
            "Workout intensity",
            options=["low", "moderate", "high"],
            index=["low", "moderate", "high"].index(default_intensity),
        )
        submitted = st.form_submit_button("Save daily entry", use_container_width=True)

    if submitted:
        upsert_daily_record(
            DailyRecoveryRecord(
                date=selected_date.isoformat(),
                sleep_hours=float(sleep_hours),
                resting_hr=int(resting_hr),
                workout_minutes=int(workout_minutes),
                workout_intensity=workout_intensity,
            )
        )
        st.success(f"Saved recovery data for {selected_date.isoformat()}.")
        st.rerun()

    if existing_record:
        st.caption("An entry already exists for this date. Submitting the form will update it.")


def render_history_view(frame: pd.DataFrame) -> None:
    st.subheader("History")
    if frame.empty:
        render_empty_recovery_state()
        return

    sort_order = st.radio(
        "Sort order",
        options=["Newest first", "Oldest first"],
        horizontal=True,
    )
    history_frame = frame.copy()
    history_frame["date"] = history_frame["date"].dt.date
    if sort_order == "Newest first":
        history_frame = history_frame.sort_values("date", ascending=False)

    display_frame = history_frame[
        ["date", "sleep_hours", "resting_hr", "workout_minutes", "workout_intensity"]
    ].rename(
        columns={
            "date": "Date",
            "sleep_hours": "Sleep (hours)",
            "resting_hr": "Resting HR",
            "workout_minutes": "Workout Minutes",
            "workout_intensity": "Workout Intensity",
        }
    )
    st.dataframe(display_frame, use_container_width=True, hide_index=True)


def render_insight_metrics(frame: pd.DataFrame) -> None:
    metrics = latest_summary_metrics(frame)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Entries", metrics["entries"])
    col2.metric("Latest Resting HR", metrics["latest_resting_hr"])
    col3.metric("Average Sleep", metrics["avg_sleep"])
    col4.metric("Average Workout", metrics["avg_workout_minutes"])


def render_time_series_charts(frame: pd.DataFrame) -> None:
    trend_frame = frame.set_index("date")[
        [
            "resting_hr",
            "resting_hr_rolling_avg",
            "sleep_hours",
            "sleep_hours_rolling_avg",
            "workout_minutes",
        ]
    ]

    st.markdown("**Trend Charts**")
    st.line_chart(
        trend_frame[["resting_hr", "resting_hr_rolling_avg"]],
        use_container_width=True,
    )
    st.line_chart(
        trend_frame[["sleep_hours", "sleep_hours_rolling_avg"]],
        use_container_width=True,
    )
    st.bar_chart(trend_frame[["workout_minutes"]], use_container_width=True)

    intensity_chart = frame.copy()
    intensity_chart["date"] = intensity_chart["date"].dt.strftime("%Y-%m-%d")
    intensity_chart = intensity_chart.set_index("date")[["workout_intensity_score"]]
    st.line_chart(intensity_chart, use_container_width=True)
    st.caption("Workout intensity is shown as low=1, moderate=2, high=3.")


def render_comparison_charts(frame: pd.DataFrame) -> None:
    summaries = build_grouped_summaries(frame)
    st.markdown("**Comparison Charts**")

    sleep_chart = summaries["sleep"].set_index("sleep_bucket")[["avg_resting_hr"]]
    minutes_chart = summaries["minutes"].set_index("minutes_bucket")[["avg_resting_hr"]]
    intensity_chart = summaries["intensity"].set_index("workout_intensity")[["avg_resting_hr"]]

    if not sleep_chart.empty:
        st.bar_chart(sleep_chart, use_container_width=True)
    if not minutes_chart.empty:
        st.bar_chart(minutes_chart, use_container_width=True)
    if not intensity_chart.empty:
        st.bar_chart(intensity_chart, use_container_width=True)


def render_insight_cards_section(frame: pd.DataFrame) -> None:
    st.markdown("**Recovery Insights**")
    for insight in generate_insight_cards(frame):
        st.info(insight)
    st.caption(
        "These patterns are descriptive associations from your own log, not medical advice or proof of causation."
    )


def render_athlete_recovery_app() -> None:
    initialize_recovery_db()
    st.title("Athlete Recovery Tracker")
    st.caption(
        "Track sleep, resting heart rate, and training load over time to see which patterns are associated with lower resting heart rate."
    )

    current_view = athlete_sidebar()
    records = fetch_daily_records()
    frame = records_to_frame(records)

    if current_view == "Daily Entry":
        render_daily_entry_view()
        if frame.empty:
            render_empty_recovery_state()
        else:
            render_insight_metrics(frame)
    elif current_view == "History":
        render_history_view(frame)
    else:
        st.subheader("Insights")
        if frame.empty:
            render_empty_recovery_state()
            return
        render_insight_metrics(frame)
        render_insight_cards_section(frame)
        render_time_series_charts(frame)
        render_comparison_charts(frame)


def render_math_tutor_app() -> None:
    inject_app_styles()
    practice_bank = load_practice_bank(file_cache_buster(PRACTICE_BANK_PATH))
    corpus = load_section_corpus(file_cache_buster(SECTION_CORPUS_PATH))
    if not practice_bank:
        st.title(APP_TITLE)
        st.error("The course data file is missing. Add `math_tutor_data/practice_bank.json` first.")
        return
    practice_bank = prepare_practice_bank(practice_bank)

    initialize_bank_state(practice_bank)
    sync_progress_from_browser(practice_bank)
    if not st.session_state.get("saved_progress_loaded"):
        render_home_hero()
        st.info("Loading saved progress from this browser before opening the course map.")
        return
    initialize_bank_state(practice_bank)
    handle_course_map_link_action(practice_bank, corpus)

    clear_progress = build_sidebar(practice_bank)

    if clear_progress:
        clear_persisted_progress()
        initialize_bank_state(practice_bank)
        reset_group_session_metrics()
        reset_tutor_problem_flow()
        st.session_state["result_feedback"] = None
        st.session_state["session_summary"] = None
        st.success("Saved course progress reset.")
        st.rerun()

    if st.session_state.get("current_session_kind") is None:
        render_home_hero()
        metrics_row(practice_bank)
        render_session_summary()
        if st.session_state.get("result_feedback"):
            if st.session_state["result_feedback"].get("status") != "summary":
                render_result_feedback()
            st.session_state["result_feedback"] = None
        render_resume_card(practice_bank, corpus)
        render_course_map(practice_bank, corpus)
    elif st.session_state["current_problem"]:
        render_active_session(practice_bank)


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="∑", layout="wide")
    initialize_state()
    render_math_tutor_app()


if __name__ == "__main__":
    main()
