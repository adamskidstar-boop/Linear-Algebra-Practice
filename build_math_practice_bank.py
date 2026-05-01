from __future__ import annotations

import json
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from pypdf import PdfReader


TEXTBOOK_PATH = Path("/Users/adamskidmore/Downloads/Linear Algebra with Applications 5th Edition Otto Bretsch .pdf")
DATA_DIR = Path("math_tutor_data")
PRACTICE_BANK_PATH = DATA_DIR / "practice_bank.json"
SECTION_CORPUS_PATH = DATA_DIR / "section_corpus.json"

PDF_OFFSET = 19
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180


@dataclass(frozen=True)
class SectionInfo:
    code: str
    title: str
    book_start_page: int


SECTION_INFO = [
    SectionInfo("Appendix", "Vectors", 457),
    SectionInfo("1.1", "Introduction to Linear Systems", 1),
    SectionInfo("1.2", "Matrices, Vectors, and Gauss-Jordan Elimination", 8),
    SectionInfo("1.3", "On the Solutions of Linear Systems; Matrix Algebra", 25),
    SectionInfo("2.1", "Introduction to Linear Transformations and Their Inverses", 41),
    SectionInfo("2.2", "Linear Transformations in Geometry", 58),
    SectionInfo("2.3", "Matrix Products", 75),
    SectionInfo("2.4", "The Inverse of a Linear Transformation", 88),
    SectionInfo("3.1", "Image and Kernel of a Linear Transformation", 110),
    SectionInfo("3.2", "Subspaces of Rn; Bases and Linear Independence", 122),
    SectionInfo("3.3", "The Dimension of a Subspace of Rn", 133),
    SectionInfo("3.4", "Coordinates", 147),
    SectionInfo("4.1", "Introduction to Linear Spaces", 166),
    SectionInfo("4.2", "Linear Transformations and Isomorphisms", 178),
    SectionInfo("4.3", "The Matrix of a Linear Transformation", 186),
    SectionInfo("5.1", "Orthogonal Projections and Orthonormal Bases", 202),
    SectionInfo("5.3", "Orthogonal Transformations and Orthogonal Matrices", 225),
    SectionInfo("5.4", "Least Squares and Data Fitting", 236),
    SectionInfo("5.5", "Inner Product Spaces", 249),
    SectionInfo("6.1", "Introduction to Determinants", 265),
    SectionInfo("6.2", "Properties of the Determinant", 277),
    SectionInfo("7.1", "Diagonalization", 310),
    SectionInfo("7.2", "Finding the Eigenvalues of a Matrix", 327),
    SectionInfo("7.3", "Finding the Eigenvectors of a Matrix", 339),
    SectionInfo("7.5", "Complex Eigenvalues", 360),
]


GROUPS = [
    {
        "group_id": "group_01",
        "display_label": "Appendix, 1.3, 2.2, 3.2, 5.1",
        "title": "Vectors, Matrix Algebra, Geometry, Bases, and Orthogonality",
        "sections": ["Appendix", "1.3", "2.2", "3.2", "5.1"],
    },
    {
        "group_id": "group_02",
        "display_label": "1.1-1.3, 2.2, 5.1",
        "title": "Linear Systems Through Orthogonal Projections",
        "sections": ["1.1", "1.2", "1.3", "2.2", "5.1"],
    },
    {
        "group_id": "group_03",
        "display_label": "1.2, 1.3, 2.3",
        "title": "Matrix Operations and Matrix Products",
        "sections": ["1.2", "1.3", "2.3"],
    },
    {
        "group_id": "group_04",
        "display_label": "2.3, 2.4, 5.3",
        "title": "Products, Inverses, and Orthogonal Matrices",
        "sections": ["2.3", "2.4", "5.3"],
    },
    {
        "group_id": "group_05",
        "display_label": "2.4, 3.1, 4.1",
        "title": "Inverse Maps, Image and Kernel, and Linear Spaces",
        "sections": ["2.4", "3.1", "4.1"],
    },
    {
        "group_id": "group_06",
        "display_label": "3.1-3.3, 4.1",
        "title": "Image, Kernel, Bases, Dimension, and Linear Spaces",
        "sections": ["3.1", "3.2", "3.3", "4.1"],
    },
    {
        "group_id": "group_07",
        "display_label": "3.2-3.4, 4.1, 5.5",
        "title": "Bases, Dimension, Coordinates, Vector Spaces, and Inner Products",
        "sections": ["3.2", "3.3", "3.4", "4.1", "5.5"],
    },
    {
        "group_id": "group_08",
        "display_label": "5.1, 5.5",
        "title": "Orthogonal Projections and Inner Product Spaces",
        "sections": ["5.1", "5.5"],
    },
    {
        "group_id": "group_09",
        "display_label": "2.1, 4.2, 5.4",
        "title": "Linear Transformations, Isomorphisms, and Least Squares",
        "sections": ["2.1", "4.2", "5.4"],
    },
    {
        "group_id": "group_10",
        "display_label": "2.1, 4.2, 4.3",
        "title": "Transformations, Isomorphisms, and Matrix Representations",
        "sections": ["2.1", "4.2", "4.3"],
    },
    {
        "group_id": "group_11",
        "display_label": "4.3, 6.1",
        "title": "Matrix Representations and Determinant Basics",
        "sections": ["4.3", "6.1"],
    },
    {
        "group_id": "group_12",
        "display_label": "6.1, 6.2, 7.1-7.3, 7.5",
        "title": "Determinants and Eigenvalues/Eigenvectors",
        "sections": ["6.1", "6.2", "7.1", "7.2", "7.3", "7.5"],
    },
    {
        "group_id": "group_13",
        "display_label": "7.1-7.3",
        "title": "Diagonalization, Eigenvalues, and Eigenvectors",
        "sections": ["7.1", "7.2", "7.3"],
    },
    {
        "group_id": "group_14",
        "display_label": "7.1, 7.3",
        "title": "Diagonalization and Eigenvectors",
        "sections": ["7.1", "7.3"],
    },
]


def section_ranges() -> dict[str, tuple[int, int]]:
    sections = sorted(SECTION_INFO, key=lambda item: item.book_start_page)
    ranges: dict[str, tuple[int, int]] = {}
    for index, section in enumerate(sections):
        pdf_start = section.book_start_page + PDF_OFFSET
        if index + 1 < len(sections):
            next_pdf_start = sections[index + 1].book_start_page + PDF_OFFSET
            pdf_end = next_pdf_start - 1
        else:
            pdf_end = pdf_start + 12
        ranges[section.code] = (pdf_start, pdf_end)
    return ranges


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str) -> list[str]:
    if not text:
        return []
    chunks = []
    start = 0
    step = max(CHUNK_SIZE - CHUNK_OVERLAP, 1)
    while start < len(text):
        chunk = text[start : start + CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def build_section_corpus() -> dict:
    reader = PdfReader(str(TEXTBOOK_PATH))
    ranges = section_ranges()
    chunks = []
    sections_payload = {}

    for info in SECTION_INFO:
        start_page, end_page = ranges[info.code]
        page_texts = []
        for page_number in range(start_page, min(end_page, len(reader.pages)) + 1):
            page = reader.pages[page_number - 1]
            text = clean_text(page.extract_text() or "")
            if text:
                page_texts.append(text)

        merged = "\n\n".join(page_texts)
        section_chunks = []
        for chunk_index, chunk in enumerate(chunk_text(merged), start=1):
            chunk_id = f"{info.code}_chunk_{chunk_index:02d}"
            section_chunks.append(chunk_id)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "section": info.code,
                    "section_title": info.title,
                    "text": chunk,
                }
            )

        sections_payload[info.code] = {
            "title": info.title,
            "chunk_ids": section_chunks,
        }

    return {
        "textbook_title": "Linear Algebra with Applications (5th Edition)",
        "source_path": str(TEXTBOOK_PATH),
        "sections": sections_payload,
        "chunks": chunks,
    }


def pick_chunk_ids(section_corpus: dict, sections: list[str], seed: int, take: int = 3) -> list[str]:
    ids: list[str] = []
    for offset in range(take):
        section = sections[(seed + offset) % len(sections)]
        section_chunk_ids = section_corpus["sections"][section]["chunk_ids"]
        if not section_chunk_ids:
            continue
        ids.append(section_chunk_ids[(seed + offset) % len(section_chunk_ids)])
    return ids


def section_title(code: str) -> str:
    for item in SECTION_INFO:
        if item.code == code:
            return item.title
    return code


def section_tags(sections: list[str]) -> list[str]:
    return [section_title(section) for section in sections]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def determinant_2x2(seed: int) -> tuple[list[list[int]], int]:
    a = 2 + (seed % 4)
    b = 1 + ((seed * 2) % 5)
    c = 1 + ((seed * 3) % 4)
    d = 3 + ((seed * 5) % 4)
    return [[a, b], [c, d]], a * d - b * c


def matrix_inverse_problem(seed: int) -> tuple[list[list[int]], int]:
    options = [
        [[1, 2], [3, 5]],
        [[2, 1], [1, 1]],
        [[3, 2], [5, 3]],
        [[2, -1], [1, 1]],
        [[1, 3], [2, 5]],
    ]
    matrix = options[seed % len(options)]
    det = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    return matrix, det


def vector_pair(seed: int) -> tuple[list[int], list[int]]:
    v1 = [1 + seed % 4, 2 + (seed * 2) % 5]
    v2 = [2 + (seed * 3) % 4, -1 - (seed % 3)]
    return v1, v2


def triple_vector(seed: int) -> tuple[list[int], list[int], list[int]]:
    return (
        [1 + seed % 3, 0 + (seed % 2), 2 + (seed * 2) % 3],
        [2 + (seed * 3) % 3, 1 + seed % 4, -1 - (seed % 2)],
        [3 + (seed * 2) % 4, 2 + (seed * 5) % 3, 1 + seed % 3],
    )


def fmt_number(value: Fraction | int | float) -> str:
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def frac(value: int, denominator: int = 1) -> Fraction:
    return Fraction(value, denominator)


def generic_problem(section: str, seed: int, difficulty_tier: str) -> dict:
    if section == "Appendix":
        u = [1 + seed % 4, 2 + (seed * 2) % 5, -1 - seed % 3]
        v = [2 + (seed * 3) % 4, -1 - seed % 2, 3 + (seed * 5) % 4]
        answer = [2 * u_i - v_i for u_i, v_i in zip(u, v)]
        return {
            "problem_statement": f"Compute 2u - v for the vectors u = {u} and v = {v}.",
            "latex_problem": rf"u={u},\quad v={v},\quad \text{{compute }}2u-v",
            "starter_prompt": "Start by doubling the vector u one component at a time.",
            "expected_skill": "Basic vector arithmetic",
            "concept_tags": ["Vectors", "Componentwise operations"],
            "checker": "vector_exact",
            "answer_key": {"values": [fmt_number(item) for item in answer]},
        }
    if section == "1.1":
        x = 1 + seed % 4
        y = 2 + (seed * 2) % 5
        a = 1 + seed % 3
        b = 2 + (seed * 3) % 4
        c = a * x + b * y
        d = (a + 1) * x - y
        return {
            "problem_statement": f"Solve the system {a}x + {b}y = {c}, ({a + 1})x - y = {d}.",
            "latex_problem": rf"\begin{{cases}} {a}x+{b}y={c}\\ ({a+1})x-y={d}\end{{cases}}",
            "starter_prompt": "Write the augmented matrix for the system before row reducing.",
            "expected_skill": "Solving a 2x2 linear system",
            "concept_tags": ["Linear systems", "Augmented matrices"],
            "checker": "variable_assignment",
            "answer_key": {"variables": {"x": fmt_number(x), "y": fmt_number(y)}},
        }
    if section == "1.2":
        matrix = [
            [1 + seed % 3, 2 + (seed * 2) % 4, 4 + seed % 5],
            [2 + (seed * 3) % 3, 1 + seed % 4, 5 + (seed * 2) % 5],
        ]
        a, b, c = matrix[0]
        d, e, f = matrix[1]
        det = a * e - b * d
        if det == 0:
            e += 1
            matrix[1][1] = e
            det = a * e - b * d
        x = Fraction(c * e - b * f, det)
        y = Fraction(a * f - c * d, det)
        return {
            "problem_statement": "Use Gauss-Jordan elimination to solve the augmented matrix problem.",
            "latex_problem": (
                r"\left[\begin{array}{cc|c}"
                f"{matrix[0][0]}&{matrix[0][1]}&{matrix[0][2]}\\\\"
                f"{matrix[1][0]}&{matrix[1][1]}&{matrix[1][2]}"
                r"\end{array}\right]"
            ),
            "starter_prompt": "Your first step should create a leading 1 in the leftmost column.",
            "expected_skill": "Gauss-Jordan elimination",
            "concept_tags": ["Row reduction", "Matrices", "Linear systems"],
            "checker": "variable_assignment",
            "answer_key": {"variables": {"x": fmt_number(x), "y": fmt_number(y)}},
        }
    if section == "1.3":
        matrix = [
            [1, 2 + seed % 3],
            [0, 1 + (seed * 2) % 3],
        ]
        vector = [2 + (seed * 3) % 4, 1 + seed % 5]
        answer = [
            matrix[0][0] * vector[0] + matrix[0][1] * vector[1],
            matrix[1][0] * vector[0] + matrix[1][1] * vector[1],
        ]
        return {
            "problem_statement": "Compute the matrix-vector product and interpret the result as a new vector.",
            "latex_problem": (
                r"\begin{bmatrix}"
                f"{matrix[0][0]}&{matrix[0][1]}\\\\{matrix[1][0]}&{matrix[1][1]}"
                r"\end{bmatrix}"
                r"\begin{bmatrix}"
                f"{vector[0]}\\\\{vector[1]}"
                r"\end{bmatrix}"
            ),
            "starter_prompt": "Multiply the first row by the vector first.",
            "expected_skill": "Matrix-vector multiplication",
            "concept_tags": ["Matrix algebra", "Solutions of systems"],
            "checker": "vector_exact",
            "answer_key": {"values": [fmt_number(item) for item in answer]},
        }
    if section == "2.1":
        return {
            "problem_statement": "Determine whether the rule T(x, y) = (x + y, x - y) is linear, and justify your first verification step.",
            "latex_problem": r"T(x,y)=(x+y,\ x-y)",
            "starter_prompt": "Begin by checking T(0,0) or one of the linearity properties explicitly.",
            "expected_skill": "Testing linearity",
            "concept_tags": ["Linear transformations", "Linearity test"],
            "checker": "boolean_keyword",
            "answer_key": {"accepted": ["linear", "yes"]},
        }
    if section == "2.2":
        point = [1 + seed % 4, 2 + (seed * 2) % 4]
        answer = [point[0], -point[1]]
        return {
            "problem_statement": f"Reflect the point {tuple(point)} across the x-axis using a matrix transformation.",
            "latex_problem": rf"\text{{Reflect }} \begin{{bmatrix}}{point[0]}\\{point[1]}\end{{bmatrix}} \text{{ across the x-axis}}",
            "starter_prompt": "Write the standard reflection matrix first.",
            "expected_skill": "Geometric linear transformations",
            "concept_tags": ["Geometry", "Reflections", "Matrices"],
            "checker": "vector_exact",
            "answer_key": {"values": [fmt_number(item) for item in answer]},
        }
    if section == "2.3":
        a = [[1 + seed % 3, 2 + (seed * 2) % 4], [0 + seed % 2, 1 + (seed * 3) % 3]]
        b = [[2 + seed % 4, 1 + (seed * 2) % 3], [1, 3 + (seed * 5) % 4]]
        product = [
            [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
            [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
        ]
        return {
            "problem_statement": "Compute the matrix product AB.",
            "latex_problem": (
                r"A=\begin{bmatrix}"
                f"{a[0][0]}&{a[0][1]}\\\\{a[1][0]}&{a[1][1]}"
                r"\end{bmatrix},\quad "
                r"B=\begin{bmatrix}"
                f"{b[0][0]}&{b[0][1]}\\\\{b[1][0]}&{b[1][1]}"
                r"\end{bmatrix}"
            ),
            "starter_prompt": "Start with the entry in the first row and first column of AB.",
            "expected_skill": "Matrix multiplication",
            "concept_tags": ["Matrix products"],
            "checker": "matrix_exact",
            "answer_key": {"rows": [[fmt_number(item) for item in row] for row in product]},
        }
    if section == "2.4":
        matrix, det = matrix_inverse_problem(seed)
        inverse = [
            [Fraction(matrix[1][1], det), Fraction(-matrix[0][1], det)],
            [Fraction(-matrix[1][0], det), Fraction(matrix[0][0], det)],
        ]
        return {
            "problem_statement": "Find the inverse of the matrix if it exists.",
            "latex_problem": (
                r"A=\begin{bmatrix}"
                f"{matrix[0][0]}&{matrix[0][1]}\\\\{matrix[1][0]}&{matrix[1][1]}"
                r"\end{bmatrix}"
            ),
            "starter_prompt": f"Begin by checking that the determinant is nonzero.",
            "expected_skill": "Finding a matrix inverse",
            "concept_tags": ["Inverse transformations", "Determinant"],
            "checker": "matrix_exact",
            "answer_key": {"rows": [[fmt_number(item) for item in row] for row in inverse]},
        }
    if section == "3.1":
        return {
            "problem_statement": "Find the kernel of the transformation T(x, y) = (x + 2y, 3x + 6y).",
            "latex_problem": r"T(x,y)=(x+2y,\ 3x+6y)",
            "starter_prompt": "Set the output equal to the zero vector before solving.",
            "expected_skill": "Finding the kernel",
            "concept_tags": ["Kernel", "Image", "Linear transformations"],
            "checker": "vector_multiple",
            "answer_key": {"basis_vector": ["-2", "1"]},
        }
    if section == "3.2":
        v1, v2 = vector_pair(seed)
        dependent = v1[0] * v2[1] - v1[1] * v2[0] == 0
        return {
            "problem_statement": f"Determine whether the vectors {v1} and {v2} are linearly independent.",
            "latex_problem": rf"v_1={v1},\quad v_2={v2}",
            "starter_prompt": "Start by setting c1 v1 + c2 v2 = 0 and comparing components.",
            "expected_skill": "Testing linear independence",
            "concept_tags": ["Subspaces", "Linear independence", "Bases"],
            "checker": "boolean_keyword",
            "answer_key": {"accepted": ["dependent"] if dependent else ["independent"]},
        }
    if section == "3.3":
        return {
            "problem_statement": "Find the dimension of the span of the vectors (1, 0, 1), (2, 1, 3), and (3, 1, 4).",
            "latex_problem": r"\operatorname{span}\{(1,0,1),(2,1,3),(3,1,4)\}",
            "starter_prompt": "Place the vectors into a matrix and row reduce to count pivots.",
            "expected_skill": "Computing dimension from a spanning set",
            "concept_tags": ["Dimension", "Rank", "Span"],
            "checker": "scalar_exact",
            "answer_key": {"value": "2"},
        }
    if section == "3.4":
        c2 = Fraction(4, 3)
        c1 = Fraction(7, 3)
        return {
            "problem_statement": "Find the coordinates of (5, 1) relative to the basis {(1, 1), (2, -1)}.",
            "latex_problem": r"[(5,1)]_{\{(1,1),(2,-1)\}}",
            "starter_prompt": "Write (5, 1) as c1(1,1) + c2(2,-1).",
            "expected_skill": "Coordinates relative to a basis",
            "concept_tags": ["Coordinates", "Bases"],
            "checker": "vector_exact",
            "answer_key": {"values": [fmt_number(c1), fmt_number(c2)]},
        }
    if section == "4.1":
        return {
            "problem_statement": "Show that the set of all polynomials of degree at most 2 forms a linear space by checking a key closure property.",
            "latex_problem": r"P_2=\{a+bx+cx^2\}",
            "starter_prompt": "Start by taking two generic polynomials in the set and adding them.",
            "expected_skill": "Recognizing a vector space",
            "concept_tags": ["Linear spaces", "Closure"],
            "checker": "boolean_keyword",
            "answer_key": {"accepted": ["yes", "linear space", "vector space"]},
        }
    if section == "4.2":
        return {
            "problem_statement": "Explain whether T(x, y) = (x + y, x - y) is an isomorphism and justify the first step of your argument.",
            "latex_problem": r"T(x,y)=(x+y,\ x-y)",
            "starter_prompt": "A good first step is to test injectivity by solving T(x, y) = (0, 0).",
            "expected_skill": "Checking isomorphisms",
            "concept_tags": ["Isomorphisms", "Linear transformations"],
            "checker": "boolean_keyword",
            "answer_key": {"accepted": ["yes", "isomorphism"]},
        }
    if section == "4.3":
        return {
            "problem_statement": "Find the matrix of the transformation T(x, y) = (2x + y, x - y) relative to the standard basis.",
            "latex_problem": r"T(x,y)=(2x+y,\ x-y)",
            "starter_prompt": "Apply T to the standard basis vectors e1 and e2 first.",
            "expected_skill": "Matrix of a linear transformation",
            "concept_tags": ["Matrix representation", "Linear transformations"],
            "checker": "matrix_exact",
            "answer_key": {"rows": [["2", "1"], ["1", "-1"]]},
        }
    if section == "5.1":
        answer = [Fraction(6, 5), Fraction(12, 5)]
        return {
            "problem_statement": "Project the vector (4, 1) onto the line spanned by (1, 2).",
            "latex_problem": r"\operatorname{proj}_{(1,2)}(4,1)",
            "starter_prompt": "Use the projection formula with the dot product.",
            "expected_skill": "Orthogonal projection",
            "concept_tags": ["Orthogonality", "Projection", "Orthonormal bases"],
            "checker": "vector_exact",
            "answer_key": {"values": [fmt_number(item) for item in answer]},
        }
    if section == "5.3":
        return {
            "problem_statement": "Verify that the matrix represents an orthogonal transformation.",
            "latex_problem": r"Q=\begin{bmatrix}0&-1\\1&0\end{bmatrix}",
            "starter_prompt": "Compute Q^T Q as your first check.",
            "expected_skill": "Testing orthogonality of a matrix",
            "concept_tags": ["Orthogonal matrices", "Transformations"],
            "checker": "boolean_keyword",
            "answer_key": {"accepted": ["yes", "orthogonal"]},
        }
    if section == "5.4":
        return {
            "problem_statement": "Find the least-squares line y = mx + b through the points (0, 1), (1, 2), and (2, 2). Begin with the normal-equation setup.",
            "latex_problem": r"(0,1),\ (1,2),\ (2,2)",
            "starter_prompt": "Start by writing the design matrix A and vector b.",
            "expected_skill": "Least squares setup",
            "concept_tags": ["Least squares", "Data fitting"],
            "checker": "line_parameters",
            "answer_key": {"m": "1/2", "b": "7/6"},
        }
    if section == "5.5":
        return {
            "problem_statement": "Compute the inner product and then the norm induced by the standard dot product for u = (2, -1, 2) and v = (1, 3, 0).",
            "latex_problem": r"u=(2,-1,2),\quad v=(1,3,0)",
            "starter_prompt": "Compute the inner product first, one component product at a time.",
            "expected_skill": "Inner products and norms",
            "concept_tags": ["Inner products", "Norms"],
            "checker": "pair_values",
            "answer_key": {"first": "-1", "second": "3", "labels": ["inner", "norm"]},
        }
    if section == "6.1":
        matrix, det = determinant_2x2(seed)
        return {
            "problem_statement": "Compute the determinant of the matrix.",
            "latex_problem": (
                r"\det\begin{bmatrix}"
                f"{matrix[0][0]}&{matrix[0][1]}\\\\{matrix[1][0]}&{matrix[1][1]}"
                r"\end{bmatrix}"
            ),
            "starter_prompt": "Use the 2x2 determinant formula directly.",
            "expected_skill": "Computing a determinant",
            "concept_tags": ["Determinants"],
            "checker": "scalar_exact",
            "answer_key": {"value": fmt_number(det)},
        }
    if section == "6.2":
        return {
            "problem_statement": "Use determinant properties to find det(B) when det(A) = 4 and B is obtained by multiplying one row of A by 3.",
            "latex_problem": r"\det(A)=4,\quad B \text{ is obtained by multiplying one row of } A \text{ by } 3",
            "starter_prompt": "Recall exactly how a row scaling affects the determinant.",
            "expected_skill": "Determinant properties",
            "concept_tags": ["Determinant properties", "Row operations"],
            "checker": "scalar_exact",
            "answer_key": {"value": "12"},
        }
    if section == "7.1":
        return {
            "problem_statement": "Determine whether the matrix is diagonalizable.",
            "latex_problem": r"A=\begin{bmatrix}3&0\\0&1\end{bmatrix}",
            "starter_prompt": "Start by identifying the eigenvalues visible on the diagonal.",
            "expected_skill": "Diagonalization",
            "concept_tags": ["Diagonalization", "Eigenvalues"],
            "checker": "boolean_keyword",
            "answer_key": {"accepted": ["yes", "diagonalizable"]},
        }
    if section == "7.2":
        return {
            "problem_statement": "Find the eigenvalues of the matrix.",
            "latex_problem": r"A=\begin{bmatrix}2&1\\1&2\end{bmatrix}",
            "starter_prompt": "Begin by forming det(A - λI).",
            "expected_skill": "Finding eigenvalues",
            "concept_tags": ["Eigenvalues", "Characteristic polynomial"],
            "checker": "scalar_set",
            "answer_key": {"values": ["1", "3"]},
        }
    if section == "7.3":
        return {
            "problem_statement": "Find an eigenvector corresponding to the eigenvalue λ = 3 for the matrix A = [[2, 1], [1, 2]].",
            "latex_problem": r"A=\begin{bmatrix}2&1\\1&2\end{bmatrix},\quad \lambda=3",
            "starter_prompt": "Start by solving (A - 3I)x = 0.",
            "expected_skill": "Finding eigenvectors",
            "concept_tags": ["Eigenvectors", "Null space"],
            "checker": "vector_multiple",
            "answer_key": {"basis_vector": ["1", "1"]},
        }
    if section == "7.5":
        return {
            "problem_statement": "Find the complex eigenvalues of the rotation matrix.",
            "latex_problem": r"A=\begin{bmatrix}0&-1\\1&0\end{bmatrix}",
            "starter_prompt": "Begin with the characteristic polynomial det(A - λI).",
            "expected_skill": "Complex eigenvalues",
            "concept_tags": ["Complex eigenvalues", "Rotations"],
            "checker": "scalar_set",
            "answer_key": {"values": ["i", "-i"]},
        }

    return {
        "problem_statement": f"Work a representative problem from Section {section}.",
        "latex_problem": rf"\text{{Section {section}: }} {section_title(section)}",
        "starter_prompt": "Begin by identifying the main algebraic operation the section emphasizes.",
        "expected_skill": section_title(section),
        "concept_tags": [section_title(section)],
        "checker": "free_text",
        "answer_key": {"accepted": []},
    }


def problem_for(group: dict, problem_index: int, section_corpus: dict) -> dict:
    sections = group["sections"]
    section = sections[problem_index % len(sections)]
    difficulty_cycle = ["starter", "starter", "core", "core", "stretch"]
    difficulty_tier = difficulty_cycle[problem_index % len(difficulty_cycle)]
    base = generic_problem(section, problem_index, difficulty_tier)
    source_chunk_ids = pick_chunk_ids(section_corpus, [section], problem_index, take=3)
    return {
        "problem_id": f"{group['group_id']}_p{problem_index + 1:03d}",
        "unit_id": group["group_id"],
        "section_refs": [section],
        "difficulty_tier": difficulty_tier,
        "problem_statement": base["problem_statement"],
        "latex_problem": base["latex_problem"],
        "starter_prompt": base["starter_prompt"],
        "expected_skill": base["expected_skill"],
        "concept_tags": sorted(set(base["concept_tags"] + section_tags([section]))),
        "checker": base["checker"],
        "answer_key": base["answer_key"],
        "source_chunk_ids": source_chunk_ids,
        "grounding_context": [section_corpus["chunks_by_id"][chunk_id][:280] for chunk_id in source_chunk_ids],
    }


def build_skill_description(skill_title: str, section_refs: list[str], section_corpus: dict) -> str:
    section_names = [
        f"{section} ({section_corpus['sections'][section]['title']})"
        for section in section_refs
        if section in section_corpus["sections"]
    ]
    return f"{skill_title}. Covers: " + ", ".join(section_names)


def build_mixed_problems(
    *,
    session_prefix: str,
    session_kind: str,
    skill_payloads: list[dict],
    target_count: int,
    covered_skill_ids: list[str] | None = None,
) -> list[dict]:
    ordered_skills = sorted(skill_payloads, key=lambda item: item["skill_title"])
    if covered_skill_ids:
        allowed = set(covered_skill_ids)
        ordered_skills = [skill for skill in ordered_skills if skill["skill_id"] in allowed]
    pointers = {skill["skill_id"]: 0 for skill in ordered_skills}
    problems: list[dict] = []

    while len(problems) < target_count:
        added_in_round = False
        for skill in ordered_skills:
            if len(problems) >= target_count:
                break
            skill_problems = skill["problems"]
            if not skill_problems:
                continue
            pointer = pointers[skill["skill_id"]] % len(skill_problems)
            candidate = dict(skill_problems[pointer])
            pointers[skill["skill_id"]] += 1
            candidate["problem_id"] = f"{session_prefix}_p{len(problems) + 1:02d}"
            candidate["session_kind"] = session_kind
            candidate["source_skill_id"] = skill["skill_id"]
            problems.append(candidate)
            added_in_round = True
        if not added_in_round:
            break

    return problems[:target_count]


def build_unit_test_problems(unit_id: str, skill_payloads: list[dict]) -> list[dict]:
    target_count = min(11, max(8, len(skill_payloads)))
    return build_mixed_problems(
        session_prefix=f"{unit_id}_unit_test",
        session_kind="unit_test",
        skill_payloads=skill_payloads,
        target_count=target_count,
    )


def build_quizzes(unit_id: str, skill_payloads: list[dict]) -> list[dict]:
    ordered_skills = sorted(skill_payloads, key=lambda item: item["skill_title"])
    if not ordered_skills:
        return []

    checkpoints: list[int] = []
    covered = 3
    while covered < len(ordered_skills):
        checkpoints.append(covered)
        covered += 3
    if not checkpoints or checkpoints[-1] != len(ordered_skills):
        checkpoints.append(len(ordered_skills))

    quizzes = []
    for index, covered_count in enumerate(checkpoints, start=1):
        covered_skills = ordered_skills[:covered_count]
        covered_skill_ids = [skill["skill_id"] for skill in covered_skills]
        problems = build_mixed_problems(
            session_prefix=f"{unit_id}_quiz_{index:02d}",
            session_kind="quiz",
            skill_payloads=ordered_skills,
            target_count=5,
            covered_skill_ids=covered_skill_ids,
        )
        quizzes.append(
            {
                "quiz_id": f"{unit_id}_quiz_{index:02d}",
                "title": f"Quiz {index}",
                "covered_skill_ids": covered_skill_ids,
                "problem_count": len(problems),
                "problems": problems,
            }
        )
    return quizzes


def build_course_challenge(all_units: list[dict]) -> dict:
    pseudo_skills = []
    for unit in all_units:
        for skill in unit["skills"]:
            pseudo_skills.append(
                {
                    "skill_id": skill["skill_id"],
                    "skill_title": skill["skill_title"],
                    "problems": skill["problems"],
                }
            )
    problems = build_mixed_problems(
        session_prefix="course_challenge",
        session_kind="course_challenge",
        skill_payloads=pseudo_skills,
        target_count=20,
    )
    return {
        "course_challenge_id": "course_challenge",
        "title": "Course Challenge",
        "problem_count": len(problems),
        "problems": problems,
    }


def build_practice_bank(section_corpus: dict) -> dict:
    units = {}
    built_units = []
    for group in GROUPS:
        all_problems = [problem_for(group, index, section_corpus) for index in range(100)]
        skills_by_title: dict[str, list[dict]] = {}
        for problem in all_problems:
            skills_by_title.setdefault(problem["expected_skill"], []).append(problem)

        skills = []
        for skill_index, skill_title in enumerate(sorted(skills_by_title), start=1):
            problems = skills_by_title[skill_title]
            section_refs = sorted({section for problem in problems for section in problem["section_refs"]})
            skill_id = f"{group['group_id']}_skill_{slugify(skill_title)}"
            skill_problems = []
            for index, problem in enumerate(problems, start=1):
                item = dict(problem)
                item["problem_id"] = f"{skill_id}_p{index:03d}"
                item["unit_id"] = group["group_id"]
                item["skill_id"] = skill_id
                item["session_kind"] = "skill"
                skill_problems.append(item)

            skills.append(
                {
                    "skill_id": skill_id,
                    "skill_title": skill_title,
                    "skill_description": build_skill_description(skill_title, section_refs, section_corpus),
                    "section_refs": section_refs,
                    "problems": skill_problems,
                }
            )

        quizzes = build_quizzes(group["group_id"], skills)
        unit_test_problems = build_unit_test_problems(group["group_id"], skills)
        unit_payload = {
            "unit_id": group["group_id"],
            "title": group["title"],
            "display_label": group["display_label"],
            "section_refs": group["sections"],
            "skills": skills,
            "quizzes": quizzes,
            "unit_test": {
                "unit_test_id": f"{group['group_id']}_unit_test",
                "title": f"{group['title']} Unit Test",
                "covered_skill_ids": [skill["skill_id"] for skill in skills],
                "problem_count": len(unit_test_problems),
                "problems": unit_test_problems,
            },
        }
        units[group["group_id"]] = unit_payload
        built_units.append(unit_payload)
    return {
        "units": units,
        "course_challenge": build_course_challenge(built_units),
    }


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    section_corpus = build_section_corpus()
    section_corpus["chunks_by_id"] = {chunk["chunk_id"]: chunk["text"] for chunk in section_corpus["chunks"]}
    practice_bank = build_practice_bank(section_corpus)

    corpus_payload = {
        "textbook_title": section_corpus["textbook_title"],
        "source_path": section_corpus["source_path"],
        "sections": section_corpus["sections"],
        "chunks": section_corpus["chunks"],
    }

    with SECTION_CORPUS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(corpus_payload, handle, indent=2)

    with PRACTICE_BANK_PATH.open("w", encoding="utf-8") as handle:
        json.dump(practice_bank, handle, indent=2)

    print(f"Wrote {SECTION_CORPUS_PATH}")
    print(f"Wrote {PRACTICE_BANK_PATH}")


if __name__ == "__main__":
    main()
