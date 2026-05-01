from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from unittest import mock

import app
from math_tutor.progress import (
    PROGRESS_STORAGE_VERSION,
    build_course_summary,
    derive_skill_status,
    mastery_points_from_counters,
    normalize_progress_payload,
    rebuild_unit_progress,
    serialize_progress_payload,
    skill_snapshot,
    trailing_perfect_runs,
)


PRACTICE_BANK = json.loads(Path("math_tutor_data/practice_bank.json").read_text(encoding="utf-8"))
SECTION_CORPUS = json.loads(Path("math_tutor_data/section_corpus.json").read_text(encoding="utf-8"))


class LinearAlgebraPracticeTests(unittest.TestCase):
    @staticmethod
    def _find_problem(skill_id: str, problem_id: str) -> dict:
        for unit in PRACTICE_BANK["chapters"].values():
            for skill in unit["skills"]:
                if skill.get("skill_id") != skill_id:
                    continue
                for problem in skill.get("problems", []):
                    if problem.get("problem_id") == problem_id:
                        return problem
        raise AssertionError(f"Missing problem {skill_id}/{problem_id}")

    @staticmethod
    def _prepared_bank() -> dict:
        return app.prepare_practice_bank(json.loads(json.dumps(PRACTICE_BANK)))

    def _prepared_problem(self, skill_id: str, raw_problem_id: str) -> dict:
        prepared = self._prepared_bank()
        for unit in prepared["chapters"].values():
            for skill in unit["skills"]:
                if skill.get("skill_id") != skill_id:
                    continue
                for problem in skill.get("problems", []):
                    if problem.get("raw_problem_id") == raw_problem_id:
                        return problem
        raise AssertionError(f"Missing prepared problem {skill_id}/{raw_problem_id}")

    def _canonical_problem_answer(self, problem: dict) -> tuple[str, str]:
        if app.detect_answer_mode(problem) == "multiple_choice":
            return "multiple_choice", app.textual_choice_payload(problem)["correct"]
        checker = problem.get("checker")
        answer_key = problem.get("answer_key", {})

        if checker in {"free_text", "text_exact", "boolean_keyword"}:
            accepted = answer_key.get("accepted", [])
            return "local", str(accepted[0])
        if checker == "variable_assignment":
            variables = answer_key.get("variables", {})
            return "local", ", ".join(f"{name}={value}" for name, value in variables.items())
        if checker == "line_parameters":
            return "local", f"m={answer_key['m']}, b={answer_key['b']}"
        if checker == "pair_values":
            labels = answer_key.get("labels", ["x", "y"])
            return "local", f"{labels[0]}={answer_key['first']}, {labels[1]}={answer_key['second']}"
        return "local", app.hint_answer_text(problem)

    def _assert_problem_accepts_canonical_answer(self, problem: dict) -> None:
        answer_kind, answer = self._canonical_problem_answer(problem)
        if answer_kind == "multiple_choice":
            self.assertTrue(
                app.check_multiple_choice_answer(problem, answer),
                problem.get("raw_problem_id"),
            )
            return

        answer_mode = app.detect_answer_mode(problem)
        validation_error = app.validate_answer_format(answer_mode, answer, problem)
        self.assertIsNone(
            validation_error,
            f"{problem.get('raw_problem_id')} rejected canonical answer format: {validation_error}",
        )
        normalized = app.normalize_answer(answer_mode, answer)
        verdict = app.check_local_answer(problem, normalized)["verdict"]
        self.assertEqual(verdict, "correct", problem.get("raw_problem_id"))

    def setUp(self) -> None:
        app.st.session_state.clear()
        app.initialize_state()

    def test_normalize_answer_formats_common_inputs(self) -> None:
        self.assertEqual(app.normalize_answer("basic_numeric", " 3/4 "), "3/4")
        self.assertEqual(app.normalize_answer("vector", "[1,2]"), "[1, 2]")
        self.assertEqual(app.normalize_answer("matrix", "[1,2;3,4]"), "[1, 2; 3, 4]")

    def test_validate_answer_format_catches_common_errors(self) -> None:
        variable_problem = {"problem_statement": "Solve for x and y", "latex_problem": ""}
        self.assertIn(
            "Use variable assignments",
            app.validate_answer_format("variables", "[2,1]", variable_problem),
        )

        matrix_problem = {"problem_statement": "", "latex_problem": ""}
        self.assertEqual(
            app.validate_answer_format("matrix", "[1,2;3,4", matrix_problem),
            "Make sure your brackets are balanced.",
        )

    def test_check_local_answer_handles_scalar_vector_and_matrix(self) -> None:
        scalar_problem = {
            "input_type": "scalar",
            "checker": "scalar_exact",
            "computable_solution": 1,
            "answer_key": {"value": 1},
        }
        self.assertEqual(app.check_local_answer(scalar_problem, "1")["verdict"], "correct")
        self.assertEqual(app.check_local_answer(scalar_problem, "2")["verdict"], "incorrect")

        vector_problem = {
            "input_type": "vector_2",
            "checker": "vector_exact",
            "computable_solution": [[3], [4]],
            "answer_key": {"values": [[3], [4]]},
        }
        self.assertEqual(app.check_local_answer(vector_problem, "[3,4]")["verdict"], "correct")
        self.assertEqual(app.check_local_answer(vector_problem, "[4,3]")["verdict"], "incorrect")

        matrix_problem = {
            "input_type": "matrix_2x2",
            "checker": "matrix_exact",
            "computable_solution": [[1, 2], [3, 4]],
            "answer_key": {"rows": [[1, 2], [3, 4]]},
        }
        self.assertEqual(app.check_local_answer(matrix_problem, "[1,2;3,4]")["verdict"], "correct")
        self.assertEqual(app.check_local_answer(matrix_problem, "[1,2;4,3]")["verdict"], "incorrect")

    def test_multiple_choice_answer_check_is_deterministic(self) -> None:
        problem = {
            "problem_id": "mc_01",
            "input_type": "multiple_choice",
            "checker": "multiple_choice",
            "computable_solution": "Not Invertible",
            "problem_statement": "Is the matrix [[2,4],[1,2]] invertible?",
            "answer_key": {"accepted": ["Not Invertible"]},
        }
        self.assertTrue(app.is_textual_multiple_choice_problem(problem))
        payload = app.textual_choice_payload(problem)
        self.assertIn("Not Invertible", payload["options"])
        self.assertTrue(app.check_multiple_choice_answer(problem, "Not Invertible"))
        self.assertFalse(app.check_multiple_choice_answer(problem, "Invertible"))

    def test_explicit_multiple_choice_supports_answer_letters_and_prefixed_labels(self) -> None:
        problem = {
            "problem_id": "mc_letter_01",
            "input_type": "multiple_choice",
            "checker": "multiple_choice",
            "question": "Pick the correct matrix.",
            "options": [
                "A) $$ \\\\begin{bmatrix} 1 & 0 \\\\\\\\ 0 & 1 \\\\end{bmatrix} $$",
                "B) $$ \\\\begin{bmatrix} 1 & 2 \\\\\\\\ 3 & 4 \\\\end{bmatrix} $$",
            ],
            "correct_answer_letter": "B",
        }

        payload = app.textual_choice_payload(problem)
        spec = app.build_problem_player_spec(problem)

        self.assertEqual(payload["correct"], "[1, 2; 3, 4]")
        self.assertEqual(payload["options"][0], "[1, 0; 0, 1]")
        self.assertEqual(spec["options"][0]["label"], "$$ \\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix} $$")
        self.assertTrue(app.check_multiple_choice_answer(problem, "[1, 2; 3, 4]"))

    def test_course_map_tile_link_stays_in_same_tab(self) -> None:
        markup = app.course_map_tile_link(
            "?map_action=start_skill&unit_id=chapter_04&skill_id=chapter_04_skill_05",
            "ka-tile-mastered",
            "♛",
            "Diagonalization • Mastered",
        )
        self.assertIn("target='_self'", markup)
        self.assertIn("href='?map_action=start_skill&amp;unit_id=chapter_04&amp;skill_id=chapter_04_skill_05'", markup)
        self.assertIn("class='ka-tile-link'", markup)

    def test_reset_answer_ui_state_clears_stale_controls(self) -> None:
        state = {
            "answer_choice": "No solution",
            "answer_choice_problem_id": "old_problem",
            "show_keypad": True,
            "clear_answer_buffer_pending": False,
        }
        app.reset_answer_ui_state(state)
        self.assertEqual(state["answer_choice"], "")
        self.assertIsNone(state["answer_choice_problem_id"])
        self.assertFalse(state["show_keypad"])
        self.assertTrue(state["clear_answer_buffer_pending"])

    def test_serialize_and_normalize_progress_payload(self) -> None:
        mini_bank = {
            "chapters": {
                "chapter_01": {
                    "unit_id": "chapter_01",
                    "display_label": "Chapter 1",
                    "title": "Systems",
                    "skills": [
                        {"skill_id": "skill_a"},
                        {"skill_id": "skill_b"},
                    ],
                }
            }
        }
        state = {
            "unit_progress": {
                "chapter_01": {
                    "skills": {
                        "skill_a": skill_snapshot(
                            attempt_scores=[5, 5],
                            flawless_skill_challenge_runs=1,
                            unit_test_correct_count=1,
                            unit_test_attempt_count=1,
                        ),
                        "skill_b": skill_snapshot(
                            attempt_scores=[3],
                            flawless_skill_challenge_runs=0,
                            unit_test_correct_count=0,
                            unit_test_attempt_count=1,
                        ),
                    }
                }
            },
            "selected_unit_id": "chapter_01",
            "selected_skill_id": "skill_a",
            "current_session_kind": "skill",
            "current_session_id": "skill_a",
            "current_problem_index": 1,
            "current_session_score": 1,
            "current_session_correct_problem_ids": ["p1"],
            "current_session_first_attempt_outcomes": {"p1": True, "p2": False},
            "current_session_problems": [{"problem_id": "p1"}, {"problem_id": "p2"}],
        }
        payload = serialize_progress_payload(state, mini_bank)
        self.assertEqual(payload["version"], PROGRESS_STORAGE_VERSION)
        self.assertEqual(payload["skill_status_by_id"]["skill_a"], "Mastered")
        self.assertEqual(payload["attempt_history_by_skill"]["skill_b"], [3])
        self.assertEqual(payload["flawless_skill_challenge_runs_by_skill"]["skill_a"], 1)
        self.assertEqual(payload["unit_test_correct_by_skill"]["skill_a"], 1)
        self.assertEqual(payload["last_session_state"]["problem_index"], 1)
        self.assertEqual(payload["last_session_state"]["correct_problem_ids"], ["p1"])
        self.assertEqual(payload["last_session_state"]["first_attempt_outcomes"], {"p1": True, "p2": False})
        self.assertEqual(payload["course_summary"]["mastered_skills"], 1)

        normalized = normalize_progress_payload(payload, mini_bank)
        rebuilt = rebuild_unit_progress(
            mini_bank,
            normalized["skill_status_by_id"],
            normalized["attempt_history_by_skill"],
            normalized["flawless_skill_challenge_runs_by_skill"],
            normalized["unit_test_correct_by_skill"],
            normalized["unit_test_attempts_by_skill"],
        )
        self.assertEqual(
            rebuilt["chapter_01"]["skills"]["skill_a"]["flawless_skill_challenge_runs"],
            1,
        )
        self.assertEqual(
            normalized["last_session_state"]["first_attempt_outcomes"],
            {"p1": True, "p2": False},
        )
        self.assertEqual(normalized["course_summary"]["skills_started"], 2)

    def test_progress_version_mismatch_falls_back_to_empty(self) -> None:
        mini_bank = {
            "chapters": {
                "chapter_01": {
                    "unit_id": "chapter_01",
                    "display_label": "Chapter 1",
                    "title": "Systems",
                    "skills": [{"skill_id": "skill_a"}],
                }
            }
        }
        normalized = normalize_progress_payload({"version": 999}, mini_bank)
        self.assertEqual(normalized["skill_status_by_id"], {})
        self.assertIsNone(normalized["last_session_state"])

    def test_progress_helpers_compute_summary_and_trailing_perfect_runs(self) -> None:
        self.assertEqual(trailing_perfect_runs([3, 5, 5]), 2)
        self.assertEqual(mastery_points_from_counters(1, 0), 2)
        self.assertEqual(mastery_points_from_counters(1, 1), 3)
        self.assertEqual(derive_skill_status(skill_snapshot(unit_test_correct_count=1)), "Attempted")
        self.assertEqual(derive_skill_status(skill_snapshot(attempt_scores=[1])), "Attempted")
        self.assertEqual(derive_skill_status(skill_snapshot(attempt_scores=[4])), "Familiar")
        self.assertEqual(
            derive_skill_status(skill_snapshot(attempt_scores=[5], flawless_skill_challenge_runs=1)),
            "Proficient",
        )
        self.assertEqual(
            derive_skill_status(skill_snapshot(attempt_scores=[5, 5], flawless_skill_challenge_runs=2)),
            "Mastered",
        )
        self.assertEqual(
            derive_skill_status(skill_snapshot(attempt_scores=[4], unit_test_correct_count=1)),
            "Familiar",
        )
        self.assertEqual(
            derive_skill_status(
                skill_snapshot(
                    attempt_scores=[5],
                    flawless_skill_challenge_runs=1,
                    unit_test_correct_count=1,
                )
            ),
            "Mastered",
        )
        summary = build_course_summary(
            {
                "chapters": {
                    "chapter_01": {
                        "unit_id": "chapter_01",
                        "skills": [{"skill_id": "skill_a"}, {"skill_id": "skill_b"}],
                    }
                }
            },
            {
                "chapter_01": {
                    "skills": {
                        "skill_a": skill_snapshot(
                            attempt_scores=[5],
                            flawless_skill_challenge_runs=1,
                            unit_test_correct_count=1,
                        ),
                        "skill_b": skill_snapshot(
                            attempt_scores=[2],
                            unit_test_attempt_count=1,
                        ),
                    }
                }
            },
        )
        self.assertEqual(summary["skills_started"], 2)
        self.assertEqual(summary["mastered_skills"], 1)

    def test_course_structure_uses_four_groups_with_five_skills_each(self) -> None:
        expected = {
            "chapter_01": ("Group 1", "Homework sets 1-3"),
            "chapter_02": ("Group 2", "Homework sets 4-5"),
            "chapter_03": ("Group 3", "Homework sets 6-8"),
            "chapter_04": ("Group 4", "Homework sets 9-10"),
        }

        self.assertEqual(set(PRACTICE_BANK["chapters"]), set(expected))
        for unit_id, (label, description) in expected.items():
            unit = PRACTICE_BANK["chapters"][unit_id]
            self.assertEqual(unit["display_label"], label)
            self.assertEqual(unit["description"], description)
            self.assertEqual(app.chapter_label(unit), label)
            self.assertEqual(len(unit["skills"]), 5)
            self.assertEqual(unit["unit_test"]["title"], f"{label} Test")
            self.assertEqual(
                unit["unit_test"]["covered_skill_ids"],
                [skill["skill_id"] for skill in unit["skills"]],
            )

    def test_chapter_one_skill_one_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_01"]["skills"][0]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g1_s1_01", "g1_s1_02", "g1_s1_03", "g1_s1_04"])
        self.assertEqual(second_attempt, ["g1_s1_05", "g1_s1_06", "g1_s1_07", "g1_s1_08"])

    def test_chapter_one_skill_two_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_01"]["skills"][1]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g1_s2_01", "g1_s2_02", "g1_s2_03", "g1_s2_04"])
        self.assertEqual(second_attempt, ["g1_s2_05", "g1_s2_06", "g1_s2_07", "g1_s2_08"])

    def test_chapter_one_skill_three_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_01"]["skills"][2]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g1_s3_01", "g1_s3_02", "g1_s3_03", "g1_s3_04"])
        self.assertEqual(second_attempt, ["g1_s3_05", "g1_s3_06", "g1_s3_07", "g1_s3_08"])

    def test_chapter_one_skill_four_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_01"]["skills"][3]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g1_s4_01", "g1_s4_02", "g1_s4_03", "g1_s4_04"])
        self.assertEqual(second_attempt, ["g1_s4_05", "g1_s4_06", "g1_s4_07", "g1_s4_08"])

    def test_chapter_one_skill_five_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_01"]["skills"][4]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g1_s5_01", "g1_s5_02", "g1_s5_03", "g1_s5_04"])
        self.assertEqual(second_attempt, ["g1_s5_05", "g1_s5_06", "g1_s5_07", "g1_s5_08"])

    def test_chapter_two_skill_one_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_02"]["skills"][0]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g2_s1_01", "g2_s1_02", "g2_s1_03", "g2_s1_04"])
        self.assertEqual(second_attempt, ["g2_s1_05", "g2_s1_06", "g2_s1_07", "g2_s1_08"])

    def test_chapter_two_skill_two_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_02"]["skills"][1]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g2_s2_01", "g2_s2_02", "g2_s2_03", "g2_s2_04"])
        self.assertEqual(second_attempt, ["g2_s2_05", "g2_s2_06", "g2_s2_07", "g2_s2_08"])

    def test_chapter_two_skill_three_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_02"]["skills"][2]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g2_s3_01", "g2_s3_02", "g2_s3_03", "g2_s3_04"])
        self.assertEqual(second_attempt, ["g2_s3_05", "g2_s3_06", "g2_s3_07", "g2_s3_08"])

    def test_chapter_two_skill_four_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_02"]["skills"][3]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g2_s4_01", "g2_s4_02", "g2_s4_03", "g2_s4_04"])
        self.assertEqual(second_attempt, ["g2_s4_05", "g2_s4_06", "g2_s4_07", "g2_s4_08"])

    def test_chapter_two_skill_five_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_02"]["skills"][4]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g2_s5_01", "g2_s5_02", "g2_s5_03", "g2_s5_04"])
        self.assertEqual(second_attempt, ["g2_s5_05", "g2_s5_06", "g2_s5_07", "g2_s5_08"])

    def test_chapter_three_skill_one_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_03"]["skills"][0]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g3_s1_01", "g3_s1_02", "g3_s1_03", "g3_s1_04"])
        self.assertEqual(second_attempt, ["g3_s1_05", "g3_s1_06", "g3_s1_07", "g3_s1_08"])

    def test_chapter_three_skill_two_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_03"]["skills"][1]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g3_s2_01", "g3_s2_02", "g3_s2_03", "g3_s2_04"])
        self.assertEqual(second_attempt, ["g3_s2_05", "g3_s2_06", "g3_s2_07", "g3_s2_08"])

    def test_chapter_three_skill_three_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_03"]["skills"][2]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g3_s3_01", "g3_s3_02", "g3_s3_03", "g3_s3_04"])
        self.assertEqual(second_attempt, ["g3_s3_05", "g3_s3_06", "g3_s3_07", "g3_s3_08"])

    def test_chapter_three_skill_four_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_03"]["skills"][3]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g3_s4_01", "g3_s4_02", "g3_s4_03", "g3_s4_04"])
        self.assertEqual(second_attempt, ["g3_s4_05", "g3_s4_06", "g3_s4_07", "g3_s4_08"])

    def test_chapter_three_skill_five_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_03"]["skills"][4]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g3_s5_01", "g3_s5_02", "g3_s5_03", "g3_s5_04"])
        self.assertEqual(second_attempt, ["g3_s5_05", "g3_s5_06", "g3_s5_07", "g3_s5_08"])

    def test_chapter_four_skill_one_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_04"]["skills"][0]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g4_s1_01", "g4_s1_02", "g4_s1_03", "g4_s1_04"])
        self.assertEqual(second_attempt, ["g4_s1_05", "g4_s1_06", "g4_s1_07", "g4_s1_08"])

    def test_chapter_four_skill_two_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_04"]["skills"][1]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g4_s2_01", "g4_s2_02", "g4_s2_03", "g4_s2_04"])
        self.assertEqual(second_attempt, ["g4_s2_05", "g4_s2_06", "g4_s2_07", "g4_s2_08"])

    def test_chapter_four_skill_three_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_04"]["skills"][2]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g4_s3_01", "g4_s3_02", "g4_s3_03", "g4_s3_04"])
        self.assertEqual(second_attempt, ["g4_s3_05", "g4_s3_06", "g4_s3_07", "g4_s3_08"])

    def test_chapter_four_skill_four_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_04"]["skills"][3]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g4_s4_01", "g4_s4_02", "g4_s4_03", "g4_s4_04"])
        self.assertEqual(second_attempt, ["g4_s4_05", "g4_s4_06", "g4_s4_07", "g4_s4_08"])

    def test_chapter_four_skill_five_attempt_windows_use_first_then_last_four(self) -> None:
        skill = PRACTICE_BANK["chapters"]["chapter_04"]["skills"][4]
        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]

        self.assertEqual(first_attempt, ["g4_s5_01", "g4_s5_02", "g4_s5_03", "g4_s5_04"])
        self.assertEqual(second_attempt, ["g4_s5_05", "g4_s5_06", "g4_s5_07", "g4_s5_08"])

    def test_chapter_one_skill_one_uses_four_problem_progression_ladder(self) -> None:
        self.assertEqual(
            derive_skill_status(
                skill_snapshot(
                    attempt_scores=[1],
                    challenge_problem_count=4,
                    familiar_score_threshold=3,
                )
            ),
            "Attempted",
        )
        self.assertEqual(
            derive_skill_status(
                skill_snapshot(
                    attempt_scores=[2],
                    challenge_problem_count=4,
                    familiar_score_threshold=3,
                )
            ),
            "Attempted",
        )
        self.assertEqual(
            derive_skill_status(
                skill_snapshot(
                    attempt_scores=[3],
                    challenge_problem_count=4,
                    familiar_score_threshold=3,
                )
            ),
            "Familiar",
        )
        self.assertEqual(
            derive_skill_status(
                skill_snapshot(
                    attempt_scores=[4],
                    flawless_skill_challenge_runs=1,
                    challenge_problem_count=4,
                    familiar_score_threshold=3,
                )
            ),
            "Proficient",
        )
        self.assertEqual(
            derive_skill_status(
                skill_snapshot(
                    attempt_scores=[4, 4],
                    flawless_skill_challenge_runs=2,
                    challenge_problem_count=4,
                    familiar_score_threshold=3,
                )
            ),
            "Mastered",
        )

        prepared = self._prepared_bank()
        app.initialize_bank_state(prepared)
        progress = app.skill_progress("chapter_01", "chapter_01_skill_01")
        progress["attempt_scores"] = [4, 4]
        progress["flawless_skill_challenge_runs"] = 2

        self.assertEqual(app.refresh_skill_status("chapter_01", "chapter_01_skill_01"), "Mastered")
        self.assertEqual(progress["consecutive_perfect_runs"], 2)

    def test_chapter_one_skill_one_player_spec_preserves_latex_prompt_choices_and_hints(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_01", "g1_s1_02")
        app.st.session_state["unit_one_hint_revealed_steps_by_problem_id"][problem["problem_id"]] = 2

        spec = app.build_problem_player_spec(problem)

        self.assertEqual(spec["kind"], "multiple_choice")
        self.assertIn("$$ B = \\begin{bmatrix}", spec["prompt"])
        self.assertTrue(spec["options"])
        self.assertIn("$$ \\begin{bmatrix}", spec["options"][0]["label"])
        self.assertNotIn("$$", spec["options"][0]["value"])
        self.assertEqual(
            spec["revealedHintSteps"][:2],
            [
                "Step 1: To find the original matrix, you must perform the inverse row operation on matrix $B$.",
                "Step 2: The inverse operation of subtracting $2R_1$ from $R_2$ is adding $2R_1$ back to $R_2$. The required operation is $R_2 \\to R_2 + 2R_1$.",
            ],
        )

    def test_chapter_one_skill_one_prepared_content_preserves_latex_markup(self) -> None:
        prepared = self._prepared_bank()
        skill = prepared["chapters"]["chapter_01"]["skills"][0]

        self.assertIn("$$ \\begin{bmatrix}", skill["problems"][0]["problem_statement"])
        self.assertIn("$x_1 = 4 + 2x_2$", skill["problems"][0]["hints"][-1])
        self.assertIn("\\begin{bmatrix}", skill["problems"][1]["options"][0])

    def test_chapter_one_skill_two_prepared_content_preserves_latex_markup(self) -> None:
        prepared = self._prepared_bank()
        skill = prepared["chapters"]["chapter_01"]["skills"][1]

        self.assertIn("$CH_4 + O_2 \\rightarrow CO_2 + H_2O$", skill["problems"][0]["problem_statement"])
        self.assertIn("\\begin{bmatrix}", skill["problems"][0]["options"][0])
        self.assertIn("$150 \\le x_3 \\le 300$", skill["problems"][5]["hints"][-1])

    def test_problem_player_uses_local_katex_assets(self) -> None:
        html = Path("math_tutor/components/problem_player_v5/index.html").read_text(encoding="utf-8")
        self.assertIn('href="./vendor/css/katex.css"', html)
        self.assertIn('src="./vendor/js/katex.min.js"', html)
        self.assertNotIn("cdn.jsdelivr.net/npm/katex", html)

    def test_prepare_practice_bank_builds_unique_ids_and_unit_tests(self) -> None:
        mini_bank = {
            "chapters": {
                "chapter_01": {
                    "unit_id": "chapter_01",
                    "display_label": "Chapter 1",
                    "title": "Systems",
                    "skills": [
                        {
                            "skill_id": "skill_a",
                            "skill_title": "Solve systems",
                            "problems": [
                                {
                                    "problem_id": "skill1_01",
                                    "problem_statement": "Solve $$\\begin{cases} x+y=4 \\\\ x-y=2 \\end{cases}$$",
                                    "starter_prompt": "Enter your answer below.",
                                    "input_type": "vector_2",
                                    "checker": "variable_assignment",
                                }
                            ],
                        },
                        {
                            "skill_id": "skill_b",
                            "skill_title": "Read augmented matrices",
                            "problems": [
                                {
                                    "problem_id": "skill1_01",
                                    "problem_statement": "Interpret $$\\begin{bmatrix} 1 & 0 & | & 2 \\\\ 0 & 1 & | & 3 \\end{bmatrix}$$.",
                                    "starter_prompt": "Enter your answer below.",
                                    "input_type": "multiple_choice",
                                    "checker": "multiple_choice",
                                }
                            ],
                        },
                    ],
                    "unit_test": {"unit_test_id": "chapter_01_test", "problems": []},
                }
            }
        }

        prepared = app.prepare_practice_bank(mini_bank)
        unit = prepared["chapters"]["chapter_01"]
        skill_problem_ids = [skill["problems"][0]["problem_id"] for skill in unit["skills"]]
        self.assertEqual(len(set(skill_problem_ids)), 2)
        self.assertEqual(len(unit["unit_test"]["problems"]), 2)
        self.assertTrue(all(problem["problem_id"].startswith("unit_test:") for problem in unit["unit_test"]["problems"]))

    def test_problem_formatting_and_answer_modes_are_polished(self) -> None:
        plain_text = app._plainify_latex_text(
            "Apply $R_1 \\\\leftrightarrow R_2$ to $$\\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}$$ in $\\\\mathbb{R}^2$."
        )
        self.assertIn("<->", plain_text)
        self.assertIn("[1, 2; 3, 4]", plain_text)
        self.assertIn("R^2", plain_text)

        variable_problem = {
            "problem_statement": "Solve $$\\begin{cases} x+y=4 \\\\ x-y=2 \\end{cases}$$",
            "input_type": "vector_2",
            "checker": "variable_assignment",
        }
        self.assertEqual(app.detect_answer_mode(variable_problem), "variables")

    def test_transport_escaped_math_text_is_decoded_before_rendering(self) -> None:
        raw = r"Prompt:\n$$ \\begin{bmatrix} 1 \\\\ 2 \\end{bmatrix} $$"
        decoded = app.decode_transport_math_text(raw)

        self.assertIn("Prompt:\n$$", decoded)
        self.assertIn(r"\begin{bmatrix} 1 \\ 2 \end{bmatrix}", decoded)
        self.assertNotIn(r"\\begin{bmatrix}", decoded)

    def test_problem_player_component_contains_transport_math_decoder(self) -> None:
        html = Path("math_tutor/components/problem_player_v5/index.html").read_text(encoding="utf-8")
        self.assertIn("function decodeTransportMathText(value)", html)
        self.assertIn("function parseMixedMathSegments(text)", html)
        self.assertIn("window.katex.renderToString", html)
        self.assertNotIn("esm.sh/react-markdown", html)

    def test_chapter_one_skill_two_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_02", "g1_s2_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_one_skill_three_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_03", "g1_s3_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_one_skill_four_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_04", "g1_s4_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_one_skill_five_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_05", "g1_s5_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_two_skill_one_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_01", "g2_s1_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_two_skill_two_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_02", "g2_s2_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_two_skill_three_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_03", "g2_s3_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_two_skill_four_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_04", "g2_s4_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_two_skill_five_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_05", "g2_s5_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_three_skill_one_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_01", "g3_s1_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_three_skill_two_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_02", "g3_s2_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_three_skill_three_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_03", "g3_s3_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_three_skill_four_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_04", "g3_s4_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_three_skill_five_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_05", "g3_s5_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_four_skill_one_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_01", "g4_s1_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_four_skill_two_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_02", "g4_s2_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_four_skill_three_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_03", "g4_s3_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_four_skill_four_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_04", "g4_s4_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_four_skill_five_uses_streamlit_multiple_choice_renderer(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_05", "g4_s5_01")

        self.assertTrue(app.use_streamlit_multiple_choice_renderer(problem))
        self.assertTrue(
            app.check_multiple_choice_answer(
                problem,
                app.textual_choice_payload(problem)["correct"],
            )
        )

    def test_chapter_one_skill_four_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_04", "g1_s4_08")

        self.assertIn(r"\vec{b}", problem["hints"][1])
        self.assertIn("might be inconsistent", problem["hints"][-1])

    def test_chapter_one_skill_three_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_03", "g1_s3_08")

        self.assertEqual(problem["hints"][0].count("$"), 2)
        self.assertIn(r"\vec{u}", problem["hints"][0])
        self.assertIn(r"\begin{bmatrix}", problem["hints"][-1])

    def test_chapter_one_skill_five_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_05", "g1_s5_08")

        self.assertIn(r"\vec{u}", problem["hints"][-1])
        self.assertIn(r"\vec{0}", problem["hints"][-1])

    def test_chapter_two_skill_one_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_01", "g2_s1_08")

        self.assertIn(r"\begin{bmatrix}", problem["hints"][0])
        self.assertIn(r"\cdot", problem["hints"][1])

    def test_chapter_two_skill_two_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_02", "g2_s2_08")

        self.assertIn(r"(A^T)^{-1}", problem["hints"][-1])
        self.assertIn(r"(A^{-1})^T", problem["hints"][-1])

    def test_chapter_two_skill_three_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_03", "g2_s3_05")

        self.assertIn(r"RREF\vec{x}", problem["hints"][0])
        self.assertIn(r"[-2, 1, 0]^T", problem["hints"][-1])

    def test_chapter_two_skill_four_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_04", "g2_s4_01")

        self.assertIn(r"\text{rank}(A)", problem["hints"][0])
        self.assertIn(r"\text{dim}(\text{ker}(A))", problem["hints"][-1])

    def test_chapter_two_skill_five_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_05", "g2_s5_04")

        self.assertIn(r"[p]_{\mathcal{B}}", problem["problem_statement"])
        self.assertIn(r"[4, -3, 1]^T", problem["hints"][-1])

    def test_chapter_three_skill_one_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_01", "g3_s1_02")

        self.assertIn(r"T(\vec{e}_1)", problem["problem_statement"])
        self.assertIn(r"\begin{bmatrix}", problem["hints"][-1])
        self.assertIn("-22", problem["hints"][-1])

    def test_chapter_three_skill_two_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_02", "g3_s2_08")

        self.assertIn(r"[p]_\mathcal{C}", problem["problem_statement"])
        self.assertIn(r"P_{\mathcal{B} \leftarrow \mathcal{C}}", problem["hints"][0])
        self.assertIn(r"[-1, -2, 1]^T", problem["hints"][2])

    def test_chapter_three_skill_three_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_03", "g3_s3_07")

        self.assertIn(r"\vec{x}", problem["problem_statement"])
        self.assertIn(r"\langle \vec{x}, \vec{y} \rangle", problem["hints"][-1])
        self.assertIn(r"\|\vec{x} + \vec{y}\|^2", problem["hints"][0])

    def test_chapter_three_skill_three_orthonormal_option_uses_distinct_indices_wording(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_03", "g3_s3_04")

        self.assertIn("for all distinct $i$ and $j$", problem["options"][0])
        self.assertIn("whenever $i$ and $j$ are distinct", problem["hints"][1])

    def test_chapter_three_skill_four_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_04", "g3_s4_04")

        self.assertIn(r"W^{\perp}", self._prepared_problem("chapter_03_skill_04", "g3_s4_01")["problem_statement"])
        self.assertIn(r"\mathbb{R}^n", self._prepared_problem("chapter_03_skill_04", "g3_s4_01")["problem_statement"])
        self.assertIn(r"A^T", problem["hints"][-1])

    def test_chapter_three_skill_four_vector_options_preserve_three_entry_matrix_layout(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_04", "g3_s4_05")

        self.assertIn(r"\begin{bmatrix} 1 \\ 2 \\ 1 \end{bmatrix}", problem["options"][0])
        self.assertIn(r"\begin{bmatrix} 1 \\ 5 \\ 1 \end{bmatrix}", problem["options"][3])

    def test_chapter_three_skill_five_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_05", "g3_s5_02")

        self.assertIn(r"\hat{x}", problem["problem_statement"])
        self.assertIn("column space", problem["hints"][-1].lower())
        self.assertNotRegex(problem["hints"][0], r"\\begin\{|\\end\{|\\\\[A-Za-z]+")

    def test_chapter_three_skill_five_design_matrix_problem_preserves_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_05", "g3_s5_03")

        self.assertIn(r"\vec{x}", problem["problem_statement"])
        self.assertIn(r"\begin{bmatrix}", problem["options"][2])
        self.assertIn("design matrix", problem["hints"][2].lower())

    def test_chapter_four_skill_one_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_01", "g4_s1_05")

        self.assertIn(r"[T]_\mathcal{B}", problem["problem_statement"])
        self.assertIn(r"P^{-1}AP", problem["options"][-1])
        self.assertNotRegex(problem["hints"][0], r"\\begin\{|\\end\{|\\\\[A-Za-z]+")

    def test_chapter_four_skill_one_polynomial_operator_problem_preserves_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_01", "g4_s1_06")

        self.assertIn(r"T(p(t)) = p(0) \cdot 1", problem["problem_statement"])
        self.assertIn(r"\begin{bmatrix}", problem["options"][0])
        self.assertNotRegex(problem["hints"][0], r"\\begin\{|\\end\{|\\\\[A-Za-z]+")

    def test_chapter_four_skill_two_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_02", "g4_s2_06")

        self.assertIn(r"\det(A^T A^{-1})", problem["problem_statement"])
        self.assertIn("one fourth", problem["hints"][2].lower())
        self.assertNotRegex(problem["hints"][0], r"\\begin\{|\\end\{|\\\\[A-Za-z]+")

    def test_chapter_four_skill_three_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_03", "g4_s3_03")

        self.assertIn(r"A B^T A^{-1}", problem["problem_statement"])
        self.assertIn(r"\det(B)", problem["options"][-1])
        self.assertNotRegex(problem["hints"][0], r"\\begin\{|\\end\{|\\\\[A-Za-z]+")

    def test_chapter_four_skill_four_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_04", "g4_s4_03")

        self.assertIn(r"\lambda", problem["problem_statement"])
        self.assertIn(r"A - \lambda I", problem["options"][0])
        self.assertNotRegex(problem["hints"][0], r"\\begin\{|\\end\{|\\\\[A-Za-z]+")

    def test_chapter_four_skill_five_prepared_hints_preserve_latex_markup(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_05", "g4_s5_03")

        self.assertIn(r"A = PDP^{-1}", problem["problem_statement"])
        self.assertIn(r"P D^3 P^{-1}", problem["options"][2])
        self.assertNotRegex(problem["hints"][0], r"\\begin\{|\\end\{|\\\\[A-Za-z]+")

    def test_skill_attempt_problems_rotate_through_new_bank_items(self) -> None:
        prepared = self._prepared_bank()
        skill = prepared["chapters"]["chapter_01"]["skills"][0]

        first_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 0)]
        second_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 1)]
        third_attempt = [problem["problem_id"] for problem in app.skill_attempt_problems(skill, 2)]

        self.assertEqual(len(first_attempt), 4)
        self.assertEqual(len(second_attempt), 4)
        self.assertEqual(len(set(first_attempt)), 4)
        self.assertEqual(len(set(second_attempt)), 4)
        self.assertNotEqual(first_attempt, second_attempt)
        self.assertTrue(set(first_attempt).isdisjoint(set(second_attempt)))
        self.assertEqual(first_attempt, third_attempt)

    def test_hint_marks_problem_incorrect_for_first_attempt_scoring(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_01", "g1_s1_01")
        problem_id = problem["problem_id"]

        app.reveal_stepwise_hint_step(problem)

        self.assertFalse(app.st.session_state["current_session_first_attempt_outcomes"][problem_id])
        self.assertEqual(app.st.session_state["unit_one_hint_revealed_steps_by_problem_id"][problem_id], 1)
        self.assertTrue(app.st.session_state["unit_one_hint_used_by_problem_id"][problem_id])

    def test_initial_correct_answer_scores_and_advances(self) -> None:
        prepared = self._prepared_bank()
        app.initialize_bank_state(prepared)
        unit = prepared["chapters"]["chapter_01"]
        skill = unit["skills"][0]
        problems = app.skill_attempt_problems(skill, 0)[:2]
        first_problem = problems[0]
        second_problem = problems[1]
        correct_answer = app.textual_choice_payload(first_problem)["correct"]

        app.st.session_state["selected_unit_id"] = unit["unit_id"]
        app.st.session_state["selected_skill_id"] = skill["skill_id"]
        app.st.session_state["current_session_kind"] = "skill"
        app.st.session_state["current_session_id"] = skill["skill_id"]
        app.st.session_state["current_session_problems"] = problems
        app.st.session_state["current_problem_index"] = 0
        app.st.session_state["current_problem"] = first_problem
        app.st.session_state["current_problem_id"] = first_problem["problem_id"]
        app.st.session_state["current_session_score"] = 0
        app.st.session_state["current_session_correct_problem_ids"] = []
        app.st.session_state["current_session_first_attempt_outcomes"] = {}

        def fake_load_current_session_problem(_corpus: dict) -> None:
            app.st.session_state["current_problem"] = second_problem
            app.st.session_state["current_problem_id"] = second_problem["problem_id"]

        with mock.patch.object(app, "load_current_session_problem", side_effect=fake_load_current_session_problem), mock.patch.object(
            app.st,
            "rerun",
            lambda: None,
        ):
            app.handle_problem_submission_result(
                practice_bank=prepared,
                problem=first_problem,
                normalized_prompt=app.normalize_text(correct_answer),
                evaluation={"verdict": "correct", "render_latex": "", "socratic_prompt": ""},
            )

        self.assertEqual(app.st.session_state["current_problem_index"], 1)
        self.assertEqual(app.st.session_state["current_problem_id"], second_problem["problem_id"])
        self.assertEqual(app.st.session_state["current_session_score"], 1)
        self.assertTrue(app.st.session_state["current_session_first_attempt_outcomes"][first_problem["problem_id"]])

    def test_correct_after_initial_wrong_answer_advances_without_awarding_score(self) -> None:
        prepared = self._prepared_bank()
        app.initialize_bank_state(prepared)
        unit = prepared["chapters"]["chapter_01"]
        skill = unit["skills"][0]
        problems = app.skill_attempt_problems(skill, 0)[:2]
        first_problem = problems[0]
        second_problem = problems[1]
        payload = app.textual_choice_payload(first_problem)
        correct_answer = payload["correct"]
        wrong_answer = next(option for option in payload["options"] if option != correct_answer)

        app.st.session_state["selected_unit_id"] = unit["unit_id"]
        app.st.session_state["selected_skill_id"] = skill["skill_id"]
        app.st.session_state["current_session_kind"] = "skill"
        app.st.session_state["current_session_id"] = skill["skill_id"]
        app.st.session_state["current_session_problems"] = problems
        app.st.session_state["current_problem_index"] = 0
        app.st.session_state["current_problem"] = first_problem
        app.st.session_state["current_problem_id"] = first_problem["problem_id"]
        app.st.session_state["current_session_score"] = 0
        app.st.session_state["current_session_correct_problem_ids"] = []
        app.st.session_state["current_session_first_attempt_outcomes"] = {}

        def fake_load_current_session_problem(_corpus: dict) -> None:
            app.st.session_state["current_problem"] = second_problem
            app.st.session_state["current_problem_id"] = second_problem["problem_id"]

        with mock.patch.object(
            app,
            "load_current_session_problem",
            side_effect=fake_load_current_session_problem,
        ), mock.patch.object(app.st, "rerun", lambda: None):
            app.handle_problem_submission_result(
                practice_bank=prepared,
                problem=first_problem,
                normalized_prompt=app.normalize_text(wrong_answer),
                evaluation={"verdict": "incorrect", "render_latex": "", "socratic_prompt": ""},
            )
            app.handle_problem_submission_result(
                practice_bank=prepared,
                problem=first_problem,
                normalized_prompt=app.normalize_text(correct_answer),
                evaluation={"verdict": "correct", "render_latex": "", "socratic_prompt": ""},
            )

        self.assertEqual(app.st.session_state["current_problem_index"], 1)
        self.assertEqual(app.st.session_state["current_problem_id"], second_problem["problem_id"])
        self.assertEqual(app.st.session_state["current_session_score"], 0)
        self.assertFalse(app.st.session_state["current_session_first_attempt_outcomes"][first_problem["problem_id"]])

    def test_unit_one_multiple_choice_answers_render_and_grade_cleanly(self) -> None:
        consistency_problem = self._prepared_problem("chapter_01_skill_01", "g1_s1_03")
        self.assertEqual(app.detect_answer_mode(consistency_problem), "multiple_choice")
        self.assertTrue(
            app.check_multiple_choice_answer(
                consistency_problem,
                app.textual_choice_payload(consistency_problem)["correct"],
            )
        )

        matrix_vector_problem = self._prepared_problem("chapter_01_skill_03", "g1_s3_01")
        self.assertEqual(matrix_vector_problem["input_type"], "multiple_choice")
        self.assertEqual(
            app.textual_choice_payload(matrix_vector_problem)["correct"],
            "[2, 0, -5; -1, 4, 3] [x_1, x_2, x_3]",
        )

        free_text_geometry_problem = self._prepared_problem("chapter_01_skill_02", "g1_s2_05")
        self.assertEqual(app.detect_answer_mode(free_text_geometry_problem), "multiple_choice")
        self.assertEqual(
            app.check_multiple_choice_answer(
                free_text_geometry_problem,
                app.textual_choice_payload(free_text_geometry_problem)["correct"],
            ),
            True,
        )

    def test_problem_player_spec_matches_math_input_shape(self) -> None:
        variable_problem = {
            "problem_id": "p_var",
            "problem_statement": "Solve $$\\begin{cases} x+y=4 \\\\ x-y=2 \\end{cases}$$",
            "input_type": "vector_2",
            "checker": "variable_assignment",
        }
        variable_spec = app.build_problem_player_spec(variable_problem)
        self.assertEqual(variable_spec["kind"], "variables")
        self.assertEqual(variable_spec["variableNames"], ["x", "y"])
        self.assertEqual(variable_spec["initialValue"], {"x": "", "y": ""})

        matrix_problem = {
            "problem_id": "p_mat",
            "problem_statement": "Find the inverse.",
            "input_type": "matrix_2x2",
            "checker": "matrix_exact",
            "answer_key": {"rows": [[1, 0], [0, 1]]},
        }
        matrix_spec = app.build_problem_player_spec(matrix_problem)
        self.assertEqual(matrix_spec["kind"], "matrix")
        self.assertEqual(matrix_spec["rows"], 2)
        self.assertEqual(matrix_spec["cols"], 2)

        multiple_choice_problem = {
            "problem_id": "p_mc",
            "problem_statement": "Can the system be solved?",
            "input_type": "multiple_choice",
            "checker": "multiple_choice",
            "computable_solution": "Yes",
            "answer_key": {"accepted": ["Yes"]},
        }
        multiple_choice_spec = app.build_problem_player_spec(multiple_choice_problem)
        self.assertEqual(multiple_choice_spec["kind"], "multiple_choice")
        self.assertTrue(multiple_choice_spec["options"])

    def test_practice_bank_references_valid_corpus_chunks(self) -> None:
        chunk_ids = {chunk["chunk_id"] for chunk in SECTION_CORPUS["chunks"]}
        chapters = PRACTICE_BANK["chapters"]
        self.assertTrue(chapters)

        for unit in chapters.values():
            self.assertTrue(unit["skills"], f"{unit['unit_id']} should expose at least one skill")
            for skill in unit["skills"]:
                self.assertTrue(skill["problems"], f"{skill['skill_id']} should include practice problems")
                for problem in skill["problems"]:
                    for chunk_id in problem.get("source_chunk_ids", []):
                        self.assertIn(chunk_id, chunk_ids, f"Missing chunk {chunk_id} for {problem['problem_id']}")

    def test_rank_consistency_multiple_choice_is_presented_cleanly(self) -> None:
        problem = self._find_problem("chapter_01_skill_04", "g1_s4_01")
        self.assertEqual(app.detect_answer_mode(problem), "multiple_choice")
        payload = app.textual_choice_payload(problem)
        self.assertIn(payload["correct"], payload["options"])
        self.assertIn("rank", payload["correct"].lower())
        self.assertEqual(len(payload["options"]), 5)

    def test_linear_dependence_multiple_choice_is_presented_cleanly(self) -> None:
        problem = self._find_problem("chapter_01_skill_05", "g1_s5_01")
        self.assertEqual(app.detect_answer_mode(problem), "multiple_choice")
        payload = app.textual_choice_payload(problem)
        self.assertIn(payload["correct"], payload["options"])
        self.assertIn("scalar multiple", payload["correct"].lower())
        self.assertEqual(len(payload["options"]), 5)

    def test_conceptual_multiple_choice_never_uses_numeric_code_as_correct_label(self) -> None:
        problem = self._find_problem("chapter_01_skill_02", "g1_s2_02")
        payload = app.textual_choice_payload(problem)
        self.assertEqual(payload["correct"], "x_1 - x_2 = -150")
        self.assertTrue(all(not re.fullmatch(r"\d+", option.strip()) for option in payload["options"]))

    def test_chapter_three_rebuilt_skills_remain_multiple_choice(self) -> None:
        problem = self._find_problem("chapter_03_skill_05", "g3_s5_01")
        self.assertEqual(app.detect_answer_mode(problem), "multiple_choice")

    def test_full_bank_multiple_choice_quality_audit(self) -> None:
        problems = [
            problem
            for unit in PRACTICE_BANK["chapters"].values()
            for skill in unit["skills"]
            for problem in skill.get("problems", [])
        ]
        for problem in problems:
            if app.detect_answer_mode(problem) != "multiple_choice":
                continue
            payload = app.textual_choice_payload(problem)
            expected_option_count = (
                len(problem["options"])
                if isinstance(problem.get("options"), list) and problem.get("options")
                else 4
            )
            self.assertEqual(len(payload["options"]), expected_option_count, problem.get("problem_id"))
            normalized_options = {
                re.sub(r"\s+", " ", str(option)).strip().lower() for option in payload["options"]
            }
            self.assertEqual(
                len(normalized_options),
                expected_option_count,
                problem.get("problem_id"),
            )
            self.assertIn(payload["correct"], payload["options"], problem.get("problem_id"))
            self.assertFalse(
                any(option.lower().startswith("option ") for option in payload["options"]),
                problem.get("problem_id"),
            )
            accepted = problem.get("answer_key", {}).get("accepted", [])
            if accepted:
                accepted_text = app._plainify_latex_text(str(accepted[0]))
                if re.search(r"[A-Za-z]", accepted_text):
                    self.assertFalse(
                        re.fullmatch(r"-?\d+(?:\.\d+)?", payload["correct"]),
                        problem.get("problem_id"),
                    )

        free_text_scalar = [
            problem
            for problem in problems
            if problem.get("checker") == "free_text" and problem.get("input_type") == "scalar"
        ]
        self.assertEqual(free_text_scalar, [])

    def test_prepared_practice_bank_surfaces_clean_student_prompts(self) -> None:
        prepared = app.prepare_practice_bank(json.loads(json.dumps(PRACTICE_BANK)))
        chapters = prepared["chapters"]
        self.assertTrue(chapters)

        for unit in chapters.values():
            self.assertEqual(len(unit["unit_test"]["problems"]), len(unit["skills"]))
            seen_problem_ids = set()
            for skill in unit["skills"]:
                self.assertTrue(skill["problems"], f"{skill['skill_id']} should include prepared problems")
                for problem in skill["problems"]:
                    self.assertNotIn(problem["problem_id"], seen_problem_ids)
                    seen_problem_ids.add(problem["problem_id"])
                    rendered = app._plainify_latex_text(problem.get("problem_statement", ""))
                    self.assertNotRegex(rendered, r"\\begin\{|\\end\{|\\\\[A-Za-z]+")
                    self.assertNotIn("[[", rendered)

    def test_unit_one_prompts_are_legible_and_code_free(self) -> None:
        prepared = app.prepare_practice_bank(json.loads(json.dumps(PRACTICE_BANK)))
        unit_one = prepared["chapters"]["chapter_01"]
        total = 0

        for skill in unit_one["skills"]:
            self.assertTrue(app.skill_short_description(skill))
            for problem in skill.get("problems", []):
                total += 1
                for field_name in ["problem_statement", "question", "starter_prompt", "expected_skill"]:
                    value = str(problem.get(field_name, ""))
                    self.assertTrue(value.strip(), f"{problem['problem_id']} missing {field_name}")
                    self.assertNotIn("\t", value, f"{problem['problem_id']} has tab artifact in {field_name}")
                    self.assertNotIn("\x00", value, f"{problem['problem_id']} has null byte in {field_name}")
                    rendered = app._plainify_latex_text(value)
                    self.assertNotRegex(
                        rendered,
                        r"\\begin\{|\\end\{|\\\\[A-Za-z]+",
                        f"{problem['problem_id']} leaks raw latex in {field_name}",
                    )

                if app.detect_answer_mode(problem) == "multiple_choice":
                    payload = app.textual_choice_payload(problem)
                    for option in payload["options"]:
                        self.assertNotRegex(option, r"\\begin\{|\\end\{|\\\\[A-Za-z]+", problem["problem_id"])

        self.assertEqual(total, 40)

    def test_unit_two_prompts_use_clean_matrix_layouts(self) -> None:
        prepared = app.prepare_practice_bank(json.loads(json.dumps(PRACTICE_BANK)))
        unit_two = prepared["chapters"]["chapter_02"]
        total = 0
        by_raw_problem_id = {}

        for skill in unit_two["skills"]:
            for problem in skill.get("problems", []):
                total += 1
                by_raw_problem_id[problem["raw_problem_id"]] = problem
                rendered = app._plainify_latex_text(problem.get("problem_statement", ""))
                self.assertNotRegex(
                    rendered,
                    r"\\begin\{|\\end\{|\\\\[A-Za-z]+",
                    f"{problem['raw_problem_id']} leaks raw latex in the rendered prompt",
                )
                if str(problem.get("input_type", "")).startswith("matrix_"):
                    self.assertEqual(
                        problem.get("starter_prompt"),
                        "Enter the matrix in the answer grid.",
                        problem["raw_problem_id"],
                    )
                if "\\begin{bmatrix}" in problem.get("problem_statement", ""):
                    self.assertTrue(
                        "$$" in problem["problem_statement"] or "$" in problem["problem_statement"],
                        problem["raw_problem_id"],
                    )

        self.assertEqual(total, 40)
        self.assertIn(
            "compute the matrix $2a - b$",
            by_raw_problem_id["g2_s1_01"]["problem_statement"].lower(),
        )
        self.assertIn(
            "3 × 2",
            app._plainify_latex_text(app.textual_choice_payload(by_raw_problem_id["g2_s1_02"])["correct"]).lower(),
        )
        self.assertIn("gauss-jordan elimination", by_raw_problem_id["g2_s2_02"]["problem_statement"].lower())
        self.assertIn("kernel", by_raw_problem_id["g2_s3_01"]["problem_statement"].lower())
        self.assertIn("rank-nullity", by_raw_problem_id["g2_s4_01"]["hints"][0].lower())
        self.assertIn(r"\mathbb{P}_2", by_raw_problem_id["g2_s5_01"]["problem_statement"])

    def test_unit_two_prepared_problems_accept_canonical_stored_answers(self) -> None:
        prepared = self._prepared_bank()
        unit_two = prepared["chapters"]["chapter_02"]

        for skill in unit_two["skills"]:
            for problem in skill.get("problems", []):
                self._assert_problem_accepts_canonical_answer(problem)

    def test_unit_two_all_problems_have_guided_hint_steps(self) -> None:
        prepared = self._prepared_bank()
        unit_two = prepared["chapters"]["chapter_02"]
        seen_skill_ids = set()

        for skill in unit_two["skills"]:
            seen_skill_ids.add(skill["skill_id"])
            for problem in skill.get("problems", []):
                steps = app.build_unit_two_hint_steps(problem)
                self.assertGreaterEqual(len(steps), 4, problem["raw_problem_id"])
                self.assertNotEqual(steps[0], steps[-1], problem["raw_problem_id"])
                if app.detect_answer_mode(problem) == "multiple_choice":
                    self.assertTrue(steps[-1].startswith("Choose `"), problem["raw_problem_id"])
                else:
                    self.assertTrue(steps[-1].startswith("Enter `"), problem["raw_problem_id"])

        self.assertEqual(
            seen_skill_ids,
            {skill["skill_id"] for skill in unit_two["skills"]},
        )

    def test_unit_two_hints_reveal_one_step_and_forfeit_first_attempt_credit(self) -> None:
        problem = self._prepared_problem("chapter_02_skill_05", "g2_s5_01")
        problem_id = problem["problem_id"]
        steps = app.build_unit_two_hint_steps(problem)

        self.assertGreaterEqual(len(steps), 4)
        self.assertEqual(app.st.session_state["current_session_first_attempt_outcomes"], {})

        app.reveal_stepwise_hint_step(problem)
        self.assertEqual(
            app.st.session_state["current_session_first_attempt_outcomes"],
            {problem_id: False},
        )
        self.assertTrue(app.st.session_state["unit_two_hint_used_by_problem_id"][problem_id])
        self.assertEqual(
            app.st.session_state["unit_two_hint_revealed_steps_by_problem_id"][problem_id],
            1,
        )
        self.assertEqual(app.st.session_state["result_feedback"]["status"], "hint")

        app.reveal_stepwise_hint_step(problem)
        self.assertEqual(
            app.st.session_state["unit_two_hint_revealed_steps_by_problem_id"][problem_id],
            2,
        )

    def test_unit_one_prepared_problems_accept_canonical_stored_answers(self) -> None:
        prepared = self._prepared_bank()
        unit_one = prepared["chapters"]["chapter_01"]

        for skill in unit_one["skills"]:
            for problem in skill.get("problems", []):
                self._assert_problem_accepts_canonical_answer(problem)

    def test_unit_one_hints_reveal_one_step_and_forfeit_first_attempt_credit(self) -> None:
        problem = self._prepared_problem("chapter_01_skill_01", "g1_s1_01")
        problem_id = problem["problem_id"]
        steps = app.build_unit_one_hint_steps(problem)

        self.assertGreaterEqual(len(steps), 4)
        self.assertEqual(app.st.session_state["current_session_first_attempt_outcomes"], {})

        app.reveal_unit_one_hint_step(problem)
        self.assertEqual(
            app.st.session_state["current_session_first_attempt_outcomes"],
            {problem_id: False},
        )
        self.assertTrue(app.st.session_state["unit_one_hint_used_by_problem_id"][problem_id])
        self.assertEqual(
            app.st.session_state["unit_one_hint_revealed_steps_by_problem_id"][problem_id],
            1,
        )
        self.assertEqual(app.st.session_state["result_feedback"]["status"], "hint")

        app.reveal_unit_one_hint_step(problem)
        self.assertEqual(
            app.st.session_state["unit_one_hint_revealed_steps_by_problem_id"][problem_id],
            2,
        )

    def test_unit_three_prompts_use_clean_basis_and_transformation_layouts(self) -> None:
        prepared = self._prepared_bank()
        unit_three = prepared["chapters"]["chapter_03"]
        total = 0
        by_raw_problem_id = {}

        for skill in unit_three["skills"]:
            for problem in skill.get("problems", []):
                total += 1
                by_raw_problem_id[problem["raw_problem_id"]] = problem
                rendered = app._plainify_latex_text(problem.get("problem_statement", ""))
                self.assertNotRegex(
                    rendered,
                    r"\\begin\{|\\end\{|\\\\[A-Za-z]+",
                    f"{problem['raw_problem_id']} leaks raw latex in the rendered prompt",
                )
                self.assertNotIn("<= ft", rendered, problem["raw_problem_id"])

        self.assertEqual(total, 40)
        self.assertIn("linear transformation", by_raw_problem_id["g3_s1_01"]["problem_statement"].lower())
        self.assertEqual(by_raw_problem_id["g3_s1_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"\text{tr}(A)", by_raw_problem_id["g3_s1_08"]["problem_statement"])
        self.assertIn("coordinate vector", by_raw_problem_id["g3_s2_01"]["problem_statement"].lower())
        self.assertEqual(by_raw_problem_id["g3_s2_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"P_{\mathcal{B} \leftarrow \mathcal{C}}", by_raw_problem_id["g3_s2_08"]["problem_statement"])
        self.assertIn("inner product", by_raw_problem_id["g3_s3_01"]["problem_statement"].lower())
        self.assertEqual(by_raw_problem_id["g3_s3_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"\text{tr}(A^T B)", by_raw_problem_id["g3_s3_02"]["problem_statement"])
        self.assertIn("orthogonal complement", by_raw_problem_id["g3_s4_01"]["problem_statement"].lower())
        self.assertEqual(by_raw_problem_id["g3_s4_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"W^{\perp}", by_raw_problem_id["g3_s4_02"]["problem_statement"])
        self.assertIn(r"A^T", by_raw_problem_id["g3_s4_04"]["hints"][-1])
        self.assertIn("normal equations", by_raw_problem_id["g3_s5_01"]["problem_statement"].lower())
        self.assertEqual(by_raw_problem_id["g3_s5_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn("least-squares", by_raw_problem_id["g3_s5_02"]["problem_statement"].lower())
        self.assertIn("design matrix", by_raw_problem_id["g3_s5_03"]["problem_statement"].lower())
        self.assertIn("orthonormal", by_raw_problem_id["g3_s3_04"]["problem_statement"].lower())
        self.assertEqual(app.detect_answer_mode(by_raw_problem_id["g3_s4_08"]), "multiple_choice")
        self.assertEqual(app.detect_answer_mode(by_raw_problem_id["g3_s5_08"]), "multiple_choice")

    def test_unit_three_display_latex_normalizer_cleans_overescaped_matrices(self) -> None:
        raw = (
            r"\mathfrak{B} = \\\left( \\\begin{bmatrix} 2 \\\\ 0 \\\\end{bmatrix}, "
            r"\\\begin{bmatrix} 0 \\\\ 1 \\\\end{bmatrix} \\\right)"
        )
        self.assertEqual(
            app._normalize_display_latex(raw),
            (
                r"\mathfrak{B} = \left( \begin{bmatrix} 2 \\ 0 \end{bmatrix}, "
                r"\begin{bmatrix} 0 \\ 1 \end{bmatrix} \right)"
            ),
        )

    def test_unit_three_prepared_problems_accept_canonical_stored_answers(self) -> None:
        prepared = self._prepared_bank()
        unit_three = prepared["chapters"]["chapter_03"]

        for skill in unit_three["skills"]:
            for problem in skill.get("problems", []):
                self._assert_problem_accepts_canonical_answer(problem)

    def test_unit_four_prompts_are_clear_and_have_specific_input_guidance(self) -> None:
        prepared = self._prepared_bank()
        unit_four = prepared["chapters"]["chapter_04"]
        total = 0
        by_raw_problem_id = {}

        for skill in unit_four["skills"]:
            for problem in skill.get("problems", []):
                total += 1
                by_raw_problem_id[problem["raw_problem_id"]] = problem
                rendered = app._plainify_latex_text(problem.get("problem_statement", ""))
                self.assertNotRegex(
                    rendered,
                    r"\\begin\{|\\end\{|\\\\[A-Za-z]+",
                    f"{problem['raw_problem_id']} leaks raw latex in the rendered prompt",
                )
                self.assertNotIn("cdot", rendered, problem["raw_problem_id"])
                self.assertNotIn("[1, 0 0, 0]", rendered, problem["raw_problem_id"])
                self.assertNotIn("[p(0) p(1)]", rendered, problem["raw_problem_id"])

                answer_mode = app.detect_answer_mode(problem)
                if answer_mode == "matrix":
                    self.assertEqual(
                        problem.get("starter_prompt"),
                        "Enter the matrix in the answer grid.",
                        problem["raw_problem_id"],
                    )
                elif answer_mode == "multiple_choice":
                    self.assertEqual(
                        problem.get("starter_prompt"),
                        "Choose the correct option.",
                        problem["raw_problem_id"],
                    )
                elif problem.get("checker") == "scalar_exact":
                    expected_prompt = (
                        "Enter the dimension as a single number."
                        if "dimension" in rendered.lower()
                        else "Enter the value as a single number."
                    )
                    self.assertEqual(problem.get("starter_prompt"), expected_prompt, problem["raw_problem_id"])

        self.assertEqual(total, 40)
        self.assertIn("orthogonal matrix", by_raw_problem_id["g4_s3_01"]["problem_statement"])
        self.assertEqual(by_raw_problem_id["g4_s3_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"A B^T A^{-1}", by_raw_problem_id["g4_s3_03"]["problem_statement"])
        self.assertIn(r"\text{tr}(A) = 7", by_raw_problem_id["g4_s4_01"]["problem_statement"])
        self.assertEqual(by_raw_problem_id["g4_s4_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"A\vec{v} = \lambda\vec{v}", by_raw_problem_id["g4_s4_02"]["answer"])
        self.assertIn(r"\lambda = 0", by_raw_problem_id["g4_s4_05"]["problem_statement"])
        self.assertIn("Matrices $A$ and $B$ are similar", by_raw_problem_id["g4_s5_01"]["problem_statement"])
        self.assertEqual(by_raw_problem_id["g4_s5_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"A = PDP^{-1}", by_raw_problem_id["g4_s5_03"]["problem_statement"])
        self.assertIn("Spectral Theorem", by_raw_problem_id["g4_s5_05"]["problem_statement"])
        self.assertIn("reflects points across the horizontal x-axis", by_raw_problem_id["g4_s1_01"]["problem_statement"])
        self.assertEqual(by_raw_problem_id["g4_s1_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"\mathbb{P}_2", by_raw_problem_id["g4_s1_02"]["problem_statement"])
        self.assertIn(r"\mathcal{C} \leftarrow \mathcal{B}", by_raw_problem_id["g4_s1_02"]["problem_statement"])
        self.assertIn("Laplace expansion", by_raw_problem_id["g4_s2_01"]["problem_statement"])
        self.assertEqual(by_raw_problem_id["g4_s2_01"]["starter_prompt"], "Choose the correct option.")
        self.assertIn(r"\det(A^2 B)", by_raw_problem_id["g4_s2_02"]["problem_statement"])
        self.assertEqual(
            by_raw_problem_id["g4_s1_07"]["starter_prompt"],
            "Choose the correct option.",
        )
        self.assertEqual(
            by_raw_problem_id["g4_s2_08"]["starter_prompt"],
            "Choose the correct option.",
        )
        self.assertEqual(
            by_raw_problem_id["g4_s3_08"]["starter_prompt"],
            "Choose the correct option.",
        )
        self.assertEqual(
            by_raw_problem_id["g4_s4_08"]["starter_prompt"],
            "Choose the correct option.",
        )
        self.assertEqual(
            by_raw_problem_id["g4_s5_08"]["starter_prompt"],
            "Choose the correct option.",
        )
        self.assertEqual(
            by_raw_problem_id["g4_s5_01"]["starter_prompt"],
            "Choose the correct option.",
        )

    def test_unit_four_prepared_problems_accept_canonical_stored_answers(self) -> None:
        prepared = self._prepared_bank()
        unit_four = prepared["chapters"]["chapter_04"]

        for skill in unit_four["skills"]:
            for problem in skill.get("problems", []):
                self._assert_problem_accepts_canonical_answer(problem)

    def test_unit_four_all_problems_have_guided_hint_steps(self) -> None:
        prepared = self._prepared_bank()
        unit_four = prepared["chapters"]["chapter_04"]
        seen_skill_ids = set()

        for skill in unit_four["skills"]:
            seen_skill_ids.add(skill["skill_id"])
            for problem in skill.get("problems", []):
                steps = app.build_unit_four_hint_steps(problem)
                self.assertGreaterEqual(len(steps), 4, problem["raw_problem_id"])
                self.assertNotEqual(steps[0], steps[-1], problem["raw_problem_id"])
                if app.detect_answer_mode(problem) == "multiple_choice":
                    self.assertTrue(steps[-1].startswith("Choose `"), problem["raw_problem_id"])
                else:
                    self.assertTrue(steps[-1].startswith("Enter `"), problem["raw_problem_id"])

        self.assertEqual(
            seen_skill_ids,
            {skill["skill_id"] for skill in unit_four["skills"]},
        )

    def test_current_session_label_prefers_current_problem_source_skill(self) -> None:
        prepared = self._prepared_bank()
        problem = self._prepared_problem("chapter_03_skill_02", "g3_s2_01")

        app.st.session_state["selected_unit_id"] = "chapter_03"
        app.st.session_state["selected_skill_id"] = "chapter_03_skill_01"
        app.st.session_state["current_session_kind"] = "skill"
        app.st.session_state["current_problem"] = problem

        self.assertEqual(
            app.current_session_label(prepared),
            "Finding coordinate vectors and using change-of-basis matrices",
        )

    def test_chapter_three_skill_completion_recovers_missing_progress_entry(self) -> None:
        prepared = self._prepared_bank()
        problem = self._prepared_problem("chapter_03_skill_01", "g3_s1_01")
        _answer_kind, answer = self._canonical_problem_answer(problem)

        app.st.session_state["selected_unit_id"] = "chapter_03"
        app.st.session_state["selected_skill_id"] = "chapter_03_skill_01"
        app.st.session_state["current_session_kind"] = "skill"
        app.st.session_state["current_session_id"] = "chapter_03_skill_01"
        app.st.session_state["current_session_problems"] = [problem]
        app.st.session_state["current_problem"] = problem
        app.st.session_state["current_problem_index"] = 0
        app.st.session_state["current_session_score"] = 0
        app.st.session_state["current_session_correct_problem_ids"] = []
        app.st.session_state["current_session_first_attempt_outcomes"] = {}
        app.st.session_state["problem_player_draft_by_id"] = {}
        app.st.session_state["unit_progress"] = {
            "chapter_03": {"skills": {}, "quizzes": {}, "unit_test_scores": []}
        }

        original_player = app.render_problem_player
        original_rerun = app.st.rerun
        original_use_streamlit_renderer = app.use_streamlit_multiple_choice_renderer
        try:
            app.use_streamlit_multiple_choice_renderer = lambda current_problem: False
            app.render_problem_player = lambda spec, key: {
                "submitted": True,
                "nonce": "chapter3-final",
                "rawAnswer": answer,
            }
            app.st.rerun = lambda: None
            app.render_answer_input(prepared)
        finally:
            app.use_streamlit_multiple_choice_renderer = original_use_streamlit_renderer
            app.render_problem_player = original_player
            app.st.rerun = original_rerun

        progress = app.st.session_state["unit_progress"]["chapter_03"]["skills"]["chapter_03_skill_01"]
        self.assertEqual(progress["attempt_scores"], [1])
        self.assertEqual(progress["flawless_skill_challenge_runs"], 1)
        self.assertIn(
            "Finished Reasoning about linear transformations, composition, image, and kernel with 1/1.",
            app.st.session_state["session_summary"],
        )

    def test_finalize_current_session_updates_summary_and_serialized_progress(self) -> None:
        prepared = self._prepared_bank()
        problem = self._prepared_problem("chapter_03_skill_01", "g3_s1_01")

        app.st.session_state["selected_unit_id"] = "chapter_03"
        app.st.session_state["selected_skill_id"] = "chapter_03_skill_01"
        app.st.session_state["current_session_kind"] = "skill"
        app.st.session_state["current_session_id"] = "chapter_03_skill_01"
        app.st.session_state["current_session_problems"] = [problem]
        app.st.session_state["current_problem"] = problem
        app.st.session_state["current_problem_index"] = 0
        app.st.session_state["current_session_score"] = 1
        app.st.session_state["current_session_correct_problem_ids"] = [problem["problem_id"]]
        app.st.session_state["current_session_first_attempt_outcomes"] = {problem["problem_id"]: True}
        app.st.session_state["saved_resume_session"] = {"session_kind": "skill"}
        app.st.session_state["unit_progress"] = {
            "chapter_03": {"skills": {}, "quizzes": {}, "unit_test_scores": []}
        }

        summary = app.finalize_current_session(prepared)

        self.assertIn(
            "Finished Reasoning about linear transformations, composition, image, and kernel with 1/1.",
            summary,
        )
        progress = app.st.session_state["unit_progress"]["chapter_03"]["skills"]["chapter_03_skill_01"]
        self.assertEqual(progress["attempt_scores"], [1])
        self.assertEqual(progress["flawless_skill_challenge_runs"], 1)
        self.assertIsNone(app.st.session_state["saved_resume_session"])
        self.assertEqual(app.st.session_state["selected_unit_id"], "chapter_03")
        payload = serialize_progress_payload(app.st.session_state, prepared)
        self.assertEqual(payload["course_summary"]["skills_started"], 1)
        self.assertEqual(payload["course_summary"]["skills_completed"], 0)
        self.assertIsNone(payload["last_session_state"])

    def test_finalize_unit_test_session_awards_skill_credit(self) -> None:
        prepared = self._prepared_bank()
        app.initialize_bank_state(prepared)
        unit = prepared["chapters"]["chapter_03"]
        problem = unit["unit_test"]["problems"][0]
        skill_id = problem["source_skill_id"]

        app.st.session_state["selected_unit_id"] = "chapter_03"
        app.st.session_state["current_session_kind"] = "unit_test"
        app.st.session_state["current_session_id"] = unit["unit_test"]["unit_test_id"]
        app.st.session_state["current_session_problems"] = [problem]
        app.st.session_state["current_session_correct_problem_ids"] = [problem["problem_id"]]
        app.st.session_state["current_session_first_attempt_outcomes"] = {problem["problem_id"]: True}
        app.st.session_state["current_session_score"] = 1

        summary = app.finalize_current_session(prepared)

        skill_progress = app.st.session_state["unit_progress"]["chapter_03"]["skills"][skill_id]
        self.assertEqual(skill_progress["unit_test_attempt_count"], 1)
        self.assertEqual(skill_progress["unit_test_correct_count"], 1)
        self.assertEqual(app.derive_skill_status(skill_progress), "Attempted")
        self.assertEqual(app.st.session_state["unit_progress"]["chapter_03"]["unit_test_scores"], [1])
        self.assertIn(unit["unit_test"]["title"], summary)

    def test_chapter_test_correct_answer_bumps_a_perfect_skill_to_mastered(self) -> None:
        prepared = self._prepared_bank()
        app.initialize_bank_state(prepared)
        unit = prepared["chapters"]["chapter_03"]
        problem = unit["unit_test"]["problems"][0]
        skill_id = problem["source_skill_id"]
        skill_progress = app.skill_progress("chapter_03", skill_id)
        skill_progress["attempt_scores"] = [5]
        skill_progress["flawless_skill_challenge_runs"] = 1
        app.refresh_skill_status("chapter_03", skill_id)

        app.record_unit_test_score("chapter_03", 1, [problem], [problem["problem_id"]])

        updated = app.skill_progress("chapter_03", skill_id)
        self.assertEqual(updated["unit_test_correct_count"], 1)
        self.assertEqual(app.derive_skill_status(updated), "Mastered")

    def test_sync_progress_from_browser_keeps_richer_in_memory_progress(self) -> None:
        prepared = self._prepared_bank()
        problem = self._prepared_problem("chapter_03_skill_01", "g3_s1_01")
        app.initialize_bank_state(prepared)

        app.st.session_state["selected_unit_id"] = "chapter_03"
        app.st.session_state["selected_skill_id"] = "chapter_03_skill_01"
        app.st.session_state["current_session_kind"] = "skill"
        app.st.session_state["current_session_id"] = "chapter_03_skill_01"
        app.st.session_state["current_session_problems"] = [problem]
        app.st.session_state["current_problem"] = problem
        app.st.session_state["current_problem_index"] = 0
        app.st.session_state["current_session_score"] = 1
        app.st.session_state["current_session_correct_problem_ids"] = [problem["problem_id"]]
        app.st.session_state["current_session_first_attempt_outcomes"] = {problem["problem_id"]: True}
        progress = app.skill_progress("chapter_03", "chapter_03_skill_01")
        progress["attempt_scores"] = [1]
        progress["flawless_skill_challenge_runs"] = 1
        app.refresh_skill_status("chapter_03", "chapter_03_skill_01")

        original_bridge = app.browser_storage_bridge
        original_rerun = app.st.rerun
        reruns: list[str] = []
        try:
            app.browser_storage_bridge = lambda **kwargs: {
                "ready": True,
                "value": json.dumps({"version": PROGRESS_STORAGE_VERSION}),
            }
            app.st.rerun = lambda: reruns.append("called")
            app.sync_progress_from_browser(prepared)
        finally:
            app.browser_storage_bridge = original_bridge
            app.st.rerun = original_rerun

        self.assertTrue(reruns)
        self.assertTrue(app.st.session_state["saved_progress_loaded"])
        preserved = app.st.session_state["unit_progress"]["chapter_03"]["skills"]["chapter_03_skill_01"]
        self.assertEqual(preserved["attempt_scores"], [1])
        self.assertEqual(preserved["flawless_skill_challenge_runs"], 1)
        self.assertEqual(app.st.session_state["current_session_kind"], "skill")

    def test_render_math_tutor_app_waits_for_saved_progress_before_course_actions(self) -> None:
        prepared = self._prepared_bank()
        original_inject_styles = app.inject_app_styles
        original_load_practice_bank = app.load_practice_bank
        original_load_section_corpus = app.load_section_corpus
        original_prepare_practice_bank = app.prepare_practice_bank
        original_sync_progress_from_browser = app.sync_progress_from_browser
        original_render_home_hero = app.render_home_hero
        original_handle_course_map_link_action = app.handle_course_map_link_action
        original_info = app.st.info

        messages: list[str] = []
        actions: list[str] = []
        try:
            app.inject_app_styles = lambda: None
            app.load_practice_bank = lambda cache_buster=None: prepared
            app.load_section_corpus = lambda cache_buster=None: {}
            app.prepare_practice_bank = lambda practice_bank: practice_bank
            app.sync_progress_from_browser = lambda practice_bank: None
            app.render_home_hero = lambda: messages.append("hero")
            app.handle_course_map_link_action = lambda practice_bank, corpus: actions.append("handled")
            app.st.info = lambda message: messages.append(str(message))
            app.render_math_tutor_app()
        finally:
            app.inject_app_styles = original_inject_styles
            app.load_practice_bank = original_load_practice_bank
            app.load_section_corpus = original_load_section_corpus
            app.prepare_practice_bank = original_prepare_practice_bank
            app.sync_progress_from_browser = original_sync_progress_from_browser
            app.render_home_hero = original_render_home_hero
            app.handle_course_map_link_action = original_handle_course_map_link_action
            app.st.info = original_info

        self.assertFalse(actions)
        self.assertTrue(any("Loading saved progress" in message for message in messages))

    def test_unit_three_hints_reveal_one_step_and_forfeit_first_attempt_credit(self) -> None:
        problem = self._prepared_problem("chapter_03_skill_05", "g3_s5_01")
        problem_id = problem["problem_id"]
        steps = app.build_unit_three_hint_steps(problem)

        self.assertGreaterEqual(len(steps), 4)
        self.assertEqual(app.st.session_state["current_session_first_attempt_outcomes"], {})

        app.reveal_unit_three_hint_step(problem)
        self.assertEqual(
            app.st.session_state["current_session_first_attempt_outcomes"],
            {problem_id: False},
        )
        self.assertTrue(app.st.session_state["unit_three_hint_used_by_problem_id"][problem_id])
        self.assertEqual(
            app.st.session_state["unit_three_hint_revealed_steps_by_problem_id"][problem_id],
            1,
        )
        self.assertEqual(app.st.session_state["result_feedback"]["status"], "hint")

        app.reveal_unit_three_hint_step(problem)
        self.assertEqual(
            app.st.session_state["unit_three_hint_revealed_steps_by_problem_id"][problem_id],
            2,
        )

    def test_unit_four_hints_reveal_one_step_and_forfeit_first_attempt_credit(self) -> None:
        problem = self._prepared_problem("chapter_04_skill_05", "g4_s5_01")
        problem_id = problem["problem_id"]
        steps = app.build_unit_four_hint_steps(problem)

        self.assertGreaterEqual(len(steps), 4)
        self.assertEqual(app.st.session_state["current_session_first_attempt_outcomes"], {})

        app.reveal_stepwise_hint_step(problem)
        self.assertEqual(
            app.st.session_state["current_session_first_attempt_outcomes"],
            {problem_id: False},
        )
        self.assertTrue(app.st.session_state["unit_four_hint_used_by_problem_id"][problem_id])
        self.assertEqual(
            app.st.session_state["unit_four_hint_revealed_steps_by_problem_id"][problem_id],
            1,
        )
        self.assertEqual(app.st.session_state["result_feedback"]["status"], "hint")

        app.reveal_stepwise_hint_step(problem)
        self.assertEqual(
            app.st.session_state["unit_four_hint_revealed_steps_by_problem_id"][problem_id],
            2,
        )



if __name__ == "__main__":
    unittest.main()
