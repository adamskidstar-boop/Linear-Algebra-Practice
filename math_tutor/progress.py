from __future__ import annotations

from copy import deepcopy
from typing import Any


PROGRESS_STORAGE_VERSION = 2
STATUS_ORDER = ("Not started", "Attempted", "Familiar", "Proficient", "Mastered")
STATUS_TO_MASTERY_POINTS = {
    "Not started": 0,
    "Attempted": 0,
    "Familiar": 1,
    "Proficient": 2,
    "Mastered": 3,
}


def trailing_perfect_runs(scores: list[int], perfect_score: int = 5) -> int:
    streak = 0
    target = max(1, int(perfect_score))
    for score in reversed(scores):
        if int(score) == target:
            streak += 1
        else:
            break
    return streak


def skill_challenge_problem_count(skill_state: dict[str, Any]) -> int:
    return max(1, int(skill_state.get("challenge_problem_count", 5)))


def familiar_score_threshold(skill_state: dict[str, Any]) -> int:
    total = skill_challenge_problem_count(skill_state)
    default_threshold = 3 if total >= 3 else total
    configured = max(1, int(skill_state.get("familiar_score_threshold", default_threshold)))
    return min(total - 1, configured) if total > 1 else total


def skill_challenge_status(
    status_scores: list[int],
    flawless_skill_challenge_runs: int,
    *,
    challenge_problem_count: int = 5,
    familiar_threshold: int = 3,
    consecutive_perfect_runs: int | None = None,
) -> str:
    scores = [int(score) for score in status_scores]
    total = max(1, int(challenge_problem_count))
    threshold = min(total - 1, max(1, int(familiar_threshold))) if total > 1 else total
    if not scores:
        return "Not started"

    best_score = max(scores)
    perfect_streak = (
        max(0, int(consecutive_perfect_runs))
        if consecutive_perfect_runs is not None
        else trailing_perfect_runs(scores, total)
    )
    if best_score >= total:
        if perfect_streak >= 2:
            return "Mastered"
        return "Proficient"
    if best_score >= threshold:
        return "Familiar"
    if best_score > 0 or max(0, int(flawless_skill_challenge_runs)) > 0:
        return "Attempted"
    return "Not started"


def status_index(status: str) -> int:
    try:
        return STATUS_ORDER.index(str(status))
    except ValueError:
        return 0


def mastery_points_from_counters(flawless_skill_challenge_runs: int, unit_test_correct_count: int) -> int:
    flawless_runs = max(0, int(flawless_skill_challenge_runs))
    unit_hits = max(0, int(unit_test_correct_count))
    if flawless_runs >= 2 or (flawless_runs >= 1 and unit_hits >= 1):
        return 3
    if flawless_runs >= 1:
        return 2
    if unit_hits >= 1:
        return 1
    return 0


def derive_skill_status(skill_state: dict[str, Any]) -> str:
    challenge_total = skill_challenge_problem_count(skill_state)
    consecutive_perfect_runs = max(
        0,
        int(
            skill_state.get(
                "consecutive_perfect_runs",
                trailing_perfect_runs(skill_state.get("attempt_scores", []), challenge_total),
            )
        ),
    )
    challenge_status = skill_challenge_status(
        skill_state.get("attempt_scores", []),
        skill_state.get("flawless_skill_challenge_runs", 0),
        challenge_problem_count=challenge_total,
        familiar_threshold=familiar_score_threshold(skill_state),
        consecutive_perfect_runs=consecutive_perfect_runs,
    )
    unit_test_correct_count = max(0, int(skill_state.get("unit_test_correct_count", 0)))
    challenge_index = status_index(challenge_status)
    has_perfect_skill_run = any(int(score) >= challenge_total for score in skill_state.get("attempt_scores", []))
    max_reachable = status_index("Mastered") if has_perfect_skill_run else status_index("Familiar")
    final_index = min(max_reachable, challenge_index + unit_test_correct_count)
    derived = STATUS_ORDER[final_index]
    if derived == "Not started" and skill_state.get("unit_test_attempt_count", 0):
        return "Attempted"
    return derived


def skill_snapshot(
    *,
    attempt_scores: list[int] | None = None,
    flawless_skill_challenge_runs: int = 0,
    unit_test_correct_count: int = 0,
    unit_test_attempt_count: int = 0,
    challenge_problem_count: int = 5,
    familiar_score_threshold: int = 3,
) -> dict[str, Any]:
    snapshot = {
        "attempt_scores": [int(score) for score in (attempt_scores or [])],
        "flawless_skill_challenge_runs": int(flawless_skill_challenge_runs),
        "unit_test_correct_count": int(unit_test_correct_count),
        "unit_test_attempt_count": int(unit_test_attempt_count),
        "challenge_problem_count": max(1, int(challenge_problem_count)),
        "familiar_score_threshold": max(1, int(familiar_score_threshold)),
    }
    snapshot["best_status"] = derive_skill_status(snapshot)
    snapshot["consecutive_perfect_runs"] = trailing_perfect_runs(
        snapshot["attempt_scores"],
        snapshot["challenge_problem_count"],
    )
    return snapshot


def legacy_status_points(status: str) -> int:
    return STATUS_TO_MASTERY_POINTS.get(str(status), 0)


def build_course_summary(practice_bank: dict, unit_progress: dict) -> dict[str, int]:
    units = list((practice_bank.get("chapters") or practice_bank.get("units") or {}).values())
    total_skills = sum(len(unit.get("skills", [])) for unit in units)
    skills_started = 0
    skills_completed = 0
    mastered_skills = 0

    for unit in units:
        progress = unit_progress.get(unit["unit_id"], {})
        for skill in unit.get("skills", []):
            skill_state = progress.get("skills", {}).get(skill["skill_id"], {})
            status = derive_skill_status(skill_state)
            if status != "Not started":
                skills_started += 1
            if status in {"Familiar", "Proficient", "Mastered"}:
                skills_completed += 1
            if status == "Mastered":
                mastered_skills += 1

    return {
        "chapters": len(units),
        "total_skills": total_skills,
        "skills_started": skills_started,
        "skills_completed": skills_completed,
        "mastered_skills": mastered_skills,
    }


def build_last_session_state(state: dict[str, Any]) -> dict[str, Any] | None:
    if not state.get("current_session_kind"):
        return None

    problems = state.get("current_session_problems") or []
    if not problems:
        return None

    return {
        "session_kind": state.get("current_session_kind"),
        "unit_id": state.get("selected_unit_id"),
        "skill_id": state.get("selected_skill_id"),
        "session_id": state.get("current_session_id"),
        "problem_index": int(state.get("current_problem_index", 0)),
        "score": int(state.get("current_session_score", 0)),
        "correct_problem_ids": list(state.get("current_session_correct_problem_ids", [])),
        "first_attempt_outcomes": {
            str(problem_id): bool(is_correct)
            for problem_id, is_correct in (state.get("current_session_first_attempt_outcomes") or {}).items()
            if isinstance(problem_id, str)
        },
        "problems": deepcopy(problems),
    }


def serialize_progress_payload(state: dict[str, Any], practice_bank: dict) -> dict[str, Any]:
    unit_progress = state.get("unit_progress", {})
    skill_status_by_id: dict[str, str] = {}
    attempt_history_by_skill: dict[str, list[int]] = {}
    flawless_skill_challenge_runs_by_skill: dict[str, int] = {}
    unit_test_correct_by_skill: dict[str, int] = {}
    unit_test_attempts_by_skill: dict[str, int] = {}

    for unit in (practice_bank.get("chapters") or practice_bank.get("units") or {}).values():
        progress = unit_progress.get(unit["unit_id"], {})
        for skill in unit.get("skills", []):
            skill_state = progress.get("skills", {}).get(skill["skill_id"], {})
            skill_status_by_id[skill["skill_id"]] = derive_skill_status(skill_state)
            attempt_history_by_skill[skill["skill_id"]] = [
                int(score) for score in skill_state.get("attempt_scores", [])
            ]
            flawless_skill_challenge_runs_by_skill[skill["skill_id"]] = int(
                skill_state.get("flawless_skill_challenge_runs", 0)
            )
            unit_test_correct_by_skill[skill["skill_id"]] = int(skill_state.get("unit_test_correct_count", 0))
            unit_test_attempts_by_skill[skill["skill_id"]] = int(skill_state.get("unit_test_attempt_count", 0))

    return {
        "version": PROGRESS_STORAGE_VERSION,
        "skill_status_by_id": skill_status_by_id,
        "attempt_history_by_skill": attempt_history_by_skill,
        "flawless_skill_challenge_runs_by_skill": flawless_skill_challenge_runs_by_skill,
        "unit_test_correct_by_skill": unit_test_correct_by_skill,
        "unit_test_attempts_by_skill": unit_test_attempts_by_skill,
        "last_active_unit_id": state.get("selected_unit_id"),
        "last_active_skill_id": state.get("selected_skill_id"),
        "last_session_state": build_last_session_state(state),
        "course_summary": build_course_summary(practice_bank, unit_progress),
    }


def progress_payload_activity_score(payload: dict[str, Any]) -> tuple[int, ...]:
    course_summary = payload.get("course_summary") or {}
    attempt_count = sum(len(scores) for scores in (payload.get("attempt_history_by_skill") or {}).values())
    flawless_runs = sum(int(count) for count in (payload.get("flawless_skill_challenge_runs_by_skill") or {}).values())
    unit_test_correct = sum(int(count) for count in (payload.get("unit_test_correct_by_skill") or {}).values())
    unit_test_attempts = sum(int(count) for count in (payload.get("unit_test_attempts_by_skill") or {}).values())
    last_session_state = payload.get("last_session_state") or {}
    return (
        int(course_summary.get("mastered_skills", 0)),
        int(course_summary.get("skills_completed", 0)),
        int(course_summary.get("skills_started", 0)),
        attempt_count,
        flawless_runs,
        unit_test_correct,
        unit_test_attempts,
        len(last_session_state.get("problems") or []),
        int(last_session_state.get("score", 0)),
        int(last_session_state.get("problem_index", 0)),
    )


def payload_has_meaningful_activity(payload: dict[str, Any]) -> bool:
    return any(progress_payload_activity_score(payload))


def empty_progress_payload(practice_bank: dict) -> dict[str, Any]:
    return {
        "version": PROGRESS_STORAGE_VERSION,
        "skill_status_by_id": {},
        "attempt_history_by_skill": {},
        "flawless_skill_challenge_runs_by_skill": {},
        "unit_test_correct_by_skill": {},
        "unit_test_attempts_by_skill": {},
        "last_active_unit_id": None,
        "last_active_skill_id": None,
        "last_session_state": None,
        "course_summary": build_course_summary(practice_bank, {}),
    }


def normalize_progress_payload(payload: dict[str, Any] | None, practice_bank: dict) -> dict[str, Any]:
    normalized = empty_progress_payload(practice_bank)
    if not isinstance(payload, dict):
        return normalized

    version = payload.get("version")
    if version not in {1, PROGRESS_STORAGE_VERSION}:
        return normalized

    normalized["skill_status_by_id"] = {
        str(skill_id): str(status)
        for skill_id, status in (payload.get("skill_status_by_id") or {}).items()
        if isinstance(skill_id, str) and isinstance(status, str)
    }
    normalized["attempt_history_by_skill"] = {
        str(skill_id): [int(score) for score in scores if isinstance(score, (int, float))]
        for skill_id, scores in (payload.get("attempt_history_by_skill") or {}).items()
        if isinstance(skill_id, str) and isinstance(scores, list)
    }
    if version == 1:
        normalized["flawless_skill_challenge_runs_by_skill"] = {}
        normalized["unit_test_correct_by_skill"] = {
            str(skill_id): legacy_status_points(status)
            for skill_id, status in normalized["skill_status_by_id"].items()
        }
        normalized["unit_test_attempts_by_skill"] = {}
    else:
        normalized["flawless_skill_challenge_runs_by_skill"] = {
            str(skill_id): int(count)
            for skill_id, count in (payload.get("flawless_skill_challenge_runs_by_skill") or {}).items()
            if isinstance(skill_id, str) and isinstance(count, (int, float))
        }
        normalized["unit_test_correct_by_skill"] = {
            str(skill_id): int(count)
            for skill_id, count in (payload.get("unit_test_correct_by_skill") or {}).items()
            if isinstance(skill_id, str) and isinstance(count, (int, float))
        }
        normalized["unit_test_attempts_by_skill"] = {
            str(skill_id): int(count)
            for skill_id, count in (payload.get("unit_test_attempts_by_skill") or {}).items()
            if isinstance(skill_id, str) and isinstance(count, (int, float))
        }
    normalized["last_active_unit_id"] = payload.get("last_active_unit_id")
    normalized["last_active_skill_id"] = payload.get("last_active_skill_id")

    session = payload.get("last_session_state")
    if isinstance(session, dict):
        normalized["last_session_state"] = {
            "session_kind": session.get("session_kind"),
            "unit_id": session.get("unit_id"),
            "skill_id": session.get("skill_id"),
            "session_id": session.get("session_id"),
            "problem_index": int(session.get("problem_index", 0)),
            "score": int(session.get("score", 0)),
            "correct_problem_ids": [str(problem_id) for problem_id in (session.get("correct_problem_ids") or [])],
            "first_attempt_outcomes": {
                str(problem_id): bool(is_correct)
                for problem_id, is_correct in (session.get("first_attempt_outcomes") or {}).items()
                if isinstance(problem_id, str)
            },
            "problems": deepcopy(session.get("problems") or []),
        }

    normalized["course_summary"] = build_course_summary(
        practice_bank,
        rebuild_unit_progress(
            practice_bank,
            normalized["skill_status_by_id"],
            normalized["attempt_history_by_skill"],
            normalized["flawless_skill_challenge_runs_by_skill"],
            normalized["unit_test_correct_by_skill"],
            normalized["unit_test_attempts_by_skill"],
        ),
    )
    return normalized


def rebuild_unit_progress(
    practice_bank: dict,
    skill_status_by_id: dict[str, str],
    attempt_history_by_skill: dict[str, list[int]],
    flawless_skill_challenge_runs_by_skill: dict[str, int] | None = None,
    unit_test_correct_by_skill: dict[str, int] | None = None,
    unit_test_attempts_by_skill: dict[str, int] | None = None,
) -> dict[str, Any]:
    rebuilt: dict[str, Any] = {}
    units = practice_bank.get("chapters") or practice_bank.get("units") or {}
    flawless_skill_challenge_runs_by_skill = flawless_skill_challenge_runs_by_skill or {}
    unit_test_correct_by_skill = unit_test_correct_by_skill or {}
    unit_test_attempts_by_skill = unit_test_attempts_by_skill or {}

    for unit in units.values():
        rebuilt[unit["unit_id"]] = {
            "skills": {},
            "quizzes": {},
            "unit_test_scores": [],
        }
        for skill in unit.get("skills", []):
            scores = list(attempt_history_by_skill.get(skill["skill_id"], []))
            legacy_points = legacy_status_points(skill_status_by_id.get(skill["skill_id"], "Not started"))
            unit_test_correct_count = int(unit_test_correct_by_skill.get(skill["skill_id"], legacy_points))
            skill_state = skill_snapshot(
                attempt_scores=scores,
                flawless_skill_challenge_runs=int(flawless_skill_challenge_runs_by_skill.get(skill["skill_id"], 0)),
                unit_test_correct_count=unit_test_correct_count,
                unit_test_attempt_count=int(unit_test_attempts_by_skill.get(skill["skill_id"], 0)),
                challenge_problem_count=int(skill.get("challenge_problem_count", 5)),
                familiar_score_threshold=int(skill.get("familiar_score_threshold", 3)),
            )
            rebuilt[unit["unit_id"]]["skills"][skill["skill_id"]] = skill_state
    return rebuilt
