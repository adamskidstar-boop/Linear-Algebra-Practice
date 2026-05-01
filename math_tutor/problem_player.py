from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components


PROBLEM_PLAYER_COMPONENT_VERSION = "v5"
_COMPONENT_PATH = Path(__file__).resolve().parent / "components" / f"problem_player_{PROBLEM_PLAYER_COMPONENT_VERSION}"
_problem_player_component = components.declare_component(
    f"problem_player_{PROBLEM_PLAYER_COMPONENT_VERSION}",
    path=str(_COMPONENT_PATH),
)


def render_problem_player(
    *,
    spec: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    payload = _problem_player_component(
        spec=spec,
        key=key,
        default={"submitted": False, "nonce": None, "rawAnswer": "", "problemId": None},
    )
    if not isinstance(payload, dict):
        return {"submitted": False, "nonce": None, "rawAnswer": "", "problemId": None}
    return payload
