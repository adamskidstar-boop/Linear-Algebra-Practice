from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components


_COMPONENT_PATH = Path(__file__).resolve().parent / "components" / "browser_storage"
_browser_storage_component = components.declare_component(
    "browser_storage",
    path=str(_COMPONENT_PATH),
)


def browser_storage_bridge(
    *,
    storage_key: str,
    save_value: str | None,
    clear_requested: bool = False,
    key: str = "browser_storage_bridge",
) -> dict[str, Any]:
    payload = _browser_storage_component(
        storageKey=storage_key,
        saveValue=save_value,
        clearRequested=clear_requested,
        height=0,
        key=key,
        default={"ready": False, "value": ""},
    )
    if not isinstance(payload, dict):
        return {"ready": False, "value": ""}
    return payload
