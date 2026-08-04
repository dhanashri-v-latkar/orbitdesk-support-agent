"""Small helpers for consistent node-execution logging.

Every node calls ``trace(state, node_name, detail)`` on entry/exit so a
reviewer can see exactly which nodes ran and which conditional path was
taken, both in the Python logger output and in ``state["node_trace"]``
(returned to the caller and printed by the CLI).
"""
from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger("orbitdesk_agent.graph")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


def trace(state: Dict[str, Any], node_name: str, detail: str = "") -> None:
    entry = f"{node_name}" + (f" :: {detail}" if detail else "")
    state.setdefault("node_trace", []).append(entry)
    logger.info(entry)
