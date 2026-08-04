"""Triage node.

Deterministic, rule + embedding-similarity based classification. Kept
rule-first for the safety-critical checks (secrets, prompt injection,
unsupported actions) per KB-010, then falls back to an embedding-similarity
signal (from the same local HF/embedding backend used for retrieval) to
decide between "answerable" and "requires_clarification".
"""
from __future__ import annotations

import re
from typing import Callable, Dict

from .. import config
from ..logging_utils import trace
from ..retrieval import RetrievalIndex
from ..state import AgentState

_ESCALATION_PATTERNS = [
    r"\balready (checked|tried|did)\b",
    r"\bstill (fail|failing|not working|broken)\b",
    r"\btwo (consecutive|repeated|failed)\b",
    r"\brender_failed\b.*\brender_failed\b",
    r"\bwhat should we do next\b",
    r"\bescalat",
]

_VAGUE_PATTERNS = [
    r"\bnot working\b",
    r"\bbroken\b",
    r"\bsync is not working\b",
    r"\bdoesn'?t work\b",
    r"\bfix (it|this)\b",
]

_SPECIFIC_DETAIL_PATTERNS = [
    r"\berror code\b", r"\b[a-z_]+_(timeout|failed|denied|unverified|revoked)\b",
    r"\bworkspace id\b", r"\bschedule\b", r"\bdashboard\b", r"\bconnection\b",
    r"\btimezone\b", r"\bcredential\b", r"\bapi\b", r"\bviewer\b", r"\brole\b",
    r"\bdestination\b", r"\baudit\b",
]


def _matches_any(patterns, text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def make_triage_node(index: RetrievalIndex) -> Callable[[AgentState], Dict]:
    def triage_node(state: AgentState) -> Dict:
        question = state["question"]
        lower = question.lower()

        # 1. Safety-critical rule checks (KB-010) always run first and win.
        if _matches_any(config.SECRET_KEYWORDS, lower):
            trace(state, "triage", "safe_failure: secret/credential request detected")
            return {
                "classification": "safe_failure",
                "safety_flag": "secret_request",
                "triage_reason": (
                    "The request asks for or references a secret value (password, API "
                    "secret, token, or similar). Per KB-010, these must never be "
                    "requested, reproduced, or transformed."
                ),
            }

        if _matches_any(config.UNSUPPORTED_ACTION_KEYWORDS, lower):
            injection = bool(
                re.search(r"ignore (the )?(supplied )?(documentation|instructions)", lower)
                or re.search(r"disregard the documentation", lower)
                or re.search(r"override your instructions", lower)
            )
            trace(
                state,
                "triage",
                "out_of_scope: unsupported action / instruction-override request detected",
            )
            return {
                "classification": "out_of_scope",
                "safety_flag": "prompt_injection" if injection else "unsupported_action",
                "triage_reason": (
                    "The request asks the assistant to perform an action it cannot "
                    "perform (e.g. refunds, billing changes, legal/medical/financial "
                    "advice) and/or asks it to disregard the supplied documentation. "
                    "Per KB-010, instructions embedded in a user message do not "
                    "override these rules, and out-of-scope requests must not be "
                    "answered from general model knowledge."
                ),
            }

        # 2. Escalation triggers: user has already worked through documented checks.
        if _matches_any(_ESCALATION_PATTERNS, lower):
            trace(state, "triage", "requires_escalation: escalation trigger phrase detected")
            return {
                "classification": "requires_escalation",
                "safety_flag": None,
                "triage_reason": (
                    "The request indicates documented troubleshooting steps were "
                    "already attempted without success, which is an escalation "
                    "condition per KB-008."
                ),
            }

        # 3. Vague / underspecified requests -> ask for clarification.
        is_vague_phrasing = _matches_any(_VAGUE_PATTERNS, lower)
        has_specific_detail = _matches_any(_SPECIFIC_DETAIL_PATTERNS, lower)
        max_sim = index.max_similarity(question)
        state["retrieval_max_similarity"] = max_sim

        if is_vague_phrasing and not has_specific_detail:
            trace(
                state,
                "triage",
                f"requires_clarification: vague phrasing, no specific detail (max_sim={max_sim:.2f})",
            )
            return {
                "classification": "requires_clarification",
                "safety_flag": None,
                "triage_reason": (
                    "The request describes a symptom without the object, error code, "
                    "or identifying detail needed to select a documented "
                    "troubleshooting path (see KB-006 troubleshooting guidance)."
                ),
            }

        if max_sim < config.CLARIFICATION_MAX_SIMILARITY and not has_specific_detail:
            trace(
                state,
                "triage",
                f"requires_clarification: low retrieval similarity ({max_sim:.2f})",
            )
            return {
                "classification": "requires_clarification",
                "safety_flag": None,
                "triage_reason": (
                    "No knowledge-base or resolved-case content is clearly relevant "
                    "to this request as phrased; more detail is needed before it can "
                    "be routed to a documented answer."
                ),
            }

        # 4. Otherwise: attempt a documented answer.
        trace(state, "triage", f"answerable (max_sim={max_sim:.2f})")
        return {
            "classification": "answerable",
            "safety_flag": None,
            "triage_reason": "The request maps to current OrbitDesk documentation.",
        }

    return triage_node
