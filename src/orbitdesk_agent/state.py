"""Shared typed state passed between LangGraph nodes.

Using a single TypedDict as the graph's state satisfies the "shared typed
state" orchestration requirement: every node reads/writes a well-defined
set of fields instead of passing ad hoc arguments around.
"""
from __future__ import annotations

from typing import List, Optional, TypedDict


class SourceRef(TypedDict):
    source_id: str
    passage: str


class AgentState(TypedDict, total=False):
    # input
    question: str

    # triage
    classification: str                 # answerable | requires_clarification | requires_escalation | out_of_scope | safe_failure
    triage_reason: str
    safety_flag: Optional[str]          # "secret_request" | "unsupported_action" | "prompt_injection" | None

    # retrieval
    evidence: List[SourceRef]
    evidence_scores: List[float]
    retrieval_max_similarity: float

    # generation
    answer: str
    generation_attempts: int

    # verification
    verification_passed: bool
    verification_issues: List[str]

    # final output (mirrors output_schema.json)
    final_response: dict

    # clarification
    clarification_question: Optional[str]

    # bookkeeping / observability
    node_trace: List[str]
    warnings: List[str]
