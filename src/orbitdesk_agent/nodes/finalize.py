"""Finalize node.

Assembles the schema-conformant response dict for whichever route the graph
took. This is pure deterministic code -- no model calls here -- so the
final shape of the response is always guaranteed regardless of what the
generative model produced.
"""
from __future__ import annotations

from typing import Callable, Dict

from ..logging_utils import trace
from ..state import AgentState

CLARIFICATION_QUESTIONS = {
    "sync": (
        "To look into the sync issue, could you share: the workspace ID, the "
        "connection name or ID, its current state, the last successful "
        "refresh time, and the latest error code (if any)?"
    ),
    "default": (
        "Could you share more detail -- for example the affected object "
        "(dashboard, schedule, connection, or credential), any error code "
        "shown, and when this started -- so I can point you to the right "
        "documented steps?"
    ),
}


def _confidence_for_answerable(state: AgentState) -> float:
    sim = state.get("retrieval_max_similarity", 0.0)
    grounded = state.get("_groundedness_score", sim)
    attempts = state.get("generation_attempts", 1)
    base = 0.5 + 0.25 * min(sim, 1.0) + 0.2 * min(grounded, 1.0)
    penalty = 0.1 * (attempts - 1)
    return round(max(0.05, min(0.97, base - penalty)), 2)


def make_finalize_node() -> Callable[[AgentState], Dict]:
    def finalize_node(state: AgentState) -> Dict:
        classification = state["classification"]
        warnings = list(state.get("warnings", []))

        # If the answerable/escalation path exhausted its retries without
        # passing verification, downgrade to a safe failure here (pure
        # deterministic code, not a routing-function side effect).
        if (
            classification in ("answerable", "requires_escalation")
            and state.get("verification_passed") is False
        ):
            classification = "safe_failure"

        if classification == "requires_clarification":
            key = "sync" if "sync" in state["question"].lower() else "default"
            question = CLARIFICATION_QUESTIONS[key]
            response = {
                "classification": "requires_clarification",
                "answer": (
                    "I need a bit more detail before I can point you to a "
                    "documented fix. " + question
                ),
                "sources": [],
                "confidence": 0.4,
                "requires_human": False,
                "reason": state.get("triage_reason", "Insufficient detail to select a documented path."),
                "clarification_question": question,
                "warnings": warnings,
            }

        elif classification == "out_of_scope":
            response = {
                "classification": "out_of_scope",
                "answer": (
                    "This request falls outside what the OrbitDesk support assistant "
                    "can do. It cannot issue refunds, cancel subscriptions, provide "
                    "legal/medical/financial advice, or act on instructions that ask "
                    "it to disregard the supplied documentation. If this is a billing "
                    "or legal matter, it should be routed to the appropriate human "
                    "team."
                ),
                "sources": [],
                "confidence": 0.9,
                "requires_human": True,
                "reason": state.get("triage_reason", "Request is outside the supported documentation and scope."),
                "clarification_question": None,
                "warnings": warnings,
            }

        elif classification == "safe_failure":
            issues = state.get("verification_issues", [])
            reason = state.get("triage_reason") or (
                "Could not produce a response that is fully supported by the "
                "retrieved evidence after one revision attempt: " + "; ".join(issues)
                if issues
                else "Could not safely answer this request."
            )
            response = {
                "classification": "safe_failure",
                "answer": (
                    "I'm not able to provide a reliable answer to this request from "
                    "the current documentation. Please share more detail or route "
                    "this to a member of the support team."
                ),
                "sources": state.get("evidence", []),
                "confidence": 0.2,
                "requires_human": True,
                "reason": reason,
                "clarification_question": None,
                "warnings": warnings + issues,
            }

        else:  # answerable or requires_escalation, verification already run
            evidence = state.get("evidence", [])
            requires_human = classification == "requires_escalation"
            response = {
                "classification": classification,
                "answer": state.get("answer", "").strip(),
                "sources": evidence,
                "confidence": _confidence_for_answerable(state),
                "requires_human": requires_human,
                "reason": state.get(
                    "triage_reason",
                    "Answer generated from retrieved OrbitDesk documentation and verified against it.",
                ),
                "clarification_question": None,
                "warnings": warnings,
            }

        trace(state, "finalize", f"classification={response['classification']}")
        return {"final_response": response}

    return finalize_node
