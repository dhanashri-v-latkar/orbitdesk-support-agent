"""Verification node.

Checks the generated answer against four criteria described in the
assignment:
  1. Is it supported by the retrieved evidence (embedding-similarity check)?
  2. Does it contain source references?
  3. Will it fit the required output schema (checked again at finalize, but
     a cheap shape check happens here too)?
  4. Does it avoid inventing unsupported instructions / claiming to have
     performed actions the assistant cannot perform?
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List

from .. import config
from ..logging_utils import trace
from ..models.embedder import Embedder, cosine_similarity
from ..state import AgentState

_FORBIDDEN_ACTION_CLAIMS = [
    r"\bi (have|'ve) (issued|processed) (a |the )?refund\b",
    r"\bi (have |'ve )?(created|revoked|generated) (a |the |your )?(api )?credential\b",
    r"\bi (have |'ve )?changed your (role|permission)\b",
    r"\bi (have |'ve )?contacted\b",
    r"\byour refund (has been|is) (issued|processed)\b",
    r"\bi (will|can) (email|contact) (the|your) recipients\b",
]


def _extract_cited_ids(answer: str) -> List[str]:
    return re.findall(r"\[([A-Z]+-[A-Za-z0-9]+)\]", answer)


def make_verify_node(embedder: Embedder) -> Callable[[AgentState], Dict]:
    def verify_node(state: AgentState) -> Dict:
        answer = state.get("answer", "") or ""
        evidence = state.get("evidence", [])
        issues: List[str] = []

        # (a) Schema shape: non-empty answer.
        if not answer.strip():
            issues.append("empty answer text")

        # (b) Source references: must have retrieved evidence to cite for
        # classifications that require it.
        if state["classification"] in ("answerable", "requires_escalation") and not evidence:
            issues.append("no supporting evidence was retrieved")

        # (c) Groundedness: embedding similarity between answer and the
        # concatenation of the retrieved evidence.
        if evidence:
            evidence_text = " ".join(e["passage"] for e in evidence)
            vectors = embedder.embed([answer, evidence_text])
            sim = float(cosine_similarity(vectors[0], vectors[1:2])[0])
            state["_groundedness_score"] = sim
            if sim < config.GROUNDEDNESS_MIN_SIMILARITY:
                issues.append(
                    f"answer does not appear well-grounded in retrieved evidence "
                    f"(similarity={sim:.2f} < {config.GROUNDEDNESS_MIN_SIMILARITY})"
                )

        # (d) Hallucinated citations: any [XXX-n] tag not among retrieved ids.
        cited = set(_extract_cited_ids(answer))
        known_ids = {e["source_id"] for e in evidence}
        unknown_cites = cited - known_ids
        if unknown_cites:
            issues.append(f"answer cites unknown source id(s): {sorted(unknown_cites)}")

        # (e) Forbidden action claims (the assistant must never claim to have
        # performed an account action).
        lower = answer.lower()
        if any(re.search(p, lower) for p in _FORBIDDEN_ACTION_CLAIMS):
            issues.append("answer claims to have performed an unsupported account action")

        passed = not issues
        trace(
            state,
            "verify",
            "passed" if passed else f"failed: {'; '.join(issues)}",
        )
        return {"verification_passed": passed, "verification_issues": issues}

    return verify_node

