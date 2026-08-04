"""Retrieval node.

Uses the local embedding model (via RetrievalIndex) to pull the top-k most
similar KB / resolved-case chunks. Superseded resolved cases are kept in the
candidate pool (useful for the "verify a historical case is flagged
outdated" scenario) but are explicitly marked so the generation node and
verification node can treat them as non-authoritative.
"""
from __future__ import annotations

from typing import Callable, Dict

from .. import config
from ..logging_utils import trace
from ..retrieval import RetrievalIndex
from ..state import AgentState


def make_retrieve_node(index: RetrievalIndex) -> Callable[[AgentState], Dict]:
    def retrieve_node(state: AgentState) -> Dict:
        question = state["question"]
        results = index.search(question, top_k=config.RETRIEVAL_TOP_K)
        passing = [r for r in results if r.score >= config.RETRIEVAL_MIN_SIMILARITY]
        # Always keep at least min(2, top_k) candidates so multi-document
        # questions have a chance to be answered from more than one source,
        # even if the runner-up score sits just under the threshold.
        kept = passing if len(passing) >= 2 else results[: min(2, len(results))]

        evidence = []
        for r in kept:
            entry = r.chunk.as_source_dict()
            if r.chunk.status == "superseded":
                entry["passage"] = "[SUPERSEDED - outdated, do not follow] " + entry["passage"]
            evidence.append(entry)

        scores = [r.score for r in kept]
        trace(
            state,
            "retrieve",
            f"{len(evidence)} chunks kept, top score={scores[0]:.2f}" if scores else "no evidence",
        )
        return {
            "evidence": evidence,
            "evidence_scores": scores,
            "retrieval_max_similarity": scores[0] if scores else 0.0,
        }

    return retrieve_node
