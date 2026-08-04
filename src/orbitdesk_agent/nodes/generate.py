"""Response-generation node.

Calls the local generative model with a prompt built deterministically from
the retrieved evidence. Note that `sources` in the final schema are derived
from the retrieval step (deterministic code), NOT parsed out of the model's
free-text output -- this keeps the "which sources were used" guarantee
independent of model reliability, per the assignment's emphasis on "clear
separation between deterministic code and model reasoning".
"""
from __future__ import annotations

from typing import Callable, Dict

from ..logging_utils import trace
from ..models.generator import Generator, build_prompt
from ..state import AgentState


def make_generate_node(generator: Generator) -> Callable[[AgentState], Dict]:
    def generate_node(state: AgentState) -> Dict:
        attempts = state.get("generation_attempts", 0) + 1
        feedback = None
        if attempts > 1 and state.get("verification_issues"):
            feedback = (
                "Your previous answer failed verification for the following "
                "reason(s): " + "; ".join(state["verification_issues"]) + ". "
                "Revise the answer so it only states what the evidence "
                "supports, cites the evidence source ids, and does not claim "
                "to have performed any account action."
            )

        prompt = build_prompt(state["question"], state.get("evidence", []), feedback=feedback)
        raw_answer = generator.generate(prompt)

        trace(state, "generate", f"attempt {attempts} via {generator.name}")
        return {"answer": raw_answer, "generation_attempts": attempts}

    return generate_node
