"""Builds the OrbitDesk support-agent LangGraph.

Graph shape
-----------

                    +----------+
                    |  triage  |
                    +----------+
                     |   |   |  |
          answerable |   |   |  | out_of_scope / safe_failure
      requires_esc.  |   |   +--+---------------------+
                      v   v                            v
                 +----------+                   +-----------+
                 | retrieve |                    | finalize  |
                 +----------+                    +-----------+
                      |
                      v
                 +----------+
        +------->| generate |
        |        +----------+
        |             |
        |             v
        |        +----------+
        | retry  |  verify  |
        +--------+----------+
             (<=1 retry)  |
                           v
                      +-----------+
                      | finalize  |
                      +-----------+

* Shared typed state: ``AgentState`` (state.py), passed between every node.
* Conditional routing: ``route_after_triage`` and ``route_after_verify``.
* Retry / fallback path: on verification failure the graph loops back to
  ``generate`` at most ``config.MAX_GENERATION_RETRIES`` times, then falls
  back to a ``safe_failure`` response.
* Infinite-loop protection: the retry counter is enforced in code AND the
  compiled graph is invoked with an explicit ``recursion_limit`` as a
  second, independent safety net.
"""
from __future__ import annotations

import logging

from langgraph.graph import END, StateGraph

from . import config
from .models.embedder import build_embedder
from .models.generator import build_generator
from .nodes.finalize import make_finalize_node
from .nodes.generate import make_generate_node
from .nodes.retrieve import make_retrieve_node
from .nodes.triage import make_triage_node
from .nodes.verify import make_verify_node
from .retrieval import RetrievalIndex
from .state import AgentState

logger = logging.getLogger("orbitdesk_agent.graph")

_TERMINAL_CLASSIFICATIONS = {"requires_clarification", "out_of_scope", "safe_failure"}


def route_after_triage(state: AgentState) -> str:
    if state["classification"] in _TERMINAL_CLASSIFICATIONS:
        return "finalize"
    return "retrieve"


def route_after_verify(state: AgentState) -> str:
    if state.get("verification_passed"):
        return "finalize"
    if state.get("generation_attempts", 1) <= config.MAX_GENERATION_RETRIES:
        return "generate"
    # Exhausted retries: route to finalize, which will observe
    # verification_passed == False and downgrade to a safe_failure response.
    return "finalize"


class OrbitDeskGraph:
    """Owns the loaded models/index and the compiled LangGraph app."""

    def __init__(self, embedder=None, generator=None, index: RetrievalIndex | None = None):
        self.index = index or RetrievalIndex(embedder=embedder)
        self.embedder = self.index.embedder
        self.generator = generator or build_generator()
        self.app = self._build()

    def _build(self):
        graph = StateGraph(AgentState)

        graph.add_node("triage", make_triage_node(self.index))
        graph.add_node("retrieve", make_retrieve_node(self.index))
        graph.add_node("generate", make_generate_node(self.generator))
        graph.add_node("verify", make_verify_node(self.embedder))
        graph.add_node("finalize", make_finalize_node())

        graph.set_entry_point("triage")
        graph.add_conditional_edges(
            "triage", route_after_triage, {"retrieve": "retrieve", "finalize": "finalize"}
        )
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", "verify")
        graph.add_conditional_edges(
            "verify", route_after_verify, {"generate": "generate", "finalize": "finalize"}
        )
        graph.add_edge("finalize", END)

        return graph.compile()

    def run(self, question: str) -> AgentState:
        initial_state: AgentState = {
            "question": question,
            "node_trace": [],
            "warnings": [],
            "generation_attempts": 0,
        }
        # recursion_limit is an explicit second safety net against infinite
        # loops, independent of the retry counter enforced in route_after_verify.
        result = self.app.invoke(initial_state, config={"recursion_limit": 25})
        return result


def build_graph() -> OrbitDeskGraph:
    return OrbitDeskGraph()
