#!/usr/bin/env python3
"""Renders the OrbitDesk support-agent graph as a PNG diagram.

Usage: python scripts/make_diagram.py
Output: assets/graph_diagram.png
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from graphviz import Digraph  # noqa: E402


def build_diagram() -> Digraph:
    dot = Digraph("orbitdesk_support_graph", format="png")
    dot.attr(rankdir="TB", fontname="Helvetica", fontsize="11", bgcolor="white")
    dot.attr("node", fontname="Helvetica", fontsize="11", style="filled")

    dot.node("start", "question", shape="oval", fillcolor="#eeeeee")
    dot.node(
        "triage",
        "triage\n(rule + embedding-similarity\nclassification, safety checks)",
        shape="box",
        fillcolor="#cfe8fc",
    )
    dot.node(
        "retrieve",
        "retrieve\n(embedding search over\nKB docs + resolved cases)",
        shape="box",
        fillcolor="#cfe8fc",
    )
    dot.node(
        "generate",
        "generate\n(local HF text2text model,\nprompted with evidence only)",
        shape="box",
        fillcolor="#d7f7d7",
    )
    dot.node(
        "verify",
        "verify\n(groundedness, citation,\nforbidden-action checks)",
        shape="box",
        fillcolor="#fff2cc",
    )
    dot.node(
        "finalize",
        "finalize\n(assemble schema-conformant\nresponse; may downgrade to\nsafe_failure)",
        shape="box",
        fillcolor="#e6ccff",
    )
    dot.node("end", "structured JSON response", shape="oval", fillcolor="#eeeeee")

    dot.edge("start", "triage")
    dot.edge("triage", "retrieve", label="answerable /\nrequires_escalation")
    dot.edge(
        "triage",
        "finalize",
        label="requires_clarification /\nout_of_scope / safe_failure",
    )
    dot.edge("retrieve", "generate")
    dot.edge("generate", "verify")
    dot.edge("verify", "finalize", label="passed")
    dot.edge(
        "verify",
        "generate",
        label="failed\n(<= 1 retry)",
        style="dashed",
        color="#cc6600",
        fontcolor="#cc6600",
    )
    dot.edge(
        "verify",
        "finalize",
        label="failed\n(retries exhausted\n-> safe_failure)",
        style="dashed",
        color="#cc0000",
        fontcolor="#cc0000",
    )
    dot.edge("finalize", "end")

    return dot


def main() -> None:
    dot = build_diagram()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "assets")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "graph_diagram")
    dot.render(out_path, cleanup=True)
    print(f"Wrote {out_path}.png")


if __name__ == "__main__":
    main()
