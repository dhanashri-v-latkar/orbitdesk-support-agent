#!/usr/bin/env python3
"""OrbitDesk Support Agent - CLI.

Usage:
    python cli.py "Our exports stopped after a timezone change"
    python cli.py --offline "..."      # force the no-download offline stub backends
    python cli.py --json "..."          # print only the structured JSON output
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="OrbitDesk local support agent")
    parser.add_argument("question", nargs="?", help="Support question to ask")
    parser.add_argument(
        "--offline", action="store_true",
        help="Force the deterministic offline stub backends (no model download / network needed)",
    )
    parser.add_argument("--json", action="store_true", help="Print only the final JSON response")
    args = parser.parse_args()

    if args.offline:
        os.environ["ORBITDESK_OFFLINE_STUB"] = "1"

    question = args.question or input("Ask OrbitDesk support> ").strip()

    from orbitdesk_agent.graph import build_graph
    from orbitdesk_agent.schema import validate

    t0 = time.time()
    graph = build_graph()
    load_s = time.time() - t0
    if not args.json:
        print(f"[setup] embedder = {graph.embedder.name}")
        print(f"[setup] generator = {graph.generator.name}")
        print(f"[setup] model load time ≈ {load_s:.2f}s")
        print()

    t0 = time.time()
    result = graph.run(question)
    latency = time.time() - t0

    ok, err = validate(result["final_response"])

    if args.json:
        print(json.dumps(result["final_response"], indent=2))
        return

    print("=== Node trace ===")
    for line in result["node_trace"]:
        print(" -", line)
    print()
    print(f"=== Response (latency ≈ {latency:.2f}s, schema_valid={ok}{'' if ok else ': ' + err}) ===")
    print(json.dumps(result["final_response"], indent=2))


if __name__ == "__main__":
    main()
