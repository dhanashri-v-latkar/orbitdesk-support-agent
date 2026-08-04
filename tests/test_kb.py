import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from orbitdesk_agent.kb import load_all_chunks, load_kb_chunks, load_resolved_case_chunks


def test_loads_all_ten_kb_documents():
    chunks = load_kb_chunks()
    doc_ids = {c.source_id for c in chunks}
    assert doc_ids == {f"KB-{i:03d}" for i in range(1, 11)}


def test_loads_resolved_cases_with_status():
    chunks = load_resolved_case_chunks()
    statuses = {c.source_id: c.status for c in chunks}
    assert statuses["CASE-0914"] == "superseded"
    assert statuses["CASE-1103"] == "escalated"
    assert statuses["CASE-1041"] == "resolved"


def test_superseded_case_is_flagged_in_text():
    chunks = load_resolved_case_chunks()
    superseded = next(c for c in chunks if c.source_id == "CASE-0914")
    assert "SUPERSEDED" in superseded.text


def test_all_chunks_combines_both_sources():
    kb = load_kb_chunks()
    cases = load_resolved_case_chunks()
    combined = load_all_chunks()
    assert len(combined) == len(kb) + len(cases)
