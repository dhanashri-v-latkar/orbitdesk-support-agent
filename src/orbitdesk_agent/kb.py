"""Loads the OrbitDesk knowledge base and resolved cases and splits them
into retrievable chunks.

This module is deliberately dependency-light and deterministic: it does not
call any model. Embedding the chunks happens later in retrieval.py.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from . import config


@dataclass
class Chunk:
    """A single retrievable unit of evidence."""

    chunk_id: str
    source_id: str          # KB-xxx or CASE-xxxx
    source_kind: str        # "kb" or "resolved_case"
    title: str
    heading: str
    text: str
    status: str = "current"     # "current" | "resolved" | "escalated" | "superseded"
    metadata: dict = field(default_factory=dict)

    def as_source_dict(self) -> dict:
        return {"source_id": self.source_id, "passage": self.text.strip()[:600]}


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    raw = match.group(1)
    body = text[match.end():]
    meta = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip("[]")
    return meta, body


def _split_by_headings(body: str) -> List[tuple[str, str]]:
    """Split markdown body into (heading, text) sections on '##' headings."""
    sections: List[tuple[str, str]] = []
    current_heading = "Overview"
    current_lines: List[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = line[3:].strip()
            current_lines = []
        elif line.startswith("# "):
            # top-level title line, skip from body text
            continue
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))
    return [(h, t) for h, t in sections if t]


def load_kb_chunks(kb_dir: Path = config.KB_DIR) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        doc_id = meta.get("document_id", path.stem)
        title = meta.get("title", path.stem)
        status = meta.get("status", "current")
        for i, (heading, text) in enumerate(_split_by_headings(body)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-{i}",
                    source_id=doc_id,
                    source_kind="kb",
                    title=title,
                    heading=heading,
                    text=f"{heading}: {text}",
                    status=status,
                    metadata={"tags": meta.get("tags", ""), "file": path.name},
                )
            )
    return chunks


def load_resolved_case_chunks(path: Path = config.RESOLVED_CASES_PATH) -> List[Chunk]:
    chunks: List[Chunk] = []
    data = json.loads(path.read_text(encoding="utf-8"))
    for case in data.get("cases", []):
        case_id = case["case_id"]
        status = case.get("status", "resolved")
        title = case.get("title", case_id)
        symptoms = "; ".join(case.get("symptoms", []))
        resolution = "; ".join(case.get("resolution", []))
        text_parts = [f"Title: {title}"]
        if symptoms:
            text_parts.append(f"Symptoms: {symptoms}")
        if resolution:
            text_parts.append(f"Resolution steps: {resolution}")
        if case.get("important_limit"):
            text_parts.append(f"Important limit: {case['important_limit']}")
        if status == "superseded" and case.get("superseded_reason"):
            text_parts.append(
                f"SUPERSEDED - do not follow as current guidance: {case['superseded_reason']}"
            )
        chunks.append(
            Chunk(
                chunk_id=f"{case_id}-0",
                source_id=case_id,
                source_kind="resolved_case",
                title=title,
                heading=title,
                text="\n".join(text_parts),
                status=status,
                metadata={"source_documents": case.get("source_documents", [])},
            )
        )
    return chunks


def load_all_chunks() -> List[Chunk]:
    return load_kb_chunks() + load_resolved_case_chunks()
