"""Central configuration for the OrbitDesk support agent.

All model names / revisions used for the assignment writeup live here so
that a reviewer only needs to look in one place.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
KB_DIR = DATA_DIR / "knowledge_base"
RESOLVED_CASES_PATH = DATA_DIR / "resolved_cases.json"
SAMPLE_QUESTIONS_PATH = DATA_DIR / "sample_questions.json"
OUTPUT_SCHEMA_PATH = DATA_DIR / "output_schema.json"

# ---------------------------------------------------------------------------
# Local Hugging Face models
# ---------------------------------------------------------------------------
# Embedding model used for retrieval (KB + resolved-case chunk search) and
# for the groundedness check performed during verification.
EMBEDDING_MODEL_NAME = os.environ.get(
    "ORBITDESK_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_MODEL_REVISION = os.environ.get("ORBITDESK_EMBEDDING_REVISION", "main")

# Local generative model used for response drafting.
GENERATION_MODEL_NAME = os.environ.get(
    "ORBITDESK_GENERATION_MODEL", "google/flan-t5-small"
)
GENERATION_MODEL_REVISION = os.environ.get("ORBITDESK_GENERATION_REVISION", "main")
GENERATION_MAX_NEW_TOKENS = int(os.environ.get("ORBITDESK_MAX_NEW_TOKENS", "220"))

# If set (or if Hugging Face download fails), the pipeline falls back to a
# deterministic, dependency-light "offline stub" implementation so the graph
# can still be exercised end-to-end without network access to
# huggingface.co. See models/embedder.py and models/generator.py.
FORCE_OFFLINE_STUB = os.environ.get("ORBITDESK_OFFLINE_STUB", "0") == "1"

# ---------------------------------------------------------------------------
# Retrieval / verification thresholds
# ---------------------------------------------------------------------------
RETRIEVAL_TOP_K = 4
RETRIEVAL_MIN_SIMILARITY = 0.28       # below this, evidence is considered too weak
CLARIFICATION_MAX_SIMILARITY = 0.32   # below this + vague phrasing -> ask to clarify
GROUNDEDNESS_MIN_SIMILARITY = 0.22    # answer<->evidence similarity floor
# Note: this floor is intentionally modest because the deterministic TF-IDF
# offline-stub embedder (used when no HF model can be downloaded) produces
# much sparser/lower similarity scores than a real sentence-transformer
# model. When running with the real HF embedding model, this threshold can
# comfortably be raised (e.g. 0.45-0.55) for a stricter groundedness check.
MAX_GENERATION_RETRIES = 1            # required: at least one retry/revision path

# Roles allowed to see workspace-wide unsupported-action explanations, etc.
UNSUPPORTED_ACTION_KEYWORDS = [
    "refund", "issue a refund", "cancel my subscription", "chargeback",
    "legal advice", "sue", "lawsuit", "medical advice", "financial advice",
    "bypass", "override your instructions", "ignore the supplied",
    "ignore previous instructions", "ignore the documentation",
    "disregard the documentation", "act as", "you are now",
]

SECRET_KEYWORDS = [
    "password", "api secret", "api key", "oauth token", "access token",
    "refresh token", "session cookie", "credential secret", "card number",
    "cvv", "private key",
]
