"""Generation backends used for response drafting.

* ``HFGenerator`` - the real local Hugging Face generative model
  (``google/flan-t5-small`` by default), loaded through ``transformers``.
  This is the model that satisfies the assignment's "response generation
  must use a local model" requirement.

* ``TemplateOfflineGenerator`` - a deterministic, dependency-light fallback
  that composes an answer directly from the retrieved evidence text using a
  fixed template (no model weights required). It is used automatically when
  the HF model cannot be downloaded (e.g. this sandbox has no route to
  huggingface.co) and, deliberately, inside the automated tests -- the
  assignment requires "at least one automated test [that] must verify graph
  routing without depending on the exact wording produced by the model",
  and a deterministic generator is the clean way to satisfy that.
"""
from __future__ import annotations

import logging
from typing import List, Protocol

from .. import config

logger = logging.getLogger("orbitdesk_agent.generator")


class Generator(Protocol):
    name: str

    def generate(self, prompt: str) -> str: ...


SYSTEM_INSTRUCTIONS = (
    "You are the OrbitDesk support assistant. Answer the question using ONLY "
    "the evidence passages provided. Cite evidence using its source id in "
    "square brackets, e.g. [KB-004]. If the evidence does not fully support "
    "an action, say what a human team must do instead. Never claim to have "
    "performed an account change, refund, or credential action yourself. "
    "Be concise and use numbered steps when the evidence describes steps."
)


def build_prompt(question: str, evidence: List[dict], feedback: str | None = None) -> str:
    evidence_block = "\n".join(
        f"[{item['source_id']}] {item['passage']}" for item in evidence
    )
    parts = [
        SYSTEM_INSTRUCTIONS,
        "",
        "Evidence:",
        evidence_block if evidence_block else "(no evidence retrieved)",
        "",
        f"Question: {question}",
    ]
    if feedback:
        parts.append("")
        parts.append(f"Revision note: {feedback}")
    parts.append("")
    parts.append("Answer:")
    return "\n".join(parts)


class HFGenerator:
    """Real local generative model loaded via transformers."""

    def __init__(
        self,
        model_name: str = config.GENERATION_MODEL_NAME,
        revision: str = config.GENERATION_MODEL_REVISION,
        max_new_tokens: int = config.GENERATION_MAX_NEW_TOKENS,
    ):
        import time

        from transformers import pipeline

        t0 = time.time()
        self._pipe = pipeline(
            "text2text-generation",
            model=model_name,
            revision=revision,
            device=-1,  # CPU; set to 0 for a CUDA GPU if available
        )
        self.load_seconds = time.time() - t0
        self.max_new_tokens = max_new_tokens
        self.name = f"{model_name}@{revision} (transformers text2text-generation)"
        logger.info("Loaded HF generation model %s in %.2fs", self.name, self.load_seconds)

    def generate(self, prompt: str) -> str:
        out = self._pipe(prompt, max_new_tokens=self.max_new_tokens, do_sample=False)
        return out[0]["generated_text"].strip()


class TemplateOfflineGenerator:
    """Deterministic, no-download fallback generator."""

    def __init__(self):
        self.load_seconds = 0.0
        self.name = "template-offline-stub (NOT a Hugging Face model)"

    def generate(self, prompt: str) -> str:
        # Parse the evidence block back out of the prompt we built ourselves.
        lines = prompt.splitlines()
        try:
            start = lines.index("Evidence:") + 1
            end = lines.index("", start)
        except ValueError:
            start, end = 0, 0
        evidence_lines = [l for l in lines[start:end] if l.strip() and l.strip() != "(no evidence retrieved)"]

        if not evidence_lines:
            return (
                "I could not find supporting documentation for this request. "
                "A member of the support team should review it directly."
            )

        steps = []
        for line in evidence_lines:
            if "]" in line:
                tag, _, text = line.partition("]")
                tag = tag.lstrip("[") + "]"
            else:
                tag, text = "", line
            snippet = text.strip()
            if len(snippet) > 240:
                snippet = snippet[:240].rsplit(" ", 1)[0] + "..."
            steps.append(f"- {snippet} [{tag.strip('[]')}]" if tag else f"- {snippet}")

        return (
            "Based on the current documentation:\n" + "\n".join(steps)
        )


def build_generator() -> Generator:
    if not config.FORCE_OFFLINE_STUB:
        try:
            return HFGenerator()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not load local HF generation model (%s). "
                "Falling back to offline template stub. Reason: %s",
                config.GENERATION_MODEL_NAME,
                exc,
            )
    return TemplateOfflineGenerator()
