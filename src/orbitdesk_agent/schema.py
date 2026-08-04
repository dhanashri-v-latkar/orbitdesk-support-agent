"""Validates a final response dict against data/output_schema.json."""
from __future__ import annotations

import json
from typing import Tuple

import jsonschema

from . import config

_SCHEMA = json.loads(config.OUTPUT_SCHEMA_PATH.read_text(encoding="utf-8"))


def validate(response: dict) -> Tuple[bool, str]:
    try:
        jsonschema.validate(instance=response, schema=_SCHEMA)
        return True, ""
    except jsonschema.ValidationError as exc:
        return False, exc.message
