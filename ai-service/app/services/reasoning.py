"""Which models understand OpenAI's ``reasoning`` controls.

Reasoning models (the ``gpt-5`` family and the ``o1``/``o3``/``o4`` series) accept
a reasoning effort and spend hidden reasoning tokens. Non-reasoning models such as
``gpt-4o`` reject the parameter with a 400, so it must be omitted for them.
"""

from __future__ import annotations

import re
from typing import Any

_REASONING_NAME = re.compile(r"^(gpt-5|o\d)", re.IGNORECASE)


def is_reasoning_model(model: str) -> bool:
    """True for models that accept a reasoning effort (provider prefix ignored)."""
    return bool(_REASONING_NAME.match(model.rsplit("/", 1)[-1]))


def reasoning_params(model: str, effort: str) -> dict[str, Any]:
    """``responses.create`` kwargs carrying the reasoning controls, or ``{}`` when
    the model does not support them."""
    if not is_reasoning_model(model):
        return {}
    return {"reasoning": {"effort": effort, "summary": "auto"}}


def reasoning_effort_for(model: str, effort: str | None) -> str | None:
    """The ``reasoning_effort`` to forward through LiteLLM, or None for models that reject it."""
    return effort if is_reasoning_model(model) else None
