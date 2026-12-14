"""The agent's reason→act→observe trace.

Lives in ``schemas`` (not ``agentic``) so it can be referenced both by the agentic
loops that *produce* it and by the RAG response models (``GenerateResult`` /
``TaskHoursResult``) that *carry* it, without the RAG layer importing ``agentic``.
``app.agentic.agent_schemas`` re-exports both models for backward compatibility.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

# A model may occasionally emit NUL or other control characters inside a malformed
# unicode escape in a tool argument; strip them so they never poison the trace.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class AgentStep(BaseModel):
    """One reason→act→observe step of the loop."""

    step: int = Field(ge=1)
    reasoning_summary: str | None = Field(
        default=None,
        description="Model reasoning summary for this step (Responses API reasoning summary).",
    )
    tool: str = Field(description="Name of the invoked tool.")
    tool_args: dict[str, Any] = Field(
        description="Arguments the model passed to the tool."
    )
    observation: str = Field(description="Human-readable summary of the tool result.")


class AgentTrace(BaseModel):
    """Ordered record of everything the agent did, for auditing."""

    steps: list[AgentStep] = Field(default_factory=list)

    def render(self) -> str:
        """Render the trace in the ``STEP N`` console format."""
        if not self.steps:
            return "(no tool steps — the agent answered without calling any tool)"
        blocks: list[str] = []
        for s in self.steps:
            reasoning = s.reasoning_summary or "(no reasoning summary emitted)"
            args = _CONTROL_CHARS.sub(
                "", json.dumps(s.tool_args, ensure_ascii=False, default=str)
            )
            blocks.append(
                f"STEP {s.step}\n"
                f"  reasoning:   {reasoning}\n"
                f"  action:      {s.tool}({args})\n"
                f"  observation: {s.observation}"
            )
        return "\n\n".join(blocks)
