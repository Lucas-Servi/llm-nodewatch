from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..models import RunTrace


@dataclass
class EvalResult:
    """One judgment; ``passed=None`` means inconclusive, not a failed agent answer."""

    name: str
    passed: bool | None
    details: str = ""
    value: str | float | None = None
    confidence: float | None = None
    probabilities: dict[str | int, float] = field(default_factory=dict)
    run_id: str = ""
    model: str | None = None
    duration_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


def trace_state(trace: RunTrace) -> dict[str, Any]:
    """Context for a judge, using only evidence already captured in the trace.

    Tool inputs and outputs are stored previews, not guaranteed to be complete.
    Metadata, conversation IDs and model accounting are intentionally excluded.
    Use a custom ``state_fn`` to select/redact evidence or supply original sources.
    """
    return {
        "query": trace.query,
        "final_response": trace.final_response,
        "error": trace.error,
        "tool_calls": [
            {
                "node_name": span.node_name,
                "tool_name": call.tool_name,
                "success": call.success,
                "error": call.error,
                "input_preview": call.input,
                "output_preview": call.output_preview,
                "output_size": call.output_size,
                "output_truncated": call.output_size > len(call.output_preview or ""),
            }
            for span in trace.node_spans
            for call in span.tool_calls
        ],
    }


class Evaluator(Protocol):
    """Protocol for response quality evaluators."""

    name: str

    def evaluate(self, trace: RunTrace) -> EvalResult: ...
