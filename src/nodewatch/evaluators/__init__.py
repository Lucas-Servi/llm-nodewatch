"""Generic LLM-judge evaluators for nodewatch traces.

Ships no built-in criteria — see :class:`TypeSafeEvaluator` for a judge backed by the
optional TypeSafe/Jev API (``pip install 'llm-nodewatch[typesafe]'``).
"""

from .base import EvalResult, Evaluator, trace_state
from .typesafe_eval import TypeSafeEvaluator

__all__ = ["EvalResult", "Evaluator", "TypeSafeEvaluator", "trace_state"]
