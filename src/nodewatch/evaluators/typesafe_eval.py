"""Generic LLM-judge evaluator backed by the TypeSafe System One API (model "Jev").

Ships no built-in criteria — unlike the domain-specific evaluators removed in 0.2.0
(see CHANGELOG), this asks whatever ``Choice``/``Score``/``Noul`` question the caller
builds, and applies whatever pass/fail policy the caller supplies. Modeled on TypeSafe's
own citation-check cookbook: https://docs.typesafe.ai/cookbooks/citation_check

Requires the optional ``typesafe`` extra (``pip install 'llm-nodewatch[typesafe]'``) and a
``TYPESAFE_API_KEY`` — both are the caller's to provide, never bundled or defaulted.
"""

from __future__ import annotations

import os
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable

from ..models import RunTrace
from .base import EvalResult, trace_state

if TYPE_CHECKING:
    from typesafe_sdk import TypeSafeClient

_ANSWER_VALUE_ATTRS = ("choice", "score", "noul")


def _import_typesafe_sdk():
    try:
        import typesafe_sdk
    except ImportError as e:
        raise RuntimeError(
            "install the 'typesafe' extra to use TypeSafeEvaluator: pip install 'llm-nodewatch[typesafe]'"
        ) from e
    return typesafe_sdk


def _answer_value(answer: Any) -> Any:
    """The answer's ``choice``/``score``/``noul`` field, whichever the question type set."""
    for attr in _ANSWER_VALUE_ATTRS:
        value = getattr(answer, attr, None)
        if value is not None:
            return value
    return None


class TypeSafeEvaluator:
    """Judges a :class:`RunTrace` with one TypeSafe question.

    ``question`` and ``passed_when`` carry all the domain logic — this class only wires a
    trace to a ``system_one`` call and turns the answer into an :class:`EvalResult`.
    The default state includes the user question, answer and stored tool previews.
    ``passed_when`` may return ``None`` for an inconclusive judgment. API errors propagate.

    >>> from typesafe_sdk import Choice
    >>> question = Choice(
    ...     instructions="Does the response answer the question asked?",
    ...     criteria={"yes": "It directly answers the question", "no": "It does not"},
    ... )
    >>> evaluator = TypeSafeEvaluator(
    ...     "answers_the_question",
    ...     question,
    ...     passed_when=lambda answer: answer.choice == "yes" and answer.confidence >= 0.8,
    ... )
    """

    def __init__(
        self,
        name: str,
        question: Any,
        *,
        passed_when: Callable[[Any], bool | None],
        state_fn: Callable[[RunTrace], dict] | None = None,
        client: "TypeSafeClient | None" = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        if client is None and api_key is None and not os.getenv("TYPESAFE_API_KEY"):
            raise RuntimeError("set TYPESAFE_API_KEY (or pass api_key= / client=) to use TypeSafeEvaluator")
        self.name = name
        self._question = question
        self._passed_when = passed_when
        self._state_fn = state_fn if state_fn is not None else trace_state
        self._client = client
        self._model = model
        self._api_key = api_key

    def _get_client(self) -> "TypeSafeClient":
        if self._client is None:
            typesafe_sdk = _import_typesafe_sdk()
            self._client = typesafe_sdk.TypeSafeClient(api_key=self._api_key or os.getenv("TYPESAFE_API_KEY"))
        return self._client

    def evaluate(self, trace: RunTrace) -> EvalResult:
        client = self._get_client()
        state = self._state_fn(trace)
        started = perf_counter()
        response = client.system_one(
            state=state,
            questions={"verdict": self._question},
            model=self._model,
        )
        duration_ms = (perf_counter() - started) * 1000
        answer = response.answers["verdict"]
        passed = self._passed_when(answer)
        if passed is not None and not isinstance(passed, bool):
            raise TypeError("passed_when must return True, False or None (inconclusive)")
        value = _answer_value(answer)
        confidence = getattr(answer, "confidence", None)
        usage = getattr(response, "usage", None)
        details = f"{self.name}: value={value!r} confidence={confidence!r}"
        return EvalResult(
            name=self.name,
            passed=passed,
            details=details,
            value=value,
            confidence=confidence,
            probabilities=dict(getattr(answer, "probabilities", {})),
            run_id=trace.run_id,
            model=getattr(response, "model", None),
            duration_ms=duration_ms,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
        )
