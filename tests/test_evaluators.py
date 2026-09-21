"""Tests for the generic TypeSafe-backed evaluator.

No real network calls: the TypeSafe client is always injected as a stub, so these run
without the `typesafe` extra installed and without a real TYPESAFE_API_KEY set.
"""

from __future__ import annotations

import builtins
import json
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from nodewatch.evaluators import EvalResult, TypeSafeEvaluator, trace_state
from nodewatch.models import NodeSpan, RunTrace, ToolCall


@dataclass
class _FakeAnswer:
    choice: str | None = None
    confidence: float | None = None
    probabilities: dict = field(default_factory=dict)


class _FakeResponse:
    def __init__(self, answer: _FakeAnswer) -> None:
        self.answers = {"verdict": answer}


class _FakeClient:
    def __init__(self, answer: _FakeAnswer) -> None:
        self.answer = answer
        self.response = _FakeResponse(answer)
        self.calls: list[dict[str, Any]] = []

    def system_one(self, *, state, questions, model=None):
        self.calls.append({"state": state, "questions": questions, "model": model})
        return self.response


def _trace(final_response: str = "some answer") -> RunTrace:
    return RunTrace(final_response=final_response)


def test_evaluate_passes_when_passed_when_is_true():
    client = _FakeClient(_FakeAnswer(choice="supports", confidence=0.92))
    evaluator = TypeSafeEvaluator(
        "groundedness",
        question=object(),
        passed_when=lambda a: a.choice == "supports" and a.confidence >= 0.8,
        client=client,
    )

    result = evaluator.evaluate(_trace())

    assert isinstance(result, EvalResult)
    assert result.name == "groundedness"
    assert result.passed is True
    assert "supports" in result.details
    assert "0.92" in result.details


def test_evaluate_fails_when_passed_when_is_false():
    client = _FakeClient(_FakeAnswer(choice="contradicts", confidence=0.6))
    evaluator = TypeSafeEvaluator(
        "groundedness",
        question=object(),
        passed_when=lambda a: a.choice == "supports",
        client=client,
    )

    result = evaluator.evaluate(_trace())

    assert result.name == "groundedness"
    assert result.passed is False


def test_default_state_fn_sends_question_answer_and_stored_evidence():
    client = _FakeClient(_FakeAnswer(choice="ok"))
    evaluator = TypeSafeEvaluator("custom", question=object(), passed_when=lambda a: True, client=client)
    trace = RunTrace(
        query="How much is available?",
        final_response="There are 42 items.",
        error="later tool failed",
        metadata={"internal_notes": "must not be sent to the judge"},
        conversation_id="private-conversation",
        node_spans=[
            NodeSpan(
                node_name="lookup",
                tool_calls=[
                    ToolCall(
                        node_name="lookup",
                        tool_name="inventory",
                        input="product=widget",
                        output_preview="42 items",
                        output_size=800,
                    ),
                    ToolCall(
                        node_name="lookup",
                        tool_name="refresh_inventory",
                        success=False,
                        error="Timed out",
                    ),
                ],
            )
        ],
    )
    before = asdict(trace)

    evaluator.evaluate(trace)

    state = client.calls[0]["state"]
    assert state["query"] == trace.query
    assert state["final_response"] == trace.final_response
    assert state["error"] == trace.error
    assert state["tool_calls"] == [
        {
            "node_name": "lookup",
            "tool_name": "inventory",
            "success": True,
            "error": None,
            "input_preview": "product=widget",
            "output_preview": "42 items",
            "output_size": 800,
            "output_truncated": True,
        },
        {
            "node_name": "lookup",
            "tool_name": "refresh_inventory",
            "success": False,
            "error": "Timed out",
            "input_preview": None,
            "output_preview": None,
            "output_size": 0,
            "output_truncated": False,
        },
    ]
    assert set(state) == {"query", "final_response", "error", "tool_calls"}
    assert asdict(trace) == before
    assert client.calls[0]["questions"] == {"verdict": evaluator._question}


def test_state_preserves_missing_and_complete_outputs_without_inventing_evidence():
    trace = RunTrace(
        node_spans=[
            NodeSpan(
                node_name="lookup",
                tool_calls=[
                    ToolCall("lookup", "complete", output_preview="café", output_size=4),
                    ToolCall("lookup", "missing", output_preview=None, output_size=80),
                ],
            )
        ]
    )

    tools = trace_state(trace)["tool_calls"]

    assert tools[0]["output_preview"] == "café"
    assert tools[0]["output_truncated"] is False
    assert tools[1]["output_preview"] is None
    assert tools[1]["output_truncated"] is True


def test_state_fn_override_receives_the_trace():
    client = _FakeClient(_FakeAnswer(choice="ok"))
    evaluator = TypeSafeEvaluator(
        "custom",
        question=object(),
        passed_when=lambda a: True,
        state_fn=lambda trace: {"response": trace.final_response, "extra": 1},
        client=client,
    )

    evaluator.evaluate(_trace("hello"))

    assert client.calls[0]["state"] == {"response": "hello", "extra": 1}


def test_result_keeps_judgment_and_request_metrics_separate_from_agent_metrics(monkeypatch):
    answer = _FakeAnswer(choice="supports", confidence=0.92, probabilities={"supports": 0.96, "no": 0.04})
    client = _FakeClient(answer)
    client.response.model = "jev-served-version"
    client.response.usage = SimpleNamespace(input_tokens=123, output_tokens=0)
    times = iter([10.0, 10.125])
    monkeypatch.setattr("nodewatch.evaluators.typesafe_eval.perf_counter", lambda: next(times))
    evaluator = TypeSafeEvaluator(
        "groundedness", question=object(), passed_when=lambda a: True, client=client, model="jev-requested"
    )
    trace = RunTrace(run_id="stored-run", total_duration_ms=9000)

    result = evaluator.evaluate(trace)

    assert result.value == "supports"
    assert result.confidence == 0.92
    assert result.probabilities == answer.probabilities
    assert result.run_id == "stored-run"
    assert result.model == "jev-served-version"
    assert result.duration_ms == 125
    assert result.input_tokens == 123
    assert result.output_tokens == 0
    assert trace.total_duration_ms == 9000
    assert client.calls[0]["model"] == "jev-requested"
    assert json.loads(json.dumps(asdict(result)))["probabilities"] == answer.probabilities
    answer.probabilities["supports"] = 0
    assert result.probabilities["supports"] == 0.96


def test_unreported_usage_and_model_stay_unknown():
    client = _FakeClient(_FakeAnswer(choice="yes"))
    evaluator = TypeSafeEvaluator(
        "quality", question=object(), passed_when=lambda a: True, client=client, model="requested-alias"
    )

    result = evaluator.evaluate(_trace())

    assert result.model is None
    assert result.input_tokens is None
    assert result.output_tokens is None


def test_uncertain_judgment_can_be_inconclusive_without_losing_its_score():
    client = _FakeClient(_FakeAnswer(choice="supports", confidence=0.2))
    evaluator = TypeSafeEvaluator(
        "groundedness",
        question=object(),
        passed_when=lambda a: None if a.confidence < 0.8 else a.choice == "supports",
        client=client,
    )

    result = evaluator.evaluate(_trace())

    assert result.passed is None
    assert result.value == "supports"
    assert result.confidence == 0.2


def test_service_failure_is_not_an_agent_failure(monkeypatch):
    client = _FakeClient(_FakeAnswer())

    def unavailable(**kwargs):
        raise TimeoutError("judge unavailable")

    monkeypatch.setattr(client, "system_one", unavailable)
    evaluator = TypeSafeEvaluator("quality", question=object(), passed_when=lambda a: False, client=client)

    with pytest.raises(TimeoutError, match="judge unavailable"):
        evaluator.evaluate(_trace())


def test_invalid_pass_policy_is_rejected():
    evaluator = TypeSafeEvaluator(
        "quality", question=object(), passed_when=lambda a: "false", client=_FakeClient(_FakeAnswer())
    )

    with pytest.raises(TypeError, match="passed_when must return"):
        evaluator.evaluate(_trace())


@pytest.mark.parametrize(
    "answer_data,value,confidence,probabilities",
    [
        (
            {"type": "choice", "choice": "yes", "confidence": 0.8, "probabilities": {"yes": 0.9, "no": 0.1}},
            "yes",
            0.8,
            {"yes": 0.9, "no": 0.1},
        ),
        (
            {
                "type": "score",
                "score": 0.25,
                "confidence": 0.5,
                "legend": {0: "unsupported", 1: "supported"},
                "probabilities": {0: 0.75, 1: 0.25},
            },
            0.25,
            0.5,
            {0: 0.75, 1: 0.25},
        ),
        ({"type": "noul", "noul": 0.0}, 0.0, None, {}),
    ],
)
def test_real_sdk_response_types_without_network(answer_data, value, confidence, probabilities):
    sdk = pytest.importorskip("typesafe_sdk")
    client = _FakeClient(_FakeAnswer())
    client.response = sdk.SystemOneResponse(
        model="jev-test",
        usage=sdk.Usage(input_tokens=1, output_tokens=None),
        answers={"verdict": answer_data},
    )
    evaluator = TypeSafeEvaluator("quality", question=object(), passed_when=lambda a: True, client=client)

    result = evaluator.evaluate(_trace())

    assert result.value == value
    assert result.confidence == confidence
    assert result.probabilities == probabilities
    assert result.model == "jev-test"
    assert result.output_tokens is None


def test_missing_api_key_raises_without_importing_typesafe_sdk(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
        TypeSafeEvaluator("groundedness", question=object(), passed_when=lambda a: True)


def test_explicit_api_key_is_accepted_without_env_var(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    TypeSafeEvaluator("groundedness", question=object(), passed_when=lambda a: True, api_key="k")


def test_missing_typesafe_sdk_raises_actionable_error(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    evaluator = TypeSafeEvaluator("groundedness", question=object(), passed_when=lambda a: True)

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "typesafe_sdk":
            raise ImportError("no module named typesafe_sdk")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    with pytest.raises(RuntimeError, match="typesafe"):
        evaluator.evaluate(_trace())
