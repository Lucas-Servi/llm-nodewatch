from nodewatch.models import LLMCall, NodeSpan, RunTrace
from nodewatch.reporter import trace_to_json, trace_to_markdown


def test_unknown_model_is_reported_as_missing_cost(monkeypatch):
    monkeypatch.setattr("nodewatch.models.PRICING_PER_MTOK", {"known": (1, 2)})
    trace = RunTrace(
        node_spans=[
            NodeSpan(
                node_name="researcher",
                llm_calls=[
                    LLMCall(node_name="researcher", model="unpriced", provider="test", input_tokens=1000),
                    LLMCall(node_name="researcher", model="known", provider="test", input_tokens=1000),
                ],
            )
        ]
    )
    payload = trace_to_json(trace)
    assert payload["total_cost_usd"] == 0.001
    assert payload["cost_estimate_complete"] is False
    assert payload["unpriced_models"] == ["unpriced"]
    assert "Cost estimate incomplete" in trace_to_markdown(trace)
