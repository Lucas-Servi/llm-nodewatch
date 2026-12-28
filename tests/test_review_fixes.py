"""Regression tests: failed saves, remote mode, LangGraph control flow and model identification."""

import sqlite3
import uuid
from datetime import datetime, timezone
from typing import TypedDict

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

import nodewatch.client as client_module
from nodewatch import GraphTracker, LLMCall, NodeSpan, RemoteClient, RunTrace, SQLiteStorage
from nodewatch.models import prices_for_model
from nodewatch.stats import _short_model
from nodewatch.tracker import _detect_provider


def _trace(run_id="abcdef123456", **kwargs):
    call = LLMCall("n", "claude-opus-4-8", "anthropic", input_tokens=10, cache_creation_tokens=100_000)
    return RunTrace(run_id=run_id, graph_name="g", node_spans=[NodeSpan("n", llm_calls=[call])], **kwargs)


# ── Storage ──────────────────────────────────────────────────────────────────


def test_failed_save_keeps_the_old_run_and_releases_the_lock(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(path)
    storage.save(_trace())

    broken = _trace(final_response=object())  # SQLite cannot bind this
    with pytest.raises(sqlite3.Error):
        storage.save(broken)

    assert len(storage.load("abcdef123456").node_spans) == 1
    other = sqlite3.connect(path, timeout=0.1)
    other.execute("DELETE FROM runs WHERE run_id = 'nope'")  # raises "database is locked" if held
    other.close()
    storage.close()


def test_metadata_json_cannot_represent_is_stored_as_text(tmp_path):
    storage = SQLiteStorage(tmp_path / "runs.db")
    storage.save(_trace(metadata={"when": datetime(2026, 1, 2, tzinfo=timezone.utc)}))
    assert storage.load("abcdef123456").metadata["when"].startswith("2026-01-02")
    storage.close()


# ── Remote mode, against the real API ────────────────────────────────────────


@pytest.fixture
def remote(tmp_path, monkeypatch):
    monkeypatch.setenv("NODEWATCH_DB", str(tmp_path / "runs.db"))
    monkeypatch.setenv("NODEWATCH_API_TOKEN", "test-token")
    monkeypatch.setenv("NODEWATCH_TOKEN", "test-token")
    from nodewatch.api import _create_standalone_app

    storage = SQLiteStorage(tmp_path / "runs.db")
    storage.save(_trace(final_response="the answer"))
    storage.close()

    http = TestClient(_create_standalone_app())

    def post(url, timeout=None, **kwargs):
        return http.post("/", **kwargs)

    monkeypatch.setattr(client_module.requests, "post", post)
    return RemoteClient("http://testserver/nodewatch")


def test_remote_client_authenticates_against_the_builtin_token(remote):
    assert [t.run_id for t in remote.list_runs()] == ["abcdef123456"]


def test_remote_trace_keeps_cost_tokens_and_answer(remote):
    original, loaded = _trace(), remote.load("abcdef123456")
    assert loaded.total_tokens == original.total_tokens
    assert loaded.total_cost_usd == pytest.approx(original.total_cost_usd)
    assert loaded.final_response == "the answer"


def test_remote_unknown_run_is_not_an_exception(remote):
    from nodewatch.cli import _resolve_trace

    assert remote.load("nope") is None
    assert remote.delete("nope") is False
    assert _resolve_trace(remote, "abcd").run_id == "abcdef123456"


# ── Tracker ──────────────────────────────────────────────────────────────────


class State(TypedDict, total=False):
    q: str
    out: str


def _graph(node, checkpointer=None):
    graph = StateGraph(State)
    graph.add_node("worker", node)
    graph.add_edge(START, "worker")
    graph.add_edge("worker", END)
    return graph.compile(checkpointer=checkpointer)


def test_interrupt_is_not_recorded_as_an_error():
    tracker = GraphTracker("g")
    graph = _graph(lambda state: {"out": interrupt("approve?")}, InMemorySaver())
    graph.invoke({"q": "x"}, config={**tracker.config, "configurable": {"thread_id": "1"}})
    assert tracker.finalize().error is None


def test_failed_node_is_named_and_timed():
    import time

    def boom(state):
        time.sleep(0.01)
        raise ValueError("bad input")

    tracker = GraphTracker("g")
    with pytest.raises(ValueError):
        _graph(boom).invoke({"q": "x"}, config=tracker.config)
    trace = tracker.finalize()
    assert trace.error == "[worker] ValueError: bad input"
    assert trace.node_spans[0].duration_ms > 0


def test_model_is_read_from_response_metadata_model_name():
    tracker, run_id = GraphTracker("g"), uuid.uuid4()
    message = AIMessage("hi", response_metadata={"model_name": "claude-opus-4-8"})
    tracker.on_llm_start({}, ["x"], run_id=run_id, metadata={"langgraph_node": "n"})
    tracker.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id)
    assert tracker.finalize().node_spans[0].llm_calls[0].model == "claude-opus-4-8"


# ── Model ids and prices ─────────────────────────────────────────────────────


@pytest.mark.parametrize("prefix", ["global.", "apac.", ""])
def test_bedrock_ids_without_a_us_or_eu_prefix(prefix):
    assert _detect_provider(f"{prefix}anthropic.claude-opus-5-6") == "bedrock"


@pytest.mark.parametrize(
    "model,short",
    [
        ("us.anthropic.claude-opus-4-8-v1:0", "opus-4-8"),
        ("claude-fable-5-2", "fable-5-2"),
        ("claude-sonnet-5", "sonnet-5"),
        ("claude-opus-4-20250514", "opus-4"),
        ("claude-haiku-4-5-20251001", "haiku-4-5"),
        ("gpt-5.5", "gpt-5.5"),
    ],
)
def test_short_model(model, short):
    assert _short_model(model) == short


@pytest.mark.parametrize(
    "model,prices",
    [
        ("claude-opus-5-6", (4.0, 20.0, 0.2, 5.0)),
        ("claude-opus-5", (5.0, 25.0, 0.5, 6.25)),
        ("claude-fable-5-2", (8.0, 40.0, 0.2, 10.0)),
        ("claude-opus-4-20250514", (15.0, 75.0, 1.5, 18.75)),
        ("gpt-4o-mini", (0.15, 0.6, 0.075, 0.15)),
        ("grok-4.7", (2.0, 6.0, 0.5, 2.0)),
        ("gemini-2.5-flash-lite", (0.1, 0.4, 0.01, 0.1)),
        ("MiniMax-M4-Highspeed", (1.6, 6.2, 0.1, 1.6)),
    ],
)
def test_specific_rows_win_over_their_family(model, prices):
    assert prices_for_model(model) == prices
