# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] — 2026-12-28

First release on PyPI.

### Added
- **`nodewatch.evaluators`** — a generic LLM-judge evaluator interface (`Evaluator`,
  `EvalResult`) and `TypeSafeEvaluator`, a judge backed by the optional TypeSafe/Jev API
  (`pip install 'llm-nodewatch[typesafe]'`, requires `TYPESAFE_API_KEY`). This is not a return
  of the domain-specific evaluators removed in 0.2.0: it ships no built-in criteria — the
  caller supplies its own `Choice`/`Score`/`Noul` question and pass/fail policy. See
  [docs/evaluators.md](docs/evaluators.md).
- Evaluators receive the query, answer and stored tool evidence with output truncation
  flags by default; `state_fn` selects or replaces that context. Results retain typed
  values, probabilities, confidence, run ID and separate judge timing/token usage.
  Pass policies can return `None` for inconclusive judgments. The evaluator guide
  includes replaying saved traces and checking agreement with human labels.
- Jev documentation includes API-key setup, all three question types, a complete
  synthetic example, a constructor reference, replay instructions and troubleshooting.

### Fixed
- Detect tool-error payloads wrapped in LangChain messages and MCP text blocks.
- Report missing model prices in run JSON, API summaries and Markdown cost estimates.
- A failed `SQLiteStorage.save` rolls back. It used to delete the run's existing node, LLM and
  tool rows and leave the database write-locked. Metadata that JSON can't represent (datetimes,
  UUIDs) is now stored as text instead of failing the save.
- Remote mode sends the token as an `Authorization: Bearer` header, so it works against a server
  with `NODEWATCH_API_TOKEN` set. Run-id prefixes also resolve remotely instead of raising on 404.
- Run JSON includes `cache_creation_tokens` and `final_response`. Without them, remote runs
  under-reported cost and showed no answer.
- LangGraph interrupts and parent commands are no longer recorded as run errors. Failed nodes keep
  their duration, and the error names the node that raised it.
- Models reported only as `response_metadata["model_name"]` are now identified and priced, and
  Bedrock ids with `global.`, `apac.` or no routing prefix are attributed to Bedrock.
- Documentation: the quick start writes to the database the CLI reads, and `list-runs` examples use `--limit`.

### Changed
- Pricing table: adds Gemini 4 and Flash-Lite, Grok 4.3–4.7, DeepSeek Flash and V4 Pro, MiniMax M3
  and M4, and gpt-oss on Groq; updates Mistral Large and Small. Newer Grok 4.x models were being
  priced as the original Grok 4. Stored runs are re-priced, since costs are computed on read.
- Pricing table refreshed to 2026-12-28: adds Claude 5.x, GPT-5.6/6.x, GPT-4.1/4o and Gemini 3.x,
  and corrects GPT-5.x, o3 and o4-mini. Costs are computed on read, so stored runs are re-priced.

## [0.2.0] — 2026-09-03

First public release, on GitHub only.

### Fixed
- **Cache-token accounting.** The tracker read cache usage from LangChain's `usage_metadata`
  using raw Anthropic key names (`cache_read_input_tokens` / `cache_creation_input_tokens`),
  which LangChain does not emit there — it nests them under `input_token_details`
  (`cache_read` / `cache_creation`). As a result every cache column was recorded as `0`,
  `cache_hit_rate` was always 0%, and because `usage_metadata.input_tokens` is *inclusive* of
  cache while cost/stats assume it is *exclusive*, cost was over-estimated for cache-heavy runs.
  Token extraction is now normalized through `_usage_from_metadata` / `_usage_from_raw`, so
  cache reads/creation are captured and billed at their discounted rates.
- **Pricing lookup could bill a model at an unrelated model's rates.** The lookup took the
  first key that matched as either a prefix *or* an unanchored substring, iterating in
  JSON-file order — so a short key such as `o3` matched any id containing those two
  characters, and `gpt-5` could win over `gpt-5.5`. Correctness depended on line order in a
  file users are explicitly invited to replace via `NODEWATCH_PRICING`. Lookup is now
  longest-match, exposed as `models.prices_for_model()`.
- **Tool-call success is now derived from the output payload.** `ToolCall.success` was
  effectively a constant `True`: it was set to `False` only in `on_tool_error`, which never
  fires for tools that return an error *payload* instead of raising (the norm for MCP- and
  HTTP-backed tools). Recognizers are anchored, so legitimate content containing the word
  "error" is not misread as a failure.
  ⚠️ This shifts historical metrics: rows captured before this change all read as successful,
  so tool-success rates step down at the upgrade boundary. The old 100% was the bug.
- **Content-filter detection on Bedrock.** `ChatBedrockConverse` exposes the stop reason only
  at `response_metadata["stopReason"]`, never in `generation_info`, so filtered calls were
  recorded with an empty `stop_reason` and were invisible.
- Warmup-run failures in `BenchmarkRunner` are logged instead of silently swallowed.

### Added
- **A/B benchmarking**: `nodewatch ab-compare`, `ab-init` and `ab-run`, plus the
  `ABExperiment` runner. Cohorts are identified by the model that *actually served* each run
  (derived from `llm_calls.model`, not `graph_name`, which multi-model setups share), only
  matched node paths are compared, and runs are resumable.
- **MCP server** (`nodewatch mcp`) — 13 tools for querying traces and driving A/B sessions
  from an AI assistant. Requires `mcp>=2,<3`.
- **Dashboard**: sortable Runs and Conversations tables (click a header, or `s`/`S`), and a
  Logs tab backed by `NODEWATCH_LOG_PATH`.
- Run-id arguments accept a **unique prefix**; a conversation id passed by mistake is
  recognised and answered with that conversation's run ids.
- Optional Bearer auth for the HTTP API via `NODEWATCH_API_TOKEN`, and a `get_logs` method.
- `nodewatch pricing show` to inspect the price table actually in effect.
- Coverage for the async callback wrappers (`aon_*`), which LangChain uses for `ainvoke` —
  the documented primary code path, previously untested.

### Changed
- `LLMCall.total_tokens` and `NodeSpan.total_input_tokens` now include cache read/creation
  tokens as input volume, keeping `total_input + total_output == total_tokens` coherent.
- Documentation split out of the README into [`docs/`](docs/README.md).

### Removed
- `nodewatch.config` (an unused TOML config loader) and `nodewatch.evaluators` (unused, and
  domain-specific to the codebase this was extracted from). Neither was exported or imported
  anywhere.

## [0.1.0] — 2026-06-09

- Initial internal release: LangGraph callback-based per-node token/cost/latency tracing,
  SQLite storage, Typer CLI, optional FastAPI HTTP API, and chart-ready data endpoints.
  Never published to PyPI.

[Unreleased]: https://github.com/Lucas-Servi/llm-nodewatch/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/Lucas-Servi/llm-nodewatch/releases/tag/v0.3.0
[0.2.0]: https://github.com/Lucas-Servi/llm-nodewatch/commit/76ee228
[0.1.0]: https://github.com/Lucas-Servi/llm-nodewatch/releases/tag/v0.1.0
