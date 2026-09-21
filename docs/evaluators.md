# Jev evaluators

`TypeSafeEvaluator` asks TypeSafe's Jev model a question about a recorded agent run.
You supply the criteria and decide what counts as pass, fail or inconclusive.
Nodewatch supplies the captured evidence and returns a structured `EvalResult`.

Use this after a run to check qualities such as groundedness, completeness or
relevance. Ordinary tracking stays local; **calling `evaluate()` sends the selected
state to TypeSafe**. Evaluators run only when your code calls them.

- [Install and configure the API key](#install-and-configure)
- [Run the complete example](#run-the-complete-example)
- [Choose Choice, Score or Noul](#choose-a-question-type)
- [Control the evidence](#control-the-evidence)
- [Read the results](#read-the-results)
- [Replay saved traces](#replay-saved-traces)
- [API reference](#api-reference)
- [Test without an API call](#test-without-an-api-call)
- [Troubleshooting](#troubleshooting)

## Install and configure

Run from this repository's root. Installing the checkout ensures you get the
evaluator code described here:

```bash
python -m pip install -e ".[typesafe]"
```

The distribution name is `llm-nodewatch`; Python imports use `nodewatch`.
The optional extra installs `typesafe-sdk`. The core tracker does not need a
TypeSafe account or key.

### Configure the API key

1. Sign in to the [TypeSafe console](https://console.typesafe.ai/) and create an
   API key, as linked from the [TypeSafe SDK setup guide](https://docs.typesafe.ai/sdk/python).
2. Configure that key on the machine running the evaluator. Its variable is
   **`TYPESAFE_API_KEY`**. It is separate from `NODEWATCH_TOKEN`,
   `NODEWATCH_API_TOKEN` and your agent's model-provider keys.
3. Choose one of the following methods.

**Current terminal — Bash**

```bash
read -rsp "TypeSafe API key: " TYPESAFE_API_KEY
printf '\n'
export TYPESAFE_API_KEY
```

Paste the key at the prompt; it is not echoed or included in the command history.
Programs launched from this shell inherit it. A new terminal needs its own export.
Use `unset TYPESAFE_API_KEY` to remove it from the current shell.

**Local `.env` file**

```bash
python -m pip install python-dotenv
cp -n .env.example .env
chmod 600 .env
nano .env
```

Uncomment the Jev setting and paste your key:

```dotenv
TYPESAFE_API_KEY=your_actual_typesafe_key
```

Keep the real value in `.env`, which this repository ignores in Git. Leave
`.env.example` as a template. The included example loads the repository's `.env`
when `python-dotenv` is installed, without replacing exported environment variables.

For your own scripts, explicitly load the intended file before constructing the client:

```python
from dotenv import load_dotenv

load_dotenv(".env", override=False)  # path is relative to your working directory
```

For a deployed service, set `TYPESAFE_API_KEY` in that service's environment or
secret configuration. An export in your laptop terminal does not configure a
separate server or an already-running process.

### Verify configuration without displaying the key

If you used the terminal method:

```bash
python -c 'import os; print("TYPESAFE_API_KEY is set" if os.getenv("TYPESAFE_API_KEY") else "TYPESAFE_API_KEY is missing")'
```

If you used `.env`, run from the repository root:

```bash
python -c 'from dotenv import load_dotenv; load_dotenv(".env", override=False); import os; print("TYPESAFE_API_KEY is set" if os.getenv("TYPESAFE_API_KEY") else "TYPESAFE_API_KEY is missing")'
```

These checks confirm presence only. The example below makes authenticated
requests and will surface an invalid or revoked key as an API error.

## Run the complete example

[`examples/jev_evaluators.py`](../examples/jev_evaluators.py) is a complete script
using synthetic inventory data. It defines a `RunTrace`, three questions and
their pass policies, then prints JSON containing the criteria and results:

```bash
python examples/jev_evaluators.py
```

This makes **three real TypeSafe requests**, one per criterion, and uses the
SDK/service default model. To select a specific model, replace `MODEL_ID` with
a model ID available to your TypeSafe account:

```bash
python examples/jev_evaluators.py --model MODEL_ID
python examples/jev_evaluators.py > evaluations.json
```

The script does not run an agent or read a customer database. It uses one
synchronous `TypeSafeClient` for all three checks and closes it afterward.
`--help` describes the command without making requests.

Edit `CRITERIA` and the three policy functions in the example to change the
questions and thresholds. Increase `RUBRIC_VERSION` when their meaning changes.
The supplied thresholds demonstrate the API; tune them against your own labels.

## Choose a question type

| Type | Best for | Raw SDK answer | `EvalResult.value` |
|---|---|---|---|
| `Choice` | One of a named set, such as supported/contradicted/unknown | `.choice`, `.confidence`, `.probabilities` | Selected string |
| `Score` | Degree along an ordered rubric, such as completeness | `.score`, `.confidence`, `.probabilities` | Continuous number |
| `Noul` | Probability that a yes/no condition holds | `.noul` | Number from 0 to 1 |

**Choice:** include an outcome for insufficient evidence when appropriate.
Keep factual contradiction separate from a lack of evidence.

**Score:** criteria are ordered from lowest to highest. A three-level rubric uses
levels `0`, `1`, `2`; the returned score is probability-weighted and can be fractional.
For example, `1.8` is a score near the top level, not “80% confidence.”
In Python, Score probability keys are integer levels; JSON object keys become strings.

**Noul:** `0.9` means a high probability that the condition is true. It does not
mean “90% of the answer is correct.” Noul has no separate confidence or probability
distribution: Nodewatch returns `confidence=None` and `probabilities={}`.

The example keeps groundedness, completeness and relevance separate. This makes
it possible to distinguish a relevant but incomplete answer from an unsupported one.
Each evaluator currently sends one question per request; this adapter does not
batch the three criteria into one request.

### Define pass, fail and inconclusive

Your `passed_when` function receives the raw SDK answer and must return exactly:

| Return value | Meaning |
|---|---|
| `True` | The answer satisfies your policy |
| `False` | The answer fails your policy |
| `None` | The judgment is inconclusive; gather evidence or review it |

For Choice, the example uses:

```python
def grounding_policy(answer):
    if answer.choice == "insufficient_evidence" or answer.confidence < 0.8:
        return None
    return answer.choice == "supports"
```

For Noul, use its probability rather than `.confidence`:

```python
def relevance_policy(answer):
    if answer.noul >= 0.8:
        return True
    if answer.noul <= 0.2:
        return False
    return None
```

Check `result.passed is None` before treating a result as pass/fail.
`if not result.passed` combines failure and inconclusive, which is often unintended.
Confidence describes the judge's certainty; validate correctness against human labels.

## Control the evidence

The default `state_fn=trace_state` builds a new dictionary from the existing trace.
To inspect exactly what would be sent, without making a model request:

```python
import json
from examples.jev_evaluators import sample_trace
from nodewatch import trace_state

print(json.dumps(trace_state(sample_trace()), indent=2))
```

| State field | Content |
|---|---|
| `query` | The recorded user question |
| `final_response` | The recorded agent answer |
| `error` | The run error, if present |
| `tool_calls` | Node/tool names, success/error, input/output previews, original output length and truncation flag |

Metadata, conversation IDs and agent model/cost fields are excluded. The helper
does not fetch missing evidence or modify the trace. In particular:

- Tool inputs and outputs are captured previews, not guaranteed full documents.
- `output_size` is the original output length in characters.
- `output_truncated=True` means the recorded output is longer than the saved preview.
- `output_preview=None` means no output was captured, even when truncation is false.
- The original input length is not recorded, so input completeness is unknown.

The capture limits are `NODEWATCH_TOOL_INPUT_CHARS` and
`NODEWATCH_TOOL_OUTPUT_CHARS` (defaults: 2000 and 1000 characters). Set them
before importing the tracker when recording new runs. Increasing them cannot
restore missing text in an old trace.

A tool call or an evidence label alone does not establish groundedness. The
question must compare the answer with the evidence actually provided.

### Select or replace the state

Use `state_fn` to redact fields, choose relevant tools or provide an original
source. Its return value replaces the entire default state; write the question
against the fields it supplies.

For example, an application that already holds the approved source can use:

```python
source_text = "Inventory snapshot: 42 widgets are available in the North warehouse."


def evidence_state(trace):
    return {
        "query": trace.query,
        "final_response": trace.final_response,
        "source": source_text,
    }

# Pass state_fn=evidence_state to TypeSafeEvaluator and ask about the source field.
# For answer-only checks:
# state_fn=lambda trace: {"final_response": trace.final_response}
```

The evaluator passes the chosen state to the service as supplied. Select and
redact content before the call when your application needs that.

## Read the results

`EvalResult` is a dataclass. `dataclasses.asdict(result)` produces a dictionary
that can be written as JSON.

| Field | Meaning |
|---|---|
| `name` | Your criterion name |
| `passed` | `True`, `False` or `None` according to your policy |
| `details` | A readable value/confidence summary, not a generated explanation |
| `value` | Choice label, continuous Score or Noul probability |
| `confidence` | Choice/Score confidence; `None` for Noul |
| `probabilities` | Choice/Score distribution; empty for Noul |
| `run_id` | ID of the evaluated trace |
| `model` | Model reported by the judge service; `None` if unavailable |
| `duration_ms` | Judge request time, including any SDK retries |
| `input_tokens`, `output_tokens` | Judge usage reported by the service; `None` when unknown |

These describe the evaluator call and leave the agent's accounting unchanged.
Nodewatch does not estimate Jev prices or turn unreported usage into zero.
Results are returned to your code; they are not automatically saved to SQLite
or displayed in the dashboard.

## Replay saved traces

Evaluate a completed, stored trace to keep the agent's behavior fixed while
comparing judges or rubric versions. Run this from the repository root after
configuring your key:

```python
import json
from dataclasses import asdict
from typesafe_sdk import TypeSafeClient
from examples.jev_evaluators import CRITERIA, RUBRIC_VERSION, build_evaluators
from nodewatch import SQLiteStorage

with SQLiteStorage("runs.db") as storage:
    trace = storage.load("replace-with-an-exact-run-id")
if trace is None:
    raise ValueError("Run not found")

with TypeSafeClient(timeout=30.0) as client, open("evaluations.jsonl", "a", encoding="utf-8") as handle:
    evaluators = build_evaluators(client)
    for repetition in range(3):
        for evaluator, (_, question, _) in zip(evaluators, CRITERIA):
            result = evaluator.evaluate(trace)
            record = {
                **asdict(result),
                "rubric_version": RUBRIC_VERSION,
                "question": question.model_dump(mode="json"),
                "repetition": repetition,
            }
            handle.write(json.dumps(record) + "\n")
```

Replace the database path and run ID. `SQLiteStorage.load()` needs the exact ID;
the CLI's prefix resolution does not apply here. This example makes nine requests
and appends their results to JSONL. It does not rerun the agent.

Keep the trace, external evidence and rubric fixed across repetitions. Record
the served model and rubric version when comparing runs. Evaluate a small
human-labeled set and report these separately:

- **Agreement:** how often conclusive judgments match the human labels.
- **Coverage:** the fraction of judgments that were conclusive.
- **Repeatability:** how much scores or decisions vary on identical inputs.
- **Usage and latency:** the evaluator's reported tokens and measured request time.

Record service errors separately from agent failures. A consistently wrong judge
can have excellent repeatability.

## API reference

```text
TypeSafeEvaluator(
    name,
    question,
    *,
    passed_when,
    state_fn=None,
    client=None,
    model=None,
    api_key=None,
)
```

| Argument | Behavior |
|---|---|
| `name` | Required criterion name copied into the result |
| `question` | Required TypeSafe `Choice`, `Score` or `Noul` question |
| `passed_when` | Required callable returning `True`, `False` or `None` |
| `state_fn` | `RunTrace -> dict`; defaults to `trace_state` |
| `client` | Synchronous `TypeSafeClient` or a compatible test stub |
| `model` | Optional model ID forwarded to `system_one`; otherwise the SDK/client default applies |
| `api_key` | Explicit key used when creating an internal client; otherwise `TYPESAFE_API_KEY` is used |

If `client` is supplied, that client's credentials and configuration are used.
Otherwise a key must be configured when the evaluator is constructed, and the SDK
client is created lazily on the first call. Inject a client when you need to
configure timeout/retries or control cleanup. The example uses a `with` block
to close its shared client; Nodewatch does not close an injected client.

`evaluate(trace)` is synchronous and blocks its caller. It is not attached to
the chat stream, CLI, `BenchmarkRunner` or `ABExperiment`. Call it explicitly
after a run, or from an application worker that handles completed traces.

The `Evaluator` protocol also accepts your own implementation:
`name: str` and `evaluate(trace: RunTrace) -> EvalResult`.

## Test without an API call

Inject a stub client to verify your wiring and pass policy without a key or
network access. The extra must be installed for the `Noul` question below:

```python
from types import SimpleNamespace
from typesafe_sdk import Noul
from nodewatch import RunTrace, TypeSafeEvaluator


class StubClient:
    def system_one(self, **kwargs):
        return SimpleNamespace(
            answers={"verdict": SimpleNamespace(noul=0.95)},
            model="offline-test",
        )


evaluator = TypeSafeEvaluator(
    "relevance",
    Noul(instructions="Does final_response address query?"),
    passed_when=lambda answer: answer.noul >= 0.8,
    client=StubClient(),
)
result = evaluator.evaluate(RunTrace(query="How many?", final_response="42"))
assert result.passed is True
assert result.value == 0.95
assert result.confidence is None
```

This tests code behavior, not Jev's accuracy. The project's evaluator tests
likewise use mocked responses, including the installed SDK's answer types.

## Troubleshooting

| Symptom | Check |
|---|---|
| Cannot import `TypeSafeEvaluator` | Install this checkout with `python -m pip install -e ".[typesafe]"`; verify the interpreter with `python -c "import nodewatch; print(nodewatch.__file__)"` |
| Missing SDK error | Install the `typesafe` extra in the same Python environment |
| Missing key error | Use the presence check above; `.env` loading needs `python-dotenv`, and exported values take precedence |
| Authentication fails | Verify that the TypeSafe key is active and belongs to this account; restart the process/client after replacing it |
| Score/Noul policy raises `AttributeError` | Use the answer fields for the selected primitive; Noul has no `.confidence` |
| Policy raises `TypeError` | Return a Python `bool` or `None`, not a string, score or SDK answer object |
| Result is inconclusive | Inspect selected evidence, truncation flags, the returned value and confidence before changing thresholds |
| Timeout or another API error | The exception propagates; record it as evaluator failure, separate from an agent's pass/fail result |
| Nothing appears in the dashboard | Persist/display returned results in your application; this integration has no automatic evaluation UI or CLI command |

Further reading: TypeSafe's [Python SDK](https://docs.typesafe.ai/sdk/python),
[question types](https://docs.typesafe.ai/primitives),
[confidence guide](https://docs.typesafe.ai/confidence), and
[citation-checking example](https://docs.typesafe.ai/cookbooks/citation_check).
LangChain's [Jev evaluation experiment](https://www.langchain.com/blog/jev-agent-evals-langsmith)
inspired the replay approach. Its five weather cases demonstrate a method; test
accuracy and thresholds on your own domain.
