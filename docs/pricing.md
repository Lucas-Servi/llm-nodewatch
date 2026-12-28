# Pricing Configuration

Default pricing ships inside the package at `nodewatch/data/pricing.json` and covers
Anthropic, OpenAI, Google (Gemini), Mistral, DeepSeek, Llama-on-Groq, Cohere, xAI (Grok),
and MiniMax. Prices are **approximate public list prices** (per million tokens) and will drift
over time — treat them as estimates and override them whenever exact accounting matters.

Each entry maps a model id fragment to `[input, output]` or `[input, output, cache_read, cache_creation]`:

```json
{
  "claude-opus-4-8": [5.0, 25.0, 0.5, 6.25],
  "gemini-2.5-pro": [1.25, 10.0],
  "gpt-5.4": [2.5, 15.0, 0.25, 2.5]
}
```

The longest key contained in the lowercased model ID wins (e.g., `"claude-opus-4-6"`
matches `us.anthropic.claude-opus-4-6-v1`). If cache prices are omitted, defaults are
`cache_read = input * 0.1`, `cache_creation = input * 1.25`.

Only standard-tier rates are modelled. Long-context surcharges (Claude Haiku 5.5 above 100K prompt
tokens, GPT-5.4 and later above 272K, Gemini 3.1 Pro and Grok 4.x above 200K,
MiniMax M3 above 512K), 1-hour cache writes, batch
discounts and fast modes are not, so those calls are mis-estimated. DeepSeek is priced
at its peak rate; off-peak calls cost half. Costs are computed when a run
is read, so changing the table also re-prices runs already stored.

A model with no matching entry is reported at **$0** and logs a one-time warning — add it to a
custom pricing file rather than trusting the zero. Inspect what's currently loaded with:

```bash
nodewatch pricing show
```

To use a custom pricing file (takes precedence over the bundled default):

```bash
export NODEWATCH_PRICING=/path/to/my-pricing.json
```

