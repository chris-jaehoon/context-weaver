# ContextWeaver

A small, configurable, token-budgeted multi-agent harness for LLM applications. Route a task to specialist agents, retrieve role-specific evidence, and synthesize their reports without copying the entire repository into every prompt.

**Status:** v0.2.0 experimental serving-aware MVP. This is a standalone community project, not affiliated with any model provider. No live model results or production adoption are claimed.

## Quick start

Python 3.10+; the mock and provider adapters use only the standard library. From this repository:

```bash
python -m context_weaver.cli "Review architecture change impact and tests" \
  --config examples/agents.json --root examples/demo --benchmark
python -m unittest discover -s tests -v
```

Optional editable installation: `python -m pip install -e .` (requires setuptools 68+). The `context-weaver` command is then available.

## How it works

```mermaid
flowchart TD
  T[Task] --> R[Keyword router]
  R --> A[Architecture agent]
  R --> B[Review agent]
  F[Explicit local text root] --> S[Scoped lexical retrieval]
  S --> A
  S --> B
  C[Shared admission budget] --> A
  C --> B
  A --> O[Bounded report synthesis]
  B --> O
  C --> O
  O --> M[Answer and usage telemetry]
```

Agent calls are sequential by default; opt-in bounded parallel waves reserve aggregate input and output before dispatch. Each agent receives its own instruction, selected task and scoped context, not other agents' histories. Synthesis receives the task and reports, not the original repository. The router uses deterministic keyword matching and falls back to the first agent. Retrieval ranks 25-line text chunks by word overlap. Configure agents by editing `examples/agents.json` (role instruction, keywords, relative path prefixes, output reservation); use a trailing slash for directory scopes. Scopes constrain retrieval, not access control.

The budget admits each completion only when its counted input plus reserved output fits its allowance. An initial synthesis reservation and fair-share policy leave space for reports. Missing or over-budget agents and omitted reports are visible in JSON. Output is reserved rather than refunded to keep the accounting conservative. Provider-reported usage can differ from admission estimates: this is not a hard API billing cap or a model context-window guarantee. Choose a budget compatible with your model. Count requests are tracked separately from completion calls. Remote counting now uses local candidate packing followed by final provider validation and shrink/recheck; identical counts are memoized within a run. The byte proxy can underfill real token budgets.

## Providers

- `mock`: deterministic offline smoke test, no model or tokenization; the mock echoes the task and does not evaluate answer quality.
- `anthropic`: Messages API and count_tokens endpoint; set `ANTHROPIC_API_KEY`.
- `openai`: Chat Completions adapter; set `OPENAI_API_KEY`.
- `vllm`: OpenAI-compatible endpoint, default `http://localhost:8000/v1`; optional `VLLM_API_KEY`.

Pass an actual compatible model ID (not a display name). The OpenAI-compatible adapter defaults to a UTF-8 byte proxy for admission; opt into vLLM server chat-template counting with `--exact-tokenize`. Select `--output-parameter max_completion_tokens` for compatible OpenAI models when required. Actual usage is reported where available. Provider integration has not been live-tested. Claude subscription access does not itself include API credits.

```bash
# Set credentials via your shell or secret manager, never commit them.
python -m context_weaver.cli "Review architecture change impact and tests" \
  --config examples/agents.json --root examples/demo \
  --provider anthropic --model YOUR_MODEL_ID --allow-remote-context

python -m context_weaver.cli "Review architecture change impact and tests" \
  --config examples/agents.json --root examples/demo \
  --provider vllm --model YOUR_SERVED_MODEL_ID --allow-remote-context
```

## Serving-aware mode (v0.2)

```bash
python -m context_weaver.cli "Review architecture change impact and tests" \
  --config examples/agents.json --root examples/demo \
  --provider vllm --model YOUR_SERVED_MODEL_ID --allow-remote-context \
  --exact-tokenize --prefix-first --stream \
  --max-context 8192 --max-parallel 2 --max-inflight-tokens 12000
```

- **Token counting:** vLLM `/tokenize` renders the chat template for final admission. Anthropic uses its count API. Local byte estimates select candidates before final validation; actual count mismatches may cause underpacking or extra checks. Unsupported endpoints fail explicitly rather than silently switching units.
- **Prefix locality:** `--prefix-first` places selected evidence in canonical source order before the task. Only identical token prefixes can be reused; different roles, retrieval sets, templates, models or cache eviction can prevent a hit. For vLLM, enable server-side prefix caching and, where supported, `--enable-prompt-tokens-details` for per-request cache metrics. No cache is managed by this client. Prefix reuse reduces prefill work, not necessarily total billed or logical input tokens, or decode work.
- **Claude:** `--prompt-cache` marks the stable system instruction as an ephemeral cache breakpoint. Short instructions may fall below the model's cache minimum; this does not cache arbitrary evidence. Usage includes ordinary input, cache reads, and cache writes in total logical input. Cache writes may cost extra.
- **Concurrency:** `--max-parallel` bounds independent agent requests per wave. `--max-inflight-tokens` caps the sum of admitted input and reserved output in a wave, within one harness run. It is not global to the service and does not estimate physical KV blocks or account for other clients. Start small and tune against vLLM queue, cache usage, and preemption metrics.
- **Streaming:** `--stream` requests SSE and records time to first visible text and visible-text span per reported output token. These client-side proxies include transport and may differ from engine TTFT/TPOT, especially with reasoning tokens or buffered chunks. Workflow output throughput includes counting and orchestration. Missing usage is represented by null, not zero. Live provider integrations remain unverified.

### Counting overhead benchmark

```bash
PYTHONPATH=. python benchmarks/count_overhead.py
```

100 synthetic chunks and two agents: 203 per-candidate counter calls versus 4 final-admission counter calls (98.03% fewer), with identical 10,928 admitted input units and three completions. Both use the same simulated byte counter; this isolates the counting strategy, not real latency, cost, GPU throughput, or answer quality. See `examples/serving-benchmark.json`.

### References

- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
- [vLLM optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization/)
- [vLLM metrics](https://docs.vllm.ai/en/latest/design/metrics/)
- [Claude prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)

## Reproducible benchmark

The bundled fixture deliberately contains irrelevant archive text. `--benchmark` runs the same selected agents and total budget twice, comparing scoped retrieval with unscoped retrieval in file order (both bounded by admission). This compares context selection, not single-agent vs multi-agent performance.

| Metric | Scoped | Unscoped |
|---|---:|---:|
| Input admission units (mock UTF-8 byte proxy + message allowance) | 1,268 | 8,147 |
| Charged units (includes reserved output) | 2,292 | 9,171 |
| Completion calls | 3 | 3 |
| Count operations | 5 | 15 |

Measured on the bundled fixture: ~84.4% fewer estimated input units. These are **not model tokens**, API cost savings, or quality results. Latency on the mock is not representative. Live benchmarks should report actual input/output usage, count calls, end-to-end latency, task correctness and citation accuracy over representative tasks. `--benchmark` makes two runs and can incur extra live API cost. Raw example results are in `examples/benchmark.json`.

## Safety and limitations

The harness is read-only; it does not execute model-generated commands or modify files. Local ingestion skips hidden paths, symlinks, some sensitive-looking filenames, large files and unsupported file types. These are heuristic filters, not secret detection or a sandbox. Only use a deliberately curated root containing material you may share. Live requests explicitly require `--allow-remote-context`, including local endpoints; both selected context and prompts are sent to the chosen endpoint. JSON output may contain sensitive reports. Prompt injection remains possible despite boundary instructions; review results before acting. The system does not implement retries, vector retrieval, tool execution, or automatic provider/model selection. Streaming is consumed internally for telemetry, not emitted incrementally by the CLI. Parallel requests can already be in flight when unexpectedly high reported usage is detected; reservations are not a hard billing or VRAM cap.

## Roadmap and contributions

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and benchmark guidelines. Planned work: local model-specific tokenizers, exact-fit retrieval packing, adaptive scheduling with server metrics, per-tenant global admission, provider/model routing, and quality-aware evaluation against a single-agent baseline. These are not implemented features.

## License

[MIT](LICENSE).
