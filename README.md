<div align="center">

<img src="assets/logo.png" alt="CacheAlign Logo" width="320" />

# CacheAlign

<h3>Autonomous Prompt Cache Optimizer & Prefix Alignment Middleware for AI Agents</h3>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code Style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Status](https://img.shields.io/badge/Status-Pre--release%20%2F%20Source%20Install-orange.svg)](https://github.com/invarcore/cachealign)
[![Live CI Evaluation](https://github.com/invarcore/cachealign/actions/workflows/live-eval.yml/badge.svg)](https://github.com/invarcore/cachealign/actions/workflows/live-eval.yml)

**Stop busting your prompt cache.** A 1-line drop-in SDK wrapper and self-hosted Rust sidecar proxy that deterministically stabilizes AI agent prompt prefixes across Anthropic, OpenAI, and Google Gemini (*see simulation and live smoke caveats below*).

[Quickstart](#-quickstart-python-sdk) • [Benchmarks](#-empirical-benchmarks) • [Architecture](#-architecture) • [Framework Integrations](#-framework-integrations) • [Rust Sidecar](#-rust-sidecar-proxy)

</div>

---

## 💥 The Problem: The Prompt Cache-Busting Epidemic

Cloud LLM providers offer **75% to 90% discounts** (up to 95% on Sonnet 5.5 / Haiku 5.5) on prompt-cached prefix tokens:
- **Anthropic Claude**: 90% discount on cached reads on Claude Sonnet 4.6 (`$0.30/1M` cached vs `$3.00/1M` base input; `$3.75/1M` 5-min write); current Sonnet 5.5 bills `$2.00/1M` base input (`$0.10/1M` cached) and Haiku 5.5 bills `$0.10/1M` base input ($\le 100\text{K}$).
- **OpenAI GPT-4o**: 50% discount on cached input ($1.25/1M vs $2.50/1M).
- **Google Gemini**: 75% to 90% discount on cached context reads.

However, prompt caching strictly requires **exact byte-identical prefix matching from token 0**.

In real-world multi-turn agent loops (LangGraph, CrewAI, AutoGen, custom ReAct), prompt caches silently bust on every turn due to:
1. **Volatile Injections**: Placing `Current Time: {now}` or `Turn: {step}` near the top of system prompts changes character 15, invalidating 20,000+ cached tokens downstream.
2. **JSON Schema Non-Determinism**: Python dictionary serialization produces non-deterministic key orders across worker nodes, causing prefix hash mismatches.
3. **Provider-Specific Breakpoint Friction**: Anthropic requires explicit `cache_control: {"type": "ephemeral"}` blocks with 1,024-token minimums; Gemini requires managing `CachedContent` TTLs; OpenAI automatically caches prefixes $\ge 1,024$ tokens in 128-token increments (no synthetic padding).

**Illustration**: Without prefix alignment, single-character header mutations invalidate downstream KV cache blocks on every turn, multiplying uncached prefill spend.

---

## 💡 The Solution: CacheAlign

CacheAlign is a zero-latency optimization layer available in two form factors:
1. **In-Process Python SDK (Pre-release / Git Install)**: 1-line wrapper over Anthropic, OpenAI, or Gemini clients with in-memory execution and zero network hops.
2. **Self-Hosted Sidecar Proxy (`cachealign-proxy`)**: Compiled Rust binary for Kubernetes and polyglot microservice environments.

### Core Features
* **RFC 8785 Schema Canonicalization (JCS)**: Deterministically canonicalizes tool schema parameter keys lexicographically under RFC 8785 (JCS) and sorts tool definitions by name, eliminating non-deterministic dictionary serialization with cycle detection and anti-DoS depth limits.
* **Static/Dynamic Prompt Partitioning**: Detects volatile variables (timestamps, nonces, session counters) and automatically relocates them to the dynamic prompt tail within isolated `<cachealign_ephemeral_context>` XML blocks.
* **Provider-Native Multi-Breakpoint Injection**: Automatically inserts up to 3 Anthropic `cache_control` blocks (tools, system, history turn $N-2$) within Anthropic's 4-block limit; manages Google Gemini `CachedContent` TTLs.
* **Enterprise Security & Isolation**: Injects cryptographic salts (`tenant_id`) to prevent cross-tenant **CacheProbe** timing side-channel attacks; enforces **Fail-Open Policy** (`fail_open=True`) so an optimization bug can never crash a production agent.
* **Zero Synthetic Padding Guardrail**: Enforces strictly zero synthetic padding tokens on closed-tokenizer APIs, eliminating model prompt boundary distortion.
* **Multi-Provider Smoke Probes**: Automated daily smoke testing across Anthropic, OpenAI, AWS Bedrock, and NVIDIA NIM GPU endpoints (`observatory/run_daily_observatory.py`).
* **Real-Time FinOps Terminal Reporter**: Shows instant feedback on hit rate %, cached tokens, and actual dollars saved per turn.

---

## 📊 Empirical Benchmarks

Offline cost simulation: 10-turn enterprise ReAct agent loop (Claude Sonnet 4.6 pricing ratios; 3,500-char system instructions + 15 tool definitions tokenized via `estimate_tokens`):

| Turn | Baseline Cost | CacheAlign Cost | Cache Hit Rate | Dollars Saved |
| :---: | :---: | :---: | :---: | :---: |
| **Turn 1** | $0.0113 | $0.0132 (Cache Write) | 0.0% | $0.0000 |
| **Turn 2** | $0.0115 | $0.0056 | **94.7%** | **$0.0059** |
| **Turn 3** | $0.0116 | $0.0057 | **92.8%** | **$0.0059** |
| **Turn 4** | $0.0118 | $0.0059 | **91.0%** | **$0.0059** |
| **Turn 5** | $0.0119 | $0.0060 | **89.3%** | **$0.0059** |
| **Turn 6** | $0.0121 | $0.0061 | **87.6%** | **$0.0059** |
| **Turn 7** | $0.0122 | $0.0063 | **86.0%** | **$0.0059** |
| **Turn 8** | $0.0124 | $0.0064 | **84.4%** | **$0.0059** |
| **Turn 9** | $0.0125 | $0.0066 | **82.9%** | **$0.0059** |
| **Turn 10** | $0.0126 | $0.0067 | **81.5%** | **$0.0059** |
| **TOTAL** | **$0.1199** | **$0.0685** | **71.3% (Overall)** | **$0.0514 (42.9% Saved)** |

*Run the offline simulation locally: `python benchmarks/eval_react_loop.py`*

### Salted 3-Arm Live Trace (NVIDIA NIM / `nvidia/nemotron-3-ultra-550b-a55b`)

On `nvidia/nemotron-3-ultra-550b-a55b` (`benchmarks/results/3arm_benchmark_results.json`, 3 turns per arm with salted per-arm prefixes using `uv run python benchmarks/run_3arm_benchmark.py --backend live --workload all --turns 3`): on `data_agent`, Raw (`0 / 17,472` cached) and Naive (`0 / 17,469` cached) measured **`0.0%` CTR**, whereas CacheAlign Direct (`8,768 / 17,535` cached across 3 turns: Turn 1 cold write `0` + Turns 2–3 warm reads) and CacheAlign LiteLLM (`8,768 / 17,541` cached) triggered NIM prefix caching; smaller `rotating_rag` (`~7.3K` input tokens across 3 turns) and `coding_loop` (`~8.6K` input tokens across 3 turns) remained at `0` cached tokens below NIM's ~4K-token prefix threshold. *(An earlier un-salted 2-turn smoke trace in `observatory/cache_probe_history.jsonl` from `2026-11-15T10:16:05Z` showed `4,384` cached tokens on `cold_seed` due to prior prefix collisions and is excluded as a cold-to-warm baseline.)*

### Offline Trace-Driven KV-Cache Simulation Matrix (N=30 Deterministic Replay Iterations)

Evaluated via `uv run python benchmarks/run_multirun_benchmark.py --iterations 30 --workload all --provider all` ([multirun_benchmark_summary.json](benchmarks/results/multirun_benchmark_summary.json)). Token counts, Cached Token Ratio (CTR), and modeled cost savings are **deterministic** across replay iterations (zero variance, `std = 0`, no confidence interval); simulated TTFT uses synthetic uniform latency draws ($N=30$ runs, $\nu=29, t_{0.025, 29} = 2.045$):

| Provider Model | Workload | Arm | Cached Token Ratio (CTR) | Modeled Cost Savings vs Raw | Modeled Write Surcharge | p50 TTFT (Synthetic Simulation) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Anthropic (sim)** | Enterprise Data Agent | Arm 1 (Raw) | 0.0% (deterministic) | — | — | 373.5 ± 3.4 ms |
| | | Arm 2 (Naive) | 0.0% (deterministic) | — | +19.3% | 400.5 ± 5.9 ms |
| | | **Arm 3a (Direct)** | **86.4% (deterministic)** | **59.7% (deterministic)** | — | **50.3 ± 1.0 ms** |
| | | **Arm 3b (LiteLLM)** | **86.6% (deterministic)** | **60.1% (deterministic)** | — | **50.0 ± 1.2 ms** |
| **OpenAI (sim)** | Enterprise Data Agent | Arm 1 (Raw) | 0.0% (deterministic) | — | — | 374.8 ± 3.9 ms |
| | | Arm 2 (Naive) | 0.0% (deterministic) | — | — | 398.9 ± 3.9 ms |
| | | **Arm 3a (Direct)** | **86.7% (deterministic)** | **34.5% (deterministic)** | — | **49.7 ± 0.9 ms** |
| | | **Arm 3b (LiteLLM)** | **86.6% (deterministic)** | **35.8% (deterministic)** | — | **49.3 ± 1.1 ms** |
| **vLLM (sim)** | Enterprise Data Agent | Arm 1 (Raw) | 0.0% (deterministic) | — | — | 379.9 ± 4.0 ms |
| | | Arm 2 (Naive) | 0.0% (deterministic) | — | — | 398.1 ± 4.5 ms |
| | | **Arm 3a (Direct)** | **86.4% (deterministic)** | **59.5% (deterministic)** | — | **50.1 ± 1.0 ms** |
| | | **Arm 3b (LiteLLM)** | **86.6% (deterministic)** | **60.0% (deterministic)** | — | **49.4 ± 0.9 ms** |

> **Measurement Methodology & Latency Physics (Synthetic / Non-Live):**
> This table reflects an **offline trace-replay simulation** ($N=30$ iterations) using `HardenedKVCacheSimulator` (`execution_mode: deterministic_simulation`). CTR and modeled cost ratios are deterministic across trace iterations (zero variance; no confidence interval applies). Simulated p50 TTFT ($\sim 50\text{ ms}$) is a synthetic uniform draw modeling cached block lookup vs $\sim 375\text{ ms}$ prefill, **not** live API calls over the network. Live multi-run provider validation across current models remains open and is required before claiming live cost savings.
> 
> **Task Success & Model Behavior Guardrail:** Tool declaration canonicalization alters the sequence in which tool definitions are presented to the model. While syntactic tool execution schemas remain identical under RFC 8785, token ordering can influence tool choice in edge cases. Live multi-turn task success benchmarking across complex agentic workflows has not yet been executed and remains an active requirement before claiming cost reduction without output divergence.

### Live Multi-Run Benchmark (NVIDIA NIM, `nvidia/nemotron-3-ultra-550b-a55b`, 2026-11-26)

Executed `2026-11-26T15:28:43Z` against `nvidia/nemotron-3-ultra-550b-a55b` (`N = 30` independent 2-turn iterations per arm, `240` logged turns, salted per-iteration prefixes) via:

```bash
uv run python benchmarks/run_multirun_benchmark.py --backend live --live-provider nvidia_nim --workload data_agent --iterations 30 --turns 2
```

Raw logs: [multirun_live_logs.jsonl](benchmarks/results/multirun_live_logs.jsonl) | Summary: [multirun_live_summary.json](benchmarks/results/multirun_live_summary.json).

Because NIM matched the identical `4,384`-token aligned Turn-2 prefix deterministically on `30 / 30` iterations (`std = 0` cached tokens; random per-iteration prefix salt varied input length `5,846–5,849` Direct / `5,848–5,851` LiteLLM, yielding Turn-2 CTR `74.95–74.99%` / mean `74.97%`), no wide error bar on cached token count applies; hosted network-routed TTFT (`4,095.5–59,317.7 ms`) carries wide WAN queuing variance across all arms:

| Arm | Turn 1 CTR (Cold Seed) | Turn 2 CTR (Warm Turn) | 2-Turn Cumulative CTR | Turn 2 Cached / Input Tokens | Live Hosted p50 TTFT [Mean ± 95% Student's $t$ CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 (`raw_baseline`)** | `0.0%` (deterministic) | `0.0%` (deterministic) | `0.0%` (deterministic) | `0 / 5,825–5,828` | `10,807.6 ± 1,661.9 ms` (`5,024.7–27,625.5 ms`) |
| **Arm 2 (`naive_provider`)** | `0.0%` (deterministic) | `0.0%` (deterministic) | `0.0%` (deterministic) | `0 / 5,824–5,827` | `13,290.1 ± 2,149.4 ms` (`6,721.1–32,785.1 ms`) |
| **Arm 3a (`cachealign_direct`)** | `0.0%` (`0 / 5,812–5,815`) | **`74.97%` mean** (`4,384` constant) | **`37.59%` mean** (`37.59–37.61%`) | **`4,384 / 5,846–5,849`** | `11,945.6 ± 2,682.2 ms` (`5,714.5–36,611.5 ms`) |
| **Arm 3b (`cachealign_litellm`)** | `0.0%` (`0 / 5,814–5,817`) | **`74.94%` mean** (`4,384` constant) | **`37.58%` mean** (`37.57–37.59%`) | **`4,384 / 5,848–5,851`** | `13,428.5 ± 4,122.2 ms` (`4,095.5–59,317.7 ms`) |

*Live Scope & Latency Caveat:* On a 2-turn probe where Turn 1 seeds the cache (`0.0%` cached) and Turn 2 hits the aligned prefix (`4,384 / ~5,848 = ~75.0%` Turn-2 CTR), 2-turn cumulative CTR is structurally bounded near half of the Turn-2 rate (`~37.6%`). Hosted WAN TTFT confidence intervals overlap across all 4 arms and reflect public-endpoint scheduling jitter rather than measured end-to-end latency savings. `rotating_rag` and `coding_loop` workloads remain below NIM's ~4K-token caching threshold, and multi-provider `N=30` runs across Anthropic/OpenAI/Gemini/OpenRouter remain pending API credits. Resume-safe execution with periodic checkpoints (`--resume --checkpoint-every 5`) is supported in `benchmarks/run_multirun_benchmark.py`.

---

## 🚀 Quickstart (Python SDK)

### 1. Installation

> **Note:** PyPI publication is pre-release / source install only. Install directly from Git:

```bash
# Source install via pip
pip install "git+https://github.com/invarcore/cachealign.git"

# Or with uv
uv add "git+https://github.com/invarcore/cachealign.git"

# Or with optional provider extras
pip install "cachealign[anthropic,openai,gemini] @ git+https://github.com/invarcore/cachealign.git"
```

### 2. Anthropic Claude (1-Line Wrap)
```python
import anthropic
from cachealign import wrap

# Wrap any Anthropic client (Sync or Async)
client = wrap(anthropic.Anthropic())

# Works with standard messages.create:
response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    system="You are an enterprise research assistant.\nCurrent Time: 2026-10-03 10:00:00",
    tools=[{"name": "search_db", "description": "...", "input_schema": {...}}],
    messages=[{"role": "user", "content": "Analyze Q3 revenue."}],
)

# Works with streaming context managers:
with client.messages.stream(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

### 3. OpenAI GPT-4o
```python
import openai
from cachealign import wrap

client = wrap(openai.OpenAI())

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a coding assistant.\nSession-ID: sess_9481"},
        {"role": "user", "content": "Refactor this function."},
    ],
    tools=[...],
)
```

### 4. Google Gemini (google-genai SDK)
```python
from google import genai
from cachealign import wrap

client = wrap(genai.Client())

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain quantum computing.",
    config={
        "system_instruction": "You are a physics professor.\nCurrent Time: 2026-10-03",
        "tools": [...],
    },
)
```

---

## 🔌 Framework Integrations

### LangChain & LangGraph
```python
from cachealign.integrations import CacheAlignCallbackHandler

# Attach to any RunnableConfig or LangGraph invocation:
handler = CacheAlignCallbackHandler()
response = agent.invoke(
    {"messages": [("user", "Analyze customer churn")]},
    config={"callbacks": [handler]},
)
```

### LiteLLM Proxy
In your LiteLLM `config.yaml`:
```yaml
litellm_settings:
  callbacks: ["cachealign.integrations.litellm.CacheAlignLiteLLMHandler"]
```

---

## 🦀 Rust Sidecar Proxy

For polyglot stacks (Node.js, Go, Java, Python) or Kubernetes deployments:

### Run via Docker
```bash
docker run -p 8080:8080 \
  -e UPSTREAM_ANTHROPIC="https://api.anthropic.com" \
  -e UPSTREAM_OPENAI="https://api.openai.com" \
  ghcr.io/invarcore/cachealign-proxy:latest
```

### Route Agent Traffic via Localhost
```python
import anthropic

# Simply point your SDK's base_url to localhost:8080
client = anthropic.Anthropic(base_url="http://localhost:8080")
response = client.messages.create(...)
```

### CLI Proxy Wrapper (`cachealign exec`)
Export `HTTPS_PROXY`, `HTTP_PROXY`, `NODE_USE_ENV_PROXY=1`, and `NODE_EXTRA_CA_CERTS` automatically for Node.js and terminal agent CLIs:
```bash
cachealign exec --proxy-url http://127.0.0.1:8080 -- copilot
```
> Forward-proxy `HTTP CONNECT` TLS tunneling and `cachealign-proxy ca init` in the Rust sidecar are tracked in [Issue #1](https://github.com/invarcore/cachealign/issues/1).

---

---

## 🧪 Hermetic Verification with Docker Compose

Validate CacheAlign's end-to-end prompt caching, TTFT latency reductions, and fail-open guarantees hermetically without external API keys or GPU runtimes:

```bash
docker compose -f docker-compose.test.yml up --build --abort-on-container-exit --exit-code-from smoke-test
```

This spins up:
1. `mock-cache-server`: Lightweight local KV-cache simulation server emulating real Anthropic & OpenAI prefix caching with latency simulation.
2. `smoke-test`: Isolated client container running multi-turn ReAct loops across the bridge network to verify deterministic cached token alignment (`1,000` cached tokens in the local mock simulation).

## ❓ Frequently Asked Questions (FinOps Physics)

### Why can't I just sort my tools with `sorted()` in Python?
Sorting the top-level tool list with `sorted(tools, key=lambda x: x['name'])` is necessary but insufficient to guarantee provider KV-cache hits:
1. **Nested Schema Dictionaries**: Enterprise tools feature deeply nested JSON schemas (`input_schema.properties.<param>.properties`). Python dictionaries preserve insertion order; any variation in dynamic dictionary construction or framework serialization across turns breaks byte-level identity. CacheAlign performs recursive object key canonicalization.
2. **RFC 8785 Canonical Encoding**: CacheAlign applies RFC 8785 (JSON Canonicalization Scheme) to serialize tool definitions into byte-identical UTF-8 wire representations while preserving semantic array ordering (Section 3.2.3).
3. **Cross-Provider Schema Mapping**: Normalizes tool schema representations across Anthropic (`name`, `input_schema`), OpenAI (`type: "function"`, `function: {name, parameters}`), and Gemini (`function_declarations`).

### What is "Volatile Tail Migration" and why does token position matter?
Provider KV caches (such as Anthropic prompt caching, OpenAI automatic caching, vLLM hash-based Automatic Prefix Caching over PagedAttention blocks, and SGLang RadixAttention radix trees) evaluate token sequences sequentially starting from index 0. If a runtime framework injects dynamic context (e.g. `Current Time: 2026-11-26 11:53:00`, transient user IDs, or ephemeral request headers) at token index 0, the KV-cache engine treats the entire downstream prompt as a cache miss ($0\%$ CTR). 

CacheAlign partitions the request:
- **Aligned Prefix ($[0:m]$)**: Static system instructions and canonical tool schemas are locked at the beginning of the context window.
- **Ephemeral Tail ($[m:]$)**: Volatile timestamps and transient session context are migrated to the prompt tail enclosed in `<cachealign_ephemeral_context>`.

This stabilizes prefix matching on subsequent turns so cached tokens hit the warm-read tier rather than paying cold prefill rates (in the offline simulation matrix above, saving $\sim 59\%$–$60\%$ vs raw uncached Anthropic prompts).

### What is the "Cache Invalidation Surcharge"?
On Anthropic Claude, setting `cache_control: {"type": "ephemeral"}` incurs an explicit **1.25× cache write surcharge** on first write (\$3.75/Mtok vs \$3.00/Mtok base input on Claude Sonnet 4.6). 

If an application's prompt prefix changes on every turn due to unaligned tools or volatile timestamps, the inference engine creates a new cache entry on *every turn* without ever reading from cache. Instead of saving money, the application pays the 1.25× write fee on every request—resulting in a modeled **+19.3% net cost penalty** over uncached prompts in our offline simulation. CacheAlign preserves prefix stability so turns 2–10 hit the $0.10\times$ cache read tier (\$0.30/Mtok on Sonnet 4.6).

### Can I deploy CacheAlign without modifying client application code?
Yes. CacheAlign supports passive infrastructure deployment:
- **LiteLLM Gateway Proxy**: Add `"cachealign.integrations.litellm.CacheAlignLiteLLMHandler"` to your LiteLLM `config.yaml` `callbacks`. Every upstream agent request routed through the proxy is stabilized automatically.
- **Docker Sidecar Proxy**: Run `ghcr.io/invarcore/cachealign-proxy:latest` on localhost:8080 for polyglot runtimes (Node.js, Go, Rust, Java).
- **LangChain / LangGraph**: Attach `CacheAlignCallbackHandler()` to any `RunnableConfig`.

---

## 🔒 Security & STRIDE Threat Model

CacheAlign incorporates built-in enterprise defense-in-depth:
- **Fail-Open Policy**: Optimization errors log a diagnostic warning and fallback cleanly without crashing.
- **Tenant Salt Isolation (`tenant_id`)**: Injects deterministic cryptographic salts to prevent cross-tenant **CacheProbe** timing side-channel attacks.
- **Schema Recursion Guard**: Caps dictionary nesting at depth 20 with cycle detection to prevent schema recursion bombs.
- **Safe Delimiters**: Volatile context is encapsulated within `<cachealign_ephemeral_context>` with closing tag escaping.

---

---

## 🏛️ Invarcore Verification Fabric

This engine is part of the **[Invarcore](https://invarcore.com)** enterprise verification fabric. Invarcore develops mathematical invariants, cryptographic policy contracts, and execution runtimes for autonomous AI systems.

* **Official Website & Architecture**: [https://invarcore.com](https://invarcore.com)
* **Technical Whitepapers & Invariant Specs**: [https://invarcore.com/#whitepapers](https://invarcore.com/#whitepapers)
* **GitHub Organization**: [https://github.com/invarcore](https://github.com/invarcore)
* **Security & Vulnerability Disclosure**: [security@invarcore.com](mailto:security@invarcore.com)

## 📄 License

MIT © [Vinay Kumar Ksheera Sagar](https://github.com/sagarv48)