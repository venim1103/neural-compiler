# Neural Compiler (`neural-compiler`)

**LLM-as-Compiler and Native CPU Execution Bridge for Tool-Integrated Reasoning and Weight-Compiled Neural Systems.**

## Overview

`neural-compiler` investigates how a language model can compile algorithmic intent within its own weights and execute the resulting programs with minimal latency and high reliability.

Based on empirical benchmarking on `Qwen/Qwen3.5-4B` and a two-round mathematical and systems audit of weight-compiled virtual machines (see [**`WHITEPAPER.md`**](./WHITEPAPER.md) and [`docs/review/`](./docs/review/)), this project follows a two-part architecture:

1. **The LLM as the Intent-to-Program Compiler:** Rather than running a software compiler inside neural weights (`Qwenx86`'s in-weights `qcc` requires 169,293 machine trace tokens and 71.2 s to compile and run `6 * 7`), the model directly emits compact executable programs:
   - **Default Tier (Python):** Idiomatic Python with a curated standard library (`math`, `itertools`, `fractions`, arbitrary-precision integers). Achieves **1.00× token cost** (530 tokens across our 12-task benchmark) and **10/12 zero-shot accuracy** on `Qwen3.5-4B`.
   - **Compute Tier (Freestanding / C99, planned fast path):** Reference `tcc` (**1.6 ms** compile) and `clang --target=wasm32 -O2` (**45.8 ms** compile) measurements motivate this tier. Reference C/Wasm execution was **7–32× faster** than CPython on loop-intensive tasks, with **8–10/12 zero-shot C accuracy**. These are not end-to-end hardened-jail timings.
   - **Research Track (Middle-Level IRs):** (R1) A compact, statically typed surface DSL with host intrinsics lowered to native/Wasm via Cranelift, compared against (R2) grammar/validator-constrained `LLM-WAT` emission.
2. **The Host Execution Bridge as the Program-to-Silicon Compiler (target architecture):** The P0 prototype now monitors Qwen3.5's native tool delimiters and prefills chat-template-derived response turns into the **same live KV + Gated DeltaNet recurrent cache**. The planned production bridge adds `seccomp`/cgroup containment and serving integration. Historical E3 results used markdown fences, not the new native path.

## Implementation Status

The project is at **P0**, not production-ready. [The Python bridge foundation](./src/neural_compiler/bridge/execution.py) now provides fresh per-request namespaces, wall-clock supervision, process-group kill/reap, resource limits, separate stdout/stderr, and a 64 KiB program/output budget. It fails explicitly if bubblewrap is unavailable; it never falls back to host execution.

The experimental C/assembly executors compile **inside** the jail; Wasm and x86 emulation run in separate jailed processes. [Optional seccomp filters](./src/neural_compiler/bridge/seccomp.py) can apply an explicit caller-supplied syscall allowlist through bubblewrap, failing closed if setup fails. [Optional delegated cgroup requests][cgroup-requests] configure memory/swap, PID and optional aggregate CPU-bandwidth limits before starting bubblewrap; callers must supply an already delegated cgroup-v2 subtree with the required controllers enabled. Setup/cleanup failures are explicit; the bridge never enables controllers or changes host delegation. **Production syscall/import policies, real controller qualification, and serving-engine integration remain unfinished. Do not expose these executors to untrusted workloads.**

[cgroup-requests]: ./src/neural_compiler/bridge/cgroups.py

[Native protocol framing](./src/neural_compiler/bridge/protocol.py) supports one `run(code)` call at a time, rejects incomplete/malformed calls, and escapes control delimiters in structured results. Calls are capped at 4,096 body tokens; response turns are capped at 2,048 tokens with a visible `truncated` flag when output is shortened. [Live sessions](./src/neural_compiler/bridge/session.py) preserve pending sampled tokens exactly once. Multi-call, EOS, and token-budget continuation are checked against full-prefill logits on a tiny CPU hybrid Qwen model; this is not a new 4B accuracy/latency result.

[The offline evaluation harness](./src/neural_compiler/eval/harness.py) supplies explicit
task/checker contracts, matched no-tool/Python-tool/current-best paths, shared budgets and
failure-inclusive timing. It does not load models or accept datasets; statistical held-out
evaluation remains a separate gate.

[Live sessions](./src/neural_compiler/bridge/session.py) also support bounded, process-local
CPU checkpoints and independent exact-boundary resubmission. Unsupported caches and stale
model state are rejected. This is an offline correctness prerequisite, not a production
prefix-cache integration or measured serving speedup.

The 12 fixed tasks and 6 forced-tool examples are preliminary evidence, not proof of autonomous tool use, generalization, or production latency. See [the implementation audit and next gates](./docs/review/PROJECT_DIRECTION.md#implementation-audit-2026-11-12).

## Key Empirical Findings (`Qwen3.5-4B`)

| Metric / Experiment | Measured Result | Architectural Implication |
| :--- | :--- | :--- |
| **Token Efficiency (E1, 12 tasks)** | Python: **530 tokens** (`1.00x`) vs. C: **1,673** (`3.16x`), raw x86-64 bytes: **1,288** (`2.43x`), Wasm binary: **2,246** (`4.24x`), WAT text: **6,281** (`11.85x`) | Token cost is governed by abstraction level and standard-library intrinsics (`math.comb`, `pow`, bignum), not binary vs. text encoding. |
| **Bridge Latency (historical E2 prototype medians)** | Warm jailed Python: **0.07 ms**; `wasmtime` compile: **0.64–0.75 ms**; `wasmtime` run: **54 µs**; `tcc -run`: **1.7 ms** | Warm/in-process microbenchmarks motivate a bridge; they exclude the new per-request isolation costs and do not establish hardened p95 latency. |
| **Zero-Shot Emission Accuracy (E3)** | Python: **10/12**; C: **10/12** (`gcc`) / **8/12** (strict C99 + ASan/UBSan); WAT, x86-64 asm, raw x86-64 hex: **0/12** | Base 4B models reliably emit high-level code but fail on register allocation, stack typing, and relative offsets in raw IR/assembly without SFT/RL and constrained decoding. |
| **Return-Path Prefill Cost (E3b, 4k ctx)** | Live KV + GDN cache prefill (16–64 tokens): **99–123 ms** ($\approx 1.5\text{–}2$ decode steps) vs. full re-prefill: **1,489–1,514 ms** | Preserving the live hybrid KV + Gated DeltaNet state (or using hybrid prefix caching) is the primary latency lever, saving $>1.3$ s per tool call at 4k context. |

## Repository Structure

- [**`src/neural_compiler/bridge/`**](./src/neural_compiler/bridge/) — Supervised execution, native protocol framing, live-cache sessions, and standalone experimental runtime harness.
- [**`WHITEPAPER.md`**](./WHITEPAPER.md) — Revised technical whitepaper covering (1) the LLM-as-compiler + native CPU bridge architecture, empirical benchmarks (E1–E3b), security model, and SFT/RL training recipe, and (2) the mathematically corrected analytical reference for weight-compiled neural virtual machines (`Loom`, `Qwenputer`, `Qwenx86`, `Percepta`).
- [**`docs/review/PROJECT_DIRECTION.md`**](./docs/review/PROJECT_DIRECTION.md) — Architecture decision record, literature synthesis, and phased roadmap (`P0`–`P5`) with quantitative go/no-go gates.
- [**`docs/review/WHITEPAPER_REVIEW.md`**](./docs/review/WHITEPAPER_REVIEW.md) & [**`WHITEPAPER_REVIEW_ROUND2.md`**](./docs/review/WHITEPAPER_REVIEW_ROUND2.md) — Two-round technical and numerical audit of the initial NeuroVM draft, backed by [`docs/review/verify_whitepaper.py`](./docs/review/verify_whitepaper.py).
- [**`docs/review/experiments/`**](./docs/review/experiments/) — Reproducible benchmark suite (`exp_tokens.py`, `exp_bridge.py`, `exp_loop.py`, `exp_prefill.py`, `sandbox.py`, `tasks.py`) and recorded JSON results.
- [**`.devcontainer/`**](./.devcontainer/README.md) — Multi-profile Ubuntu 24.04 development container (CPU, CUDA/Docker, CUDA/Podman-WSL) with hash-locked dependencies and the compile-and-execute toolchain (`clang`, `lld`, `tcc`, `wabt`, `bubblewrap`, `wasmtime`, `unicorn`, and `flash-linear-attention` on CUDA).

## Quick Start

Inside the prepared devcontainer, install the local package without changing its locked dependencies,
then verify the environment, unit tests, and compile-and-execute toolchain:

```bash
python -m pip install --no-deps --no-build-isolation -e .
python .devcontainer/smoke.py --tests --toolchain
python docs/review/verify_whitepaper.py
```

Execute a local Python program through the P0 bridge (Linux with working bubblewrap namespaces):

```bash
neural-compiler --run-python path/to/program.py
```

This prints JSON with `status`, `stdout`, `stderr`, and `returncode`; the CLI exits nonzero for failed execution.
CLI program files, including `--check-imports` inputs, must be UTF-8 and at most
64 KiB before newline normalization; oversized files are rejected after a bounded read.
On the audit host, 30 calls to the already-loaded Python API measured **23.92 ms p50 / 25.38 ms p95**,
including fresh jail/interpreter startup. This excludes CLI/model startup and is not a production SLO.

### Standalone research runtimes

The existing [jailed Wasm and x86-emulation APIs][jailed-runtime-apis] are also
available through mutually exclusive CLI actions in the prepared devcontainer:

```bash
neural-compiler --timeout 3 --run-wat path/to/program.wat
neural-compiler --timeout 3 --run-hex path/to/program.hex
```

For tighter work limits, add `--wat-fuel COUNT` with `--run-wat`, or
`--hex-max-insns COUNT` with `--run-hex`. Counts must be positive integers
representable by the runtime counter; invalid counts and mismatched actions
fail before reading the program file. Exhaustion is reported as `timeout`,
independently of the wall-clock deadline. Omitting these options preserves the
API defaults.

WAT must export `solve` with no arguments and one `i64` result. Hex input is an
x86-64 function that returns with `ret`, with the signed 64-bit result in `RAX`.
Both actions use the same bounded UTF-8 file reader, JSON result format and
nonzero failure exit as `--run-python`. They preserve the API's default work caps
(20 billion Wasmtime fuel units or 200 million Unicorn instructions) in addition
to the supplied wall-clock timeout. Wasmtime/Unicorn must already be installed;
neither action installs dependencies or falls back to execution outside the jail.
Missing or unloadable runtime imports report `sandbox_error`, not a guest-program
failure that can be repaired by changing the submitted code.
These remain experimental tiers, not production containment or the default
model-emission path.

[jailed-runtime-apis]: ./src/neural_compiler/bridge/native.py

### Offline evaluation evidence

Save existing result rows from the [matched evaluation harness][offline-harness]
using the [versioned evidence API][evidence-records]:

```python
from pathlib import Path

from neural_compiler.eval import dump_case_results

Path(".runs").mkdir(exist_ok=True)
with open(".runs/case_results.json", "w", encoding="utf-8") as destination:
    dump_case_results(results, destination)
```

Replay the failure-inclusive matched report without loading a model or executing
saved answers:

```bash
neural-compiler --eval-report .runs/case_results.json
```

The command prints strict JSON, requires all three paths for every case, and
rejects invalid schemas or mismatched paired observations rather than dropping
records. A successful exit means report generation succeeded, not that an
accuracy threshold or dataset-acceptance gate passed. Missing legacy provenance
remains unknown. Evidence streams are caller-owned, not authenticated or atomic
file transactions; no dataset or model study is accepted by saving a file.
Summary statistics, including fixed-seed bootstrap intervals, do not depend on
the order of case records.

For reusable exact task specifications, the same stream API provides
`dump_tasks(tasks, destination)` and `load_tasks(source)`. The separate schema-v1
task document supports only the built-in integer, rational and integer-sequence
checkers, never serialized Python callables. References use canonical decimal
strings and preserve arbitrary precision without changing interpreter digit
limits. Duplicate task IDs and unknown checker kinds fail explicitly. Task and
result files can contain reference answers or private text; keep them in ignored
`.runs/` storage rather than git. Loading specifications is not dataset acceptance.

For offline cohort preparation, `inspect_task_overlap(development, evaluation)`
reports exact declared ID/family overlaps and evaluation IDs reusing development
prompt text, even if the answer format changed. It never invokes checkers or
selects/accepts a split. Duplicate IDs within a cohort fail; empty cohorts retain
explicit zero counts rather than a pass decision. These exact-text/label checks
do not detect semantic aliases or establish absence of pretraining exposure.

Optionally recheck recorded final-answer outcomes against those specifications:

```bash
neural-compiler --eval-report .runs/case_results.json --eval-tasks .runs/tasks.json
```

This rejects mismatched task IDs, families, observed task text or final-answer
classifications. It never rewrites timeout, protocol, budget or isolation failures
as correct answers. The added `reference_validation` counts distinguish checked
answers/text from nonfinal failures and unknown text observations. This verifies
agreement with the supplied references, not their authenticity, dataset quality,
full model prompts, matched hardware or production qualification.

Add `--eval-development-tasks .runs/development_tasks.json` alongside
`--eval-tasks` with either report action to include the informational
`task_overlap` inventory. Overlaps are reported, not automatically rejected as a
benchmark policy; successful replay still does not accept a split. Invalid
development specifications fail before any report is printed.

Serving-comparison rows have corresponding `dump_serving_results(results, stream)`
and `load_serving_results(stream)` APIs. These preserve nested case evidence,
token/logit-prefix boundaries, cache counters and detached dense CPU logits.
Float16, bfloat16, float32 and float64 logit values use raw hexadecimal bytes with
explicit dtype, shape and native byte order, retaining masks, NaNs and signed
zero as observations without nonstandard JSON numbers or pickle. Readers reject
other byte orders or inconsistent metadata before tensor reconstruction.
These are offline observations, not live-cache checkpoints, model weights,
training graphs, a production serving integration or measured speedups.

Replay a saved serving report with:

```bash
neural-compiler --serving-report .runs/serving_results.json
```

Add `--eval-tasks .runs/tasks.json` for the same optional reference checks.
Incomplete mode coverage, duplicate pairs and mismatched observations fail
explicitly. A single recorded mode is supported but has no paired mode deltas.
By default, report replay validates the encoded logit fields but aggregates
observations without reconstructing the CPU logits. For numerical checks, use
`neural-compiler --serving-report .runs/serving.json --check-serving-logits`
(optionally with `--eval-tasks`). Checks run before any report is printed;
successful output adds `logit_validation` counts and tolerances. Invalid
observations fail without a partial report. This flag requires `--serving-report`.

For an explicit [recorded-logit check][serving-observations],
`validate_serving_logits(results)` requires full-reprefill reference observations
plus another mode, identical token histories and measured logit boundaries.
The logit prefix can exclude at most one pending sampled token.
When the prompt length was recorded, the history must account for the prompt,
generated and injected tokens, and the logit prefix must include the full prompt.
It checks exact live/prefix agreement when both are present and uses float64
arithmetic for full-reprefill agreement at the existing CPU fixture tolerances
(`atol=1e-6`, `rtol=1e-5`).
Matching negative-infinity masks are allowed; NaNs, positive-infinity maxima and
all-masked logits fail. Returned counts identify which comparisons ran. This is
agreement of supplied CPU values, not task accuracy, authenticated execution,
GPU/kernel qualification or a production cache guarantee.

[offline-harness]: ./src/neural_compiler/eval/harness.py
[evidence-records]: ./src/neural_compiler/eval/records.py
[serving-observations]: ./src/neural_compiler/eval/serving.py

Reproduce the representation, bridge latency, and live-cache prefill benchmarks (see [`docs/review/PROJECT_DIRECTION.md`](./docs/review/PROJECT_DIRECTION.md#appendix--reproducing-the-experiments)):

```bash
cd docs/review/experiments
python exp_tokens.py    # E1: Token cost across 9 representations
python exp_bridge.py    # E2: Trusted-reference host compilation and execution microbenchmarks
python exp_loop.py      # E3: Qwen3.5-4B zero-shot & in-decode-loop bridge (CUDA)
python exp_loop.py --native  # Native Part C only; writes separate exp_native_results.json
python exp_prefill.py   # E3b: Live KV+GDN cache resume vs. full re-prefill (CUDA)
```

The native experiment allows up to five serial calls, including error-repair turns, and records
execution status, result-token/prefill costs, prompt prefill, and end-to-end inference time.
Malformed calls and exhausted call budgets are explicit failures. Model loading happens only
when the script is run; importing it or requesting `--help` does not load/download weights.

### GPU / Colab / Kaggle P2–P4 End-to-End Pipeline

Once a local `Qwen/Qwen3.5-4B` checkpoint is cached (or with `--allow-download` on an authorized GPU host), you can run the full cohort-export, matched baseline, SFT cold-start, online GRPO (`--gradient-checkpointing` + zero-copy LoRA KL), and R1 DSL evaluation pipeline using either [`notebooks/colab_qwen35_runner.ipynb`][colab-nb] (Google Drive `.runs/` persistence, optional `MAX_WALL_HOURS = 0.0`), [`notebooks/kaggle_qwen35_runner.ipynb`][kaggle-nb] (cross-commit `RESUME_FROM_INPUT_DIR` resume, `MAX_WALL_HOURS = 11.5` default for Kaggle's 12-hour **Save & Run All** limit), or directly via the reproducible runner script:

```bash
# Inspect all commands first without running inference or downloads
bash scripts/run_qwen35_pipeline.sh --dry-run

# On a fresh Google Colab / Linux GPU host (opt-in toolchain setup + HF download)
bash scripts/run_qwen35_pipeline.sh \
  --setup-colab \
  --allow-download \
  --model Qwen/Qwen3.5-4B \
  --dtype bfloat16 \
  --device-map cuda \
  --run-dir .runs/qwen35_4b

# Resume with a clean wall-clock stop guard (e.g. 11.5h under a 12h Kaggle limit)
bash scripts/run_qwen35_pipeline.sh \
  --allow-download \
  --resume \
  --max-wall-hours 11.5 \
  --stages grpo,eval,dsl_eval,summary \
  --run-dir .runs/qwen35_4b
```

**Long-run wall-clock guard (`--max-wall-hours`) and GRPO resume sentinel:**

- **Clean wall-clock stop (`--max-wall-hours HOURS`):** Supported by both `scripts/run_qwen35_pipeline.sh` and `neural-compiler --train-online-grpo`. The pipeline honors optional `NEURAL_COMPILER_PIPELINE_START_EPOCH` (exported from `NOTEBOOK_START_EPOCH` in both runner notebooks so setup/download time counts against the budget), stops cleanly before any uncompleted heavy stage or after a completed GRPO iteration once the budget is reached, records `logs/wall_clock_stop.json` and `stopped_wall_limit` entries in `logs/stage_timings.json`, still runs offline `summary`, and exits with code `0`. When triggered (or once notebook elapsed time reaches `MAX_WALL_HOURS`), both runner notebooks skip Cell 6 (`scripts/benchmark_serving.py`) and proceed directly to Cell 7 (`push_results_to_github`, tagged `[wall-stop]`), keeping Kaggle **Save & Run All** versions succeeded instead of timing out at 12 hours (`MAX_WALL_HOURS = 11.5` by default in `kaggle_qwen35_runner.ipynb`; `MAX_WALL_HOURS = 0.0` disabled by default in `colab_qwen35_runner.ipynb`).
- **GRPO completion sentinel (`grpo_lora.safetensors.state.json`):** `run_online_grpo()` unlinks any stale `<output>.state.json` before iteration 1 and atomically updates `<output>.state.json` (`completed`, `completed_iterations`, `target_iterations`, `stopped_early`, `stop_reason`) after every completed iteration's checkpoint save. Under `--resume`, Stage 5 skips only when `grpo_lora.safetensors.state.json` reports `completed: true` with `completed_iterations >= --grpo-iterations` (or a legacy pre-sentinel `logs/train_online_grpo.json` confirms full completion); partial wall-stopped or crashed adapters are logged and Stage 5 re-runs cleanly from the SFT/init anchor rather than being silently skipped.

Each stage invokes the underlying `neural-compiler` CLI directly and writes schema-v1 artifacts and JSON logs under `.runs/qwen35_4b/`:

```bash
mkdir -p .runs

# 1. Export disjoint development and held-out task cohorts (schema v1)
neural-compiler --export-tasks .runs/dev_tasks.json --families core --per-family 20 --seed 0
neural-compiler --export-tasks .runs/eval_tasks.json --families held_out --per-family 20 --seed 1 \
  --check-overlap .runs/dev_tasks.json

# 2. Baseline matched evaluation (no_tool vs python_tool vs current_best C/tcc)
neural-compiler --run-eval .runs/eval_tasks.json \
  --model Qwen/Qwen3.5-4B --dtype bfloat16 --device-map cuda \
  --current-best-lang c --compiler tcc \
  --output .runs/baseline_cases.json

# 3. Collect verified SFT trajectories on the dev cohort
neural-compiler --collect-trajectories .runs/dev_tasks.json \
  --model Qwen/Qwen3.5-4B --dtype bfloat16 --device-map cuda \
  --num-rollouts 4 --temperature 0.7 --top-p 0.95 --seed 42 \
  --sft-only --require-tool-call --output .runs/sft_trajectories.jsonl

# 4. Masked LoRA SFT cold start (fp32 LoRA over bf16 base + gradient checkpointing)
neural-compiler --train-sft .runs/sft_trajectories.jsonl \
  --model Qwen/Qwen3.5-4B --dtype bfloat16 --device-map cuda \
  --gradient-checkpointing --epochs 2 --batch-size 4 --grad-accum-steps 4 --lr 1e-4 \
  --output .runs/sft_lora.safetensors

# 5. Iterative online GRPO (zero-copy LoRA reference KL + gradient checkpointing)
neural-compiler --train-online-grpo .runs/dev_tasks.json \
  --model Qwen/Qwen3.5-4B --dtype bfloat16 --device-map cuda \
  --lora .runs/sft_lora.safetensors --gradient-checkpointing \
  --iterations 5 --tasks-per-iter 8 --num-rollouts 4 \
  --temperature 0.7 --top-p 0.95 --kl-beta 0.02 --lr 2e-5 \
  --rollout-log .runs/grpo_rollouts.jsonl --output .runs/grpo_lora.safetensors

# 6. Evaluate trained adapter + R1 Typed Surface DSL head-to-head
neural-compiler --run-eval .runs/eval_tasks.json \
  --model Qwen/Qwen3.5-4B --dtype bfloat16 --device-map cuda \
  --lora .runs/grpo_lora.safetensors --current-best-lang c --compiler tcc \
  --output .runs/grpo_cases.json
neural-compiler --run-eval .runs/eval_tasks.json \
  --model Qwen/Qwen3.5-4B --dtype bfloat16 --device-map cuda \
  --lora .runs/grpo_lora.safetensors --current-best-lang dsl --constrain-tool-syntax \
  --output .runs/dsl_eval_cases.json
```

### Multi-Tier Token & Jailed Latency Benchmark

Compare `python`, `c_tcc`, `c_gcc`, `wat`, and `dsl` (R1 Typed Surface DSL) token counts and real jailed execution latency across the 7 integer-valued (`i64`) synthetic task families:

```bash
# Deterministic offline token-count comparison (no execution or downloads)
python scripts/benchmark_tiers.py --tokens-only --per-family 3 --seed 0

# Full jailed execution benchmark (bwrap + gcc/tcc + Wasmtime) with JSON export
python scripts/benchmark_tiers.py --reps 5 --warmup 1 --output .runs/tier_benchmark.json

# Optional: use a locally cached Qwen3.5 tokenizer for exact BPE token counts
python scripts/benchmark_tiers.py --tokenizer Qwen/Qwen3.5-4B --tokens-only
```

### GPU Serving Continuation Comparison (`live_pause_resume` vs `prefix_cached_resubmission` vs `full_reprefill_resubmission`)

Compare all three P0 serving strategies on `Qwen/Qwen3.5-4B` under identical tasks, prompts, checkers, and token/wall-clock budgets, saving strict schema-v1 `serving_cases` evidence replayable with `--serving-report`:

```bash
# Preview resolved configuration offline without loading a model
python scripts/benchmark_serving.py --dry-run

# Run on a GPU host / Colab (use --allow-download if Qwen3.5-4B is not cached yet)
python scripts/benchmark_serving.py \
  --model Qwen/Qwen3.5-4B --dtype bfloat16 --device-map cuda \
  --families held_out --per-family 2 --seed 1 \
  --tasks-out .runs/serving_tasks.json \
  --output .runs/serving_cases.json \
  --summary-out .runs/serving_summary.json

# Replay the saved schema-v1 serving evidence offline via the CLI
neural-compiler --serving-report .runs/serving_cases.json \
  --eval-tasks .runs/serving_tasks.json

# Optional: compare PyTorch modes side-by-side against a running P5 llama-server
python scripts/benchmark_serving.py \
  --model Qwen/Qwen3.5-4B --dtype bfloat16 --device-map cuda \
  --families held_out --per-family 2 --seed 1 \
  --llama-server-url http://127.0.0.1:8081 \
  --llama-server-grammar auto \
  --tasks-out .runs/serving_tasks.json \
  --output .runs/serving_cases.json \
  --llama-cases-out .runs/llama_serving_cases.json \
  --summary-out .runs/serving_summary.json

# Or benchmark llama-server standalone (tokenizer-only, no PyTorch weights loaded)
python scripts/benchmark_serving.py \
  --model Qwen/Qwen3.5-4B \
  --families held_out --per-family 2 --seed 1 \
  --llama-server-url http://127.0.0.1:8081 \
  --llama-server-grammar auto \
  --llama-server-only \
  --llama-cases-out .runs/llama_serving_cases.json \
  --summary-out .runs/llama_serving_summary.json
```

When `--llama-server-url` is passed to `scripts/benchmark_serving.py`, `--llama-server-grammar` accepts `auto`, `tool_call`, or a validated `.gbnf` file path (`dsl` is rejected because serving benchmarks run the `python_tool` path), `--llama-cases-out` saves schema-v1 `CaseResult` rows for the `llama-server` leg, and `--llama-server-only` skips PyTorch model loading (`--output`, `--check-logits`, `--omit-logits`, `--lora`, and `--no-merge-lora` cannot be combined with `--llama-server-only`). Both table and JSON reports include `timings.prompt_ms` / `cache_n` telemetry (`llama_server.timings`) and, in side-by-side runs, matched `llama_server_vs_<mode>` latency, speedup, accuracy, and exact token-history agreement deltas (`llama_server.paired_vs_pytorch`).

### P5 `llama-server` Serving & GBNF Export Workflow

For `llama.cpp` serving integration, [`bridge/llama_server.py`][llama-server-module], [`ir/gbnf.py`][gbnf-module], [`scripts/merge_lora_for_gguf.py`][merge-lora-script], and [`scripts/benchmark_serving.py`][benchmark-serving-script] provide an offline LoRA-to-HF merge helper for GGUF conversion, an OpenAI-compatible client/session adapter (`repeat_penalty=1.0`, `min_p=0.0`, `cache_prompt=True`, `id_slot=0`, and `timings.prompt_ms` / `cache_n` telemetry), offline-validated GBNF grammar export, and side-by-side or standalone serving benchmarks.

**1. Merge a trained LoRA adapter for GGUF conversion (`scripts/merge_lora_for_gguf.py`):**

Because `--llama-server-url` serves a standalone GGUF model (PyTorch-only flags like `--lora` are rejected), fold any trained `neural_compiler` safetensors LoRA adapter into a standard HuggingFace checkpoint first. The helper is offline-by-default (`local_files_only=True`, `trust_remote_code=False`, CPU `device_map=None`) and refuses to write into a non-empty `--output-dir` unless `--overwrite` is passed:

```bash
# Dry run: validate LoRA safetensors header, output path, and handoff commands without loading weights
python scripts/merge_lora_for_gguf.py \
  --model Qwen/Qwen3.5-4B \
  --lora .runs/qwen35_4b/grpo_lora.safetensors \
  --output-dir .runs/qwen35_4b_merged \
  --dry-run

# Merge, verify pre- vs. post-merge logit parity, and write standalone HF checkpoint + merge_manifest.json
python scripts/merge_lora_for_gguf.py \
  --model Qwen/Qwen3.5-4B \
  --lora .runs/qwen35_4b/grpo_lora.safetensors \
  --output-dir .runs/qwen35_4b_merged \
  --dtype bfloat16 \
  --verify
```

`--verify` compares pre- vs. post-merge logits on `--verify-prompt` (default `"Compute 6 * 7."`) and records `max_abs_logit_diff` and `mean_abs_logit_diff` in `.runs/qwen35_4b_merged/merge_manifest.json` alongside the exact `handoff.convert_command` and port-`8081` `handoff.llama_server_command` (configurable via `--gguf-outtype`, `--gguf-outfile`, `--convert-script`, and `--llama-server-port`):

```bash
# Convert the merged HuggingFace directory to GGUF using llama.cpp
python3 convert_hf_to_gguf.py .runs/qwen35_4b_merged \
  --outfile .runs/qwen35_4b_merged.gguf \
  --outtype bf16
```

**2. Launch `llama-server` on port `8081`:**

Bind loopback port `8081` rather than `8080` so Google Colab runs do not collide with Colab's internal proxy (the client, `build_llama_server_command`, and `merge_lora_for_gguf.py` handoff all fail closed on loopback port `8080` under Colab unless explicitly overridden):

```bash
llama-server \
  --model .runs/qwen35_4b_merged.gguf \
  --host 127.0.0.1 \
  --port 8081 \
  --ctx-size 8192 \
  --n-gpu-layers -1 \
  --parallel 1
```

**3. Export and validate GBNF grammars (`--export-gbnf`):**

```bash
# Standalone R1 typed surface DSL grammar (writes GBNF to stdout)
neural-compiler --export-gbnf dsl

# Multi-tier Qwen <tool_call> grammar with router_plan prefix + DSL code constraint
neural-compiler --export-gbnf tool_call \
  --languages python,c,dsl \
  --constrain-dsl-grammar \
  --prompt-mode router_plan \
  --output .runs/router.gbnf
```

For `tool_call` exports, optional `--force-language` restricts emission to a single declared language. Passing `--output FILE` writes the validated grammar atomically and prints a JSON summary (`kind`, `output`, `rules`, `bytes`).

**4. Evaluate against `llama-server` (`--llama-server-url`):**

`--run-eval` with `--llama-server-url` loads only the local tokenizer (no PyTorch model weights), leaves `no_tool` unconstrained, applies `--llama-server-grammar` (`auto`, `tool_call`, `dsl`, or a `.gbnf` file path) to tool-enabled paths only, and appends `llama_server_timings` to the stdout JSON report:

```bash
# Direct CLI evaluation (PyTorch-only flags --dtype/--device-map/--lora are not used here)
neural-compiler --run-eval .runs/eval_tasks.json \
  --model Qwen/Qwen3.5-4B \
  --llama-server-url http://127.0.0.1:8081 \
  --llama-server-grammar auto \
  --current-best-langs python,c,dsl \
  --prompt-mode router_plan \
  --output .runs/llama_router_cases.json

# Or via the pipeline runner (passthrough applies to eval stages only; preview with --dry-run)
bash scripts/run_qwen35_pipeline.sh \
  --dry-run \
  --llama-server-url http://127.0.0.1:8081 \
  --llama-server-grammar auto \
  --stages baseline,router_eval,summary
```

Both [`notebooks/colab_qwen35_runner.ipynb`][colab-nb] and [`notebooks/kaggle_qwen35_runner.ipynb`][kaggle-nb] also expose optional `LLAMA_SERVER_URL` and `LLAMA_SERVER_GRAMMAR` config toggles (empty by default). When `LLAMA_SERVER_URL` is set, Cell 5 forwards it to pipeline eval stages, Cell 6 forwards `--llama-server-url`, `--llama-cases-out` (`llama_serving_cases.json`), and non-`dsl` `--llama-server-grammar` to [`scripts/benchmark_serving.py`][benchmark-serving-script], and Cell 7 prints the saved `llama_server` summary, `timings`, and `paired_vs_pytorch` deltas. To benchmark `llama-server` throughput and `timings.prompt_ms` directly from the CLI (side-by-side or standalone via `--llama-server-only`), pass `--llama-server-url`, `--llama-server-grammar`, and optional `--llama-cases-out` to [`scripts/benchmark_serving.py`][benchmark-serving-script] as shown above. This backend is offline-tested against a local HTTP mock; live GPU `llama-server` qualification on `Qwen/Qwen3.5-4B` GGUF remains an open hardware gate.

[llama-server-module]: ./src/neural_compiler/bridge/llama_server.py
[gbnf-module]: ./src/neural_compiler/ir/gbnf.py
[merge-lora-script]: ./scripts/merge_lora_for_gguf.py
[benchmark-serving-script]: ./scripts/benchmark_serving.py
[colab-nb]: ./notebooks/colab_qwen35_runner.ipynb
[kaggle-nb]: ./notebooks/kaggle_qwen35_runner.ipynb
