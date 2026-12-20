# Architecture and Mathematical Foundations of Neural Compilation: LLM-as-Compiler with a Native CPU Execution Bridge and Audited Weight-Compiled Virtual Machines

## Abstract

A central question in neurosymbolic systems is how a language model can compile algorithmic intent within its own weights and execute the resulting computation with high speed, determinism, and safety. Prior work has pursued two distinct interpretations of "in-weights compilation and execution":
1. **Weight-Compiled Virtual Machines (`Qwenputer`, `Qwenx86`, `qwenGPU`, `Loom`, `WASM Interpreter`, `Percepta`):** Digital processors, arithmetic logic units (ALUs), and software compilers (`qcc`) are analytically compiled into transformer weights so that forward passes emulate hardware clock cycles.
2. **LLM-as-Compiler with a Native Hardware Execution Bridge:** The language model acts as the compiler from natural-language/algorithmic intent to a compact executable program (or intermediate representation), while a trusted host bridge lowers, validates, sandboxes, and executes that program natively on the physical CPU, injecting the result back into the model's live KV and recurrent state cache.

This whitepaper presents a two-part synthesis grounded in empirical measurements on `Qwen/Qwen3.5-4B` (32 layers, 24 Gated DeltaNet + 8 full-attention layers) and a rigorous numerical audit (`docs/review/verify_whitepaper.py`):
- **Part I (Primary System Architecture — LLM-as-Compiler + Native CPU Bridge):** We demonstrate experimentally (`E1`–`E3b`) why running a software compiler or emulator inside neural weights is $4\times 10^4\text{–}10^5\times$ slower than native host execution (`Qwenx86`'s in-weights `qcc` takes 169,293 machine trace tokens and 71.2 s to compile and run `6 * 7`, whereas host `tcc -run` takes 1.7 ms and `wasmtime` Cranelift compilation takes 0.64–0.75 ms). We detail our production architecture: multi-tier target emission (Python default at $1.00\times$ token cost and 10/12 zero-shot accuracy; C fast path at $7\text{–}32\times$ faster loop execution; and a middle-level IR research track comparing a typed surface DSL against validator-constrained `LLM-WAT`), an out-of-process jailed execution bridge (`bubblewrap`/`nsjail` + `seccomp` + fuel-metered `wasmtime` with in-jail compilation), live KV + Gated DeltaNet cache resumption (saving $>1.3$ s per call at 4k context over stateless re-prefill), and a two-stage SFT + GRPO RL training pipeline.
- **Part II (Audited Reference Specification for Weight-Compiled Neural Virtual Machines):** For applications requiring self-contained weight-space execution or formal circuit verification, we provide the corrected mathematical foundations of depth-looped (`Loom`) and token-driven (`Qwenputer`, `Percepta`) neural computers—resolving critical errors in prior hybrid drafts regarding MSB-vs-LSB borrow-chain indexing, floating-point precision ceilings (`bf16`/`TF32`/`fp32`/`fp64`), `ReGLU` vs. `SwiGLU` multiplication, ADC neuron scaling, continuous restoring clamps, parabolic addressing limits, and Gated DeltaNet memory banking.

---

**Implementation status (2026-12-20):** The repository now implements the end-to-end
supervised P0–P4 stack: native `Qwen3.5` `<tool_call>` / `<tool_response>` protocol, live
KV + Gated DeltaNet continuation and CUDA/CPU hybrid prefix-cache checkpointing, jailed
out-of-process execution (`bwrap` + `seccomp` + delegated `cgroup2`, plus explicit
`--sandbox container` for unprivileged cloud containers), multi-tier executors (`python`,
`c` via `tcc`/`gcc`, `asm`, `wat`, `hex`, and R1 typed `dsl`), two-stage CFG grammar
masking for R1 DSL (`DslGrammarConstraint` / `--constrain-dsl-grammar`, with balanced
close-tag gating and `allow_def=True`), compact `router` prompting, Best-of-Tiers
forced-language router SFT (`--router-sft`, `--force-language`, `--top-k-per-case`),
routing-token-weighted SFT (`--routing-token-weight`) with a stratified post-SFT tier
probe (`sft_router_probe`, `--max-tasks-per-family`, `--require-multitier-sft`),
multi-tier routing CLI + per-call/per-iteration language telemetry (`--current-best-langs`,
`CallRecord.language`, `OnlineGRPOIterationMetrics.calls_by_language`), masked LoRA SFT +
zero-copy online GRPO with correctness-gated efficiency rewards and explicit
`reward_config` logging, mixed cohort presets including disjoint `compute_bound` families,
and schema-v1 offline reference-checked replay. Sections 2.5–2.9 record the frozen
`2026-12-17` `n=100` baseline (`6ebd52a`), the `2026-12-18` architectural ablations
(`ca7d43d`), the `2026-12-19` `v4` zero-penalty 5-way `n=120` benchmark (`3e716d2`), the
`2026-12-19` `v4b` active-penalty routing RL ablation (`fd20b00`), and the `2026-12-20`
`v5` routing-token-weighted SFT + online GRPO run (`84c4541`). Out-of-distribution greedy
tier transfer (`v6`), pre-warmed executor pooling, and production vLLM/SGLang serving
integration remain active next milestones. Historical `E1`–`E3b` sections (§2.1–2.4) are
preserved verbatim for continuity. See [the project direction & dated milestone log](./docs/review/PROJECT_DIRECTION.md#2026-12-20-v5-routing-token-weighted-sft-and-online-grpo-results-84c4541).

## 1. Taxonomy of "In-Weights Compilation" and Precedent Systems

### 1.1 Four Meanings of Compiling Within Model Weights

| Paradigm | Representative Systems | Empirical Profile | Architectural Verdict |
| :--- | :--- | :--- | :--- |
| **(A) Running a compiler binary inside neural VM weights** | `Qwenx86` (`qcc` firmware in GDN ROM) | Compiling and running a C program printing `6 * 7` takes **169,293 machine trace tokens (71.2 s)**. Host `tcc -run` takes **1.7 ms**; `wasmtime` compiles in **0.64–0.75 ms**. | **$4\times 10^4\text{–}10^5\times$ slower** than host silicon; no latency or accuracy upside when a CPU is present. |
| **(B) The LLM *is* the compiler from intent to executable program** | Tool-Integrated Reasoning (`PAL`, `ToRA`, `ReTool`, `rStar2`), **Primary `neural-compiler` Path** | Real interpreter vs. LM self-execution raises GSM8K from 23.2% to 72.0% (`PAL`). In our `E3` Part C benchmark, `Qwen3.5-4B` achieved **6/6 correct final answers** with host execution taking **0.13%** of generation time. | **Primary production path.** Maximizes accuracy and minimizes wall time per correct answer. |
| **(C) Specializing a single program into FFN weights** | `Percepta` ("First Futamura Projection" mode) | Specializes WebAssembly bytecode directly into feed-forward parameters for fast in-network trace streaming (>30k tok/s on CPU). | Useful only when execution must remain inside neural forward passes. |
| **(D) Parallel/blockwise emission of IR/bytecode from hidden states** | Multi-Token Prediction (MTP) heads (`Qwen3.5` ships 1 MTP layer) | Reduces sequential decode steps via speculative drafting verified by the base model. | Orthogonal decode accelerator; compatible with Paradigm (B). |

### 1.2 Verified Comparison of Weight-Compiled Neural Computers

A primary-source audit of existing weight-compiled execution engines establishes their exact layer topologies, numerical constraints, and measured throughputs:

| System | Base Model / Architecture | Target ISA & Scope | Topology & Head Layout | Memory Substrate | Primary-Source Verified Throughput & Fidelity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwenputer** | `Qwen3.5-4B` (32 native layers, $d=2560$, vocab 248,320) | 32-bit RISC-V (`RV32IM` + `Zba` + Bignum unit) | 11 prepended chip layers (~1,400 extra residual dims); chip tokens **skip Qwen's 32 layers** | Gated DeltaNet state ($\alpha=1, \beta=1$, key dim 128) | **1.0–1.55 trace tok/instr**; **3,699 instr/s** at B=1 (13.9k at B=32; ~24k tok/s in latest executor) on L4; text **KL = $6.1\times 10^{-4}$** (noise floor $5\times 10^{-4}$) |
| **Qwenx86** | `Qwen3.5-4B` | 64-bit x86 (MSVC integer subset + flag $\mu$-ops) + `qcc` | 13 prepended chip layers; v2/v3 offload memory & calls to a **host Python bridge** | 64 GDN RAM heads (64 KB RAM, 256 KB ROM, 128 KB rodata) | 169,293 machine tokens in **71.2 s** (~2,377 tok/s) for `qcc` compile+run of `6*7`; GSM8K-28: 26/28 vs. 23/28 base |
| **qwenGPU** | `Qwen3.5-2B` (24 native layers) | 4-lane SIMT GPU (NVIDIA PTX subset, predicates, barriers) | 45 prepended chip layers (69 layers total) | Gated DeltaNet state (15 regs/lane, shared RAM, ROM) | 10–15 trace tokens/s (Apple Silicon MPS); text **KL $\approx 7\times 10^{-4}$** |
| **Loom** | Standalone Looped Transformer (`arXiv:2604.08816`) | 22-opcode single-cycle ISA (`SUBLEQ` + 21 extended ops) | **8 layers** iterated cyclically; active heads per layer: **$[1, 3, 2, 0, 2, 0, 0, 0]$** | Bipolar matrix $X \in \{-1, +1\}^{d \times n}$, **$N=8$-bit words**, $m \in [64, 224]$ data words | 1 instruction per 8-layer pass ($d=146, 155, 164$ at $n=512, 1024, 2048$); paper validates up to 1,000 steps (README: millions with **argmax**); Alveo U200 FPGA |
| **WASM Interpreter** | Standalone Autoregressive Transformer | WebAssembly subset (25 **`i32`-only** opcodes, no `call`/`return`, loops $\le 256$) | 8 heterogeneous layers ($d=100$, 30 heads: $[13, 1, 0, 8, 2, 1, 1, 4]$), **`ReGLU` FFN** | Causal `SumAttn` + parabolic keys + **host-precomputed** program positional encodings | 112/112 compliance tests on its supported subset |
| **Percepta WASM** | Standalone Autoregressive (`Percepta-Core/transformer-vm`) | WebAssembly stack VM (35 opcodes, call-depth tracking, Futamura projection) | 2D attention heads with **`HullKVCache` ($O(\log t)$ lookup)** + **`ReGLU` FFN** (`ReLU(b)*a`) | Token-embedded execution history + convex-hull KV cache | **>30,000 trace tokens/s** (C++ CPU streaming engine) |

---

## Part I: LLM-as-Compiler + Native CPU Execution Bridge

### 2. Empirical Analysis of Representations, Bridge Latency, and Cache Resumption

To ground architectural decisions in measured hardware performance rather than speculation, four experiments (`E1`, `E2`, `E3`, `E3b` in `docs/review/experiments/`) were executed on `Qwen/Qwen3.5-4B` across 12 representative algorithmic and number-theoretic tasks (`primes_sum`, `collatz`, `lcm_1_25`, `fib_mod`, `divisors`, `binomial`, `digits_2_100`, `modpow`, `lcg_median`, `double_palindromes`, `lattice_paths`, `vowels`).

#### 2.1 Experiment E1: Token Cost Across Target Representations
Every token emitted by a 4B model requires a full forward pass reading ~8 GB of `bf16` weights from GPU HBM ($\ge 2.5$ ms/token on an H100; 63–137 ms/token on an RTX A3000). Token count is therefore the dominant multiplier on total wall-clock latency.

| Emitted Representation | Total Tokens (12 Tasks, Qwen3.5 Tokenizer) | Relative to Idiomatic Python | Relative to Full C Program |
| :--- | ---: | ---: | ---: |
| **Python, idiomatic** (`math`, stdlib, native bignum) | **530** | **1.00×** | 0.32× |
| **Python, plain loops** (no stdlib / no bignum) | 1,036 | 1.95× | 0.62× |
| **x86-64 machine code, raw bytes** (1 tok/byte, unlinked `.text+.rodata+.data`) | 1,288 | 2.43× | 0.77× |
| **C, full program** (`main` + `printf`, freestanding body) | 1,673 | 3.16× | **1.00×** |
| **WAT with 1-token-per-opcode vocabulary** (estimate) | 1,844 | 3.48× | 1.10× |
| **WebAssembly binary**, raw bytes (1 tok/byte) | 2,246 | 4.24× | 1.34× |
| **x86-64 machine code as hex text** (unlinked object) | 2,482 | 4.68× | 1.48× |
| **x86-64 assembly text** (`gcc -O2`) | 3,676 | 6.94× | 2.20× |
| **WAT text** (`clang --target=wasm32 -Oz` + `wasm2wat`) | 6,281 | 11.85× | 3.75× |

**Key Insight:** Even compiler-optimized raw x86-64 machine code requires **2.43× more tokens** than idiomatic Python (and Wasm binary requires **4.24× more**). Idiomatic Python's brevity comes from high-level primitives (`math.comb`, `math.lcm`, modular `pow`, arbitrary-precision integers). Consequently, **token efficiency is determined by abstraction level and available host intrinsics**, not by binary versus text encoding.

#### 2.2 Experiment E2: Host Bridge Compilation and Execution Latency

| Host Bridge Operation (Medians Across 12 Tasks) | Measured Latency | Comparison to 1 LLM Decode Step |
| :--- | ---: | :--- |
| **Warm Python worker inside `bubblewrap` jail** (trivial program) | **0.07 ms** (0.21 ms unjailed) | $< 0.03\times$ of an H100 decode step |
| **`wasmtime` instantiate / instantiate + run** (with fuel metering) | **12 µs / 54 µs** (max 4.3 ms) | $< 0.02\times$ of an H100 decode step |
| **`wasmtime` Cranelift compile** (from binary / from WAT text) | **0.64 ms / 0.75 ms** | $\approx 0.3\times$ of an H100 decode step |
| **`tcc` C compile-only / `tcc -run`** | **1.6 ms / 1.7 ms** | $\approx 0.7\times$ of an H100 decode step |
| **Loop-heavy task (`double_palindromes`):** Native C / Wasm / CPython | **1.5 ms / 4.3 ms / 30–75 ms** | C/Wasm is **7–32× faster** than CPython on tight loops |
| **Cold process spawn:** `python3 -c` / cold `bubblewrap` | 10 ms / 16 ms | Eliminated by pre-warmed worker pool |
| **Heavy optimizing compile:** `gcc -O2` / `clang --target=wasm32 -O2` | 31.4 ms / 45.8 ms | Use `tcc` (1.6 ms) for fast C or Cranelift (0.7 ms) for Wasm |

**Key Insight:** With pre-warmed workers, `tcc`, or `wasmtime`, host compilation and execution take **0.07 ms to 1.7 ms**—less than the time required to decode a single token. Furthermore, sampled token IDs (`8 bytes/token`) already reach host CPU memory at every decode step; custom GPU-to-CPU pinned-memory (`cudaHostAllocMapped`) polling saves at most a few microseconds against millisecond-scale decode steps while introducing severe security and GPU occupancy problems.

#### 2.3 Experiment E3: Zero-Shot Model Emission and In-Decode-Loop Bridge (`Qwen3.5-4B`)

| Target Representation | Zero-Shot Accuracy ($n=12$, Greedy) | Mean Emitted Tokens | Observed Failure Modes |
| :--- | :--- | ---: | :--- |
| **Python 3** | **10 / 12** (83.3%) | **70** | 2 algorithmic logic errors (e.g., printed prime count instead of sum) |
| **C (C99)** | **10 / 12** (`gcc`) · **9 / 12** (`clang`/`tcc`) · **8 / 12** (strict C99 + ASan/UBSan) | **257** | 1 `int` overflow, 1 token cap truncation, 1 GCC nested function extension, 1 ASan out-of-bounds write |
| **WebAssembly Text (WAT)** | **0 / 12** (0.0%) | 852 | Hallucinated opcodes (`i32.sqrt`), `i32`/`i64` stack-type mismatches, infinite `(local $tempN ...)` loops |
| **x86-64 Assembly (GAS)** | **0 / 12** (0.0%) | 653 | Mixed NASM/GAS directives, operand-size mismatches, undefined labels |
| **Raw x86-64 Machine Code Hex** | **0 / 12** (0.0%) | 600 (cap) | 7 invalid hex strings; 5 segfaulted on unmapped addresses / bad `rel32` offsets |

In **Part C (In-Decode-Loop Bridge)** across 6 tasks (`double_palindromes`, `lcg_median`, `collatz`, `digits_2_100`, `lattice_paths`, `modpow`), `Qwen3.5-4B` emitted Python code, paused decoding at the closing fence, executed the program in the warm jailed worker, prefilled the output into the **same live KV + Gated DeltaNet cache**, and resumed decoding:
- **6 / 6 final answers were correct** (5 / 6 programs exact; 1 LCG off-by-one index happened to share the same median).
- Total host execution time across all 6 tasks was **180 ms** versus **138.7 s** of token generation (**0.13% overhead**).

#### 2.4 Experiment E3b: Return-Path Prefill Cost (Live Hybrid Cache vs. Full Re-Prefill)
`Qwen3.5-4B` is a hybrid architecture containing **24 Gated DeltaNet layers and 8 full-attention layers**. Measuring prefill latency with warm kernels and `logits_to_keep=1` (computing logits only for the final token, as in production serving) reveals why stateful cache continuation is critical:

| Context Length ($N$) | 1 Decode Step | Incremental Prefill of 16–64 Result Tokens into Live Cache | Stateless Full-Context Re-Prefill ($N + k$ Tokens, No Prefix Cache) |
| ---: | ---: | ---: | ---: |
| **256 tokens** | 63 ms | **78–81 ms** ($\approx 1.25\times$ decode) | 157–179 ms ($2.2\times$ slower) |
| **1,024 tokens** | 66 ms | **82–84 ms** ($\approx 1.25\times$ decode) | 440–449 ms ($5.3\times$ slower) |
| **4,096 tokens** | 63 ms | **99–123 ms** ($\approx 1.7\times$ decode) | **1,489–1,514 ms** (**$12\text{–}15\times$ slower**) |

Because Gated DeltaNet recurrent states $S_t$ cannot be arbitrarily sliced backward like standard softmax KV caches, stateless tool-calling without hybrid state checkpointing forces full sequence recomputation (which consumes 37–40% of forward time in serving benchmarks such as InferCept, `arXiv:2402.01869`). Resuming directly from the live in-memory KV + GDN state (or using hybrid prefix-cache checkpoints at tool-call boundaries, as in SGLang's `extra_buffer` mode and vLLM's hybrid prefix caching) reduces result-injection overhead to **1.2–2 decode steps**.

#### 2.5 Large-Scale Held-Out and Serving Benchmark (`Qwen3.5-4B`, `2× T4`, `2026-12-17`)
To move beyond the 12-task `E1`–`E3b` prototype, we ran the full reproducible pipeline (`scripts/run_qwen35_pipeline.sh` + `scripts/benchmark_tiers.py` + `scripts/benchmark_serving.py`, commit `6ebd52a`) on `Qwen/Qwen3.5-4B` (`float16`, `2× Tesla T4`, `--sandbox container`) across **100 disjoint held-out tasks** (5 unseen families × 20 instances: `gcd_lcm_pair`, `fibonacci_mod`, `polynomial_eval_mod`, `divisor_sum`, `continued_fraction`; zero case-ID, family, or prompt overlap with the 100-task dev cohort). Training ran 1 epoch of masked LoRA SFT (`lr=1e-5`, 313 verified dev trajectories across `dsl`/`c`/`python`, loss `0.0755 → 0.0127`) followed by 4 iterations of online GRPO on `dsl` (128 rollouts, mean reward `0.653 → 0.884`, `kl_beta=0.05`, zero length/exec penalties). All outcomes were offline reference-verified (`0` protocol, timeout, or sandbox errors).

| Evaluation Path (`n=100` Held-Out) | Accuracy (95% CI) | `s / correct` | Gen / Inj Tokens | Tool Calls | Notable Family Profile |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`no_tool` (Baseline → Post-GRPO)** | 17% [10.9%, 25.5%] → 16% [10.1%, 24.4%] | 400.96 → 382.25 | 96,395 → 97,313 / 0 | 0 | Only `continued_fraction` (16/20) solved reliably without tools |
| **`python_tool` (Baseline → Post-GRPO)** | **100%** [96.3%, 100%] → **98%** [93.0%, 99.4%] | 18.03 → **17.65** | 24,352 → 26,624 / 5,200 | 100 | 19–20/20 on all 5 families; 1.00 calls/task |
| **`current_best: c` (`tcc`, Baseline → Post-GRPO)** | 83% [74.5%, 89.1%] → **88%** [80.2%, 93.0%] | 50.65 → **38.79** | 58,670 → 53,610 / 6,433 | 143 → 140 | **20/20** on `fibonacci_mod` (**16.98 s/corr** vs Python 29.86 s), `polynomial_eval_mod`, `gcd_lcm_pair`; 9/20 on `continued_fraction` |
| **`current_best: dsl` (R1 → Wasmtime, Post-GRPO)** | **52%** [42.3%, 61.5%] | 58.44 | 46,960 / 11,711 | 223 | **20/20** on `gcd_lcm_pair` (**4.62 s/corr**, 1,162 gen tok vs Python 4.75 s / 1,337 tok); 18/20 `polynomial_eval_mod`; 13/20 `fibonacci_mod`; 1/20 `continued_fraction`; 0/20 `divisor_sum` |

On the paired **3-mode serving benchmark** (`n=10`, 2 tasks per held-out family, GRPO LoRA on `cuda:0` Tesla T4), all three modes achieved **10/10 accuracy** and identical generated token histories (`2,964` gen tokens):
- **`live_pause_resume`:** 185.71 s total (`18.57 s/corr`), 4,545 prefill tokens, `95.6 ms` p50 response prefill, `0 MB` checkpoint store.
- **`prefix_cached_resubmission`:** 186.16 s total (`18.62 s/corr`), 4,545 prefill tokens, `106.9 ms` p50 response prefill, `143.13 MB` peak hybrid checkpoint (`10/10` cache hits), and **10/10 exact logit agreement with `live_pause_resume` (`max_abs_diff = 0.0`)**.
- **`full_reprefill_resubmission`:** 191.86 s total (`19.19 s/corr`), **11,360 prefill tokens ($2.5\times$)**, `723.0 ms` p50 response prefill (**$6.8\text{–}7.6\times$ slower** return path), and `0/10` exact float16 logit matches (`max_abs_diff = 0.0625`).

**Empirical Findings Driving Next Architecture Steps:**
1. **No single fixed tier dominates every family:** Python provides the highest general reliability (98–100%), C/`tcc` wins wall-clock on tight numeric loops (`fibonacci_mod`: 16.98 s vs 29.86 s), and R1 DSL beats Python in both tokens and latency when intrinsics match the problem (`gcd_lcm_pair`: 4.62 s vs 4.75 s).
2. **Unconstrained R1 DSL failures are pretraining-prior mismatches, not algorithmic limits:** On `divisor_sum` (0/20, 74 calls, `0.57 ms` p50 execution), the 4B model repeatedly emitted Pythonic `dict`s, tuples, and helper `def`s rather than top-level scalar loops, exhausting the 1,024-token budget on compile retries. Rather than prompt-engineering around held-out failures, the principled next levers are **grammar-constrained decoding (CFG masking on R1/R2)** and **autonomous multi-tier routing (`python`/`c`/`dsl`)**.

#### 2.6 Architectural Ablations on the Frozen v3 Checkpoint (`2026-12-18`)
Holding the v3 GRPO LoRA adapter, prompts, and 100-task held-out suite fixed (`Qwen/Qwen3.5-4B`, `float16`, `2× Tesla T4`, `--sandbox container`, commit `ca7d43d`, `0` protocol/timeout/sandbox errors), we evaluated two zero-retraining architectural ablations reusing the frozen `no_tool` and `python_tool` cases:
- **Experiment 1 (`dsl_eval_constrained`):** Two-stage `DslGrammarConstraint` (`--constrain-tool-syntax --constrain-dsl-grammar`) enforcing R1 DSL syntax inside `<parameter=code>` with padded-`lm_head` masking (`248,320` logits vs. `248,077` tokenizer IDs).
- **Experiment 2 (`router_eval`, zero-shot):** Autonomous multi-tier routing (`--current-best-langs python,c,dsl --constrain-tool-syntax`) with per-call `CallRecord.language` telemetry and no routing-specific fine-tuning.

| Held-Out Path (`n=100`, Frozen v3 LoRA) | Accuracy (95% CI) | `s / correct` | Gen Tokens | Tool Calls | `budget_exh` | Routed Tiers / Family Profile |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`python_tool` (v3 Reference)** | **98%** [93.0%, 99.4%] | **17.65** | 26,624 | 100 | 0 | Fixed `python` (`19–20/20` on all 5 families) |
| **`current_best: c` (`tcc`, v3 Reference)** | **88%** [80.2%, 93.0%] | 38.79 | 53,610 | 140 | 2 | Fixed `c` (`20/20` `fibonacci_mod`, `polynomial_eval_mod`, `gcd_lcm_pair`; `19/20` `divisor_sum`; `9/20` `continued_fraction`) |
| **`current_best: dsl` Unconstrained (v3)** | **52%** [42.3%, 61.5%] | 58.44 | 46,960 | 223 | 26 | Fixed `dsl` (`20/20` `gcd_lcm_pair`, `18/20` `polynomial_eval_mod`, `13/20` `fibonacci_mod`, `1/20` `continued_fraction`, `0/20` `divisor_sum`) |
| **Exp 1: `dsl_constrained` (CFG Mask)** | **45%** [35.6%, 54.8%] | 97.31 | 60,675 | **60** | **49** | `dsl: 60` (`20/20` `gcd_lcm_pair` at 4.81 s/corr & 1,162 tok; `17/20` `polynomial_eval_mod`; **`4/20` `divisor_sum`**; `4/20` `fibonacci_mod`; `0/20` `continued_fraction`) |
| **Exp 2: `router_eval` (0-shot `py,c,dsl`)** | **81%** [72.2%, 87.5%] | 23.59 | 26,851 | 103 | 2 | **`python: 103, c: 0, dsl: 0`** (`20/20` `gcd_lcm_pair` & `divisor_sum`; `19/20` `polynomial_eval_mod`; `17/20` `continued_fraction`; **`5/20` `fibonacci_mod`**) |

The paired `n=10` serving benchmark replicated v3 under `ca7d43d`: all three modes achieved **10/10** accuracy (`2,964` gen tokens, `calls_by_language: {"python": 10}`), `prefix_cached_resubmission` (`186.47 s`, `106.0 ms` p50 response, `143.13 MB` peak checkpoint, `10/10` hits) matched `live_pause_resume` (`186.33 s`, `95.1 ms` p50 response) with **10/10 exact logit tensors (`max_abs_diff = 0.0`)**, and `full_reprefill_resubmission` (`192.05 s`, `11,360` vs. `4,545` prefill tokens) incurred a **$6.7\text{–}7.5\times$** response-prefill slowdown (`714.2 ms` p50) with `0/10` exact float16 logit matches (`max_abs_diff = 0.0625`).

**Key Ablation Takeaways:**
1. **Strict CFG masking cuts compile retries by $3.7\times$ (`223 → 60` calls) and unlocks `divisor_sum` (`0/20 → 4/20`, p50 exec `0.57 ms → 156.4 ms`), but over-strict close-tag gating causes token-budget lock-in:** Overall `budget_exhausted` rose from `26` to `49` (`continued_fraction` emitted only 1 tool call across 20 tasks; `fibonacci_mod` fell `13/20 → 4/20`). Pending transcript inspection, two likely causes are blocking `</parameter>` until the entire draft compiles cleanly (preventing the model from closing a draft to receive compiler feedback) and defaulting to `allow_def=False` despite `ir/dsl.py` supporting scalar `def` helpers.
2. **Zero-shot 3-tier routing on 4B collapses 100% to Python and suffers prompt-bloat interference:** Without routing RL, the model selected `python` on all `103/103` calls (`0` C, `0` DSL). Furthermore, concatenating all three tier specifications added `+336` prompt tokens/task (`40,001 → 73,601` across 100 tasks) and degraded `fibonacci_mod` from `19/20` (`17.40 s` total exec) to `5/20` (`142.97 s` total exec, p50 `4.18 s`, p95 `18.06 s`, `15` wrong answers) — indicating that multi-tier routing requires both a compact routing prompt and correctness-gated RL (`--gate-efficiency-on-correct`) on compute-bound workloads rather than zero-shot prompting.

#### 2.7 Five-Way Matched Evaluation with Compute-Bound Generalization (`n=120`, `2026-12-19`)
Following the `DslGrammarConstraint` v2 fix (`dd5d5e0`, defaulting `allow_def=True` and balanced non-blocking `</parameter>` closing) and compact `prompt_mode="router"` + Best-of-Tiers SFT (`3b34866`, `3e716d2`), we executed a full 5-way matched benchmark (`qwen35_4b_kaggle_2xt4_v4_router_full`, `Qwen/Qwen3.5-4B`, `float16`, `2× Tesla T4`, `--sandbox container`, `0` overlap between `140` dev tasks across `core,prime_sum_sieve,divisor_sum_prefix` and `120` unseen eval tasks across `held_out,totient_sum`, `0` protocol or sandbox errors). Training ran 2 epochs of masked LoRA SFT on `140` Best-of-Tiers dev trajectories (`18` steps, `34,752` active tokens, loss `0.0696 → 0.0373`, `calls_by_language: {"python": 94, "c": 5, "dsl": 43}`) followed by 8 iterations of online GRPO (`384` rollouts, `32` steps, `54,901` active tokens). Post-hoc inspection of `sft_trajectories.jsonl` and `grpo_rollouts.jsonl` revealed that `LENGTH_PENALTY=0.0` and `EXEC_PENALTY=0.0` remained active in the notebook run (`mean_reward = 0.9996` in SFT collect, `0.9990 → 1.0000` in GRPO), turning `v4` into an exact zero-penalty control for the compact `router` prompt, `DslGrammarConstraint` v2, and unseen compute-bound `totient_sum`:

| Unseen Evaluation Path (`n=120`, `v4` GRPO LoRA) | Accuracy (95% CI) | `s / correct` | Gen Tokens | Tool Calls | Total Exec (s) | Unseen `totient_sum` (`n=20`) / Routed Tiers |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`no_tool`** | 11.7% [7.1%, 18.6%] | 515.03 | 116,457 | 0 | 0.0 | `0/20` (`101` `budget_exh` overall) |
| **`python_tool`** | **96.7%** [91.7%, 98.7%] | 26.02 | 37,024 | 148 | 688.4 | `17/20` (**`85.04 s/corr`**, `642.3 s` exec, `20.00 s` p50 timeout) |
| **`current_best: c` (`tcc`)** | **88.3%** [81.4%, 92.9%] | 40.81 | 67,157 | 166 | 129.4 | **`20/20` (`26.06 s/corr`**, `106.1 s` exec, `5.01 s` p50; **$3.26\times$ faster** than Python) |
| **`current_best: dsl` (v2 CFG Mask)** | **41.7%** [33.2%, 50.6%] | 83.80 | 59,119 | 297 | 126.4 | `4/20` (`20/20` `gcd_lcm_pair`, `18/20` `polynomial_eval_mod`, `7/20` `fibonacci_mod`) |
| **`router_eval` (`py,c,dsl`, `prompt_mode="router"`)** | **88.3%** [81.4%, 92.9%] | **19.78** | **24,753** | 146 | 506.8 | `15/20` (`56.60 s/corr`, `3` timeouts); **`python: 146, c: 0, dsl: 0`** |

The paired `n=10` serving benchmark under `prompt_mode="router"` replicated exact cache equivalence: all three modes hit **10/10** accuracy (`2,320` gen tokens, `calls_by_language: {"python": 10}`), `prefix_cached_resubmission` (`154.90 s`, `116.7 ms` p50 response, `139.8 MiB` peak checkpoint, `10/10` hits) matched `live_pause_resume` (`154.73 s`, `102.9 ms` p50 response) with **10/10 exact logit tensors (`max_abs_diff = 0.0`)**, and `full_reprefill_resubmission` (`160.30 s`, `10,716` vs. `4,545` prefill tokens) took `664.9 ms` p50 (**$5.7\text{–}6.5\times$ slower**, `0/10` exact float16 logits, `max_abs_diff = 0.0713`).

**Key `v4` Findings:**
1. **Unseen compute-bound `totient_sum` proves the C/`tcc` tier advantage end-to-end:** On $N \in [1\text{M}, 3\text{M}]$ Euler-totient prefix sums, CPython hit the `20 s` sandbox timeout on half its calls (`17/20`, `85.04 s/corr`, `642.3 s` exec), whereas C/`tcc` achieved **20/20 (100%)** at **`26.06 s/corr`** (`-60.4 s` p50 per task, **$3.26\times$ faster** wall-clock per correct answer).
2. **Compact `prompt_mode="router"` eliminated the Experiment 2 prompt-bloat regression:** Reducing multi-tier prompt length from `736` to `492` tokens/task (`59,061 / 120`) lifted `held_out` (`n=100`) router accuracy from `81%` to **`91%`**, restored `fibonacci_mod` from `5/20` (`86.19 s/corr`) to **`20/20` (`15.77 s/corr`)**, and achieved the lowest overall `s/corr` (`19.78 s` vs. `26.02 s` for `python_tool`) and `-33%` generated tokens (`24,753` vs. `37,024`).
3. **`DslGrammarConstraint` v2 cured close-tag token lock-in:** On `continued_fraction`, tool calls recovered from `1` (`20` `budget_exhausted`) in v1 to `50` (`3` `budget_exhausted`, `17` `wrong_answer`), and `fibonacci_mod` / `polynomial_eval_mod` rose `4/20 → 7/20` and `17/20 → 18/20`.
4. **Zero efficiency penalties prevent tier specialization:** With `LENGTH_PENALTY=0.0` and `EXEC_PENALTY=0.0`, all correct tiers tied at `reward=1.0`, starving C to `5/140` SFT trajectories and giving GRPO near-zero advantage (`mean_loss ~ 1e-5`), leaving `router_eval` collapsed on Python (`146/146`).

#### 2.8 Active-Penalty Routing RL Ablation (`v4b`, `n=120`, `2026-12-19`)
Re-running the same `140` dev / `120` unseen eval split (`qwen35_4b_kaggle_2xt4_v4b_router_penalized`, `fd20b00`, `0` overlap, `0` protocol or sandbox errors) with verified active correctness-gated penalties (`length_penalty_per_token = 0.0005`, `execution_penalty_per_second = 0.08`, `gate_efficiency_on_correct = true`) shifted Best-of-Tiers SFT selection to `calls_by_language: {"python": 95, "c": 13, "dsl": 34}` (`mean_reward = 0.9062`; raw per-tier rates: Python `275/280`, C `199/280`, DSL `146/280`). After 2 epochs of uniform-weight masked LoRA SFT (`18` steps, `35,810` active tokens, loss `0.0653 → 0.0352`) and 8 iterations of online GRPO (`384` rollouts, `32` steps, `51,063` active tokens, `initial_mean_reward = 0.8590`, `final_mean_reward = 0.8475`), unseen evaluation revealed three sharp empirical lessons:

| Unseen Evaluation Path (`n=120`, `v4b` Penalized LoRA) | Accuracy (95% CI) | `s / correct` | Gen Tokens | Tool Calls | Total Exec (s) | Key Per-Family Outcomes (`n=20` each) / Tiers |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`no_tool`** | 12.5% [7.7%, 19.6%] | 489.40 | 117,076 | 0 | 0.0 | `14/20` `continued_fraction`, `1/20` `gcd_lcm_pair`, `101` `budget_exh` |
| **`python_tool`** | **98.3%** [94.1%, 99.5%] | 25.85 | 37,257 | 148 | 667.6 | `20/20` on 4 families; `19/20` `fibonacci_mod`; **`19/20` `totient_sum`** (`80.19 s` p50) |
| **`router_eval` (`py,c,dsl`, `prompt_mode="router"`)** | **83.3%** [75.7%, 88.9%] | **19.81** | **23,130** | 143 | 472.8 | `20/20` `gcd_lcm_pair`/`fibonacci_mod`; `16/20` `totient_sum` (**`13.27 s` p50**, $6.0\times$ faster); `7/20` `continued_fraction`; **`python: 143, c: 0, dsl: 0`** |

The paired `n=10` serving check under `prompt_mode="router"` again hit **10/10** accuracy across all three modes (`2,165` gen tokens, `python: 10`), with `prefix_cached_resubmission` (`148.57 s`, `110.3 ms` p50 response, `139.8 MiB` peak checkpoint, `10/10` hits) matching `live_pause_resume` (`149.79 s`, `100.8 ms` p50) to **10/10 exact logit tensors (`max_abs_diff = 0.0`)**, while `full_reprefill_resubmission` (`156.07 s`, `10,540` vs. `4,524` prefill tokens) took `792.8 ms` p50 (**$7.2\text{–}7.9\times$ slower**, `max_abs_diff = 0.0703`).

**Root Causes Diagnosed from `v4b` Artifacts (Driving `v5`):**
1. **Uniform-weight SFT cannot flip a `-4` to `-7` nat routing prior in 18 steps:** In `sft_trajectories.jsonl`, base-model log-probabilities at `<parameter=language>\n` were `-0.003` to `-0.037` (`96–99.7%`) for `python` vs. `-4.05` to `-4.98` for `c` and `-3.58` to `-6.91` for `dsl`. Because the language decision is 1 token out of ~255 (`~0.4%` of SFT cross-entropy loss), 18 steps at `lr = 1e-5` left GRPO Iteration 1 at `100%` Python (`50/50`), with `0` C calls and only `4` DSL calls across all `384` rollouts.
2. **Token-length penalty (`0.0005/tok`) caused algorithmic shortcuts without fixing tier collapse:** Penalized GRPO accelerated unseen `totient_sum` median wall-clock **$6.0\times$** vs. `python_tool` (`13.27 s` vs. `80.19 s` p50 via first-call $O(N \log \log N)$ sieves) and cut total generated tokens `-38%` (`23,130` vs. `37,257`), while lifting fixed `python_tool` accuracy to a record **`98.3%` (`118/120`)**. However, length pressure also pushed `router_eval` off `fractions.Fraction` onto a shorter buggy manual loop on `continued_fraction`, dropping accuracy from `20/20` (`python_tool`) to `7/20` (`13` wrong answers — `11` from initializing `num, den = 1, 1` instead of `1, 0`).
3. **Execution penalty (`0.08/s`) was too mild to let C win `prime_sum_sieve`:** Because Python's bytearray sieve ran in `0.40–0.57 s` on $N \in [2\text{M}, 5\text{M}]$, C won `0/20` on `prime_sum_sieve` and only `12/20` on `divisor_sum_prefix` (`13/140` total in Best-of-Tiers SFT).

#### 2.9 Routing-Token-Weighted SFT and Multi-Tier Online GRPO (`v5`, `n=120`, `2026-12-20`)
Implementing `--routing-token-weight` (`build_routing_token_weights`), stratified post-SFT tier probing (`sft_router_probe`, `--require-multitier-sft`), and recalibrated penalties (`length_penalty_per_token = 0.00025`, `execution_penalty_per_second = 0.15`, `gate_efficiency_on_correct = true`; `qwen35_4b_kaggle_2xt4_v5_router_weighted_sft`, `84c4541`, `0` overlap, `0` protocol or sandbox errors) broke in-training Python collapse decisively. Recalibrated Best-of-Tiers SFT collect (`140/140` correct, `mean_reward = 0.9173`) lifted C's SFT share **$3.5\times$** over `v4b` to `calls_by_language: {"python": 91, "c": 45, "dsl": 7}` (raw per-tier rates: Python `275/280`, C `200/280`, DSL `146/280`). Three epochs of weighted LoRA SFT (`routing_token_weight = 25.0`, `lr = 2e-5`, `27` steps, `62,061` active tokens, `429` routing tokens) drove total loss from `0.1561 → 0.0876` and **routing-token NLL from `1.0237` (step 2 peak `2.0846`) → `0.3225` (step 23 min `0.1524`)**. On the stratified 28-task dev probe (`sft_router_probe`), the SFT checkpoint achieved `26/28` (`92.9%`) with **all three tiers active (`{"python": 22, "c": 7, "dsl": 3}`)** — passing `--require-multitier-sft` (`recurrence_prefix`: `c: 4, python: 1`; `divisor_sum_prefix`: `c: 2, python: 3`; `linear_congruence`: `dsl: 3, python: 2, c: 1`). Across 8 subsequent iterations of online GRPO (`384` rollouts, `372/384` correct, `32` steps, `62,936` active tokens, `mean_reward = 0.8790 → 0.8734`), multi-tier exploration stayed active in **every iteration**, totaling **`285` Python (68.7%), `119` C (28.7%), and `11` DSL (2.7%)** calls and peaking at **`63.6%` C (`35/55` calls)** in Iteration 8 (vs. `0` C and `4` DSL calls across all 8 iterations in `v4b`).

| Unseen Evaluation Path (`n=120`, `v5` Weighted-SFT + GRPO LoRA) | Accuracy (95% CI) | `s / correct` | Gen Tokens | Tool Calls | Total Exec (s) | Key Per-Family Outcomes (`n=20` each) / Tiers |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`no_tool`** | 14.2% [9.0%, 21.5%] | 446.36 | 116,722 | 0 | 0.0 | `15/20` `continued_fraction`, `2/20` `gcd_lcm_pair`, `99` `budget_exh` |
| **`python_tool`** | **99.2%** [95.4%, 99.9%] | 23.92 | 34,126 | 144 | 594.3 | `20/20` on 5 families; **`19/20` `totient_sum`** (`67.66 s/corr`, `61.36 s` p50, `20.00 s` p50 exec) |
| **`router_eval` (`py,c,dsl`, `prompt_mode="router"`)** | **92.5%** [86.4%, 96.0%] | **13.91** | **20,431** | 125 | **165.7** | `20/20` `gcd_lcm_pair`/`fibonacci_mod`/`polynomial_eval_mod`; **`19/20` `totient_sum`** (**`15.23 s/corr`**, `1.84 s` p50 exec, **$4.44\times$ faster**, `0` to); `18/20` `divisor_sum`; `14/20` `continued_fraction`; **`python: 125, c: 0, dsl: 0`** |

The paired `n=10` serving benchmark under `prompt_mode="router"` again confirmed bit-exact prefix-cache equivalence: all three modes hit **10/10** accuracy (`2,272` gen tokens, `python: 10`), `prefix_cached_resubmission` (`160.36 s`, `111.9 ms` p50 response, `139.8 MiB` peak checkpoint, `10/10` hits) matched `live_pause_resume` (`160.14 s`, `104.3 ms` p50) to **10/10 exact logit tensors (`max_abs_diff = 0.0`)**, and `full_reprefill_resubmission` (`165.77 s`, `10,636` vs. `4,513` prefill tokens) took `749.8 ms` p50 (**$6.7\text{–}7.2\times$ slower**, `0/10` exact float16 logits, `max_abs_diff = 0.1484`).

**Key `v5` Findings & Remaining Gap (Driving `v6`):**
1. **Routing-token SFT upweighting breaks in-training Python collapse completely:** Boosting `<parameter=language>` loss weight to `25.0` flipped the base model's routing prior in 27 SFT steps (all 3 tiers active in `sft_router_probe`) and sustained `28.7%` C + `2.7%` DSL exploration throughout all 8 GRPO iterations (`119` C / `11` DSL calls vs. `0` C / `4` DSL in `v4b`).
2. **Record unseen efficiency and accuracy:** `v5` set new highs across both paths — **`99.2%` (`119/120`, `0` timeouts)** on fixed `python_tool` and **`92.5%` (`111/120`, `13.91 s/corr`, `0` timeouts)** on `router_eval` (**$1.72\times$ faster** than `python_tool` overall with **`-40%` fewer generated tokens**). On unseen `totient_sum`, `router_eval` matched `python_tool`'s `19/20` accuracy while cutting execution time from `554.3 s → 67.4 s` and wall-clock per correct answer **$4.44\times$** (`67.66 → 15.23 s/corr`, `-48.7 s` p50 paired delta). Halving `LENGTH_PENALTY` (`0.0005 → 0.00025`) also doubled `continued_fraction` accuracy (`7/20 → 14/20`).
3. **Out-of-distribution greedy tier transfer remains open:** Despite `29%` C usage during `temperature = 0.7` dev GRPO (peaking at `63.6%` in Iteration 8), greedy (`temperature = 0.0`) `router_eval` on the 6 unseen eval families still selected `python` on `125/125` calls. Dev probe breakdowns indicate two compounding causes: (a) with only 7 dev family templates, LoRA associated C/DSL with specific seen family cues (`recurrence_prefix`, `divisor_sum_prefix`, `linear_congruence`) rather than general complexity features, and (b) `wasmtime`'s `148 ms` cold-start overhead under `EXEC_PENALTY = 0.15` starved DSL to `7/140` SFT trajectories — motivating broader dev task diversity and pre-warmed DSL execution in `v6`.

---

### 3. Production System Architecture: The `neural-compiler` Bridge

```
 GPU: Inference Engine (Qwen3.5-4B, Fine-Tuned)         Host CPU: Hardened Execution Bridge (Out-of-Process)
┌──────────────────────────────────────────────┐  IDs  ┌────────────────────────────────────────────────────┐
│ ... <tool_call>  (single token ID 248058)    │──────►│ Per-Sequence Token Stream Monitor                  │
│ <function=run><parameter=code> program ...   │ 8 B / │  • Detects token 248058..248059 in O(1)            │
│ </tool_call>     (single token ID 248059)    │ token │  • Optional XGrammar / validator mask on logits    │
│   └─► Pause THIS sequence (batch continues)  │       ├────────────────────────────────────────────────────┤
│                                              │       │ Pre-Warmed Jailed Executor Pool (Fork-per-Request) │
│ Prefill turn boundary + <tool_response>...   │◄──────│  • Python: CPython in bwrap/nsjail + seccomp       │
│ (tokens 248066..248067) into SAME live       │  IDs  │  • C: tcc or clang->wasm32 COMPILED INSIDE JAIL    │
│ KV + Gated DeltaNet state & resume decoding  │       │  • Wasm / DSL: wasmtime + Cranelift (fuel + epoch) │
└──────────────────────────────────────────────┘       │  • Dedicated control pipe + hard kill/reap timer   │
                                                       └────────────────────────────────────────────────────┘
```

#### 3.1 Native Protocol and Turn Boundaries
Instead of ad-hoc markdown fences, the bridge uses `Qwen3.5`'s native tool tokens, which are single vocabulary IDs: `<tool_call>` (`248058`), `</tool_call>` (`248059`), `<tool_response>` (`248066`), and `</tool_response>` (`248067`). When the stream monitor observes `248059`, it pauses the sequence, executes the payload, and prefills the complete chat-template turn transition (`<|im_end|>\n<|im_start|>user\n<tool_response>\n...\n</tool_response><|im_end|>\n<|im_start|>assistant\n`) directly into the live cache.

#### 3.2 Multi-Tier Language & Intermediate Representation Strategy
1. **Tier 1 — Curated Python (Default):** Provides arbitrary-precision arithmetic, `math`, `fractions`, `itertools`, and `collections` at $1.0\times$ token cost. Ideal for symbolic math, combinatorics, and rapid prototyping.
2. **Tier 2 — Jailed C (`tcc` / `clang --target=wasm32`):** Used when algorithmic time complexity requires native loop speed ($7\text{–}32\times$ faster than CPython on nested loops).
3. **Research Track — The "Middle-Level" IR (`R1` vs. `R2`):**
   - **R1 (Compact Typed Surface DSL + Host Intrinsics):** A statically typed Pythonic/AST subset with built-in bignum and math intrinsics that lowers to native code or Wasm via Cranelift in $<2$ ms—combining Python's low token count with native loop speed and static safety.
   - **R2 (Validator-Constrained `LLM-WAT`):** Normalized WebAssembly text emitted under an incremental stack-and-type validator mask (XGrammar / SynCode style, $\mu\text{s/token}$ overhead), guaranteeing 100% parse-and-validate success by construction.

#### 3.3 Security Model and Sandbox Hardening
Giving LLM-generated code direct host access (`POSIX_READ/WRITE`, `LLVM_JIT_COMPILE`, or raw pointers) is a critical remote code execution (RCE) vulnerability, underscored by recent CVSS 9.8–10.0 sandbox escapes in LLM frameworks (LangChain, LlamaIndex, `smolagents`) and JIT compiler advisories (e.g., Wasmtime Winch `CVE-2026-34987`). In `neural-compiler`, **the host bridge is the security boundary**:
- **Defense-in-Depth Isolation:** Every execution runs out-of-process inside Linux user/PID/mount/network/IPC namespaces (`bubblewrap` / `nsjail`) with a strict `seccomp-bpf` syscall allowlist, `rlimits`/`cgroups` memory and PID caps, a read-only root filesystem, and an empty `tmpfs` scratch directory.
- **In-Jail Compilation:** C and assembly are **compiled inside the jail**, preventing compile-time file exfiltration via `#include "/path/to/secret"` or `.incbin`.
- **Unreachable Control Channel & Hard Deadlines:** To prevent guest code from forging JSON status replies on `stdout` or hanging after printing a single byte, the supervisor forks per request (or per session from a pre-warmed template process), communicates over a dedicated control descriptor closed before `exec` (or after guest completion), and enforces an outer wall-clock deadline that sends `SIGKILL` to the entire process group and reaps all children.
- **Structured Outcomes & Optional REPL Persistence:** Returns structured `(status, payload)` tuples (`ok`, `compile_error`, `runtime_error`, `timeout`) with concise, line-localized diagnostics to enable self-correction, and supports per-session state retention so the model can define helper functions once and invoke them across turns.

---

### 4. Fine-Tuning Recipe (SFT + RL) and Phased Engineering Roadmap

Untrained 4B models under-utilize tools or lose accuracy when prompted naively (`Trice`, `arXiv:2605.06326`). Following the converged literature recipe (`ToRA` `arXiv:2309.17452`, `ReTool` `arXiv:2504.11536`, `ToRL` `arXiv:2503.23383`, `SimpleTIR` `arXiv:2509.02479`, `rStar2-Agent` `arXiv:2508.20722`), training proceeds in two stages:
1. **Supervised Cold-Start (SFT):** 3k–16k **real, bridge-executed** trajectories in `Qwen3.5`'s native `<tool_call>` / `<tool_response>` format across held-out task families with randomized parameters (preventing memorization and catching lucky-answering bugs), mixed with 10–30% general text data. Real executed trajectories substantially outperform stitched synthetic traces (`AIME24` 33.2% vs. 4.4%, `arXiv:2510.11701`).
2. **Reinforcement Learning (GRPO with Execution Outcome Reward):** Group Relative Policy Optimization using binary verification rewards, **masking `<tool_response>` tokens from the policy loss**, filtering void turns, and enforcing a 5–10 call budget under the exact production bridge timeouts.

#### Phased Roadmap and Go/No-Go Gates
The primary evaluation metric across all phases is **wall-clock time (and GPU-seconds) per correct answer** with confidence intervals on held-out task families:

| Phase | Deliverable | Quantitative Go/No-Go Gate |
| :--- | :--- | :--- |
| **P0** | **Production Bridge MVP & Serving Spike:** Port `experiments/` into `src/neural_compiler/bridge/` (`protocol`, `monitor`, `sandbox`, `executors/{python,c,wasm}`) and `src/neural_compiler/eval/` (~200 randomized tasks). Benchmark live pause/resume vs. hybrid prefix-cached resubmission. | Host bridge overhead $\le 1$ decode step at p95; result return $\le 2$ decode steps; zero duplicate-token or turn-boundary bugs. |
| **P1** | **Sandbox Hardening & Red-Team Suite:** `bwrap`/`nsjail` + `seccomp` + `cgroups`, in-jail C/Wasm compilation, unreachable control pipe, outer kill+reap timer. | **100% containment** against fork bombs, memory bombs, infinite loops, `#include`/`.incbin` exfiltration, `/proc` reads, and forged stdout replies. |
| **P2** | **SFT Cold Start (`Qwen3.5-0.8B/2B/4B`):** LoRA/QLoRA training on verified multi-turn execution trajectories, including compile/runtime error recovery. | Wall time per correct answer and accuracy beat both no-tool and zero-shot Python baselines (CI-separated); no text KL regression beyond noise. |
| **P3** | **Execution-Rewarded RL (GRPO):** Rollouts via vLLM/SGLang with live bridge execution and masked tool-output loss. | Statistically significant improvement over P2 on wall time per correct answer and multi-step error recovery. |
| **P4** | **Middle-Level IR Research Track (`R1` Typed DSL / `R2` Constrained `LLM-WAT`):** Matched SFT/RL budget + constrained decoding + repair rounds vs. Python/C tiers. | Must beat Python/C tiers on **wall time per correct answer** at equal or higher accuracy on at least one task class; otherwise archive. |
| **P5** | **Serving Engine Integration:** Production vLLM/SGLang plugin with `Qwen3.5` MTP speculative decoding and continuous batching. | p95 tool-call round-trip overhead $\le 2$ decode steps under concurrent batch load. |

---

## Part II: Audited Mathematical Reference for Weight-Compiled Neural Virtual Machines

When the engineering goal is instead a **self-contained neural artifact** (shipping a deterministic state machine or ISA interpreter entirely inside `.safetensors` weights for interpretability, formal verification, or FPGA synthesis), every circuit equation must respect floating-point mantissa bounds and piecewise-linear representability. Below is the mathematically verified specification correcting all issues identified in Round 1 (`M1`–`M14`, `F1`–`F15`, `A1`–`A8`) and Round 2 (`N1`–`N13`, `C1`–`C4`).

### 5. Corrected Combinational ALU and Precision Ceilings

#### 5.1 Direct Borrow-Chain Subtraction: MSB-First Indexing with LSB Borrow Summation
In `Loom` (`arXiv:2604.08816`), two $N$-bit signed two's-complement integers $a, b$ are represented as MSB-first bipolar vectors $a_i, b_i \in \{-1, +1\}$ for $i \in \{0, \dots, N-1\}$ ($+1 \equiv 1$, $-1 \equiv 0$). Because arithmetic borrows propagate from **less significant bits ($j > i$) into bit $i$**, the weighted partial difference $D_i$ must sum from $j = i$ down to the LSB $N - 1$:

$$D_i = \sum_{j=i}^{N-1} 2^{N-2-j} \left(a_j - b_j\right)$$

*(Audit note `M1`: Summing over $j < i$ instead of $j \ge i$ inverted the borrow direction and failed on 64,255 / 65,536 input pairs at $N=8$; Loom's $j \ge i$ summation above achieves **0 / 65,536 errors**.)*

With $P_i = 2^{N-1-i}$, a single two-layer ReLU feed-forward network ($\text{FFN}(x) = W_2\,\text{ReLU}(W_1 x + b_1) + b_2$) evaluates six thresholded pre-activations per bit:

$$z_{i,1} = D_i + P_i + 1, \quad z_{i,2} = D_i + P_i, \quad z_{i,3} = -D_i, \quad z_{i,4} = -D_i - 1, \quad z_{i,5} = D_i - P_i + 1, \quad z_{i,6} = D_i - P_i$$

$$R_i = 2 \Big[ \big(\text{ReLU}(z_{i,1}) - \text{ReLU}(z_{i,2})\big) + \big(\text{ReLU}(z_{i,3}) - \text{ReLU}(z_{i,4})\big) + \big(\text{ReLU}(z_{i,5}) - \text{ReLU}(z_{i,6})\big) \Big] - 3 \in \{-1, +1\}$$

#### 5.2 Exact Floating-Point Word-Width Limits ($N_{\max}$ per Data Type)
Because the pre-activations $z_{i,1}$ reach $\approx 3 \cdot 2^{N-1}$ while the step transition width is $1.0$, the unit offset $+1$ is lost to floating-point rounding as soon as $3 \cdot 2^{N-1}$ exceeds the format's exact integer mantissa ($2^{M+1}$):

| Floating-Point Format | Mantissa Bits ($M$) | Max Exact Integer | Single-Layer Subtractor Word Limit ($N_{\max}$) | Measured Failure Rate (`verify_whitepaper.py`) |
| :--- | ---: | ---: | :--- | :--- |
| **`bfloat16`** | 7 bits | $256$ | **$N \le 7$** (Fails at $N=8$) | $N=8$: **13.4% wrong**; $N=16$: **99.6% wrong** |
| **`TF32` (TensorCore)** | 10 bits | $2,048$ | **$N \le 9$** | Must disable TF32 (`torch.backends.cuda.matmul.allow_tf32 = False`) for $N > 9$ |
| **`float32`** | 23 bits | $16,777,216$ | **$N \le 23$** (Safe for $N=8, 16$) | $N=16$: **0% wrong**; $N=24$: **13.0% wrong**; $N=32$: **100% wrong** |
| **`float64`** | 52 bits | $9.0 \times 10^{15}$ | **$N \le 52$** (Safe for $N=32$) | $N=32$: **0% wrong**; $N=64$: **100% wrong** |

The rates above are historical measurements, not backend-independent constants. The
2026-11-12 CPU rerun produced 385/3004 failures at `bf16`, $N=8$, and 3004/3004 at
$N=16$. Boundary checks (1,003 seeded/adversarial pairs per width) found no failures at
`bf16` $N=7$ or `fp64` $N=52$, and 128 failures at each next width. The precision ceiling
is $N_{\max}=M$, since the largest pre-activation is $3\cdot2^{N-1}$.

**Architectural Consequence (`M2`, `A4`):** `Loom` uses **$N = 8$** in `fp32` ($d = 9\ell + 8N + 1 = 155$ at $\ell = 10, n = 1024$). Supporting 32-bit integers in `fp32` requires either multi-limb execution ($2 \times 16$-bit limbs with carry ripple across layers/cycles) or `fp64` weights.

#### 5.3 Bitwise Operations, Shifts, and Multiplication (`M3`–`M5`, `C4`)
- **Minuend Rewriting for `OR` and `XOR` (`M3`):** Because subtracting a positive correction can only clear bits ($+1 \to -1$), `OR` cannot be staged as a subtrahend adjustment (which fails on 56,788 / 65,536 pairs at $N=8$). Instead, Layer 2's FFN computes bitwise `OR` and `XOR` directly into the **minuend register (`scr_min`)** and sets the subtrahend **`scr_sub = 0`** so Layer 4's subtractor passes the result through unchanged.
- **Inversion and Gated Shifts (`M4`):** In bipolar encoding, bitwise `NOT` is a weight sign flip $\times(-1)$ requiring zero hidden units; opcode-gated 1-bit shifts require $2N$ (`SHL`) and $2N-1$ (`SHR`) gating neurons in Layer 2.
- **Why Single-Layer 32-Bit Multiplication Fails (`M5`, `C4`):**
  1. *Gate Activation:* `SwiGLU` uses $\text{SiLU}(x) = x\sigma(x)$, which is non-linear for positive inputs ($\text{SiLU}(1)\cdot 7 = 5.12 \neq 7$). Exact bilinear multiplication requires a **ReLU-gated GLU (`ReGLU`)**: $\text{ReGLU}(a, b) = \text{ReLU}(a) \odot b$, as used in both `wasm-interpreter-transformer` and `Percepta`.
  2. *Mantissa Overflow:* Even with 8-bit limb chunking ($255 \times 255 = 65,025$), `bf16` rounds $65,025 \to 65,024$; `fp32` is mandatory.
  3. *ADC Exponential Neuron Cost:* Accumulating four 8-bit partial products yields an 18-bit column sum. Decomposing an $K=18$-bit scalar back into bipolar bits inside a single 1-layer FFN requires a periodic step function with $\sum_{j=0}^{17} 4 \cdot 2^{17-j} = \mathbf{1,048,572}$ ReLU units (or 18 sequential layers). Therefore, compact looped VMs implement multiplication iteratively via the `MULACC` instruction across $N$ clock cycles.

---

### 6. Addressing, Error Correction, and Memory Topologies in Analytical VMs

#### 6.1 Continuous Restoring Clamp and Dual-Stage Snapping (`M6`, `M8`, `M9`)
When using softmax attention with inverse temperature $\lambda = 10$ over Hamming-margin-2 bipolar coordinates ($\text{Score}(j) = \ell - 2\,d_{\text{Hamming}}(p, \text{pos}_j)$), off-target columns leak up to $(n-1)e^{-2\lambda} \approx 2.1 \times 10^{-6}$ at $n=1024$. A discontinuous step function cannot be represented by a finite ReLU layer (`M6`). Instead, drift is erased using a **continuous piecewise-linear restoring clamp** with slope $k = \frac{1}{1 - \epsilon}$ ($\epsilon = 0.1 \implies k = \frac{10}{9}$):

$$\text{Clamp}_\epsilon(x) = \text{ReLU}(k x + 1) - \text{ReLU}(k x - 1) - 1 = \begin{cases} -1.0 & \text{if } x \le -(1 - \epsilon) \\ k x & \text{if } x \in (-(1 - \epsilon), 1 - \epsilon) \\ +1.0 & \text{if } x \ge 1 - \epsilon \end{cases}$$

In `Loom`'s verified 8-layer pipeline (head layout $[1, 3, 2, 0, 2, 0, 0, 0]$), error correction occurs at **two** stages (`M9`, `F2`):
- **Layer 3 (2 Heads):** Resolves indirect `LOAD`/`FIND` pointers and folds scratchpad clamping into its FFN.
- **Layer 5 (2 Heads):** Executes direct/indirect memory writes and dual-column `SWAP`.
- **Layer 8 (0 Heads, Dedicated Error-Correction FFN):** Applies the restoring clamp across all persistent memory and `PC` rows so that softmax writeback leakage from Layer 5 is eliminated before Layer 1 of the next cycle. (When run with exact **argmax** attention, drift is zero by construction.)

#### 6.2 Parabolic Addressing Limits vs. 2D Convex-Hull Lookup (`M7`, `F14`)
Parabolic key-query matching ($Q_i = [i, 1]^T, K_j = [2j, -j^2]^T \implies Q_i^T K_j = 2ij - j^2$) relies on a unit margin between $j = i$ ($i^2$) and $j = i \pm 1$ ($i^2 - 1$). Numerical testing confirms that floating-point rounding erases this unit margin at address **$i = 100$ in `bf16`** and **$i \approx 5,000$ in `fp32`**. For long execution traces, `Percepta` (`Percepta-Core/transformer-vm`) replaces 1D parabolic scaling with **2D attention heads backed by a convex-hull KV cache (`HullKVCache`)**, achieving exact $O(\log t)$ lookup across millions of steps.

#### 6.3 Banked Matrix RAM vs. Gated DeltaNet Fast Weights (`M10`, `M11`, `A1`, `A2`)
- **Token-Driven Co-Processors (`Qwenputer`):** Because `Qwenputer` runs inside a stock `Qwen3_5ForCausalLM` graph, it repurposes `Qwen3.5`'s native Gated DeltaNet heads ($\alpha_t = 1$, per-head write gate $\beta_t^{(h)} \in \{0, 1\}$, orthonormal basis keys $e_i \in \{0, 1\}^{128}$) as addressable RAM. Note that standard Gated DeltaNet (`arXiv:2412.06464`) already supports per-head gating via scalar $\beta_t^{(h)}$; `Gated DeltaNet-2` (`arXiv:2605.22791`) channel gates are unnecessary when gates are uniform across channels (`M10`).
- **Standalone Depth-Looped VMs (`Loom`):** Because a Loom layer uses non-causal masks, symmetric $Q=K$, ReLU FFNs, and per-column biases $b_1 \in \mathbb{R}^{r \times n}$ (which are 99.9% sparse—~8,000 nonzeros out of 4.7M entries at $n=1024$), it cannot execute inside stock causal RMSNorm+SiLU LLM layers without custom kernels (`A1`, `F4`). Inside a custom depth loop, external memory is most efficiently implemented as a **direct one-hot-addressed tensor bank** `RAM[bank, row] = val` rather than storing 1 bit per float in a $64 \times 256 \times 64$ GDN state (which consumes 4 MiB in `fp32` to store 128 KiB of bits, `M11`).

---

## 7. References

1. **Qwenputer:** *A deterministic 32-bit RISC-V CPU compiled into Qwen3.5-4B weights*, `divagr.com/blog/qwenputer` & `github.com/divagr18/qwenputer` (`experimental/riscv/docs/rv32.md`).
2. **Qwenx86:** *Qwenx86-4B-compact: 64-bit x86 CPU and `qcc` compiler in 13 prepended layers*, `huggingface.co/Quazim0t0/Qwenx86-4B-compact`.
3. **qwenGPU:** *4-lane SIMT PTX GPU compiled into 45 layers ahead of Qwen3.5-2B*, `emergent.sh/news/qwengpu-qwen3-5-2b-runs-cuda-45-compiled-gpu`.
4. **Loom:** Mehmet Kerem Turkcan et al., *Loom: A Scalable Analytical Neural Computer Architecture*, `arXiv:2604.08816` & `github.com/mkturkcan/Loom`.
5. **Percepta Transformer VM:** *WebAssembly execution via 2D attention heads, `HullKVCache`, and Futamura projection*, `github.com/Percepta-Core/transformer-vm`.
6. **WASM Interpreter Transformer:** *Analytical WebAssembly subset interpreter*, `huggingface.co/eastlondoner/wasm-interpreter-transformer`.
7. **Looped Transformers as Programmable Computers:** Angeliki Giannou et al., *ICML 2023*, `arXiv:2301.13196`.
8. **Gated Delta Networks:** Songlin Yang et al., *Improving Mamba2 with Delta Rule*, `arXiv:2412.06464`.
9. **Gated DeltaNet-2:** *Decoupling Erase and Write in Linear Attention*, `arXiv:2605.22791`.
10. **LoopKV & LoopSpec:** *Non-uniform KV cache compression and pipelined self-speculative decoding for looped transformers*, `arXiv:2611.04137` & `arXiv:2609.17184`.
11. **LoopCD:** *Training-free contrastive latent decoding for looped language models*, `arXiv:2610.02185`.
12. **Tool-Integrated Reasoning & SFT/RL Recipes:** `PAL` (`arXiv:2211.10435`), `ToRA` (`arXiv:2309.17452`), `InferCept` (`arXiv:2402.01869`), `ToRL` (`arXiv:2503.23383`), `ReTool` (`arXiv:2504.11536`), `rStar2-Agent` (`arXiv:2508.20722`), `SimpleTIR` (`arXiv:2509.02479`), `Trice` (`arXiv:2605.06326`).
13. **Neural Compilation & Constrained Decoding:** Armengol-Estapé et al. (`arXiv:2108.07639`), `SynCode` (`arXiv:2403.01632`), `XGrammar` (`arXiv:2411.15100`), Mündler et al. type-constrained decoding (`arXiv:2504.09246`), `SuperCoder` (`arXiv:2505.11480`), `LEGO-Compiler` (`arXiv:2505.20356`), `arXiv:2506.14606`, `arXiv:2511.04132`.
