# Project direction: LLM-as-compiler + native execution bridge (2026-11-11)

Goal as stated by the user:
> The LLM, within its own weights and as efficiently as possible, compiles things it can then run
> (maybe directly binary, or a middle level that is then compiled to full binary). A "bridge"
> connects that output directly to the CPU for execution, and the result feeds back into the model's
> inference. Fine-tuning is allowed.

This document answers **what the best approach is**. It draws on:
- four experiments run for this review on the target model (Qwen3.5-4B, local RTX A3000 12 GB);
- three verified literature sweeps;
- an independent critique of a first draft, folded in below.

The second-round whitepaper review is in [WHITEPAPER_REVIEW_ROUND2.md](WHITEPAPER_REVIEW_ROUND2.md).

**Reading map:** [architecture][architecture-map] and [roadmap][roadmap-map]
are accepted targets; [implementation audit][audit-map] and the dated updates
below distinguish implemented, tested and still-gated work. E1-E3 remain
historical prototype evidence, not renewed model-study authority.

[architecture-map]: #4-recommended-architecture
[roadmap-map]: #6-roadmap-with-gono-go-gates
[audit-map]: #implementation-audit-2026-11-12

---

## 0. Decision in one paragraph

Make the **LLM the compiler from intent to program**, and make the **bridge the compiler from program
to machine code**.

- **The model** writes the *most compact correct program* it can.
- **The bridge** is a small trusted host component. It lowers, validates and sandboxes the program,
  runs it on the CPU, and prefills the result into the **same live KV/recurrent cache**. Decoding then
  resumes.
- **Fine-tuning** (SFT, then RL with an execution reward) teaches Qwen3.5-4B when to compute, how to
  write programs for this bridge, and how to use the results.

**Start with Python**, the most compact form and the most accurate zero-shot. **Add C** for compute-heavy
work.

**Research track — the user's "middle level":** a compact, typed surface language with shared
intrinsics (bignum, math), which the bridge compiles to Wasm or native code in milliseconds. Compare it
against direct emission of a Wasm dialect.

**Raw binary is not the primary path.** Its structural costs (tokens, time, safety, portability) hold
whatever the training. Its accuracy after fine-tuning is **untested**; §3 says what evidence would
change this.

---

## 1. What "compile within its own weights" can mean

| Meaning | Example | Evidence | Verdict |
|---|---|---|---|
| (a) A compiler *program* runs inside the weights | Qwenx86 `qcc`; the whitepaper's "Tier 1" | Qwenx86's own demo: compiling and running a C program that prints 6*7 took **169,293 machine tokens, 71.2 s**. Host: `tcc` compiles in 1.6 ms; wasmtime compiles a module in ≈0.7 ms (E2). | ❌ 10⁴–10⁵× slower; no upside when the CPU is available |
| (b) **The LLM *is* the compiler** from intent to an executable program | Tool-integrated reasoning (PAL, ToRA, ReTool, rStar2) | Real interpreter vs LM "executing" its own code: GSM8K 72.0 vs 23.2 (PAL, 2211.10435). E3: 6/6 answers zero-shot through our bridge. | ✅ This is where "in-weights" adds value |
| (c) A program is baked *into* weights | Percepta "first Futamura projection" | Only useful when execution happens inside the network | ➖ Not needed for CPU execution |
| (d) Hidden states → machine code with fewer or no autoregressive steps (parallel/blockwise emission) | — | Untested; no evidence either way. Multi-token prediction (Qwen3.5 ships one MTP layer) is the proven way to cut sequential steps. | ➖ Not a starting point |

So the question becomes: **what form should the model emit, and how much of the lowering should the
bridge do?**

---

## 2. Evidence

### E1 — Token cost of each representation (12 tasks, Qwen3.5 tokenizer)

Script: [experiments/exp_tokens.py](experiments/exp_tokens.py). The 12 tasks are written as idiomatic
Python, plain-loop Python and freestanding C.

- **Executed and cross-checked (0 mismatches):** both Python versions, the gcc-native C, and both
  clang wasm builds.
- **Assembly and machine-code sizes:** taken from **unlinked** gcc objects of the same C
  (`.text + .rodata + .data`). They are approximate sizes, not runnable artifacts.

| Representation the model would emit | Tokens | × idiomatic Python | × C program |
|---|---:|---:|---:|
| Python, idiomatic (stdlib, bignum) | 530 | **1.00** | 0.32 |
| Python, plain loops | 1,036 | 1.95 | 0.62 |
| C, full program (`main` + `printf`) | 1,673 | 3.16 | 1.00 |
| x86-64 machine code, raw bytes (1 token/byte, approx.) | 1,288 | 2.43 | 0.77 |
| WAT with a 1-token-per-opcode vocabulary (estimate) | 1,844 | 3.48 | 1.10 |
| wasm binary, raw bytes | 2,246 | 4.24 | 1.34 |
| x86-64 machine code as hex (approx.) | 2,482 | 4.68 | 1.48 |
| x86-64 assembly text (gcc -O2) | 3,676 | 6.94 | 2.20 |
| WAT text (clang -Oz) | 6,281 | 11.85 | 3.75 |

How to read the table:
- **Compiler outputs are reference points, not minimum-token programs.** In E3 the model's own WAT and
  asm attempts were longer still.
- **Idiomatic Python's advantage comes largely from its library primitives** (`math.comb`, `pow`,
  bignum), which the freestanding forms lack.
- So token cost is driven mostly by **abstraction level and available intrinsics**, not by "binary vs
  text". It also implies that a low-level IR given the *same* intrinsics would shrink. That is the
  research track below.

### E2 — Cost of the bridge itself (medians over the 12 tasks)

Script: [experiments/exp_bridge.py](experiments/exp_bridge.py). The jailed worker is in
[experiments/sandbox.py](experiments/sandbox.py); it is a prototype, see its docstring.

| Bridge step | Cost |
|---|---|
| wasmtime compile (Cranelift) from WAT / from binary | 0.75 ms / 0.64 ms |
| wasmtime instantiate / instantiate+run (with fuel) | 12 µs / 54 µs (max 4.3 ms) |
| Warm Python worker, unjailed / inside bubblewrap (no net, read-only FS) | 0.21 ms / **0.07 ms** per exec (trivial program) |
| Cold `python -c` / cold bubblewrap spawn | 10 ms / 16 ms |
| C: `tcc` compile-only / `tcc -run` | 1.6 ms / 1.7 ms |
| C: clang C→wasm32 -O2 / `gcc -O2` | **45.8 ms** / 31.4 ms |
| Loop-heavy task (double palindromes): Python worker / wasm / native exec | 30–75 ms / 4.3 ms / 1.5 ms |

### E3 — The model itself (Qwen3.5-4B, bf16, greedy, thinking off, zero-shot)

Script: [experiments/exp_loop.py](experiments/exp_loop.py). Every program was executed: bubblewrap,
wasmtime with fuel, or the unicorn emulator for raw bytes. C was re-checked with the production
toolchains and with ASan/UBSan.

| Target | Correct | Failure modes | Mean tokens |
|---|---:|---|---:|
| Python | **10/12** | 2 wrong (one printed the count, not the sum) | **70** |
| C | **10/12** gcc · 9/12 clang C99 / tcc · **8/12 strict** | 1 int overflow; 1 truncated; 1 relies on a GCC nested function; 1 out-of-bounds write (ASan) | 257 |
| WAT | 0/12 | Invented ops (`i32.sqrt`); i32/i64 stack-type errors; 10/12 looped on `(local $tempN …)` until the 900-token cap | 852 |
| x86-64 asm (GAS) | 0/12 | NASM directives in GAS; operand-size mismatches; undefined symbols | 653 |
| Raw x86-64 hex | 0/12 | 7 not even valid hex; 5 crashed on unmapped memory | 600 (all at cap) |

This is one greedy sample, n=12, zero-shot. It shows **today's starting point**, not what each
representation could reach after training.

**In-decode-loop bridge, Part C (6 tasks, code use requested by the system prompt).** The model
writes a program, generation pauses, a warm jailed worker runs it, the output is prefilled into the
same cache, and decoding resumes.
- **6/6 final answers correct; 5/6 programs correct.** The LCG program sampled x0..x50 instead of
  x1..x51 and got the right median by luck.
- Execution totalled **0.13 %** of program-generation time (180 ms vs 138.7 s across the 6 tasks).
- This is a smoke test of the mechanism. It says nothing about autonomous tool selection.
- It used an in-band ```output fence, not Qwen3.5's native `<tool_response>` turn.

**E3b — return-path cost.** Script: [experiments/exp_prefill.py](experiments/exp_prefill.py). Kernels
are warm, and only last-position logits are computed, as in serving:

| Context | Decode step | Prefill 16–64 result tokens into live cache | Re-prefill whole context, no prefix cache |
|---:|---:|---:|---:|
| 256 | 63 ms | 78–81 ms | 157–179 ms |
| 1k | 66 ms | 82–84 ms | 440–449 ms |
| 4k | 63 ms | 99–123 ms | **1,489–1,514 ms** |

What the timings mean:
- Absolute speeds are slow here: HF eager, laptop GPU under WSL, and decode varied from 63 to
  137 ms/token across runs. The first prefill of a new shape also paid ≈13 s of one-off Triton
  autotuning; production engines must pre-warm or capture graphs.
- **Host-side bridge work** for small programs with warm executors is 0.05–2 ms on the wasm, tcc and
  warm-Python paths (clang→wasm adds ≈46 ms). That is less than one decode step on current GPUs: even
  an H100 must read ≈8.4 GB of bf16 weights per step, ≥2.5 ms at batch 1.
- **Returning the result** costs ≈1.2–2 decode steps of prefill.
- **Prefix caching changes the comparison.** A stateless request that hits a prefix cache does not
  re-prefill everything. Hybrid caches can resume from saved recurrent-state checkpoints; see the
  literature below.

### Literature (verified on primary sources)

**Direct low-level emission is weak unaided:**
- C→x86, 33 % IO-correct (2108.07639).
- Claude-3.5 direct-to-assembly success@1 28–35 % (2511.04132). Most of that paper's *error
  diagnostics* are assembler-stage; that counts error instances, not failed programs.
- Base 1.5–3B coders score ≈0 % on assembly translation (2506.14606).

**It becomes strong only with heavy scaffolding.** These are different tasks from ours:
- About 1M compiler-made pairs: 93–99 % on easy -O0 asm *translation*, but 15–50 % at -O2.
- RL with an execution reward: SuperCoder, 61→95 %, *optimizing* existing asm (2505.11480).
- Decomposition plus ≤5 repair rounds: LEGO-Compiler (2505.20356).

No paper evaluates LLMs *emitting* WAT/Wasm or bytecode.

**Execute-and-feed-back works at small scale only after training:**
- An untrained 4B made 0.07 tool calls and *lost* accuracy (Trice, 2605.06326).
- PAL-prompted CodeLlama-7B scored 16.6 on MATH, vs 44.6 after tool SFT (ToRA).
- The converged recipe is a small SFT on real trajectories, then RL with an outcome reward and the
  tool output masked from the loss (ReTool 2504.11536, ToRL 2503.23383, SimpleTIR 2509.02479,
  rStar2-Agent 2508.20722).

**Serving:**
- Treating a tool call as a new request with recomputation costs 37–40 % of forward time (InferCept
  2402.01869).
- Qwen3.5's 24 Gated-DeltaNet layers hold recurrent state that cannot be *truncated* like KV. It can
  be checkpointed or restored at exact boundaries: SGLang's `extra_buffer` mode, and vLLM's hybrid
  prefix caching (marked experimental).
- So there are two candidate designs: **live pause/resume**, or **prefix-cached resubmission**.
  Test both early.

**Constrained decoding** cuts syntax errors by 96 % (SynCode) and compile errors by 52–75 %
(type-constrained, 2504.09246), at µs-per-token mask cost (XGrammar).

---

## 3. Why raw binary is not the primary path (and what would change that)

1. **Accuracy (zero-shot evidence only).** 0/12 here; ≈0 % for base models in the literature. Errors
   concentrate exactly where binary is hardest: ModRM/REX encodings, rel32 offsets, ABI, stack and
   addressing. Its potential after fine-tuning is **untested**.
2. **No token saving.** Even compiler-written machine code costs 2.4× idiomatic Python (E1). Most of
   that gap is missing intrinsics, which a host library could supply to *any* representation.
3. **No time saving.** The step it skips costs 0.6–1.6 ms (wasmtime compile, `tcc`), less than one
   decode token.
4. **Unsafe by construction.** Arbitrary machine code can issue any syscall. It needs an OS jail around
   everything, or a NaCl-style instruction validator. Wasm provides software fault isolation with a
   simple, fast validator.
5. **Not portable.** It is ISA-specific, and so is its training data.

**What would change the verdict:** a *matched* comparison, with equal fine-tuning budget, constrained
decoding and repair rounds, in which binary or IR emission reaches parity in accuracy at a **lower wall
time per correct answer** than the Python/C tiers. Reasons 2–5 make that unlikely, but it is a testable
claim, and P4 below is where it gets tested.

---

## 4. Recommended architecture

```
 GPU: inference engine (Qwen3.5-4B, fine-tuned)        Host: bridge (separate jailed process)
┌──────────────────────────────────────────────┐ ids  ┌────────────────────────────────────────────┐
│ … <tool_call>  (single token 248058)         │─────►│ Stream monitor (per sequence)              │
│ <function=run><parameter=code> program …     │8 B/  │  · optional constrained-decoding mask      │
│ </tool_call>   (248059) → pause THIS sequence│token │  · streams/parses the program as it arrives│
│                                              │      │ Pre-warmed executor pool                   │
│ prefill turn boundary + <tool_response>…     │◄─────│  · python: CPython in bwrap/nsjail+seccomp │
│ into the SAME live KV + GDN state → resume   │ ids  │  · c: tcc / clang→wasm, compiled IN the jail│
│ (other sequences in the batch keep decoding) │      │  · wasm/WAT: wasmtime+Cranelift, fuel/epoch│
└──────────────────────────────────────────────┘      │ Result formatter: truncate, localize errors│
                                                      └────────────────────────────────────────────┘
```

| Concern | Choice | Why |
|---|---|---|
| Protocol | Qwen3.5's native `<tool_call>…</tool_call>`, with the response as a proper chat-template turn (`<\|im_end\|>`, user `<tool_response>…</tool_response>`, new assistant turn) | Delimiters are single tokens (248058/248059/248066/248067). The model already knows the format. Detection is a token-ID compare. |
| Default language | Python with a curated stdlib (math, fractions, itertools, bignum) | 1.0× tokens; 10/12 zero-shot |
| Fast path | C → `tcc` (1.6 ms) or clang→wasm (≈46 ms), compiled inside the jail | 7–32× faster than CPython on the loop-heavy tasks in E2 (≈1–3× on tiny ones). C is 8–10/12 zero-shot, depending on toolchain strictness. |
| Research path (the "middle level") | **(R1)** a compact *typed* surface language (e.g. a statically typed Python subset or small AST/DSL) with host intrinsics, compiled by the bridge to Wasm/native. **(R2)** direct "LLM-WAT" emission with incremental-validator-constrained decoding. Both lower via Cranelift. | R1 aims at Python-like brevity *and* native speed and safety. R2 is valid by construction but token-heavy. Candidate R1 compilers (LPython, Codon, Numba, mypyc) were **not evaluated here**. |
| Isolation | Out-of-process jail (namespaces + seccomp + rlimits/cgroups, no network, read-only FS) *and* Wasm SFI where used. Caps on size, time, memory and output. **Compile inside the jail too:** C `#include "/any/host/file"` and asm `.incbin` read host files at compile time and leak them through error messages. | Every sandbox class has had escapes. LLM-app code-exec CVEs are common (LangChain, llama_index and smolagents scored CVSS 9.8–10). |
| Deadlines | Fork-per-request (or per-session child) with an outer wall-clock deadline that kills and reaps. Control channel unreachable from guest code. | The prototype's warm worker bounds only the first byte; guest code can stall or forge replies (critique, reproduced) |
| State | Per-session namespaces (REPL semantics) with structured statuses (`ok` / `error` / `timeout`) | Enables "toolmaking": define once, call cheaply later. The prototype is stateless and reports exceptions as `ok`. |
| Return path | Text tokens prefilled into the live cache, or a prefix-cache hit | ≈1–2 decode steps; exact. Embedding injection needs a trained adapter and buys nothing for small outputs. |
| GPU↔CPU link | None special: sampled IDs already reach the host every step | The whitepaper's pinned-MMIO bridge saves µs against ms-scale costs |
| Speed levers, in priority order | (1) fewer tokens: high-level language + intrinsics; (2) fewer failed attempts: fine-tuning, constrained decoding, localized errors; (3) faster decode: Qwen3.5's MTP head for speculative decoding, quantization; (4) live resume or prefix-cache hits; (5) warm executors | Follows from E1–E3 |

---

## 5. Fine-tuning plan

| Stage | What | Notes |
|---|---|---|
| Data | Problems with checkable answers (math, number theory, combinatorics, algorithms, strings), held out **by task family**, plus text-only data (10–30 %). Randomized instances per family. | Avoid memorizable classics. Randomization catches "right for the wrong reason" (E3 Part C's LCG). |
| SFT (cold start) | 3k–16k **real, executed** trajectories in the native tool format. Teacher: a larger Qwen3.5 or rejection sampling from the 4B, run through **the same bridge**. | Real trajectories beat stitched ones: AIME24 33.2 vs 4.4 (2510.11701) |
| RL | GRPO with a binary outcome reward; tool-output tokens masked from the loss; drop void turns; 5–10 call cap; same bridge, formatting and timeouts as serving | ReTool, ToRL, SimpleTIR, rStar2 |
| Research track (R1/R2) | R1: SFT on (task → typed-DSL) programs, from translated Python solutions verified by execution. R2: SFT on (task/C → LLM-WAT) pairs from clang -O1 → wasm2wat → normalizer. Then RL. | The literature needed ~10⁶ pairs for asm; budget accordingly |
| Hardware | SFT: LoRA/QLoRA of the 4B is likely to fit on 12 GB at ≤2k tokens (to verify). Fast iteration on Qwen3.5-0.8B/2B. RL: rent ≥24–80 GB, since local HF decode (63–137 ms/token across our runs) is too slow for rollouts. | Use vLLM/SGLang for rollouts; Qwen3.5 recipes exist |

---

## 6. Roadmap with go/no-go gates

**Primary metric everywhere:** wall time (or GPU-seconds) **per correct answer**, with confidence
intervals, on held-out task families.

**Baselines, always reported:**
- the no-tool model;
- the zero-shot Python-tool model;
- the current best tier.

| Phase | Deliverable | Gate |
|---|---|---|
| P0 (≈1–2 wk) | Bridge MVP in the repo, ported from `experiments/`: native tool protocol with correct turn boundaries; fork-per-request executors with real deadlines and structured statuses; eval harness (~200 tasks, randomized instances). **Serving spike:** live pause/resume vs prefix-cached resubmission on Qwen3.5's hybrid state. | Host-side bridge work ≤1 decode step at p95. Result return ≤2 decode steps. Both serving designs measured. |
| P1 (≈1 wk) | Hardening: nsjail/bwrap + seccomp + cgroups, compile-in-jail, caps, watchdog. Red-team suite: fork/memory bombs, infinite loops, `#include`/`.incbin` exfiltration, `/proc`, huge output, network, forged replies. | 100 % contained |
| P2 (≈2 wk) | SFT cold start | Time per correct answer and accuracy beat both baselines (CI-separated); no text regression beyond noise; recovery from tool errors demonstrated |
| P3 (2–4 wk, bigger GPU) | RL with execution reward | Time per correct answer improves on P2 (token count may rise if accuracy pays for it) |
| P4 (research, after P1) | R1 typed DSL and/or R2 LLM-WAT, with constrained decoding and SFT/RL | Beats the Python/C tiers on time per correct answer for at least one task class at equal accuracy; **otherwise stop** |
| P5 | vLLM/SGLang production integration (chosen serving design, MTP speculation, batching) | p95 tool-call overhead ≤2 decode steps under load |

---

## 7. What happens to the current repo

- **The NeuroVM whitepaper.** In-weights *execution* is not needed for this goal, so archive it as
  background, marked as superseded. The parts worth keeping are §6.1 (the IR question, re-framed) and
  §7.2 (the bridge, redone safely).
- **The scaffold.** `snap_bipolar` and `gdn_exact_*` are not used by this direction. Proposed layout:
  `src/neural_compiler/bridge/` (protocol, monitor, sandbox, `executors/{python,c,wasm}`) and
  `src/neural_compiler/eval/`. The prototypes in `experiments/` are the starting point; they are
  **not hardened**.
- **New dependencies:** now part of the devcontainer (see
  [.devcontainer/README.md](../../.devcontainer/README.md#compile-and-execute-toolchain)):
  - `wasmtime` and `unicorn` in all locks;
  - `bubblewrap`, `clang`, `lld`, `tcc` and `wabt` via apt;
  - `flash-linear-attention` + `fla-core` in the CUDA lock, for Qwen3.5 speed. HF falls back to slow
    reference kernels without them.
  - `nsjail` is not packaged for Ubuntu 24.04; add it in P1 if chosen over bubblewrap.

---

## Appendix — reproducing the experiments

All dependencies are part of the devcontainer; see
[.devcontainer/README.md](../../.devcontainer/README.md#compile-and-execute-toolchain). The GPU
experiments need a CUDA profile, which provides the fla kernels.

```bash
cd docs/review/experiments
python exp_tokens.py    # E1 (+ writes exp_tokens_results.json used by E3)
python exp_bridge.py    # E2
python exp_loop.py      # E3 (CUDA profile; downloads Qwen/Qwen3.5-4B, ~25 min on an RTX A3000)
python exp_prefill.py   # E3b (CUDA profile)
```

Notes:
- Raw results are in `experiments/exp_*_results.json`. E3 stores every generated program with its
  execution status.
- `exp_loop.py` has since been patched for a failure-path bug (a duplicate token feed when the budget
  runs out), which never triggered in the recorded run.
- E3b was re-run with `logits_to_keep=1`. The first version computed full-vocabulary logits for every
  prefix position, which inflated all timings.

## Implementation audit (2026-11-12)

The architecture above is a **target**, not a description of a completed product. The revised
whitepaper and README previously overstated the implemented protocol, isolation, and latency.

### Verified issues and repairs

| Finding | Evidence | Repair |
|---|---|---|
| Python exceptions were reported as success | `raise ValueError(...)` returned `("ok", "ValueError: ...")` | Host-supervised process exit determines status; stdout is never a control reply |
| Warm-worker timeout covered only the first byte | A partial response took 301 ms despite a 50 ms timeout, then raised `JSONDecodeError` | Replace the guest-sharing worker with per-request execution; deadline covers all output and process exit; kill and reap on timeout |
| Compilation could read host files and was unbounded | C/asm invoked host gcc before entering bubblewrap | Compile in a writable private work directory inside the jail; compile and execution share one wall-clock budget; C uses strict C99 |
| Wasm/unicorn ran inside the supervisor | Fuel/instruction limits did not bound native runtime memory or compilation time | Separate jailed processes with an outer deadline and resource limits; Wasm linear memory and tables are bounded |
| Invalid hex was silently rewritten | `b82a000000c3xyz` was accepted as a program returning 42 | Reject non-hex text; permit whitespace only between bytes; require the emulator actually reaches the return sentinel |
| Experimental result handling assumed the old statuses | New resource/isolation failures could not be counted | E3 now records `output_limit`/`sandbox_error` and requires successful execution for program correctness |

The reusable Python API and CLI are in [execution.py](../../src/neural_compiler/bridge/execution.py)
and [cli.py](../../src/neural_compiler/cli.py). Regression coverage includes deadlines with partial
output/closed pipes, process reaping, output caps, explicit failures, host-file isolation, strict C99,
and Wasm fuel/memory/signature errors.

**Deliberate tradeoff:** cold per-request isolation replaces the unsafe warm Python worker.
The historical 0.07 ms measurement does **not** describe this executor. Recorded JSON results are
kept unchanged as historical evidence; E3 reruns use the new executors and last-position logits.
The E2 trusted-reference microbenchmarks are not a hardened-bridge latency gate.
On the audit host, 30 `print(6 * 7)` calls through the already-loaded Python API measured
**23.92 ms p50 / 25.38 ms p95**, including jail/interpreter startup. A partial-output timeout
returned `timeout` in 101.46 ms against a 100 ms deadline, instead of blocking for the guest's
whole response. These shared-host measurements exclude CLI/model startup and do not establish
an H100 or concurrent-serving SLO.

### Approach risks and the next development gates

1. **Keep Python first, but keep the conclusion provisional.** E1 compares handwritten programs
   with compiler output and unmatched libraries. Twelve fixed tasks and six prompted tool calls
   do not establish autonomous tool selection, held-out-family accuracy, or an advantage over
   the no-tool model. Use randomized instances, matched intrinsics/budgets, and both baselines.
2. **Finish containment before training or exposing a service.** Namespaces and rlimits alone
   are insufficient: seccomp, per-request cgroups/PID caps, an import policy, and an independent
   containment review remain prerequisites. A finite test suite cannot prove universal containment.
3. **Native protocol/cache-correct continuation now has a P0 implementation.** See the continuation
   below. A prefix-cache serving spike is still outstanding; do not assume live pause/resume wins.
4. **Measure the real objective.** Record full prompt-to-answer time, including isolation startup,
   compilation, result prefill, failed attempts, and repair turns; report p50/p95 and time per
   correct answer with uncertainty. Add warm pooling only after correctness and containment.
5. **Defer DSL/RL investment until these gates pass.** A typed DSL with arbitrary-precision host
   intrinsics is research, not an implemented low-latency compiler. Grammar/type validity is not
   semantic correctness.

### P0 continuation: native tool turns and live hybrid state

Implemented [protocol.py](../../src/neural_compiler/bridge/protocol.py) and
[session.py](../../src/neural_compiler/bridge/session.py):

- Token IDs are derived from the tokenizer and checked for single-token, distinct delimiters.
  Each sequence owns its own bounded monitor. Only one `run(code: str)` call is accepted at a
  time; malformed, nested, partial, and oversized calls fail before execution.
- Return turns are derived from the installed chat template, including assistant thinking
  boundaries. The real template includes an empty `<think>` block when thinking is disabled;
  the old whitepaper's handwritten transition omitted it.
- Results are JSON with status/stdout/stderr/returncode; angle brackets are escaped so guest
  output cannot become chat-control tokens. Response turns have a 2,048-token cap. Shortened
  output carries `truncated: true`; an envelope that cannot fit fails explicitly.
- Stop/EOS tokens remain pending and are prefilled once with the result. If a generation budget
  is exhausted, all sampled tokens are already cached and none are replayed.
- Offline tests exercise two serial calls on a real, tiny Qwen3.5 model with one linear-attention
  and one full-attention layer. Incremental logits match full-prefill reference logits within
  `atol=1e-6, rtol=1e-5`, with the same cache object retained. CPU checks use Torch reference
  kernels, not FLA/Triton; CUDA-kernel equivalence is not claimed.

The opt-in native Part C path is:

```bash
cd docs/review/experiments
python exp_loop.py --native
```

It uses the same supervised Python executor, permits five serial calls (including repairs),
and records structured protocol failures and end-to-end inference timings. It writes
`exp_native_results.json` separately from historical results. Tests include actual jailed
runtime-error recovery and a real locally cached Qwen tokenizer round trip; the latter skips
when absent and never downloads it. Importing the experiment no longer loads model weights.

**Not completed:** new 4B native accuracy/latency measurements, randomized held-out-family
evaluation with no-tool and Python-tool baselines, prefix-cached resubmission, continuous
batching, and P1 containment. Those remain the next gates before SFT/RL.

## Archived implementation updates (2026-11-12 through 2026-11-16)

Whole dated updates, including failures, approvals, spent ledgers and evidence
limits, are preserved verbatim in the [historical archive][direction-history-map].
They are history, not renewed experiment authority. Existing deep links land
on the corresponding archive entry below.

- <a id="2026-11-12-bounded-offline-evaluation-prerequisites"></a>[2026-11-12: bounded offline evaluation prerequisites][direction-history-001]
- <a id="2026-11-12-exact-boundary-cpu-hybrid-checkpoints"></a>[2026-11-12: exact-boundary CPU hybrid checkpoints][direction-history-002]
- <a id="2026-11-12-paired-casefamily-reporting"></a>[2026-11-12: paired case/family reporting][direction-history-003]
- <a id="2026-11-12-opt-in-syscall-filter-plumbing"></a>[2026-11-12: opt-in syscall-filter plumbing][direction-history-004]
- <a id="2026-11-12-source-only-import-policy-inventory"></a>[2026-11-12: source-only import-policy inventory][direction-history-005]
- <a id="2026-11-12-opt-in-delegated-cgroup-requests"></a>[2026-11-12: opt-in delegated cgroup requests][direction-history-006]
- <a id="2026-11-12-evaluation-correctness-beyond-qualification-blockers"></a>[2026-11-12: evaluation correctness beyond qualification blockers][direction-history-007]
- <a id="2026-11-12-serving-dependency-compatibility-prerequisite"></a>[2026-11-12: serving dependency compatibility prerequisite][direction-history-008]
- <a id="2026-11-12-repeated-stopping-diagnosis-and-continuation-safeguards"></a>[2026-11-12: repeated stopping diagnosis and continuation safeguards][direction-history-009]
- <a id="2026-11-12-actual-continuation-and-complete-model-mode-guards"></a>[2026-11-12: actual continuation and complete model-mode guards][direction-history-010]
- <a id="2026-11-12-checkpoint-identity-bound-to-the-initial-prefix"></a>[2026-11-12: checkpoint identity bound to the initial prefix][direction-history-011]
- <a id="2026-11-12-user-requested-wip-checkpoint-and-pause"></a>[2026-11-12: user-requested WIP checkpoint and pause][direction-history-012]
- <a id="2026-11-12-ci-repair-and-multi-family-offline-evaluation-prerequisites"></a>[2026-11-12: CI repair and multi-family offline evaluation prerequisites][direction-history-013]
- <a id="2026-11-12-bounded-checkpoint-store-and-offline-p0-serving-comparison-harness"></a>[2026-11-12: bounded checkpoint store and offline P0 serving comparison harness][direction-history-014]
- <a id="2026-11-12-in-jail-c99assembly-bridge-module-and-candidate-p1-policy-baselines"></a>[2026-11-12: in-jail C99/assembly bridge module and candidate P1 policy baselines][direction-history-015]
- <a id="2026-11-12-unified-jailed-wasmx86-bridge-wrappers-and-cli-policynative-entry-points"></a>[2026-11-12: unified jailed Wasm/x86 bridge wrappers and CLI policy/native entry points][direction-history-016]
- <a id="2026-11-12-uncertainty-intervals-paired-deltas-jailed-tcc-fast-path-and-import-pre-filter"></a>[2026-11-12: uncertainty intervals, paired deltas, jailed tcc fast path, and import pre-filter][direction-history-017]
- <a id="2026-11-12-unified-bridgepolicy-dispatcher-and-red-team-contract-suite"></a>[2026-11-12: unified BridgePolicy dispatcher and red-team contract suite][direction-history-018]
- <a id="2026-11-13-review-of-intervening-implementation-and-contract-repairs"></a>[2026-11-13: review of intervening implementation and contract repairs][direction-history-019]
- <a id="2026-11-13-failed-turn-boundaries-in-full-re-prefill-comparison"></a>[2026-11-13: failed-turn boundaries in full re-prefill comparison][direction-history-020]
- <a id="2026-11-13-impossible-evaluation-records-fail-before-aggregation"></a>[2026-11-13: impossible evaluation records fail before aggregation][direction-history-021]
- <a id="2026-11-13-stateless-model-identity-and-deterministic-ci-classification"></a>[2026-11-13: stateless model identity and deterministic CI classification][direction-history-022]
- <a id="2026-11-13-primary-sglang-compatibility-prerequisite-recovered"></a>[2026-11-13: primary SGLang compatibility prerequisite recovered][direction-history-023]
- <a id="2026-11-13-standalone-native-framing-budgets-reject-invalid-caps"></a>[2026-11-13: standalone native framing budgets reject invalid caps][direction-history-024]
- <a id="2026-11-13-cpu-continuation-identity-includes-generation-eos-settings"></a>[2026-11-13: CPU continuation identity includes generation EOS settings][direction-history-025]
- <a id="2026-11-13-jail-setup-consumes-the-execution-allowance"></a>[2026-11-13: jail setup consumes the execution allowance][direction-history-026]
- <a id="2026-11-13-checkpoint-capacity-failures-remain-matched-failed-cases"></a>[2026-11-13: checkpoint capacity failures remain matched failed cases][direction-history-027]
- <a id="2026-11-13-invalid-final-answer-formats-cannot-count-as-correct"></a>[2026-11-13: invalid final-answer formats cannot count as correct][direction-history-028]
- <a id="2026-11-13-target-checkpoint-storage-lower-bounds-metadata-only"></a>[2026-11-13: target checkpoint storage lower bounds, metadata only][direction-history-029]
- <a id="2026-11-13-explicit-adapter-snapshot-overrides-reach-the-comparison-helper"></a>[2026-11-13: explicit adapter snapshot overrides reach the comparison helper][direction-history-030]
- <a id="2026-11-13-target-loader-metadata-supports-the-existing-causal-interface"></a>[2026-11-13: target loader metadata supports the existing causal interface][direction-history-031]
- <a id="2026-11-13-pinned-sglang-api-and-checkpoint-source-evidence"></a>[2026-11-13: pinned SGLang API and checkpoint-source evidence][direction-history-032]
- <a id="2026-11-13-jail-startup-status-is-independent-of-guest-stderr"></a>[2026-11-13: jail startup status is independent of guest stderr][direction-history-033]
- <a id="2026-11-13-matched-synthetic-suites-validate-seeds-before-arithmetic"></a>[2026-11-13: matched synthetic suites validate seeds before arithmetic][direction-history-034]
- <a id="2026-11-13-checker-result-flags-must-satisfy-their-boolean-contract"></a>[2026-11-13: checker-result flags must satisfy their boolean contract][direction-history-035]
- <a id="2026-11-13-paired-comparison-effects-remain-visible-within-each-family"></a>[2026-11-13: paired comparison effects remain visible within each family][direction-history-036]
- <a id="2026-11-13-pinned-engine-sessions-are-an-integration-candidate-not-a-cache-proof"></a>[2026-11-13: pinned engine sessions are an integration candidate, not a cache proof][direction-history-037]
- <a id="2026-11-13-append-only-session-record-ownership-traced-at-the-pinned-source"></a>[2026-11-13: append-only session record ownership traced at the pinned source][direction-history-038]
- <a id="2026-11-13-reject-decode-budgets-before-touching-a-continuation-boundary"></a>[2026-11-13: reject decode budgets before touching a continuation boundary][direction-history-039]
- <a id="2026-11-13-snapshot-overrides-are-admitted-before-prefix-cache-work"></a>[2026-11-13: snapshot overrides are admitted before prefix-cache work][direction-history-040]
- <a id="2026-11-13-native-preparation-shares-the-execution-wall-allowance"></a>[2026-11-13: native preparation shares the execution wall allowance][direction-history-041]
- <a id="2026-11-16-python-importsource-preparation-consumes-the-same-allowance"></a>[2026-11-16: Python import/source preparation consumes the same allowance][direction-history-042]
- <a id="2026-11-16-cli-source-ingestion-stops-at-the-byte-budget-sentinel"></a>[2026-11-16: CLI source ingestion stops at the byte-budget sentinel][direction-history-043]
- <a id="2026-11-16-pinned-internal-stop-token-retention-is-source-confirmed"></a>[2026-11-16: pinned internal stop-token retention is source-confirmed][direction-history-044]
- <a id="2026-11-16-pinned-detokenization-separates-text-trimming-from-token-output"></a>[2026-11-16: pinned detokenization separates text trimming from token output][direction-history-045]
- <a id="2026-11-16-no-tool-records-cannot-include-execution-or-injected-tokens"></a>[2026-11-16: no-tool records cannot include execution or injected tokens][direction-history-046]
- <a id="2026-11-16-injected-totals-reconcile-with-per-call-response-tokens"></a>[2026-11-16: injected totals reconcile with per-call response tokens][direction-history-047]
- <a id="2026-11-16-execution-result-and-call-labels-use-the-closed-status-contract"></a>[2026-11-16: execution result and call labels use the closed status contract][direction-history-048]
- <a id="2026-11-16-pinned-response-assembly-distinguishes-delta-and-cumulative-ids"></a>[2026-11-16: pinned response assembly distinguishes delta and cumulative IDs][direction-history-049]
- <a id="2026-11-16-successful-execution-results-cannot-contain-failed-exits"></a>[2026-11-16: successful execution results cannot contain failed exits][direction-history-050]
- <a id="2026-11-16-pinned-pause-controls-are-global-server-controls"></a>[2026-11-16: pinned pause controls are global server controls][direction-history-051]
- <a id="2026-11-16-token-ids-are-validated-before-model-or-prefix-cache-work"></a>[2026-11-16: token IDs are validated before model or prefix-cache work][direction-history-052]
- <a id="2026-11-16-outer-workspace-io-failures-remain-explicit-execution-results"></a>[2026-11-16: outer workspace I/O failures remain explicit execution results][direction-history-053]
- <a id="2026-11-16-pinned-scheduler-emits-through-stop-token-deltas"></a>[2026-11-16: pinned scheduler emits through-stop token deltas][direction-history-054]
- <a id="2026-11-16-remaining-queue-gates-checked-against-current-resources"></a>[2026-11-16: remaining queue gates checked against current resources][direction-history-055]
- <a id="2026-11-16-synchronized-result-return-timing-prerequisite"></a>[2026-11-16: synchronized result-return timing prerequisite][direction-history-056]
- <a id="2026-11-16-matched-serving-deltas-including-family-effects"></a>[2026-11-16: matched serving deltas, including family effects][direction-history-057]
- <a id="2026-11-16-reject-expired-result-prefill-before-model-work"></a>[2026-11-16: reject expired result prefill before model work][direction-history-058]
- <a id="2026-11-16-per-family-serving-costs-share-the-aggregate-contract"></a>[2026-11-16: per-family serving costs share the aggregate contract][direction-history-059]
- <a id="2026-11-16-harmonic-fixture-wording-matches-exact-equivalence"></a>[2026-11-16: harmonic fixture wording matches exact equivalence][direction-history-060]
- <a id="2026-11-16-declare-configured-executors-without-changing-native-framing"></a>[2026-11-16: declare configured executors without changing native framing][direction-history-061]
- <a id="2026-11-16-retain-observed-prompt-size-separately-from-generated-tokens"></a>[2026-11-16: retain observed prompt size separately from generated tokens][direction-history-062]
- <a id="2026-11-16-reject-malformed-samples-before-terminal-boundary-mutation"></a>[2026-11-16: reject malformed samples before terminal-boundary mutation][direction-history-063]
- <a id="2026-11-16-enforce-decoder-callbackresult-conformance-before-scoring"></a>[2026-11-16: enforce decoder callback/result conformance before scoring][direction-history-064]
- <a id="2026-11-16-invalidate-sessions-after-potentially-mutating-model-failure"></a>[2026-11-16: invalidate sessions after potentially mutating model failure][direction-history-065]
- <a id="2026-11-16-admit-only-valid-model-logit-column-samples"></a>[2026-11-16: admit only valid model-logit column samples][direction-history-066]
- <a id="2026-11-16-capture-independent-serving-logit-evidence"></a>[2026-11-16: capture independent serving logit evidence][direction-history-067]
- <a id="2026-11-16-identify-the-captured-serving-logit-prefix"></a>[2026-11-16: identify the captured serving logit prefix][direction-history-068]
- <a id="2026-11-16-validate-causal-logit-shape-before-healthy-cache-commitment"></a>[2026-11-16: validate causal logit shape before healthy cache commitment][direction-history-069]
- <a id="2026-11-16-preflight-serving-settings-before-factory-side-effects"></a>[2026-11-16: preflight serving settings before factory side effects][direction-history-070]
- <a id="2026-11-16-distinguish-token-limit-cuts-from-malformed-call-termination"></a>[2026-11-16: distinguish token-limit cuts from malformed call termination][direction-history-071]
- <a id="2026-11-16-reject-premature-decoder-length-claims"></a>[2026-11-16: reject premature decoder length claims][direction-history-072]
- <a id="2026-11-16-reject-invalid-template-ids-before-factory-admission"></a>[2026-11-16: reject invalid template IDs before factory admission][direction-history-073]
- <a id="2026-11-16-complete-sampler-factory-input-preflight"></a>[2026-11-16: complete sampler-factory input preflight][direction-history-074]
- <a id="2026-11-16-reject-empty-templates-and-reassess-remaining-gates"></a>[2026-11-16: reject empty templates and reassess remaining gates][direction-history-075]

## Archived implementation updates (2026-11-17 through 2026-11-19)

Whole dated updates from November 17–19, including failed checks, spent
ledgers, source reviews and evidence limits, are preserved verbatim in the
[2026-11-17 through 2026-11-19 historical archive][direction-history-17-19-map].
They are history, not renewed experiment authority. Existing deep links land
on the corresponding archive entry below.

- <a id="2026-11-17-reject-nonfinite-greedy-selections-before-token-commitment"></a>[2026-11-17: reject nonfinite greedy selections before token commitment][direction-history-076]
- <a id="2026-11-17-keep-trusted-exec-failures-out-of-guest-error-outcomes"></a>[2026-11-17: keep trusted exec failures out of guest error outcomes][direction-history-077]
- <a id="2026-11-17-pin-offline-tokenizer-evidence-and-recheck-next-milestones"></a>[2026-11-17: pin offline tokenizer evidence and recheck next milestones][direction-history-078]
- <a id="2026-11-17-reject-reused-task-labels-with-mismatched-observed-text"></a>[2026-11-17: reject reused task labels with mismatched observed text][direction-history-079]
- <a id="2026-11-17-preserve-configured-budgets-in-independently-paired-evidence"></a>[2026-11-17: preserve configured budgets in independently paired evidence][direction-history-080]
- <a id="2026-11-17-persist-validated-offline-case-evidence"></a>[2026-11-17: persist validated offline case evidence][direction-history-081]
- <a id="2026-11-17-replay-matched-reports-through-the-public-cli"></a>[2026-11-17: replay matched reports through the public CLI][direction-history-082]
- <a id="2026-11-17-reject-invalid-observed-serving-work"></a>[2026-11-17: reject invalid observed serving work][direction-history-083]
- <a id="2026-11-17-persist-exact-task-specifications-without-executable-checkers"></a>[2026-11-17: persist exact task specifications without executable checkers][direction-history-084]
- <a id="2026-11-17-recheck-saved-outcomes-against-exact-references"></a>[2026-11-17: recheck saved outcomes against exact references][direction-history-085]
- <a id="2026-11-17-persist-complete-cpu-serving-observations-without-pickle"></a>[2026-11-17: persist complete CPU serving observations without pickle][direction-history-086]
- <a id="2026-11-17-replay-saved-serving-reports-through-the-public-cli"></a>[2026-11-17: replay saved serving reports through the public CLI][direction-history-087]
- <a id="2026-11-17-reject-serving-pairs-with-known-prompt-length-mismatches"></a>[2026-11-17: reject serving pairs with known prompt-length mismatches][direction-history-088]
- <a id="2026-11-17-explicitly-check-recorded-same-boundary-cpu-logits"></a>[2026-11-17: explicitly check recorded same-boundary CPU logits][direction-history-089]
- <a id="2026-11-17-opt-in-numerical-checks-during-serving-report-replay"></a>[2026-11-17: opt-in numerical checks during serving-report replay][direction-history-090]
- <a id="2026-11-17-reject-boolean-evaluation-times-before-scoring"></a>[2026-11-17: reject boolean evaluation times before scoring][direction-history-091]
- <a id="2026-11-17-share-strict-timeout-admission-across-execution-tiers"></a>[2026-11-17: share strict timeout admission across execution tiers][direction-history-092]
- <a id="2026-11-17-reject-non-callable-stop-callbacks-before-hybrid-state-work"></a>[2026-11-17: reject non-callable stop callbacks before hybrid state work][direction-history-093]
- <a id="2026-11-17-inspect-declared-developmentevaluation-task-overlaps-offline"></a>[2026-11-17: inspect declared development/evaluation task overlaps offline][direction-history-094]
- <a id="2026-11-17-optionally-include-task-cohort-inventory-during-report-replay"></a>[2026-11-17: optionally include task-cohort inventory during report replay][direction-history-095]
- <a id="2026-11-17-preflight-direct-adapter-sampler-overrides"></a>[2026-11-17: preflight direct adapter sampler overrides][direction-history-096]
- <a id="2026-11-17-prepare-opt-in-kernel-cgroup-pid-and-memory-checks"></a>[2026-11-17: prepare opt-in kernel cgroup PID and memory checks][direction-history-097]
- <a id="2026-11-17-guard-live-configuration-without-tensor-version-counters"></a>[2026-11-17: guard live configuration without tensor version counters][direction-history-098]
- <a id="2026-11-17-remaining-milestone-gates-after-the-new-source-prerequisites"></a>[2026-11-17: remaining milestone gates after the new source prerequisites][direction-history-099]
- <a id="2026-11-17-account-for-independently-materialized-checkpoint-logits"></a>[2026-11-17: account for independently materialized checkpoint logits][direction-history-100]
- <a id="2026-11-17-enforce-the-frozen-syscall-policys-declared-tuple-input"></a>[2026-11-17: enforce the frozen syscall policy's declared tuple input][direction-history-101]
- <a id="2026-11-17-bounded-trusted-python-startup-syscall-observations"></a>[2026-11-17: bounded trusted Python startup syscall observations][direction-history-102]
- <a id="2026-11-17-reject-unrepresentable-native-runtime-work-counters"></a>[2026-11-17: reject unrepresentable native runtime work counters][direction-history-103]
- <a id="2026-11-17-apply-counter-admission-to-shared-bridge-policies"></a>[2026-11-17: apply counter admission to shared bridge policies][direction-history-104]
- <a id="2026-11-17-trusted-native-tier-runtime-syscall-summaries"></a>[2026-11-17: trusted native-tier runtime syscall summaries][direction-history-105]
- <a id="2026-11-17-prepare-a-bounded-trusted-cpu-bandwidth-probe"></a>[2026-11-17: prepare a bounded trusted CPU-bandwidth probe][direction-history-106]
- <a id="2026-11-17-remaining-gates-after-the-native-and-cpu-prerequisites"></a>[2026-11-17: remaining gates after the native and CPU prerequisites][direction-history-107]
- <a id="2026-11-17-reject-incomplete-live-forward-cache-boundaries"></a>[2026-11-17: reject incomplete live-forward cache boundaries][direction-history-108]
- <a id="2026-11-17-preserve-generated-answer-content-and-exact-eos-boundaries"></a>[2026-11-17: preserve generated answer content and exact EOS boundaries][direction-history-109]
- <a id="2026-11-17-validate-configured-eos-ids-before-prefill"></a>[2026-11-17: validate configured EOS IDs before prefill][direction-history-110]
- <a id="2026-11-17-pinned-pause-controls-are-not-an-exact-tool-boundary"></a>[2026-11-17: pinned pause controls are not an exact tool boundary][direction-history-111]
- <a id="2026-11-18-distinguish-input-construction-from-a-mutating-forward"></a>[2026-11-18: distinguish input construction from a mutating forward][direction-history-112]
- <a id="2026-11-18-pinned-observer-hook-is-a-more-relevant-integration-candidate"></a>[2026-11-18: pinned observer hook is a more relevant integration candidate][direction-history-113]
- <a id="2026-11-18-observer-capture-is-after-penalties-not-inherently-raw"></a>[2026-11-18: observer capture is after penalties, not inherently raw][direction-history-114]
- <a id="2026-11-18-expose-existing-jailed-wasmhex-tiers-through-the-cli"></a>[2026-11-18: expose existing jailed Wasm/hex tiers through the CLI][direction-history-115]
- <a id="2026-11-18-expose-bounded-runtime-work-controls-without-new-defaults"></a>[2026-11-18: expose bounded runtime work controls without new defaults][direction-history-116]
- <a id="2026-11-18-separate-jailed-runtime-import-failures-from-guest-errors"></a>[2026-11-18: separate jailed runtime import failures from guest errors][direction-history-117]
- <a id="2026-11-18-snapshot-the-frozen-dispatch-policys-import-allowlist"></a>[2026-11-18: snapshot the frozen dispatch policy's import allowlist][direction-history-118]
- <a id="2026-11-18-enforce-immutable-typed-call-histories-in-case-evidence"></a>[2026-11-18: enforce immutable typed call histories in case evidence][direction-history-119]
- <a id="2026-11-18-validate-serving-token-histories-before-evidence-allocation"></a>[2026-11-18: validate serving token histories before evidence allocation][direction-history-120]
- <a id="2026-11-18-archive-whole-historical-updates-without-losing-evidence"></a>[2026-11-18: archive whole historical updates without losing evidence][direction-history-121]
- <a id="2026-11-19-close-false-positive-scoring-in-the-native-experiment-path"></a>[2026-11-19: close false-positive scoring in the native experiment path][direction-history-122]
- <a id="2026-11-19-preserve-finite-native-call-caps-and-token-limit-classification"></a>[2026-11-19: preserve finite native call caps and token-limit classification][direction-history-123]
- <a id="2026-11-19-include-prompt-framing-in-native-total-latency"></a>[2026-11-19: include prompt framing in native total latency][direction-history-124]
- <a id="2026-11-19-reconcile-token-counts-in-serving-logit-replay"></a>[2026-11-19: reconcile token counts in serving logit replay][direction-history-125]
- <a id="2026-11-19-make-evaluation-intervals-independent-of-record-order"></a>[2026-11-19: make evaluation intervals independent of record order][direction-history-126]
- <a id="2026-11-19-cap-evaluation-turns-before-sampling"></a>[2026-11-19: cap evaluation turns before sampling][direction-history-127]
- <a id="2026-11-19-apply-the-store-cap-before-copying-a-serving-snapshot"></a>[2026-11-19: apply the store cap before copying a serving snapshot][direction-history-128]
- <a id="2026-11-19-copy-stateless-serving-logits-only-when-releasing-a-session"></a>[2026-11-19: copy stateless serving logits only when releasing a session][direction-history-129]
- <a id="2026-11-19-release-comparison-state-before-the-next-mode"></a>[2026-11-19: release comparison state before the next mode][direction-history-130]
- <a id="2026-11-19-group-validated-offline-report-pairs-once"></a>[2026-11-19: group validated offline report pairs once][direction-history-131]
- <a id="2026-11-19-avoid-reconstructing-unused-cpu-logits-during-report-replay"></a>[2026-11-19: avoid reconstructing unused CPU logits during report replay][direction-history-132]
- <a id="2026-11-19-apply-recorded-logit-tolerances-in-float64"></a>[2026-11-19: apply recorded logit tolerances in float64][direction-history-133]
- <a id="2026-11-19-reject-stale-final-logit-boundaries-during-numerical-replay"></a>[2026-11-19: reject stale final-logit boundaries during numerical replay][direction-history-134]

## Recent implementation updates (2026-12-12 onward)

### 2026-12-12: project state review and P0/P1 gap audit

A full repository audit at `b258d38` (`main`, clean worktree, hosted
[Development Baseline CI][review-2026-12-12-ci] green on Python 3.10 and 3.12
CPU with **653 passed, 3 skipped**) confirmed strong offline verification
discipline across 16 source modules and 14 test suites, alongside an offline
hardening plateau: none of the P0/P1 real-hardware, real-model, or real-serving
gates have moved since the historical 2026-11-11 experiments.

| Phase | Implemented & tested offline | Remaining real-world gate |
|---|---|---|
| **P0** | Per-request `bwrap` isolation with private startup handshake, `QwenToolProtocol`, `LiveSession` + bounded LRU `CheckpointStore`, 3-mode CPU serving comparison, `EvaluationHarness` (`no_tool` / `python_tool` / `current_best`), 5 synthetic generators, strict schema-v1 evidence/task I/O and CLI replay. | No reusable CLI/runner for matched HF model execution or task-cohort export; no accepted ~100–200 task held-out cohort; no new `Qwen/Qwen3.5-4B` native-protocol run; cold jailed Python (~24 ms p50) remains above the $\le 1$ H100 decode-step target; no real GPU serving spike. |
| **P1** | `run_c` (`gcc` C99 / `tcc`), `run_asm`, jailed `run_wat`/`run_hex`, `BridgePolicy`, opt-in `libseccomp` BPF export (`seccomp.py`), opt-in delegated `cgroup2` requests (`cgroups.py`), static AST import triage (`imports.py`). | 3 real kernel `cgroup2` probes remain skipped (read-only host `/sys/fs/cgroup`, no delegated subtree); no accepted production syscall/import policy; C/asm compilation phase runs without seccomp. |
| **P2–P3** | None. | Requires P0/P1 gates, trajectory collection, and batched/stochastic rollout support (`LiveSession` is currently batch-1 greedy). |
| **P4–P5** | Pinned SGLang source review (`297e54fd`) identified ZMQ pause boundary and post-penalty observer risks. | Deferred behind P0/P1; no isolated SGLang/vLLM environment adopted or qualified on Qwen3.5 hybrid caches. |

**Concrete code-level observations (no code modified in this review):**

- **Multi-CPython jail startup overhead ([execution.py][review-2026-12-12-exec]:290-310):**
  `run_jailed` spawns `/usr/bin/python3 -I -c _LAUNCHER` inside `bwrap` before
  `execv`-ing guest Python, and adds a third Python wrapper (`_CGROUP_LAUNCHER`)
  when cgroups are active. Replacing both tiny wrappers with a small static C
  launcher binary is the cleanest way to cut cold isolation latency without
  reintroducing unsafe warm worker sharing.
- **Static import syntax error classification ([execution.py][review-2026-12-12-exec]:391-401, [test_execution.py][review-2026-12-12-test-exec]:550-552):**
  When `allowed_imports` is active, a guest `SyntaxError` currently returns
  `sandbox_error` (explicitly asserted by `test_run_python_static_import_policy_prefilter`),
  which conflates repairable guest syntax errors with host isolation failures.
  Any reclassification requires an explicit contract and test update.
- **Single-tool protocol surface ([protocol.py][review-2026-12-12-proto]:13-25, 108-124):**
  `QwenToolProtocol` is locked to `run(code)` even though [native.py][review-2026-12-12-native]
  already exposes 5 jailed tiers under `BridgePolicy`.
- **Compile-phase containment & sanitizers ([native.py][review-2026-12-12-native]:70-77, 107-127):**
  `_compile_and_run` applies `seccomp` only to binary execution, not to
  `compile_command`, and `BridgePolicy` has no optional ASan/UBSan mode for
  strict C99 training/evaluation checks.
- **Batch-1 greedy session limit ([session.py][review-2026-12-12-session]:191-275):**
  `LiveSession` supports deterministic P0 evaluation/logit checks, but P2/P3
  trajectory collection and GRPO rollouts will require stochastic sampling and
  log-probability/batched support.
- **Reading-map archive threshold:** This document now exceeds the ~2,500-line
  archive guideline in [AGENTS.md][review-2026-12-12-agents] and should archive
  the 2026-11-17 through 2026-11-19 block in a dedicated maintenance pass.

**Prioritized next sequence:**

1. **P0 bounded `Qwen3.5-4B` native baseline:** Add reusable task-cohort export
   and a bounded matched-evaluation runner (tested offline on tiny CPU fixtures)
   so an approved ~100–200 task cohort can run matched `no_tool` vs.
   `python_tool` on `Qwen/Qwen3.5-4B` (CUDA/FLA) and persist schema-v1 evidence.
2. **P0 cold-jail latency reduction:** Replace `_LAUNCHER`/`_CGROUP_LAUNCHER`
   with a minimal static C launcher and re-measure p50/p95 cold execution latency.
3. **P1 kernel containment qualification:** Run the 3 skipped `cgroup2` probes
   under an owner-delegated writable subtree and freeze audited seccomp policies
   covering both compile and execute stages.
4. **P5 serving runtime selection:** Qualify an isolated hybrid-cache serving
   runtime (SGLang or vLLM) on Qwen3.5 before scaling P2/P3 rollouts.

Documentation-only audit update; scoped links and anchors verified, and the
unchanged **653 passed, 3 skipped** code suite was not rerun.

[review-2026-12-12-ci]: https://github.com/venim1103/neural-compiler/actions/runs/44545790381
[review-2026-12-12-exec]: ../../src/neural_compiler/bridge/execution.py
[review-2026-12-12-test-exec]: ../../tests/test_execution.py
[review-2026-12-12-proto]: ../../src/neural_compiler/bridge/protocol.py
[review-2026-12-12-native]: ../../src/neural_compiler/bridge/native.py
[review-2026-12-12-session]: ../../src/neural_compiler/bridge/session.py
[review-2026-12-12-agents]: ../../AGENTS.md

### 2026-12-12: held-out synthetic families, matched runner, and real-kernel CI qualification

Completed two foundational P0/P1 prerequisites:

1. **Held-out families & matched model runner (`a68365c`, [CI #49022667455][ci-runner-2026-12-12]):**
   Added 5 disjoint deterministic families (`gcd_lcm_pair`, `fibonacci_mod`,
   `polynomial_eval_mod`, `divisor_sum`, `continued_fraction`) under
   `HELD_OUT_FAMILIES` + `ALL_SYNTHETIC_FAMILIES` (`eval/families.py`), added
   `eval/runner.py` (`export_task_cohort`, `make_device_synchronizer`,
   `load_local_causal_lm` enforcing `trust_remote_code=False` and
   `local_files_only=True`, and `run_matched_model`), exposed `--export-tasks`
   and `--run-eval` in `cli.py`, and verified end-to-end offline parity on the
   tiny CPU hybrid model (`tests/test_eval_runner.py`).
2. **Expanded GitHub Actions CI with real `bwrap`, `seccomp`, and `cgroup2` qualification ([mcp-ci-test #49023627314][ci-cgroup-2026-12-12]):**
   Diagnosed why 50 jailed/seccomp/native tests skipped on `ubuntu-24.04`
   runners (`bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted` under
   Ubuntu 24.04 AppArmor `unprivileged_userns` restrictions). Updated
   `.github/workflows/ci.yml` to install `apparmor-utils`, `bubblewrap`,
   `clang`, `lld`, `tcc`, `wabt`, and `libseccomp2`, load the standard
   `/etc/apparmor.d/bwrap` userns profile, assert
   `bubblewrap_namespaces is True` in `smoke.py --toolchain`, run
   `verify_whitepaper.py` on Python 3.12, and run a dedicated
   `Linux cgroup2 Containment Probes (Python 3.12)` job with an ephemeral
   delegated `/sys/fs/cgroup/neural-compiler-ci` subtree (`+cpu +memory +pids`)
   enforcing zero skips across `test_cgroups.py`, `test_seccomp.py`,
   `test_execution.py`, `test_native_bridge.py`, `test_experiment_executors.py`,
   and `test_red_team_contracts.py`.

**Next concrete step:** Replace the Python `_LAUNCHER` and `_CGROUP_LAUNCHER`
wrappers in `bridge/execution.py` with a minimal compiled C launcher to cut
cold per-request isolation latency while preserving exact startup-handshake,
seccomp (`fcntl` `F_DUPFD_CLOEXEC`), and cgroup-membership contracts.

[ci-runner-2026-12-12]: https://github.com/venim1103/neural-compiler/actions/runs/49022667455
[ci-cgroup-2026-12-12]: https://github.com/venim1103/neural-compiler/actions/runs/49023627314

### 2026-12-12: compiled native C launcher for cold-jail startup reduction

Replaced the intermediate Python `_LAUNCHER` and `_CGROUP_LAUNCHER` scripts
with a minimal compiled C launcher (`src/neural_compiler/bridge/launcher.py`,
mounted read-only at `/.neural-compiler-launcher`), compiled lazily once per
process via host `gcc`/`clang` (`-O2 -Wall -Wextra -Werror`) with transparent
fallback to the Python wrappers when no C compiler is available.

- **Exact syscall & isolation compatibility:** Uses `fcntl(0, F_DUPFD_CLOEXEC, 3)`,
  `open("/dev/null", O_RDONLY)`, `setrlimit`/`prlimit64`, and `FD_CLOEXEC` on
  the cgroup status descriptor—passing all real-jail, `libseccomp2`, and
  delegated `cgroup2` probes with zero skips ([mcp-ci-test #49024565305][ci-launcher-2026-12-12]).
- **Verification (`tests/test_launcher.py`):** Verified compiler caching,
  no-compiler Python fallback, exact rlimit/stdout parity with the Python
  launcher inside `bwrap`, and lower 10-call median cold latency for the native
  C launcher vs. the Python wrapper on the CI runner.

[ci-launcher-2026-12-12]: https://github.com/venim1103/neural-compiler/actions/runs/49024565305

### 2026-12-12: multi-tier protocol, compile seccomp/UBSan, and real cgroup2 CI fix

Completed the concrete P1/bridge audit upgrades and fixed a silent CI masking
bug in the `cgroup2` qualification job:

- **CI `pipefail` & cgroup2 common-ancestor fix (`.github/workflows/ci.yml`, [mcp-ci-test #49025627063][ci-multitier-2026-12-12]):**
  Inspecting Run `#49025100164` logs revealed that `pytest ... | tee` without
  `set -o pipefail` had masked 3 `Permission denied` failures in
  `test_opt_in_kernel_cgroup_limits` (which also affected earlier runs
  `#49023627314` and `#49024565305`). Root cause: the runner lived in root-owned
  `system.slice`, so migrating into a sibling `/sys/fs/cgroup/neural-compiler-ci`
  lacked write permission on the common ancestor `/sys/fs/cgroup`. Added
  `set -euo pipefail` to all piped CI steps and restructured delegation into
  `/sys/fs/cgroup/neural-compiler-ci/{supervisor,requests}` (owned by the runner
  user, moving `$$` into `supervisor` before `pytest`). All 3 real kernel
  `cgroup2` probes (`pids`, `memory`, `cpu`) and all containment tests then
  genuinely passed with zero skips.
- **Multi-tier native tool protocol & harness (`bridge/protocol.py`, `eval/harness.py`, `tests/test_protocol.py`):**
  Added `ToolCall.language`, `build_run_tool()`, optional `<parameter=language>`
  parsing in either parameter order, and `allowed_languages`/`language_executor`
  support in `EvaluationHarness` while keeping single-tier `run(code)` Python
  behavior unchanged.
- **Compile-phase seccomp & UBSan (`bridge/native.py`, `bridge/seccomp.py`, `tests/test_native_bridge.py`):**
  Added `compile_seccomp` and `c_sanitizer="ubsan"` (`-fsanitize=undefined
  -fno-sanitize-recover=all`) to `run_c`/`run_asm`/`BridgePolicy`, plus
  `CANDIDATE_TCC_COMPILE_SYSCALLS` / `candidate_tcc_compile_policy()`. Verified
  inside real `bwrap` jails that UBSan traps signed integer overflow and `tcc`
  compiles and executes under separate compile/run seccomp policies.
- **Repairable Python syntax errors (`bridge/execution.py`, `tests/test_execution.py`):**
  Reclassified AST `SyntaxError` under `allowed_imports` from `sandbox_error` to
  `compile_error`, preserving repairable feedback in `EvaluationHarness`.

[ci-multitier-2026-12-12]: https://github.com/venim1103/neural-compiler/actions/runs/49025627063

### 2026-12-12: audit cleanup for runner languages, launcher fallback, and CLI preflight

Resolved four edge cases identified during line-by-line review of the day's
commits ([mcp-ci-test #49026130767][ci-cleanup-2026-12-12]):

- **Non-Python & multi-tier `current_best` wiring (`eval/runner.py`, `tests/test_eval_runner.py`):**
  `run_matched_model` now passes `allowed_languages` (and optional
  `current_best_languages` / `current_best_language_executor`) to the
  `current_best` `EvaluationHarness` so non-Python runs advertise and parse
  their language properly.
- **Launcher timeout fallback & deadline accounting (`bridge/launcher.py`, `bridge/execution.py`, `tests/test_launcher.py`):**
  Caught `subprocess.SubprocessError` (including `TimeoutExpired`) alongside
  `OSError` when compiling the C launcher, cleared `errno = 0` before
  `write(membership_fd, "0", 1)` in `run_cgroup`, and moved
  `get_native_launcher()` ahead of `remaining = deadline - time.monotonic()` so
  first-call compile setup is charged to the request wall budget.
- **CLI `--output` preflight (`cli.py`, `tests/test_eval_runner.py`):**
  `--run-eval` now rejects missing parent directories or directory targets
  before loading the model.

[ci-cleanup-2026-12-12]: https://github.com/venim1103/neural-compiler/actions/runs/49026130767

### 2026-12-12: stochastic sampling, logprobs, and masked trajectory collection (P2/P3 prerequisite)

Added deterministic stochastic sampling, per-token logprob capture, and masked
trajectory collection so P2 SFT cold-start and P3 GRPO execution-reward RL can
operate directly on verified multi-call `LiveSession` rollouts
([mcp-ci-test #49027060313][ci-traj-2026-12-12]):

- **Sampling & logprobs (`bridge/session.py`, `bridge/__init__.py`):** Added
  `SamplingConfig(temperature, top_p, top_k, seed)` (defaulting to exact greedy
  `temperature=0.0`), optional per-token float32 `log_softmax` capture
  (`record_logprobs`), and exact `loss_mask` tracking (`0` on prompt and
  injected `<tool_response>` tokens, `1` on model-generated tokens) without
  altering greedy or CPU checkpoint contracts.
- **Trajectory collector & reward scorer (`eval/trajectories.py`, `eval/__init__.py`, `tests/test_trajectories.py`):**
  Added `RewardConfig`, `compute_execution_reward`, `TrajectoryRecord`,
  `collect_trajectories`, `filter_sft_trajectories`, and strict schema-v1 JSONL
  `dump_trajectories`/`load_trajectories` (validating `schema_version`,
  duplicate keys, nonfinite numbers, and exact `loss_mask`/`token_logprobs`
  alignment). Verified on Python 3.10/3.12 Pytest and zero-skip Linux `cgroup2`
  containment CI.

[ci-traj-2026-12-12]: https://github.com/venim1103/neural-compiler/actions/runs/49027060313

### 2026-12-13: masked SFT, GRPO objectives, pure-PyTorch LoRA, and trajectory CLI (P2/P3 core)

Implemented the dependency-free P2/P3 training stack and trajectory-collection
CLI entry point, verified on Python 3.10/3.12 Pytest & Ruff and zero-skip Linux
`cgroup2` containment CI ([mcp-ci-test #49049296272][ci-train-2026-12-13]):

- **Masked SFT & GRPO (`train/objectives.py`, `tests/test_training.py`):**
  Added `masked_sft_loss`, `compute_group_advantages` (per-case group
  normalization with zero-variance guard), and `grpo_loss` (clipped policy-ratio
  surrogate against recorded `token_logprobs` plus optional Schulman k3 KL
  penalty against `ref_model`), strictly excluding prompt and injected
  `<tool_response>` positions (`loss_mask == 0`) with verified zero gradient
  sensitivity on masked trailing tool tokens.
- **Pure-PyTorch LoRA (`train/lora.py`, `train/__init__.py`):**
  Added `LoRAConfig`, `LoRALinear`, `inject_lora`, `lora_parameters`,
  `lora_state_dict`, `save_lora_weights`, `load_lora_weights` (safetensors with
  strict metadata/key/shape checks), `merge_lora`, and
  `count_trainable_parameters` targeting `Qwen3.5` full-attention and Gated
  DeltaNet projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`,
  `in_proj_z`, `out_proj`) with zero new dependencies. Verified 4-step SFT NLL
  reduction, exact save/reload logit parity, and zero-overhead merge parity on
  the tiny CPU hybrid model.
- **Trajectory collection CLI (`cli.py`):**
  Added `--collect-trajectories` with `--model`, `--output`, `--num-rollouts`,
  `--temperature`, `--top-p`, `--top-k`, `--seed`, `--path`, `--sft-only`,
  `--require-tool-call`, and output-path preflight prior to model loading.

[ci-train-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49049296272

### 2026-12-13: bounded LoRA SFT/GRPO training loops and `--lora` CLI integration

Completed the end-to-end offline P2/P3 training and adapter-evaluation loop,
verified green across Python 3.10/3.12 Pytest & Ruff and zero-skip Linux
`cgroup2` containment CI ([mcp-ci-test #49049943433][ci-loops-2026-12-13]):

- **Training loops (`train/loops.py`, `train/__init__.py`):**
  Added `TrainConfig`, `TrainStepMetrics`, `TrainSummary`, `run_sft_training`,
  and `run_grpo_training` with deterministic epoch shuffling, complete
  `case_id` group preservation for GRPO microbatches, gradient accumulation,
  gradient-norm clipping, optional `ref_model` KL penalty, and safetensors
  adapter persistence (returning models cleanly to `eval()` mode).
- **Adapter loading & CLI (`eval/runner.py`, `cli.py`, `tests/test_training.py`):**
  Extended `load_local_causal_lm` with `lora_path` and `merge_adapter=True`
  for zero-overhead merged inference; exposed `--train-sft`, `--train-grpo`,
  `--lora`, and `--no-merge-lora` in `cli.py` with strict flag guards and
  output preflight. Verified SFT convergence, SFT-to-GRPO adapter chaining with
  KL > 0, and exact merged vs. unmerged LoRA logit parity on the tiny CPU
  hybrid model.

[ci-loops-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49049943433

### 2026-12-13: online iterative GRPO driver and GPU/Colab CLI runbook

Added the P3 online iterative GRPO driver and end-to-end GPU/Colab CLI
documentation, verified across Python 3.10/3.12 Ruff, Pytest, Shellcheck, and
zero-skip Linux `cgroup2` containment CI ([mcp-ci-test #49051086225][ci-online-2026-12-13]):

- **Online GRPO driver (`train/online.py`, `train/__init__.py`):**
  Added `OnlineGRPOConfig`, `OnlineGRPOIterationMetrics`, `OnlineGRPOSummary`,
  and `run_online_grpo` running deterministic per-iteration task sampling,
  `collect_trajectories(..., record_logprobs=True)` in `eval()` mode, group-preserving
  masked `grpo_loss` updates with one persistent `AdamW` across rounds (skipping
  zero-active-token rounds safely), optional frozen `ref_model` KL, safetensors
  LoRA export, and optional JSONL rollout logging.
- **CLI & runbook (`cli.py`, `README.md`, `tests/test_training.py`):**
  Exposed `--train-online-grpo` with `--iterations`, `--tasks-per-iter`, and
  `--rollout-log` plus strict flag guards and output preflight; added the
  6-step GPU/Colab CLI workflow to `README.md`. Verified multi-iteration online
  GRPO with `kl_beta > 0`, JSONL rollout round-trip, and CLI guards on the tiny
  CPU hybrid model.

[ci-online-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49051086225

### 2026-12-13: P4 research track (R1 typed surface DSL -> WAT and R2 constrained decoding)

Implemented the P4 middle-level IR compiler and non-mutating constrained
decoding hook, verified green across Python 3.10/3.12 Ruff, Pytest, Shellcheck,
Whitepaper Numerical Audit, Offline Smoke, and zero-skip Linux `cgroup2`
containment CI ([mcp-ci-test #49051773226][ci-ir-2026-12-13]):

- **R1 typed surface DSL -> WAT (`ir/dsl.py`, `ir/__init__.py`, `cli.py`):**
  Parses a compact `i64` Python-subset (functions, `if`/`elif`/`else`, `while`,
  `for ... in range(...)`, `break`/`continue`, tuple swaps, Python-compatible
  floor division/modulo, and lowered Wasm intrinsics `powmod`, `gcd`, `lcm`,
  `modinv`, `isqrt`, `comb`, `fibmod`, `abs`, `min`, `max`), emits valid WAT
  exporting `solve() -> i64`, and executes via the jailed Wasmtime worker
  (`--run-dsl`, `--wat-fuel`, `--emit-wat`).
- **R2 constrained decoding (`ir/constraints.py`, `bridge/session.py`):**
  Added an optional `logit_processor` hook to `LiveSession` that masks logits
  before sampling without mutating raw `self.logits`, plus
  `AllowedTokenSetConstraint`, `PrefixSequenceConstraint`,
  `ToolCallSyntaxConstraint`, and `WatLexicalConstraint`.
- **Verification & status (`tests/test_ir_dsl.py`, `AGENTS.md`):**
  Verified exact Python parity across algorithmic tasks in real `bwrap` +
  `wasmtime` jails, fuel-exhaustion timeouts, compile errors, CLI round-trip,
  and constrained logit enforcement on the tiny CPU hybrid model; updated
  `AGENTS.md` `Current Work` through P0–P4.

[ci-ir-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49051773226

### 2026-12-13: wire `dsl` tier and R2 constrained decoding across eval, trajectories, and GRPO

Connected P4 (`dsl` execution tier + `ToolCallSyntaxConstraint`) end-to-end
into the bridge dispatcher, matched evaluation runner, trajectory collector,
online GRPO driver, and CLI, verified green across all 3 CI jobs
([mcp-ci-test #49052854270][ci-p4-wire-2026-12-13]):

- **Bridge & policy dispatch (`bridge/native.py`, `tests/test_red_team_contracts.py`):**
  Added `"dsl"` to `Language` / `ALL_LANGUAGES` and `execute_program()`,
  forwarding `BridgePolicy.wat_fuel`, `timeout`, `output_limit`, `seccomp`,
  and `cgroup` to `ir.dsl.run_dsl`.
- **Constrained decoding across eval/RL (`eval/runner.py`, `eval/trajectories.py`, `train/online.py`, `cli.py`, `tests/test_ir_dsl.py`):**
  Added `tool_logit_processor` / `current_best_logit_processor` to
  `run_matched_model` (keeping `no_tool` unconstrained) and `logit_processor`
  to `collect_trajectories` and `run_online_grpo`; exposed `"dsl"` in
  `--current-best-lang`, plus `--languages` and `--constrain-tool-syntax` in
  `cli.py`.

[ci-p4-wire-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49052854270

### 2026-12-13: archive 2026-11-17 through 2026-11-19 historical updates

Moved **59 complete dated updates** (November 17–19) verbatim into the
[2026-11-17 through 2026-11-19 historical archive][direction-history-17-19-map]
so `PROJECT_DIRECTION.md` stays compact (~1,000 lines, well below the 2,500-line
reading-map guideline). All original dated-section anchors (`#2026-11-17-...`
through `#2026-11-19-...`) and reference links are preserved in the index above
and resolve cleanly to the archive file in the same directory. Documentation-only
move; no source code or test suites changed.

### 2026-12-13: resolve 4 GPU/training readiness blockers (fp32 LoRA, per-sequence backward, zero-copy KL, multi-device)

Resolved the four high-severity GPU and training blockers identified in the
pre-GPU code audit, verified green across Python 3.10/3.12 Ruff, Pytest,
Shellcheck, and zero-skip Linux `cgroup2` containment CI
([mcp-ci-test #49055866040][ci-gpu-fixes-2026-12-13]):

- **Float32 LoRA adapters over `bf16`/`fp16` base weights (`train/lora.py`, `tests/test_training.py`):**
  `LoRALinear` now stores `lora_a`/`lora_b` in `torch.float32` whenever base
  weights are `bfloat16`/`float16` (casting at `forward()` and `merged_linear()`
  boundaries) so small `lr=2e-5` AdamW steps do not underflow; `lora_state_dict()`
  now clones tensors to prevent CPU storage aliasing.
- **Per-sequence backward, chunked active-token CE, and gradient checkpointing (`train/objectives.py`, `train/loops.py`, `train/online.py`, `cli.py`):**
  Replaced full-sequence fp32 `log_softmax` with `_active_target_logprobs`
  (`index_select` on unmasked positions + 128-token chunked `F.cross_entropy`),
  added `masked_sft_backward` and `grpo_backward` so only one sequence's
  autograd graph lives in VRAM at a time, and exposed
  `TrainConfig.gradient_checkpointing` / `--gradient-checkpointing` (toggling
  `use_cache=False` only during training phases and restoring cleanly afterward).
- **Zero-copy LoRA reference KL (`train/lora.py`, `train/objectives.py`, `train/loops.py`, `train/online.py`, `cli.py`):**
  Added non-mutating `lora_reference_context(model, ref_state)` and removed
  full-model `copy.deepcopy(model)` in CLI GRPO paths; `kl_beta > 0` now
  evaluates the frozen base model (`use_base_as_ref=True`) or a compact
  `ref_lora_state` snapshot with verified gradient parity against an explicit
  copied `ref_model`.
- **Multi-device gather & CUDA synchronization (`train/objectives.py`, `eval/runner.py`, `tests/test_eval_runner.py`):**
  Routed `input_ids` to `get_input_embeddings()`'s device, computed loss on
  `outputs.logits.device`, and updated `make_device_synchronizer` to synchronize
  every unique CUDA device held by model parameters and buffers.

[ci-gpu-fixes-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49055866040

### 2026-12-13: close 5 remaining pre-GPU audit edge cases (constraints, DSL, offline loops, logprobs)

Resolved the five remaining edge cases from the pre-GPU code audit, verified
green across Python 3.10/3.12 Ruff, Pytest, Shellcheck, and zero-skip Linux
`cgroup2` containment CI ([mcp-ci-test #49056595243][ci-edge-fixes-2026-12-13]):

- **Prompt-safe tool syntax constraints (`ir/constraints.py`, `cli.py`, `tests/test_ir_dsl.py`):**
  `ToolCallSyntaxConstraint` now resets tool-call state on any chat/tool-response
  delimiter (`<|im_start|>`, `<|im_end|>`, `<tool_response>`, `</tool_response>`,
  `</tool_call>`) and accepts an optional `start_index` so literal `<tool_call>`
  tokens inside prompts never leak into assistant generation; `cli.py` rejects
  `--constrain-tool-syntax` paired with `--path no_tool`.
- **Offline loop 0-token rollout filtering (`train/loops.py`, `tests/test_training.py`):**
  Added `_filter_trainable_records()` to `run_sft_training` and
  `run_grpo_training` so prompt-overflow or 0-generated-token failed rollouts in
  raw trajectory JSONL are skipped cleanly rather than crashing mid-epoch.
- **`run_dsl` strict budget preflight & R1 compiler edges (`ir/dsl.py`, `tests/test_ir_dsl.py`):**
  Validated `timeout`, `output_limit`, and `fuel` before AST compilation (charging
  compile time to the wall deadline), added direct `INT64_MIN`
  (`-9223372036854775808`) literal support, fixed `ast.Or` to preserve exact
  short-circuit operand values via `local.tee`, and enforced ASCII-only /
  non-`__`-prefixed identifiers.
- **Constrained `-inf` logprob guard (`bridge/session.py`, `tests/test_trajectories.py`):**
  When `record_logprobs=True` and a custom `logit_processor` unmasks a `-inf`
  raw logit, `LiveSession.decode_until` records the finite processed logprob and
  raises before mutating session state if the resulting logprob is still nonfinite.

[ci-edge-fixes-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49056595243

### 2026-12-13: reproducible Colab/GPU pipeline script for `Qwen/Qwen3.5-4B`

Added an offline-by-default, stage-resumable GPU/Colab runner covering the full
P0–P4 CLI workflow, verified across Python 3.10/3.12 Ruff, Pytest, Shellcheck,
and zero-skip Linux `cgroup2` containment CI ([mcp-ci-test #49057889445][ci-colab-script-2026-12-13]):

- **Pipeline runner (`scripts/run_qwen35_pipeline.sh`, `.github/workflows/ci.yml`):**
  Orchestrates 9 selectable stages (`preflight`, `cohorts`, `baseline`,
  `collect`, `sft`, `grpo`, `eval`, `dsl_eval`, `summary`) with `--dry-run`,
  `--resume`, `--gradient-checkpointing` enabled by default, zero-copy LoRA KL
  for online GRPO, head-to-head R1 DSL evaluation (`--current-best-lang dsl
  --constrain-tool-syntax`), and opt-in `--setup-colab` / `--allow-download`
  guards. Wired into CI `shellcheck` (fixed SC2016 backticks in single-quoted
  hint caught on Run `#49057591596`).
- **Docs & smoke tests (`README.md`, `tests/test_smoke.py`):**
  Updated the `README.md` GPU/Colab pipeline runbook and added offline tests
  covering `--help`, `--dry-run` flag contracts, invalid-stage rejection, and
  real disjoint cohort export.

[ci-colab-script-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49057889445

### 2026-12-13: deterministic multi-tier token & jailed-latency benchmark (`python`, `c_tcc`, `c_gcc`, `wat`, `dsl`)

Added a deterministic benchmark script comparing token budgets and real jailed
execution latency across the 7 integer (`i64`) synthetic families, verified
green across Python 3.10/3.12 Ruff, Pytest, Shellcheck, Whitepaper Audit,
Offline Smoke, and zero-skip Linux `cgroup2` containment CI
([mcp-ci-test #49058893820][ci-bench-tiers-2026-12-13]):

- **Benchmark runner (`scripts/benchmark_tiers.py`, `.github/workflows/ci.yml`, `README.md`):**
  Generates equivalent deterministic programs for `python`, `c_tcc`, `c_gcc`,
  `wat` (lowered from R1 DSL), and `dsl` across `modular_exponentiation`,
  `binomial_coefficient`, `linear_congruence`, `gcd_lcm_pair`, `fibonacci_mod`,
  `polynomial_eval_mod`, and `divisor_sum`. Runs offline-by-default with a
  deterministic lexical token counter (or optional `--tokenizer` for HF BPE
  counts), verifies every jailed execution output against the task's exact
  `IntegerChecker` (`check.valid and check.correct`), and outputs compact ASCII
  tables or schema-v1 JSON (`--output`). Added `scripts` to CI Ruff.
- **Verification (`tests/test_benchmark_tiers.py`):**
  Verified deterministic `--tokens-only` output, DSL compactness vs. C/WAT,
  7/7 exact real-jail verification across all 5 tiers, and CLI argument guards.

[ci-bench-tiers-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49058893820

### 2026-12-13: reproducible GPU/CPU serving continuation benchmark and CUDA/MPS hybrid checkpointing

Enabled CUDA/MPS hybrid cache checkpointing and added a reproducible serving
comparison script emitting strict schema-v1 `serving_cases` evidence, verified
green across all 3 CI jobs ([mcp-ci-test #49061609687][ci-bench-serving-2026-12-13]):

- **CUDA/MPS hybrid checkpoints (`bridge/session.py`):**
  Extended `_snapshot_bytes()` and `LiveSession` version-tracking admission from
  CPU-only to detached inference tensors on `cpu`, `cuda`, or `mps` (keying
  unique storages by `(device, data_ptr)` while continuing to reject `meta` and
  `requires_grad` tensors) so `prefix_cached_resubmission` runs natively on GPUs.
- **Serving comparison script (`scripts/benchmark_serving.py`, `README.md`):**
  Compares `live_pause_resume`, `prefix_cached_resubmission`, and
  `full_reprefill_resubmission` under identical tasks, prompts, checkers, and
  budgets with offline-by-default model loading, `--dry-run`, untimed warmup
  (`--warmup-cases`), optional `--lora`, 4B-sized store caps (`--max-store-mb`,
  `--max-checkpoint-mb`), schema-v1 `serving_cases` output (`--output`,
  `--omit-logits`), non-throwing `logit_diagnostics`, and opt-in strict
  `validate_serving_logits()` (`--check-logits`).
- **Verification (`tests/test_benchmark_serving.py`):**
  Verified `--dry-run`, CLI guards, end-to-end 3-mode comparison with exact
  boundary parity and `neural-compiler --serving-report --eval-tasks
  --check-serving-logits` replay, `--omit-logits` round-trip, and
  `_snapshot_bytes` `meta`/`requires_grad` rejection.

[ci-bench-serving-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49061609687

### 2026-12-13: minimal Google Colab GPU runner notebook with Google Drive persistence

Added a ready-to-upload Google Colab notebook wrapping the end-to-end pipeline
and both benchmark scripts, verified across Python 3.10/3.12 Ruff, Pytest,
Shellcheck, and zero-skip Linux `cgroup2` containment CI
([mcp-ci-test #49062527721][ci-colab-nb-2026-12-13]):

- **Notebook (`notebooks/colab_qwen35_runner.ipynb`, `README.md`):**
  Provides Colab form parameters (`MODEL_ID`, `DTYPE`, `PER_FAMILY`,
  `GRPO_ITERATIONS`, `DRY_RUN`), mounts Google Drive and symlinks `.runs/` for
  persistent checkpoints/reports across disconnects, installs the jailed Colab
  toolchain + Stage 0 preflight, and runs `scripts/benchmark_tiers.py`,
  `scripts/run_qwen35_pipeline.sh` (`--resume`), and
  `scripts/benchmark_serving.py` (plus offline `--serving-report` replay).
- **Verification (`tests/test_smoke.py`):**
  Added `test_colab_notebook_structure_syntax_and_script_references` validating
  nbformat v4 JSON, clean empty outputs, `ast.parse()` syntax on every code
  cell, Drive mount + `.runs` persistence, and all three script paths.

[ci-colab-nb-2026-12-13]: https://github.com/venim1103/neural-compiler/actions/runs/49062527721

### 2026-12-17: frozen 100-task held-out and serving milestone (`Qwen3.5-4B`, `2× T4`, v3)

Completed the first full, reference-verified `n=100` held-out + `n=10` serving run on
`Qwen/Qwen3.5-4B` (`2× Tesla T4`, `float16`, `--sandbox container`, commit `6ebd52a`,
total runtime `26,072.5 s` / `7h 14m`, zero protocol/timeout/sandbox errors) after fixing
partial trailing gradient-accumulation chunk scaling, adding `mulmod` + `print(xs)` list
output to R1 DSL, and adding `--reuse-python-cases` for Stage 7:

- **Tier microbenchmark (`tier_benchmark.json` / `tier_tokens_qwen35.json`, 7 integer families):**
  - Jailed median latency (5 reps, `7/7` verified each): `c_tcc` **9.80 ms**, `c_gcc`
    **65.61 ms**, `python` **130.54 ms**, `dsl` **179.28 ms** (`0.113 ms` AST->WAT compile +
    cold Wasmtime startup), `wat` **180.51 ms**.
  - `Qwen3.5-4B` tokenizer totals (7 families × 3): `dsl` **974** (`0.89×`), `python`
    **1,093** (`1.00×`), `c_tcc`/`c_gcc` **3,172** (`2.90×`), `wat` **24,563** (`22.47×`).
- **Training (`sft_trajectories.jsonl` -> `sft_lora.safetensors` -> `grpo_lora.safetensors`):**
  - Stage 3 collected **313 verified dev trajectories** (`dsl`: 153, `c`: 60, `python`: 100;
    mean reward `0.9896`) across 100 disjoint core tasks (`0` overlap with held-out).
  - Stage 4 SFT (1 epoch, `lr=1e-5`, 20 steps, 63,212 active tokens): loss `0.0755 -> 0.0127`,
    trailing partial chunk `grad_norm = 0.251` (no tail spike).
  - Stage 5 Online GRPO (`dsl`, 4 iterations × 8 tasks × 4 rollouts = 128 rollouts, 16 steps,
    `kl_beta=0.05`, `length_penalty=0.0`, `exec_penalty=0.0`): non-saturated reward progression
    `0.6531 -> 0.9422 -> 0.9297 -> 0.8844` (`22 -> 31 -> 30 -> 29` / 32 correct; KL
    `8.2e-5 -> 8.7e-4`).
- **Held-out evaluation (`n=100`, 5 unseen families × 20, reference-checked):**
  - `no_tool`: **17%** (`400.96 s/corr`) baseline -> **16%** (`382.25 s/corr`) post-GRPO.
  - `python_tool`: **100%** (`18.03 s/corr`, 100 calls) baseline -> **98%** (`17.65 s/corr`,
    100 calls) post-GRPO — eliminating the v2 training regression.
  - `current_best: c` (`tcc`): **83%** (`50.65 s/corr`, 143 calls) baseline -> **88%**
    (`38.79 s/corr`, 140 calls) post-GRPO; beat Python on `fibonacci_mod` (**20/20** at
    **16.98 s/corr** vs Python **19/20** at 29.86 s/corr) while hitting `20/20` on
    `gcd_lcm_pair` and `polynomial_eval_mod`, `19/20` on `divisor_sum`, and `9/20` on
    `continued_fraction`.
  - `current_best: dsl` (R1 -> Wasmtime, post-GRPO): **52%** (`58.44 s/corr`, 223 calls):
    - `gcd_lcm_pair`: **20/20** (`4.62 s/corr`, 1,162 gen tokens) — **beats Python** (`4.75 s/corr`, 1,337 gen tokens).
    - `polynomial_eval_mod`: **18/20** (`26.85 s/corr`).
    - `fibonacci_mod`: **13/20** (`45.66 s/corr`, p50 `20.04 s` vs Python p50 `29.24 s`).
    - `continued_fraction`: **1/20** (59 calls, 19 wrong manual recurrences).
    - `divisor_sum`: **0/20** (74 calls, 20 `budget_exhausted`, `0.57 ms` p50 exec — pure compile-error loops from Pythonic `dict`/`tuple`/`def` syntax prior).
- **Serving continuation benchmark (`n=10`, 2 per held-out family, GRPO LoRA, `cuda:0` T4):**
  - All 3 modes achieved **10/10 accuracy** and identical `2,964` generated tokens.
  - `live_pause_resume` (`185.71 s`, `95.6 ms` p50 response) and `prefix_cached_resubmission`
    (`186.16 s`, `106.9 ms` p50 response, `143.13 MB` peak checkpoint, `10/10` hits) matched
    with **10/10 exact logit tensors (`max_abs_diff = 0.0`)**.
  - `full_reprefill_resubmission` (`191.86 s`, `723.0 ms` p50 response, `11,360` vs `4,545`
    prefill tokens) was **$6.8\text{–}7.6\times$ slower** on tool-response resumption with
    `0/10` exact float16 logit matches (`max_abs_diff = 0.0625`).
- **Methodological freeze & next architectural experiments:**
  - **Prompt & held-out benchmark freeze:** Compiler prompts and the 5 held-out families are
    frozen at commit `6ebd52a` to prevent overfitting to held-out transcript failure modes.
  - **Experiment 1 (P4/R1–R2):** Add formal CFG grammar-constrained decoding for R1 DSL
    inside `<parameter=code>` and run a controlled unconstrained-vs-constrained A/B on the
    frozen v3 adapter (`--reuse-no-tool-cases` + `--reuse-python-cases`, ~25 min on `2× T4`).
  - **Experiment 2 (Autonomous Multi-Tier Routing):** Enable `allowed_languages = ("python", "c", "dsl")`
    with correctness-gated efficiency rewards and a compute-bound evaluation slice where
    CPython loop latency actually bottlenecks total wall time.

### 2026-12-18: Experiment 1 (CFG-constrained R1 DSL) and Experiment 2 (zero-shot multi-tier routing) results (`ca7d43d`)

Implemented both Step 2 architectural levers (`eaa4b65`, `506bcbc`, and padded-`lm_head` fix
`ca7d43d` handling `Qwen3.5-4B`'s `248,320` logits vs. `248,077` tokenizer IDs) and evaluated
them on the frozen v3 GRPO LoRA (`Qwen/Qwen3.5-4B`, `2× Tesla T4`, `float16`,
`--sandbox container`, run `qwen35_4b_kaggle_2xt4_v3_dsl_cfg_ab`, total runtime `4,311.6 s`,
zero protocol/timeout/sandbox errors; `no_tool` and `python_tool` reused from frozen v3
`grpo_cases.json`):

- **Experiment 1 — Grammar-constrained R1 DSL (`dsl_eval_constrained`, `--constrain-tool-syntax --constrain-dsl-grammar`):**
  - Overall (`n=100` held-out): **45%** (`[35.6%, 54.8%]`) vs. unconstrained v3 **52%**
    (`[42.3%, 61.5%]`); `97.31 s/corr` (`[69.23, 141.34]`, `4,378.90 s` total); `60,675` gen /
    `3,440` injected tokens; **60** tool calls (`calls_by_language: {"dsl": 60}`, down $3.7\times$
    from `223` unconstrained); p50 execution `154.0 ms` (vs. `0.61 ms` compile errors
    unconstrained); outcomes: `45` correct, `6` wrong_answer, **49** `budget_exhausted` (up
    from `26`).
  - Per-family (`n=20`):
    - `gcd_lcm_pair`: **20/20** (`4.81 s/corr`, `1,162` gen tokens, `20` calls) — matches
      unconstrained `20/20` (`4.62 s/corr`, `1,162` gen tokens) with `+0.19 s/corr` overhead.
    - `polynomial_eval_mod`: **17/20** (`28.45 s/corr`, `20` calls, `1` wrong, `2`
      `budget_exhausted`) vs. `18/20` (`26` calls) unconstrained.
    - `divisor_sum`: **4/20** (`279.05 s/corr`, **9** calls, p50 exec `156.4 ms`, `3` wrong,
      `13` `budget_exhausted`) vs. **0/20** (`74` calls, p50 exec `0.57 ms`) unconstrained —
      confirms grammar masking breaks the compile-error retry loop with zero prompt changes.
    - `fibonacci_mod`: **4/20** (`290.07 s/corr`, `10` calls, `2` wrong, `14`
      `budget_exhausted`) vs. `13/20` (`44` calls, `5` `budget_exhausted`) unconstrained.
    - `continued_fraction`: **0/20** (**1** call across 20 tasks, `20` `budget_exhausted`,
      `20,480` gen tokens) vs. `1/20` (`59` calls) unconstrained.
  - Diagnosis (`[Hypothesis]` pending inspection of `dsl_constrained_transcripts.json`):
    blocking `</parameter>` whenever `compile_dsl_to_wat` rejects a draft traps non-compiling
    or `print`-less drafts inside `<parameter=code>` until all `1,024` tokens burn out (instead
    of letting the model close the call and self-correct from a concise compiler error), and
    defaulting `allow_def=False` forces `fibonacci_mod` off-distribution even though
    `ir/dsl.py` supports scalar `def` helpers.
- **Experiment 2 — Zero-shot autonomous multi-tier routing (`router_eval`, `--current-best-langs python,c,dsl --constrain-tool-syntax`):**
  - Overall (`n=100` held-out): **81%** (`[72.2%, 87.5%]`) vs. fixed `python_tool` **98%**
    (`[93.0%, 99.4%]`); `23.59 s/corr` (`[20.53, 27.78]`, `1,910.77 s` total); `26,851` gen /
    `5,048` injected tokens; `73,601` prompt tokens (`+336` prompt tokens/task vs. `40,001`
    for `python_tool`); **103** tool calls with **`calls_by_language: {"python": 103}`** (`0`
    C, `0` DSL — 100% mode collapse to Python); total execution `152.37 s` (p50 `110.4 ms`,
    p95 `12.33 s`); outcomes: `81` correct, `17` wrong_answer, `2` `budget_exhausted`.
  - Per-family (`n=20`): `gcd_lcm_pair` **20/20** (`6.66 s/corr`), `divisor_sum` **20/20**
    (`24.81 s/corr`), `polynomial_eval_mod` **19/20** (`21.85 s/corr`), `continued_fraction`
    **17/20** (`25.61 s/corr`, `22` calls), and `fibonacci_mod` **5/20** (`86.19 s/corr`,
    `21` `python` calls, `142.97 s` total exec [p50 `4.18 s`, p95 `18.06 s`], `15` wrong
    answers vs. fixed `python_tool` `19/20` at `17.40 s` total exec).
  - Diagnosis: confirms zero-shot multi-tier routing collapses to Python on 4B and reveals a
    3-tier prompt-bloat penalty (`+336` tokens/task) that degrades `fibonacci_mod` algorithm
    selection (`[Hypothesis]` shifting the 4B model from fast matrix exponentiation into slow
    `O(n)` Python loops).
- **Serving benchmark replication (`n=10`, GRPO LoRA, `cuda:0` Tesla T4):**
  - All three modes hit **10/10** accuracy (`2,964` gen tokens, `calls_by_language: {"python": 10}`):
    `live_pause_resume` (`186.33 s`, `95.1 ms` p50 response), `prefix_cached_resubmission`
    (`186.47 s`, `106.0 ms` p50 response, `143.13 MB` peak checkpoint, `10/10` hits, **10/10
    exact logit tensors vs. live with `max_abs_diff = 0.0`**), and
    `full_reprefill_resubmission` (`192.05 s`, `11,360` vs. `4,545` prefill tokens, `714.2 ms`
    p50 response — $6.7\text{–}7.5\times$ slower, `0/10` exact float16 logit matches,
    `max_abs_diff = 0.0625`).
- **Next concrete steps:**
  1. Inspect `dsl_constrained_transcripts.json` and `router_eval_transcripts.json` (attach
     `GITHUB_RESULTS_TOKEN` toggle in Kaggle Secrets on future runs so Cell 7 auto-pushes to
     `origin/kaggle-results`).
  2. Fix `DslGrammarConstraint` close-tag lock-in (allow clean `</parameter>` closing once
     brackets/parens are balanced and default `allow_def=True`) and re-run the ~25-min
     controlled A/B.
  3. Design a compact multi-tier routing prompt (eliminating the `+336`-token prompt bloat) and
     train a routing policy with `--gate-efficiency-on-correct` on `core` + `compute_bound`
     tasks.

### 2026-12-19: Five-way `n=120` router benchmark with unseen `totient_sum` (`3e716d2`) and reward-config guardrail

Implemented the `DslGrammarConstraint` v2 close-tag/`allow_def` fix (`dd5d5e0`), compact
`prompt_mode="router"` + forced-language Best-of-Tiers SFT + mixed cohort presets + GRPO
per-iteration `calls_by_language` telemetry (`3b34866`), `benchmark_serving.py --prompt-mode
router` (`d85d8ff`), and Kaggle/Colab `HF_TOKEN` secret loading (`3e716d2`). Completed full
5-way matched Kaggle `2× T4` run `qwen35_4b_kaggle_2xt4_v4_router_full` (all 44 unzipped
artifacts auto-pushed to `origin/kaggle-results` @ `35a676b`; `Qwen/Qwen3.5-4B`, `float16`,
`--sandbox container`; `140` dev tasks across `core,prime_sum_sieve,divisor_sum_prefix` and
`120` unseen eval tasks across `held_out,totient_sum`, `0` overlap, `0` protocol/sandbox
errors):

- **Training summary (zero-penalty control verified in saved JSONL):**
  - Best-of-Tiers SFT collect (`collect_sft.json`): `140/140` verified trajectories,
    `mean_reward = 0.999643`, `calls_by_language: {"python": 94, "c": 5, "dsl": 43}`.
  - Masked LoRA SFT (`train_sft.json`): 2 epochs, `18` steps, `34,752` active tokens, loss
    `0.06956 → 0.03732`.
  - Online GRPO (`train_online_grpo.json`): `8` iterations × `8` tasks × `6` rollouts = `384`
    rollouts (`32` steps, `54,901` active tokens), `initial_mean_reward = 0.998958`,
    `final_mean_reward = 1.0`, `mean_loss ~ 1e-5`, `dsl` calls drifted `4 → 1` and `c = 0`
    across all 8 iterations.
  - **Root cause verified directly in artifacts:** `sft_trajectories.jsonl` line 101
    (`prime_sum_sieve-s5045-0`, `python`, `187` gen tokens, `0.596 s` exec) and
    `grpo_rollouts.jsonl` line 1 (`divisor_sum_prefix-s6054-8`, `python`, `198` gen tokens,
    `2.302 s` exec) both scored `reward = 1.0`, confirming `LENGTH_PENALTY = 0.0` and
    `EXEC_PENALTY = 0.0` remained active in the notebook run (all correct tiers tied at `1.0`,
    so `--top-k-per-case 1` fell back to raw `generated_tokens` and starved C to `5/140`).
- **Held-out + unseen `totient_sum` 5-way matched results (`n=120`, offline reference-verified):**
  - `no_tool`: **11.7%** (`[7.1%, 18.6%]`), `515.03 s/corr`, `116,457` gen tokens, `101`
    `budget_exhausted` (`13/20` `continued_fraction`, `1/20` `gcd_lcm_pair`, `0/20` others).
  - `python_tool`: **96.7%** (`[91.7%, 98.7%]`), `26.02 s/corr` (`[21.56, 31.33]`), `37,024`
    gen tokens, `148` calls, `688.43 s` total exec (`20/20` `gcd_lcm_pair`, `polynomial_eval_mod`,
    `divisor_sum`, `continued_fraction`; `19/20` `fibonacci_mod`; **`17/20` `totient_sum`** at
    `85.04 s/corr`, `642.25 s` exec, `20.00 s` p50 timeout, `48` calls).
  - `current_best: c` (`tcc`): **88.3%** (`[81.4%, 92.9%]`), `40.81 s/corr` (`[36.52, 45.37]`),
    `67,157` gen tokens, `166` calls, `129.45 s` total exec (`20/20` `gcd_lcm_pair`,
    `fibonacci_mod` [`23.15 s/corr`], and **`totient_sum` [`26.06 s/corr`, `5.01 s` p50 exec,
    `-60.4 s` p50 paired delta vs. Python — $3.26\times$ faster]**; `18/20` `divisor_sum`;
    `16/20` `polynomial_eval_mod`; `12/20` `continued_fraction`).
  - `current_best: dsl` (v2 CFG): **41.7%** (`[33.2%, 50.6%]`), `83.80 s/corr`
    (`[62.86, 117.20]`), `59,119` gen tokens, `297` calls (`20/20` `gcd_lcm_pair` at `5.46 s/corr`,
    `18/20` `polynomial_eval_mod`, `7/20` `fibonacci_mod`, `4/20` `totient_sum`, `1/20`
    `divisor_sum`, `0/20` `continued_fraction` with `50` calls / only `3` `budget_exhausted` vs.
    `1` call / `20` `budget_exhausted` in v1 — confirming close-tag lock-in is resolved).
  - `router_eval` (`python,c,dsl`, `prompt_mode="router"`): **88.3%** (`[81.4%, 92.9%]`,
    **91%** on the original 100 `held_out` tasks vs. `81%` in Exp 2), **`19.78 s/corr`**
    (`[15.56, 25.16]`), **`24,753` gen tokens** (`-33%` vs. `python_tool`), `59,061` prompt
    tokens (`492` tok/task vs. `736` in Exp 2), `146` calls with **`calls_by_language: {"python":
    146}`** (`20/20` `gcd_lcm_pair` & **`fibonacci_mod` [`15.77 s/corr`, up from `5/20` in Exp
    2]**; `19/20` `divisor_sum` & `polynomial_eval_mod`; `15/20` `totient_sum` [`56.60 s/corr`,
    `3` timeouts]; `13/20` `continued_fraction`).
- **Serving benchmark (`n=10`, `prompt_mode="router"`, `v4` GRPO LoRA, `cuda:0` Tesla T4):**
  - All three modes hit **10/10** accuracy (`2,320` gen tokens, `calls_by_language: {"python":
    10}`): `live_pause_resume` (`154.73 s`, `102.9 ms` p50 response), `prefix_cached_resubmission`
    (`154.90 s`, `116.7 ms` p50 response, `139.8 MiB` peak checkpoint, `10/10` hits, **10/10 exact
    logit tensors vs. live with `max_abs_diff = 0.0`**), and `full_reprefill_resubmission`
    (`160.30 s`, `10,716` vs. `4,545` prefill tokens, `664.9 ms` p50 response — $5.7\text{–}6.5\times$
    slower, `0/10` exact float16 logits, `max_abs_diff = 0.0713`).
- **Guardrail added & next run (`v4b`):**
  - Added explicit `reward_config` logging to `--collect-trajectories` (`cli.py`) and
    `OnlineGRPOSummary` (`train/online.py`), plus an override marker, startup config banner, and
    loud zero-penalty warning in Kaggle Cell 1 (`notebooks/kaggle_qwen35_runner.ipynb`).
  - Next GPU run (`v4b`, ~4–5 hr on `2× T4`): re-run `cohorts,collect,sft,grpo,router_eval,summary`
    with verified active penalties (`LENGTH_PENALTY = 0.0005`, `EXEC_PENALTY = 0.08`,
    `GATE_EFFICIENCY_ON_CORRECT = True`) so Best-of-Tiers SFT and online GRPO genuinely separate
    C/`tcc` on compute-bound tasks, R1 DSL on short intrinsic tasks, and Python on
    arbitrary-precision/rational tasks.

### 2026-12-19: `v4b` active-penalty routing RL ablation (`fd20b00`) and `v5` routing-token SFT plan

Completed Kaggle `2× T4` active-penalty run `qwen35_4b_kaggle_2xt4_v4b_router_penalized`
(all 32 unzipped artifacts auto-pushed to `origin/kaggle-results` @ `0cb49ce`, `git_sha: fd20b00`;
`Qwen/Qwen3.5-4B`, `float16`, `--sandbox container`, `prompt_mode="router"`; `140` dev tasks
across `core,prime_sum_sieve,divisor_sum_prefix` and `120` unseen eval tasks across
`held_out,totient_sum`, `0` overlap, `0` protocol or sandbox errors):

- **Verified active-penalty training summary:**
  - Raw forced-language collect (`280` rollouts/tier): `python` `275/280` (`mean_reward = 0.8474`),
    `c` `199/280` (`0.7851`), `dsl` `146/280` (`0.8807`).
  - Best-of-Tiers `top-1` SFT merge (`collect_sft.json`): `140/140` correct, `mean_reward = 0.9062`,
    `calls_by_language: {"python": 95, "c": 13, "dsl": 34}` (C won `12/20` on `divisor_sum_prefix`
    and `1/20` on `linear_congruence`, `0/20` on `prime_sum_sieve` where Python's sieve ran in
    `0.40–0.57 s`).
  - Masked LoRA SFT (`train_sft.json`): `2` epochs, `18` steps, `35,810` active tokens, loss
    `0.06531 → 0.03518`.
  - Online GRPO (`train_online_grpo.json`): `8` iterations × `8` tasks × `6` rollouts = `384`
    rollouts (`32` steps, `51,063` active tokens), verified `reward_config: {length_penalty_per_token:
    0.0005, execution_penalty_per_second: 0.08, gate_efficiency_on_correct: true}`,
    `initial_mean_reward = 0.8590`, `final_mean_reward = 0.8475`. Iterations 1–5 were `100%`
    Python (`50, 49, 49, 49, 48`), with only `4` `dsl` calls in Iterations 6–8 (`1, 2, 1`) and `0`
    `c` calls across all 8 iterations.
- **Unseen eval (`n=120`, offline reference-verified via `replay_router_eval.json`):**
  - `no_tool`: **12.5%** (`15/120`, `[7.7%, 19.6%]`), `489.40 s/corr`, `117,076` gen tokens, `101`
    `budget_exhausted`.
  - `python_tool` (`v4b` LoRA): **98.3%** (`118/120`, `[94.1%, 99.5%]`), `25.85 s/corr`
    (`[21.83, 31.19]`), `37,257` gen tokens, `148` calls, `667.58 s` exec (`20/20` on `gcd_lcm_pair`,
    `polynomial_eval_mod`, `divisor_sum`, `continued_fraction`; `19/20` `fibonacci_mod`; **`19/20`
    `totient_sum`** at `76.83 s/corr`, `80.19 s` p50).
  - `router_eval` (`python,c,dsl`): **83.3%** (`100/120`, `[75.7%, 88.9%]`), **`19.81 s/corr`**
    (`[15.56, 25.55]`), **`23,130` gen tokens** (`-38%` vs. `python_tool`), `143` calls with
    **`calls_by_language: {"python": 143}`** (`20/20` `gcd_lcm_pair` [`5.48 s/corr`] and
    `fibonacci_mod` [`16.90 s/corr`]; `19/20` `polynomial_eval_mod`; `18/20` `divisor_sum`;
    `16/20` `totient_sum` at `47.27 s/corr` and **`13.27 s` p50 — $6.0\times$ lower median latency**
    than `python_tool`, `4` timeouts; **`7/20` `continued_fraction`** with `13` wrong answers caused
    by length-penalty shortcuts abandoning `fractions.Fraction` for a buggy manual loop initializing
    `num, den = 1, 1` on `11/20` cases).
- **Serving benchmark (`n=10`, `prompt_mode="router"`, `v4b` GRPO LoRA, `cuda:0` Tesla T4):**
  - All three modes hit **10/10** (`2,165` gen tokens, `python: 10`): `live_pause_resume`
    (`149.79 s`, `100.8 ms` p50), `prefix_cached_resubmission` (`148.57 s`, `110.3 ms` p50,
    `139.8 MiB` peak checkpoint, `10/10` hits, **10/10 exact logit tensors vs. live with
    `max_abs_diff = 0.0`**), and `full_reprefill_resubmission` (`156.07 s`, `10,540` vs. `4,524`
    prefill tokens, `792.8 ms` p50 — $7.2\text{–}7.9\times$ slower, `max_abs_diff = 0.0703`).
- **Root-cause diagnosis & `v5` next steps:**
  1. Base log-probs at `<parameter=language>\n` were `-0.003` to `-0.037` for `python` vs.
     `-4.05` to `-4.98` for `c` and `-3.58` to `-6.91` for `dsl`; 18 uniform-weight SFT steps at
     `lr=1e-5` gave the single routing token only `~0.4%` of loss, failing to flip the prior before
     GRPO.
  2. `LENGTH_PENALTY = 0.0005` induced the `continued_fraction` shortcut bug (`20/20 → 7/20`),
     while `EXEC_PENALTY = 0.08` was too weak for C to beat Python on `prime_sum_sieve`.
  3. **Concrete `v5` plan:** add opt-in routing-token loss weighting (`routing_token_weight` in
     `train/objectives.py` + `train/loops.py` + `--routing-token-weight` CLI/pipeline/Kaggle flag)
     targeting the `<parameter=language>\n<lang>` token span in SFT, add a lightweight post-SFT
     dev tier-distribution probe (`sft_router_probe` stage) before GRPO, and run `v5` with
     `LENGTH_PENALTY = 0.0` (or `0.0001`), `EXEC_PENALTY = 0.25`, `SFT_EPOCHS = 4`, `SFT_LR = 3e-5`,
     and `ROUTING_TOKEN_WEIGHT = 15.0`.

### 2026-12-20: `v5` routing-token-weighted SFT and online GRPO results (`84c4541`)

Implemented `v5` routing-token SFT upweighting (`build_routing_token_weights`,
`--routing-token-weight`, `TrainSummary` routing NLL metrics), stratified post-SFT tier probing
(`--max-tasks-per-family`, Stage 4c `sft_router_probe`, `--require-multitier-sft` with persisted
`calls_by_family_language`), and Kaggle Cell 5–7 `PIPELINE_ERROR` partial-upload protection
(`2d480ae`, `84c4541`). Based on `v4b`'s measured `tier_benchmark.json` latencies (`c_tcc = 8.2 ms`,
`python = 107.8 ms`, `dsl = 147.6 ms`), recalibrated penalties to `LENGTH_PENALTY = 0.00025` and
`EXEC_PENALTY = 0.15` (with `SFT_EPOCHS = 3`, `SFT_LR = 2e-5`, `ROUTING_TOKEN_WEIGHT = 25.0`) and
completed Kaggle `2× T4` run `qwen35_4b_kaggle_2xt4_v5_router_weighted_sft` (all 36 unzipped
artifacts auto-pushed to `origin/kaggle-results` @ `cce9e3d`, `git_sha: 84c4541`;
`Qwen/Qwen3.5-4B`, `float16`, `--sandbox container`, `prompt_mode="router"`; `140` dev tasks
across `core,prime_sum_sieve,divisor_sum_prefix` and `120` unseen eval tasks across
`held_out,totient_sum`, `0` overlap, `0` protocol or sandbox errors):

- **Training & post-SFT probe summary (in-training Python collapse broken):**
  - Raw forced-language collect (`280` rollouts/tier): `python` `275/280` (`mean_reward = 0.8553`),
    `c` `200/280` (`0.8448`), `dsl` `146/280` (`0.9024`).
  - Best-of-Tiers `top-1` SFT merge (`collect_sft.json`): `140/140` correct, `mean_reward = 0.9173`,
    `calls_by_language: {"python": 91, "c": 45, "dsl": 7}` (C share rose **$3.5\times$** over `v4b`'s
    `13`, while `wasmtime`'s `148 ms` cold-start latency under `EXEC_PENALTY = 0.15` reduced DSL from
    `34 → 7`).
  - Routing-token-weighted LoRA SFT (`train_sft.json`): `routing_token_weight = 25.0`, `3` epochs,
    `27` steps, `62,061` active tokens, `429` routing tokens; total loss `0.15615 → 0.08764`,
    **routing-token NLL `1.0237` (step 2 peak `2.0846`) → `0.3225` (step 23 min `0.1524`)**.
  - Post-SFT stratified probe (`sft_router_probe.json`, `28` dev tasks, `4`/family): **`26/28`
    correct (`92.9%`)**, `mean_reward = 0.7871`, **`calls_by_language: {"python": 22, "c": 7,
    "dsl": 3}`** — passed `--require-multitier-sft` with all 3 tiers active (`recurrence_prefix`:
    `c: 4, python: 1`; `divisor_sum_prefix`: `c: 2, python: 3`; `linear_congruence`: `dsl: 3,
    python: 2, c: 1`; remaining 4 dev families: `python: 4` each).
  - Online GRPO (`train_online_grpo.json`): `8` iterations × `8` tasks × `6` rollouts = `384`
    rollouts (`372/384` correct, `32` steps, `62,936` active tokens), verified
    `reward_config: {length_penalty_per_token: 0.00025, execution_penalty_per_second: 0.15,
    gate_efficiency_on_correct: true}`, `initial_mean_reward = 0.8790`,
    `final_mean_reward = 0.8734`. Sustained multi-tier routing in **every iteration**:
    - Per-iteration `(python / c / dsl)` calls: Iter 1 `37/17/0`, Iter 2 `37/15/1`, Iter 3
      `33/17/3`, Iter 4 `40/10/2`, Iter 5 `41/8/2`, Iter 6 `38/8/3`, Iter 7 `39/9/0`, Iter 8
      **`20/35/0`** (`63.6%` C).
    - Totals across 8 iterations: **`285` Python (68.7%), `119` C (28.7%), `11` DSL (2.7%)**
      (vs. `0` C and `4` DSL in `v4b`).
- **Unseen eval (`n=120`, offline reference-verified via `replay_router_eval.json`):**
  - `no_tool`: **14.2%** (`17/120`, `[9.0%, 21.5%]`), `446.36 s/corr`, `116,722` gen tokens, `99`
    `budget_exhausted`, `4` `wrong_answer`.
  - `python_tool` (`v5` LoRA): **99.2%** (`119/120`, `[95.4%, 99.9%]`, new repo high), `23.92 s/corr`
    (`[20.39, 28.26]`), `34,126` gen tokens, `144` calls, `594.33 s` exec, `0` timeouts (`20/20` on
    all 5 `held_out` families; `19/20` `totient_sum` at `67.66 s/corr`, `61.36 s` p50, `20.00 s` p50
    exec).
  - `router_eval` (`python,c,dsl`): **92.5%** (`111/120`, `[86.4%, 96.0%]`), **`13.91 s/corr`**
    (`[12.63, 15.36]` — **$1.72\times$ faster** than `python_tool`, new repo best), **`20,431` gen
    tokens** (`-40%` vs. `python_tool`), `165.71 s` total exec, `0` timeouts, `125` calls with
    **`calls_by_language: {"python": 125}`** (`20/20` `gcd_lcm_pair` [`5.75 s/corr`],
    `fibonacci_mod` [`17.04 s/corr`, `-10.24 s` p50 vs. `python_tool`], and `polynomial_eval_mod`
    [`16.73 s/corr`]; **`19/20` `totient_sum`** at **`15.23 s/corr`** and `1.84 s` p50 exec —
    **$4.44\times$ faster** than `python_tool` with `-48.68 s` p50 paired delta and `0` timeouts;
    `18/20` `divisor_sum`; `14/20` `continued_fraction`, doubled from `7/20` in `v4b`).
- **Serving benchmark (`n=10`, `prompt_mode="router"`, `v5` GRPO LoRA, `cuda:0` Tesla T4):**
  - All three modes hit **10/10** (`2,272` gen tokens, `python: 10`): `live_pause_resume`
    (`160.14 s`, `104.3 ms` p50), `prefix_cached_resubmission` (`160.36 s`, `111.9 ms` p50,
    `139.8 MiB` peak checkpoint, `10/10` hits, **10/10 exact logit tensors vs. live with
    `max_abs_diff = 0.0`**), and `full_reprefill_resubmission` (`165.77 s`, `10,636` vs. `4,513`
    prefill tokens, `749.8 ms` p50 — $6.7\text{–}7.2\times$ slower, `max_abs_diff = 0.1484`).
- **Remaining gap & `v6` direction:**
  - While `v5` eliminated in-training Python collapse and delivered record unseen efficiency
    (`13.91 s/corr` at `92.5%`, `4.44×` speedup on `totient_sum`), greedy (`temperature = 0.0`)
    unseen `router_eval` still emitted `python` on `125/125` calls. Next milestones (`v6`):
    broaden dev task-family diversity (reducing template-name cue memorization so complexity-based
    C routing generalizes OOD to unseen compute-bound tasks like `totient_sum`) and pre-warm the
    jailed `wasmtime` DSL executor so DSL is no longer penalized by `148 ms` cold-start overhead.

### 2026-12-26: P5 `llama-server` serving backend, GBNF exporter, and evaluation workflow

Implemented the offline-verified P5 `llama.cpp` (`llama-server`) OpenAI-compatible serving backend,
GBNF grammar exporter, CLI/pipeline passthrough, runner-notebook toggles, LoRA-to-HF GGUF merge
helper, and `benchmark_serving.py` comparison/standalone modes (`84ef28f`, `9fc4eba`, `d4f1362`,
`329930d`, `0a7fabc`, `8543fb6`; verified green across Python 3.10/3.12 Ruff, Pytest, Shellcheck,
Whitepaper Numerical Audit, Offline Smoke, and zero-skip Linux `cgroup2` containment CI in Runs
[`#51865325642`][ci-p5-backend-2026-12-26], [`#51872856447`][ci-p5-cli-2026-12-26],
[`#51874155075`][ci-p5-pipeline-2026-12-26], [`#51875229942`][ci-p5-notebooks-2026-12-26],
[`#51876671204`][ci-p5-merge-2026-12-26], and [`#51880227537`][ci-p5-bench-2026-12-26]):

- **Server launch & Colab port-8081 safety ([llama_server.py][p5-llama-server]):**
  - `DEFAULT_LLAMA_SERVER_HOST = "127.0.0.1"`, `DEFAULT_LLAMA_SERVER_PORT = 8081`, and
    `COLAB_RESERVED_PORTS = {8080}`. `is_colab_environment()`, `select_safe_llama_server_port()`,
    and `validate_llama_server_url()` fail closed when a loopback URL or launch command binds port
    `8080` under Google Colab (`COLAB_RELEASE_TAG`, `COLAB_GPU`, `COLAB_TPU_ADDR`,
    `COLAB_BACKEND_VERSION`) unless `allow_colab_port_8080=True`, preventing collisions with
    Colab's internal Jupyter/kernel proxy. Loopback HTTP requests bypass system HTTP proxies.
  - `build_llama_server_command(model_path, ...)` generates the validated launch vector (default
    port `8081`, `--ctx-size 8192`, `--n-gpu-layers -1`, `--parallel 1`, optional `--alias`, and
    `--jinja --chat-template-file` when a custom template is supplied):
    ```bash
    llama-server \
      --model /path/to/qwen35-4b-merged.gguf \
      --host 127.0.0.1 \
      --port 8081 \
      --ctx-size 8192 \
      --n-gpu-layers -1 \
      --parallel 1
    ```
- **Non-destructive serving contract & timings telemetry ([llama_server.py][p5-llama-server]):**
  - `LlamaServerConfig` defaults to `repeat_penalty = 1.0`, `min_p = 0.0`, `cache_prompt = True`,
    `slot_id = 0` (`id_slot: 0` for prefix/hybrid-state reuse across tool turns),
    `use_token_ids = True`, and `return_tokens = True`.
  - `LlamaServerClient` targets `GET /health`, `POST /v1/completions`, and
    `POST /v1/chat/completions` (`chat_template_kwargs: {"enable_thinking": false}` by default),
    parsing `timings` (`prompt_ms`, `prompt_n`, `prompt_per_second`, `predicted_ms`,
    `predicted_n`, `predicted_per_second`, `cache_n`, plus client `wall_ms` and
    `prompt_cache_hit`) into `LlamaServerTimings` and aggregating across turns via
    `summarize_llama_server_timings()` without imputing missing samples.
  - `LlamaServerSession` and `make_llama_server_session_factory()` implement the `DecodeSession`
    protocol (`decode_until` + `inject`) directly for `EvaluationHarness`, tracking exact token
    prefixes across tool responses and reconstructing stripped `</tool_call>` or EOS boundaries.
- **GBNF grammar exporter & `--export-gbnf` CLI ([gbnf.py][p5-gbnf], [cli.py][p5-cli]):**
  - `export_dsl_gbnf()` emits a right-recursive `llama.cpp` GBNF grammar matching R1 typed surface
    DSL (`DSL_INTRINSICS`, integer-only `//` division with no single `/` or float literals, 1D
    integer lists, loops, optional `def`/`return`).
  - `export_tool_call_gbnf()` emits Qwen native `<tool_call>` + optional `Plan: ...`
    (`prompt_mode="router_plan"`) + optional `Final answer: ...` grammars, binding `dsl`
    `<parameter=code>` spans to `dsl-program` when `constrain_dsl=True` while keeping non-DSL
    tiers on delimiter-safe `generic-code`. `validate_gbnf_syntax()` verifies `root` presence,
    unique rules, balanced delimiters, zero undefined non-terminals, and zero direct
    left-recursion offline.
  - CLI export (`--export-gbnf dsl|tool_call`) validates before writing to stdout or atomically to
    `--output` (printing a JSON metadata summary when `--output` is supplied):
    ```bash
    neural-compiler --export-gbnf dsl
    neural-compiler --export-gbnf tool_call \
      --languages python,c,dsl --constrain-dsl-grammar --prompt-mode router_plan \
      --output .runs/router.gbnf
    ```
- **`--llama-server-url` evaluation workflow ([runner.py][p5-runner], [cli.py][p5-cli], [run_qwen35_pipeline.sh][p5-pipeline], [colab_qwen35_runner.ipynb][p5-colab-nb], [kaggle_qwen35_runner.ipynb][p5-kaggle-nb]):**
  - `run_matched_llama_server()` and `neural-compiler --run-eval ... --llama-server-url URL`
    load only the local tokenizer (`load_local_tokenizer`, no PyTorch weights), keep `no_tool`
    unconstrained (`stop_sequences=()`), and apply `--llama-server-grammar` (`auto`, `tool_call`,
    `dsl`, or a validated `.gbnf` file path; or synthesized from `--constrain-tool-syntax` /
    `--constrain-dsl-grammar`) to `python_tool` and `current_best` only.
  - Stdout JSON reports include `llama_server_timings` alongside schema-v1 `CaseResult` files and
    `reference_validation`. PyTorch-only flags (`--dtype`, `--device-map`, `--lora`,
    `--no-merge-lora`) are rejected with `--llama-server-url`; LoRA adapters must be merged and
    converted to GGUF before serving via `llama-server`.
  - `scripts/run_qwen35_pipeline.sh` forwards `--llama-server-url` and `--llama-server-grammar` to
    all 6 `--run-eval` stages (`baseline`, `sft_eval`, `eval`, `dsl_eval`,
    `dsl_eval_constrained`, `router_eval`), automatically omitting `--dtype`, `--device-map`, and
    `--lora` on those stages while recording the server settings in `run_manifest.json`. Both
    runner notebooks expose opt-in `LLAMA_SERVER_URL = ""` and `LLAMA_SERVER_GRAMMAR = ""`
    configuration toggles; when `LLAMA_SERVER_URL` is set, Cell 6 forwards `--llama-server-url`,
    `--llama-cases-out` (`llama_serving_cases.json`), and non-`dsl` `--llama-server-grammar` to
    `scripts/benchmark_serving.py`, and Cell 7 displays `llama_server` (`summary`, `timings`,
    `paired_vs_pytorch`) while guarding nullable `serving_summary`.
- **LoRA-to-HF merge & GGUF handoff ([merge_lora_for_gguf.py][p5-merge-script], [test_merge_lora_for_gguf.py][p5-merge-tests]):**
  - `scripts/merge_lora_for_gguf.py` merges a trained `neural_compiler` safetensors LoRA adapter
    into a standalone HuggingFace checkpoint directory ready for `llama.cpp`
    `convert_hf_to_gguf.py` without PEFT. Defaults stay offline-safe (`local_files_only=True`,
    `trust_remote_code=False`, CPU `device_map=None`, `--dtype auto`, `--max-shard-size 5GB`),
    and non-empty `--output-dir` targets fail closed unless `--overwrite` is supplied.
  - `--dry-run` inspects the safetensors header via `inspect_lora_file()` (`neural_compiler_lora_config`
    metadata, paired `.lora_a`/`.lora_b` tensors, SHA-256), validates `--output-dir`, and checks
    Colab port-8080 safety without loading base weights or writing files.
  - Live execution folds adapters via `load_local_causal_lm` + `load_lora_weights(..., inject_if_needed=True)`
    + `merge_lora()` (asserting zero remaining `LoRALinear` submodules) and saves safetensors +
    tokenizer alongside an atomic `merge_manifest.json`. Passing `--verify` measures pre- vs.
    post-merge `torch.inference_mode()` logit parity on `--verify-prompt` (default
    `"Compute 6 * 7."`), recording `max_abs_logit_diff` and `mean_abs_logit_diff` without
    imputation.
  - `build_gguf_handoff()` prints and persists the exact `convert_hf_to_gguf.py` vector
    (`--gguf-outtype` default `bf16`, `--gguf-outfile` default `<output-dir>.gguf`) and the
    port-`8081` `build_llama_server_command()` launch vector.
- **Serving benchmark comparison & standalone mode ([benchmark_serving.py][p5-bench-script], [test_benchmark_serving.py][p5-bench-tests]):**
  - `scripts/benchmark_serving.py` accepts optional `--llama-server-url`, `--llama-server-grammar`
    (`auto`, `tool_call`, or a validated `.gbnf` file; rejects `dsl` on `python_tool` sweeps),
    `--llama-server-only`, and `--llama-cases-out`. Validation (including Colab port-`8080`
    rejection and grammar checks) runs before `--dry-run` exits.
  - Side-by-side runs preserve strict schema-v1 `serving_cases` (`--output`, replayable via
    `neural-compiler --serving-report`), isolate untimed `--warmup-cases` from timed server
    telemetry, optionally save schema-v1 `CaseResult` rows via `--llama-cases-out`, and append
    `report["llama_server"]` with `summary`, `by_family`, non-imputing `timings`
    (`total_prompt_ms`, `median_prompt_ms`, `prompt_ms_samples`, `total_predicted_ms`,
    `total_prompt_n`, `total_cache_n`, `cache_hit_turns`, `total_wall_ms`),
    `reference_validation`, and `paired_vs_pytorch` (`llama_server_vs_<mode>` elapsed deltas,
    `speedup_ratio`, `accuracy_delta`, and `exact_token_history_matches`).
  - `--llama-server-only` skips `load_local_causal_lm` and PyTorch serving modes, loads only the
    local tokenizer (`load_local_tokenizer`), rejects PyTorch-only flags (`--output`,
    `--check-logits`, `--omit-logits`, `--lora`, `--no-merge-lora`), and formats standalone
    `=== P5 llama-server Serving Telemetry ===` output in `format_serving_table()`.
- **Evidence limit:** All P5 serving, GBNF, CLI, pipeline, notebook, LoRA-merge, and serving
  benchmark contracts are verified offline via in-process HTTP mocks
  ([test_llama_server.py][p5-tests], [test_benchmark_serving.py][p5-bench-tests]) and tiny-model
  checkpoint round-trips ([test_merge_lora_for_gguf.py][p5-merge-tests]). Live GPU `llama-server`
  throughput, prefix-cache hit rate, and accuracy parity on `Qwen/Qwen3.5-4B` GGUF remain an open
  hardware qualification gate.

[ci-p5-backend-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51865325642
[ci-p5-cli-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51872856447
[ci-p5-pipeline-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51874155075
[ci-p5-notebooks-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51875229942
[ci-p5-merge-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51876671204
[ci-p5-bench-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51880227537
[p5-llama-server]: ../../src/neural_compiler/bridge/llama_server.py
[p5-gbnf]: ../../src/neural_compiler/ir/gbnf.py
[p5-runner]: ../../src/neural_compiler/eval/runner.py
[p5-cli]: ../../src/neural_compiler/cli.py
[p5-pipeline]: ../../scripts/run_qwen35_pipeline.sh
[p5-colab-nb]: ../../notebooks/colab_qwen35_runner.ipynb
[p5-kaggle-nb]: ../../notebooks/kaggle_qwen35_runner.ipynb
[p5-merge-script]: ../../scripts/merge_lora_for_gguf.py
[p5-bench-script]: ../../scripts/benchmark_serving.py
[p5-tests]: ../../tests/test_llama_server.py
[p5-merge-tests]: ../../tests/test_merge_lora_for_gguf.py
[p5-bench-tests]: ../../tests/test_benchmark_serving.py

### 2026-12-26: Long-run wall-clock guard (`--max-wall-hours`) and GRPO completion sentinel

Hardened multi-hour Kaggle (`Save & Run All`, 12-hour timeout) and Colab training runs so pipelines
stop cleanly with exit code `0` before platform timeouts and never mistake a partial per-iteration
GRPO checkpoint for a finished Stage 5 run (`2810dba`, `6484eb1`, `e615bfd`; verified green across
Python 3.10/3.12 Ruff, Pytest, Shellcheck, Whitepaper Numerical Audit, Offline Smoke, and zero-skip
Linux `cgroup2` containment CI in Runs [`#51939591425`][ci-wall-guard-2026-12-26],
[`#51953287134`][ci-grpo-sentinel-2026-12-26], and [`#51977613619`][ci-colab-wall-2026-12-26]):

- **Online GRPO & CLI wall-clock guard ([online.py][resilience-online], [cli.py][p5-cli]):**
  - `OnlineGRPOConfig` accepts optional `max_wall_hours: float | None = None` (validated finite
    positive); `OnlineGRPOSummary` records actual `iterations`, `stopped_early`, and `stop_reason`.
  - `run_online_grpo()` accepts an injectable `clock` (default `time.monotonic`) and checks elapsed
    wall time after atomically saving `grpo_lora.safetensors` at the end of each completed
    iteration, breaking cleanly once `elapsed_wall >= max_wall_hours * 3600.0`.
  - `neural-compiler --train-online-grpo` exposes `--max-wall-hours HOURS` (rejected when used
    without `--train-online-grpo` or with non-finite / `<= 0` values).
- **Pipeline wall-clock stop & runner notebooks ([run_qwen35_pipeline.sh][p5-pipeline], [kaggle_qwen35_runner.ipynb][p5-kaggle-nb], [colab_qwen35_runner.ipynb][p5-colab-nb]):**
  - `scripts/run_qwen35_pipeline.sh` adds optional `--max-wall-hours HOURS` (recorded in
    `run_manifest.json`) and honors optional `NEURAL_COMPILER_PIPELINE_START_EPOCH` (validated
    `0 < epoch <= now`) so notebook setup and download time count against the budget.
  - Before every uncompleted heavy stage (`baseline`, `collect` including per-language and
    timeout-recovery sub-steps without deleting completed shards, `sft`, `sft_eval`,
    `sft_router_probe`, `grpo`, `eval`, `dsl_eval`, `dsl_eval_constrained`, `router_eval`),
    `check_wall_budget` atomically writes `logs/wall_clock_stop.json` and records
    `stopped_wall_limit` in `logs/stage_timings.json`. Stage 5 forwards remaining wall hours to
    `--train-online-grpo` (raw `$MAX_WALL_HOURS` in `--dry-run`) and propagates `stopped_early`
    from `logs/train_online_grpo.json`. Offline Stage 8 (`summary`) still runs and the script
    exits with code `0`.
  - `notebooks/kaggle_qwen35_runner.ipynb` defaults to **`MAX_WALL_HOURS = 11.5`** (`0.0`
    disables), while `notebooks/colab_qwen35_runner.ipynb` exposes optional
    **`MAX_WALL_HOURS = 0.0`** parity. Both capture `NOTEBOOK_START_EPOCH`, export
    `NEURAL_COMPILER_PIPELINE_START_EPOCH` in `run_streamed()`, gate `--max-wall-hours` behind
    `if MAX_WALL_HOURS > 0.0:`, skip Cell 6 (`benchmark_serving.py`) cleanly when
    `logs/wall_clock_stop.json` exists or notebook elapsed time reaches `MAX_WALL_HOURS`, and let
    Cell 7 print `logs/wall_clock_stop.json` + GRPO `stopped_early`/`stop_reason` and push
    artifacts to `origin/kaggle-results` tagged `[wall-stop]`.
- **Atomic GRPO completion sentinel ([online.py][resilience-online], [run_qwen35_pipeline.sh][p5-pipeline]):**
  - Added and exported `grpo_checkpoint_state_path(output_path)` (`<output>.state.json`, i.e.,
    `grpo_lora.safetensors.state.json`). `run_online_grpo()` unlinks any stale sentinel before
    iteration 1 and atomically writes `{schema_version, completed, completed_iterations,
    target_iterations, stopped_early, stop_reason}` after each completed iteration's
    `_save_lora_atomic()`.
  - Under `--resume`, `grpo_checkpoint_status()` skips Stage 5 only when `grpo_lora.safetensors`
    has either a valid `.state.json` with `completed == true`, `not stopped_early`, and
    `completed_iterations >= max(target_iterations, --grpo-iterations)` or a legacy pre-sentinel
    `logs/train_online_grpo.json` confirming `not stopped_early` and `iterations >=
    --grpo-iterations`. Partial wall-stopped, fewer-iteration, or crashed/orphan checkpoints log
    the exact status and re-run Stage 5 cleanly from the SFT/init anchor (preserving zero-copy
    KL anchoring to SFT weights).
- **Evidence limit:** Verified offline via deterministic clock/crash unit tests
  ([test_training.py][resilience-train-tests]), backdated-epoch live CPU pipeline probes, a 5-case
  `--resume` sentinel matrix, and parametrized Kaggle/Colab notebook AST checks
  ([test_smoke.py][resilience-smoke-tests]). Live 11.5h Kaggle 2×T4 wall-stop and resumed
  `v6` Stage 5 completion remain to be observed on hardware.

[ci-wall-guard-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51939591425
[ci-grpo-sentinel-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51953287134
[ci-colab-wall-2026-12-26]: https://github.com/venim1103/neural-compiler/actions/runs/51977613619
[resilience-online]: ../../src/neural_compiler/train/online.py
[resilience-train-tests]: ../../tests/test_training.py
[resilience-smoke-tests]: ../../tests/test_smoke.py

### 2026-12-27: Kaggle `2× T4` resumed SFT + 4-iteration DSL GRPO and serving results (`f0a7b8b`)

Completed a full Kaggle `2× Tesla T4` run (`runs/qwen35_4b_kaggle_2xt4`, `60` unzipped artifacts
auto-pushed cleanly to [`origin/kaggle-results` @ `f0a7b8b`][kaggle-res-f0a7b8b] with no
`[wall-stop]` or `[partial]` tag; `git_sha: b4044a5`, `Qwen/Qwen3.5-4B`, `float16`,
`--sandbox container`, `gcc` + `tcc`, `num_workers = 2`, Python `3.13.16`, PyTorch `2.11.0+cu130`,
Transformers `5.20.2`; `0` protocol or sandbox errors across all evaluation reports):

- **Run provenance & configuration note:**
  - Resumed Stages 0–4c (`cohorts`, `collect`, `sft` skipped in `0.0 m`, plus carried-over
    `sft_eval` [`66.12 m`] and `sft_router_probe` [`12.08 m`]) from the 11-family
    `v6_ood_router_recovery` cohort and routing-token-weighted SFT checkpoint (`176` dev tasks
    across `11` families × `16`, `120` unseen eval tasks across `6` disjoint OOD families × `20`;
    `0` overlap across `case_ids`, `families`, and `evaluation_prompt_overlap_ids`).
  - The resumed session (`2026-12-26T20:57:41Z` → `2026-12-27T04:11:18Z`, `~7h 14m` pipeline
    wall time: `baseline` `123.72 m`, `grpo` `150.77 m`, `eval` `123.07 m`, `dsl_eval` `34.63 m`,
    `summary` `0.60 m`) executed under the default **`compiler` / `dsl`** profile
    (`RUN_NAME = "qwen35_4b_kaggle_2xt4"`, `max_wall_hours: null`, `llama_server_url: null`,
    `reward_config: {length_penalty_per_token: 0.0, execution_penalty_per_second: 0.0,
    gate_efficiency_on_correct: false}`) and did **not** run `router_eval` or
    `dsl_eval_constrained`.
- **Resumed SFT & 4-iteration online DSL GRPO summary:**
  - Resumed SFT collect (`collect_sft.json`): `175/176` saved/correct, `mean_reward = 0.8626`,
    `calls_by_language: {"python": 117, "c": 79, "dsl": 13}`.
  - Resumed routing-token-weighted LoRA SFT (`train_sft.json`): `175` records, `3` epochs,
    `33` steps, `128,331` active tokens, `routing_token_weight = 25.0`, `606` routing tokens;
    total loss `0.31420 → 0.19602`, routing-token NLL `2.2823 → 1.0392` (step 32 min `0.2864`).
  - Resumed post-SFT stratified probe (`sft_router_probe.json`, `44` dev tasks, `4`/family):
    `36/44` correct (`81.8%`), `mean_reward = 0.6471`, `calls_by_language: {"python": 47,
    "c": 14}` (`c` active on `divisor_count_prefix` `7`, `mobius_sum` `6`, `divisor_sum_prefix`
    `1`; `0` `dsl` calls).
  - Online GRPO (`train_online_grpo.json` + `grpo_lora.safetensors.state.json`): `4` iterations ×
    `8` tasks × `4` rollouts = `128` rollouts (`16` steps, `68,858` active tokens, `0` skipped
    updates, `353` tool calls — `100%` `dsl`: `90 / 98 / 81 / 84`). Mean reward progressed
    **`0.4531 → 0.2281 → 0.5656 → 0.5797`** (`18/32 → 11/32 → 21/32 → 21/32` correct, `71/128`
    total), `mean_kl` `4.25e-5 → 1.97e-3`. Completion sentinel verified live:
    `{schema_version: 1, completed: true, completed_iterations: 4, target_iterations: 4,
    stopped_early: false, stop_reason: null}`.
- **Held-out unseen eval (`n=120`, 6 disjoint OOD families, offline reference-verified):**
  - **Baseline (`baseline_report.json`):** `no_tool` **14.2%** (`17/120`, `[9.0%, 21.5%]`,
    `433.52 s/corr`, `100` `budget_exhausted`, `3` `wrong_answer`); `python_tool` **95.8%**
    (`115/120`, `[90.6%, 98.2%]`, `26.24 s/corr`, `36,946` gen tokens, `146` calls, `651.36 s`
    exec; `20/20` on 5 `held_out` families, `15/20` `totient_sum` at `93.35 s/corr`); forced `c`
    **85.8%** (`103/120`, `[78.5%, 91.0%]`, `41.70 s/corr`, `163` calls; `20/20` `totient_sum`
    at `26.49 s/corr`, `-40.21 s` p50 paired delta vs. `python_tool`, `11/20`
    `continued_fraction`).
  - **Resumed SFT (`sft_eval_report.json`):** `no_tool` **14.2%** (`17/120`, `446.36 s/corr`);
    `python_tool` **88.3%** (`106/120`, `[81.4%, 92.9%]`, `33.78 s/corr`, `151` calls, `2`
    timeouts; `totient_sum` dropped to `8/20` at `226.03 s/corr`); forced `c` **91.7%**
    (`110/120`, `[85.3%, 95.4%]`, `38.66 s/corr`, `160` calls; `20/20` on `fibonacci_mod`,
    `gcd_lcm_pair`, `polynomial_eval_mod`, and `totient_sum` [`27.96 s/corr`, `-70.58 s` p50
    paired delta vs. `python_tool`], `18/20` `divisor_sum`, `12/20` `continued_fraction`).
  - **4-iter DSL GRPO (`grpo_eval_report.json`):** `no_tool` **14.2%** (`17/120`, `434.74 s/corr`);
    `python_tool` **91.7%** (`110/120`, `[85.3%, 95.4%]`, `28.92 s/corr`, `38,494` gen tokens,
    `147` calls, `1` timeout; recovered `+4` vs. SFT with `totient_sum` `11/20` and
    `fibonacci_mod` `19/20`); forced `c` **85.8%** (`103/120`, `[78.5%, 91.0%]`, `39.25 s/corr`,
    `159` calls; `20/20` `totient_sum` [`26.63 s/corr`, `-49.29 s` p50 paired delta vs.
    `python_tool`], `gcd_lcm_pair`, `polynomial_eval_mod`, `19/20` `fibonacci_mod`, `17/20`
    `divisor_sum`, regressed on `continued_fraction` `12/20 → 7/20`).
  - **Unconstrained forced `dsl` eval (`dsl_eval_report.json`):** **53.3%** (`64/120`,
    `[44.4%, 62.0%]`, `60.09 s/corr`, `58,544` gen tokens, `300` `dsl` calls, `47.86 s` exec,
    `31` `budget_exhausted`, `25` `wrong_answer`, `27` cases with duplicate loops):
    `gcd_lcm_pair` **20/20** (`5.29 s/corr`), `polynomial_eval_mod` **19/20** (`28.55 s/corr`),
    `divisor_sum` `8/20` (`11` `budget_exhausted`), `fibonacci_mod` `7/20` (`7` `budget_exhausted`,
    `6` `wrong_answer`), `totient_sum` `7/20` (`13` `budget_exhausted`, `0` `wrong_answer`),
    `continued_fraction` `3/20` (`17` `wrong_answer`).
- **Serving continuation benchmark (`serving_summary.json`, `n=10` held-out tasks, `prompt_mode="compiler"`, GRPO LoRA, `cuda:0` Tesla T4, `omit_logits: true`, `30/30` reference-verified):**
  - All three modes hit **10/10** (`100%`, `2,427` gen tokens, `539` injected tokens, `3,996`
    prompt tokens, `python: 10`, `0` duplicate calls/loops):
    - `live_pause_resume`: `161.78 s` (`16.18 s/corr`), `4,545` prefill tokens, `1.11 s` response
      continuation (`104.3 ms` p50, `130.9 ms` p95).
    - `prefix_cached_resubmission`: `161.54 s` (`16.15 s/corr`), `4,545` prefill tokens, `1.23 s`
      response continuation (`116.0 ms` p50, `144.1 ms` p95), `10/10` cache hits (`139.9 MiB` /
      `146,647,040 B` peak checkpoint, `0` evictions), **10/10 exact token history & exact logit
      tensor matches vs. live (`max_abs_logit_diff = 0.0`)**.
    - `full_reprefill_resubmission`: `167.01 s` (`16.70 s/corr`), `10,823` prefill tokens
      (**$2.38\times$**), `6.73 s` response continuation (`707.4 ms` p50, `851.4 ms` p95 —
      **$6.1\text{–}6.8\times$** slower p50 than prefix-cached/live), `10/10` exact token history
      matches (`0/10` exact logit tensor matches, `max_abs_logit_diff = 0.11328125`).
- **Remaining open hardware gates:** Live `v6` multi-tier OOD router GRPO + `router_eval` (with
  `PROMPT_MODE = "router"`, `MAX_WALL_HOURS = 11.5`, `EXEC_PENALTY > 0`, and
  `GATE_EFFICIENCY_ON_CORRECT = True`), grammar-constrained `dsl_eval_constrained` on GPU, and
  live GPU `llama-server` P5 GGUF qualification remain open.

[kaggle-res-f0a7b8b]: https://github.com/venim1103/neural-compiler/commit/f0a7b8b

### 2026-12-27: Cross-run comparison (`v4`/`v4b`/`v5` vs. `f0a7b8b`), `v5` rollout/transcript audit, R1 DSL failure taxonomy, and landed diagnostics (`8d96455`, `81123f4`)

Audited `origin/kaggle-results` transcripts and rollouts across all four Kaggle `2× T4` runs on
the identical `n=120` disjoint OOD eval cohort (`6` families × `20`, `seed=1`, `0` dev/eval
overlap) and landed two CI-verified diagnostic/observability updates on `main`:

- **Cross-run comparison (`v4_router_full` [`3e716d2`], `v4b_router_penalized` [`fd20b00`],
  `v5_router_weighted_sft` [`84c4541`], and `qwen35_4b_kaggle_2xt4` [`f0a7b8b` / `b4044a5`]):**
  - **Forced DSL (`f0a7b8b` unconstrained vs. `v4` `dsl_constrained_report.json`):** Dedicated
    4-iter DSL GRPO (`f0a7b8b`, `128` rollouts, 100% `dsl`, unconstrained on `b4044a5`) beat
    `v4`'s router-trained grammar-constrained DSL eval (`3e716d2`, `11` DSL rollouts) by
    **`+14/120` (`+11.7 pp`)** and **`-23.71 s/corr` (`-28.3%`)**: `64/120` (**53.3%**,
    `60.09 s/corr`, `47.86 s` exec / `9.4 ms` p50, `20,483` injected tokens, `25` `wrong_answer` /
    `31` `budget_exhausted`) vs. `50/120` (**41.7%**, `83.80 s/corr`, `126.43 s` exec / `154.7 ms`
    p50, `30,504` injected tokens, `30` `wrong_answer` / `40` `budget_exhausted`). Per-family
    gains came from `divisor_sum` (`1/20 → 8/20`), `totient_sum` (`4/20 → 7/20`),
    `continued_fraction` (`0/20 → 3/20`), and `polynomial_eval_mod` (`18/20 → 19/20`), with
    `gcd_lcm_pair` (`20/20`) and `fibonacci_mod` (`7/20`) flat. *(Confounded factors: `128` vs.
    `11` DSL GRPO rollouts and unconstrained `b4044a5` vs. grammar-constrained `3e716d2`.)*
  - **`python_tool`, forced `c`, and `router_eval`:** Across the router series, `python_tool`
    rose `116/120` (`v4`) → `118/120` (`v4b`) → **`119/120`** (`v5`, `23.92 s/corr`) and
    `router_eval` peaked on `v5` at **`111/120` (`92.5%`) / `13.91 s/corr`**—yet all three router
    runs emitted **`100%` Python (`0` `c`, `0` `dsl`)** on OOD `router_eval` (`v4`: `146`, `v4b`:
    `143`, `v5`: `125` Python calls). On `f0a7b8b`, the resumed 11-family `v6` SFT traded
    `python_tool` accuracy (`115 → 106/120`, `totient_sum` `15 → 8/20`) for a new high on forced
    `c` (**`110/120`**, `91.7%`), after which 4-iter DSL GRPO partially recovered `python_tool`
    (`110/120`) while pulling forced `c` back to `103/120` (`continued_fraction` `12/20 → 7/20`).
  - **Serving continuation invariance (`n=10`):** All four checkpoints achieved **`10/10`** across
    all three modes (`10/10` Python) with **`10/10` exact token-history & exact logit-tensor
    parity (`max_abs_logit_diff = 0.0`)** between `prefix_cached_resubmission` (`146.55–146.65 MB`
    peak checkpoint, `10/10` hits, `110.3–116.7 ms` p50) and `live_pause_resume`
    (`100.8–104.3 ms` p50), vs. `5.7–7.2×` slower p50 continuation and `2.33–2.38×` prefill tokens
    on `full_reprefill_resubmission` (`0/10` exact logits, `max_abs_logit_diff = 0.0703–0.1484`).
    GRPO length penalty compressed generated tokens (`v4b`: `2,165` vs. unpenalized `f0a7b8b`:
    `2,427`, `-10.8%`).
- **`v5_router_weighted_sft` transcript & rollout audit (isolating the OOD `totient_sum` speedup
  and `0%` OOD C gap):**
  - **OOD `totient_sum` speedup (`router_eval_transcripts.json`, `n=20`):** `v5` achieved its
    `87.8%` execution-time drop (`554.31 s` → `67.39 s`; p50 `20.005 s` → `1.839 s`; `67.66` →
    `15.23 s/corr`, `4.44×` wall speedup, `19/20` accuracy) **entirely inside Python** by
    eliminating timeouts rather than routing to C. `python_tool` opened `20/20` cases with naive
    $O(n\sqrt{n})$ trial division (`43` calls, `23` 20s CPU `returncode: -24` timeouts burning
    `~460.2 s`, `11,201` gen tokens), whereas `v5` `router_eval` emitted a 1-call $O(n\log\log n)$
    Python Euler sieve on `19/20` cases (only `s5046-15` timed out once on Call 1; `21` calls, `1`
    timeout, `3,293` gen tokens). The same length-compression pressure also shifted `fibonacci_mod`
    on `18/20` cases from `~461`-token matrix exponentiation to `~166`-token $O(n)$ loops
    (`-10.24 s` p50 wall time) and `continued_fraction` from `fractions.Fraction` (`20/20` on
    `python_tool`) to shorter manual integer loops (`14/20`, `6` `num, den = 1, 1` init bugs).
  - **Why `28.7%` in-distribution C (`119/415` dev GRPO calls) did not transfer OOD
    (`grpo_rollouts.jsonl` + `sft_router_probe.json`):**
    - Even post-SFT (`sft_router_probe.json`), C was limited to `recurrence_prefix` (`c: 4, py: 1`),
      `divisor_sum_prefix` (`c: 2, py: 3`), and `linear_congruence` (`c: 1, dsl: 3, py: 2`), while
      `prime_sum_sieve`, `binomial_coefficient`, `harmonic_partial_sum`, and
      `modular_exponentiation` were `4/4` Python (`0` C).
    - Across **all 8 `prime_sum_sieve` groups (`48/48` rollouts)** in `grpo_rollouts.jsonl`, `v5`
      emitted **`48/48` Python (`0` C, `0` DSL)** with $P(\text{python}) \in [94.7\%, 97.6\%]$
      (`logprob` `-0.0245` to `-0.0544`). With zero C exploration on sieves, GRPO instead
      contrasted slow trial-division/`sympy` runs clamped at the `0.5000` reward floor
      (`4.43–19.35 s`) against fast Python sieves (`0.37–1.68 s`, `reward = 0.7039–0.8960`),
      lifting repeated task `prime_sum_sieve-s5045-6` from `2/6` fast sieves (Iter 3) to `6/6`
      (Iter 7) — directly explaining why `v5` generalized fast Python sieves (not C) to OOD
      `totient_sum`.
    - Across **all 8 Iteration 8 groups (lines `337–384`, `48` rollouts: `28` C, `20` Python, `0`
      DSL; `47/48` correct):** clean 1-call C strongly beat Python on `divisor_sum_prefix`
      (`0.7825–0.8786` [`0.194–0.992 s`] vs. `0.5000` [`4.393 s`], `+0.283` to `+0.379`, driving
      $P(\text{c}) \in [69.2\%, 75.9\%]$, while C timeout/compile-retry rollouts fell to
      `0.4500–0.5369`); C narrowly beat shorter Python on `recurrence_prefix` (`0.9482–0.9600`
      [`0.010–0.012 s`] vs. `0.9501–0.9505` [`0.110–0.113 s`], `+0.0020` to `+0.0076`,
      $P(\text{c}) \approx 70\%$); 1-call Python beat 3-call C on `linear_congruence`
      (`0.9180–0.9462` vs. `0.6978`, `+0.220` to `+0.248`, $P(\text{py}) = 68.0\%$,
      $P(\text{c}) = 12.8\%$); and `binomial_coefficient` ($P(\text{py}) = 98.3\%$) and
      `harmonic_partial_sum` ($P(\text{py}) = 99.4\%$) stayed locked to Python.
  - **Implication for true `v6` OOD router runs:** OOD C transfer on sieve/compute-bound tasks
    requires dev sieve families whose SFT trajectories win in C (not Python), paired with
    `PROMPT_MODE = "router"`, `EXEC_PENALTY > 0`, and `GATE_EFFICIENCY_ON_CORRECT = True`.
- **`f0a7b8b` R1 DSL failure taxonomy (`dsl_eval_cases.json` & `dsl_eval_transcripts.json`, `56`
  failures: `31` `budget_exhausted` + `25` `wrong_answer`; `0` compiler miscompilations):**
  - `continued_fraction` (`3/20`, `17` `wrong_answer`, `0` `budget_exhausted`): `20/20` hit
    multi-return helper error on Call 1, then failed on manual 2-int fraction arithmetic (`13`
    swapped `a, b = b, a * xs[i] + b`, `3` missing reciprocal `num, den = a * den + num, den`,
    `1` bad init `num, den = 1, 1`).
  - `divisor_sum` (`8/20`, `11` `budget_exhausted`, `1` `wrong_answer`): `8` 4-call
    `Dict → Tuple → List literal` compile cascades hitting the 1,024-token cap, `3` duplicate
    `Dict` compile-error loops, `1` `*=` instead of `+=` (`s3028-15`).
  - `fibonacci_mod` (`7/20`, `6` `wrong_answer`, `7` `budget_exhausted`): `6` $O(n)$ off-by-one
    `range(n - 1)` + `print(a)` ($F_{n-1}$) when $n \in [2.9\text{M}, 26.6\text{M}]$ fit fuel;
    `3` fuel-trap → bare `print(fibmod)` → 2D `mat_mul` cascades; `2` `def fibmod` shadows →
    2D `mat_mul`; `1` fuel-trap + `def fibmod` + list literal; `1` unrolled `if` table (`0` calls).
  - `totient_sum` (`7/20`, `13` `budget_exhausted`, `0` `wrong_answer`): `20/20` hit
    $O(n\sqrt{n})$ fuel trap on Call 1 → `6` `def sieve_phi ... return phi` 5-call exhaustions
    (after `list(range(n + 1))` → `ListComp` → scalar-return error), `5` exact-duplicate
    $O(n\sqrt{n})$ fuel-trap loops, `1` double $O(n\sqrt{n})$ + `list(range)` + `ListComp` token
    exhaustion, `1` comment-repetition degeneration (`s5046-17`).
  - `polynomial_eval_mod` (`19/20`, `1` `wrong_answer`): `s2019-3` shifted every power of `x` via
    `x1 = mulmod(x, x, MOD)`.
- **Loop-breaker audit & landed fixes on `main`:**
  - Confirmed `loop_breaker_triggers: 0` in `dsl_eval_report.json` despite `27` duplicate-loop
    cases (`26` `duplicate_calls`, `46` `duplicate_failures`: `divisor_sum` `14`, `totient_sum`
    `11`, `fibonacci_mod` `2`) was expected: [`EvaluationHarness.run()`][eval-harness-2026-12-27]
    always records duplicate telemetry while hint injection (`--loop-breaker` / `LOOP_BREAKER`) is
    opt-in and defaults to `False` across notebooks, pipeline script, and CLI.
  - **`8d96455`** ([CI Run `#52123727125`][ci-dsl-diag-2026-12-27], all 3 jobs green): Sharpened
    R1 DSL compiler diagnostics and WASM fuel-trap hints in [`src/neural_compiler/ir/dsl.py`][r1-dsl-src-2026-12-27]
    (covered in [`tests/test_ir_dsl.py`][r1-dsl-tests-2026-12-27]) for `Dict`, `Tuple`, `ListComp`,
    `list(range(...))`, `list()`, `range()`, helper returning a list, bare intrinsic references
    (`print(fibmod)` → `fibmod(n, m)`), intrinsic shadowing (`_DSL_INTRINSIC_SIGNATURES`), and
    `_DSL_FUEL_HINT` (`[0] * (n + 1)` sieve + `fibmod(n, m)`, `powmod(a, e, m)`).
  - **`81123f4`** ([CI Run `#52131839509`][ci-manifest-obs-2026-12-27], all 3 jobs green): Added
    `prompt_mode`, `loop_breaker`, and `constrain_dsl_grammar` to Stage 0 `run_manifest.json` in
    [`scripts/run_qwen35_pipeline.sh`][p5-pipeline], verified by live `preflight` probes in
    [`tests/test_smoke.py`][resilience-smoke-tests].

[ci-dsl-diag-2026-12-27]: https://github.com/venim1103/neural-compiler/actions/runs/52123727125
[ci-manifest-obs-2026-12-27]: https://github.com/venim1103/neural-compiler/actions/runs/52131839509
[r1-dsl-src-2026-12-27]: ../../src/neural_compiler/ir/dsl.py
[r1-dsl-tests-2026-12-27]: ../../tests/test_ir_dsl.py
[eval-harness-2026-12-27]: ../../src/neural_compiler/eval/harness.py

[direction-history-map]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md
[direction-history-001]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-bounded-offline-evaluation-prerequisites
[direction-history-002]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-exact-boundary-cpu-hybrid-checkpoints
[direction-history-003]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-paired-casefamily-reporting
[direction-history-004]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-opt-in-syscall-filter-plumbing
[direction-history-005]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-source-only-import-policy-inventory
[direction-history-006]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-opt-in-delegated-cgroup-requests
[direction-history-007]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-evaluation-correctness-beyond-qualification-blockers
[direction-history-008]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-serving-dependency-compatibility-prerequisite
[direction-history-009]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-repeated-stopping-diagnosis-and-continuation-safeguards
[direction-history-010]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-actual-continuation-and-complete-model-mode-guards
[direction-history-011]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-checkpoint-identity-bound-to-the-initial-prefix
[direction-history-012]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-user-requested-wip-checkpoint-and-pause
[direction-history-013]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-ci-repair-and-multi-family-offline-evaluation-prerequisites
[direction-history-014]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-bounded-checkpoint-store-and-offline-p0-serving-comparison-harness
[direction-history-015]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-in-jail-c99assembly-bridge-module-and-candidate-p1-policy-baselines
[direction-history-016]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-unified-jailed-wasmx86-bridge-wrappers-and-cli-policynative-entry-points
[direction-history-017]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-uncertainty-intervals-paired-deltas-jailed-tcc-fast-path-and-import-pre-filter
[direction-history-018]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-12-unified-bridgepolicy-dispatcher-and-red-team-contract-suite
[direction-history-019]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-review-of-intervening-implementation-and-contract-repairs
[direction-history-020]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-failed-turn-boundaries-in-full-re-prefill-comparison
[direction-history-021]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-impossible-evaluation-records-fail-before-aggregation
[direction-history-022]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-stateless-model-identity-and-deterministic-ci-classification
[direction-history-023]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-primary-sglang-compatibility-prerequisite-recovered
[direction-history-024]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-standalone-native-framing-budgets-reject-invalid-caps
[direction-history-025]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-cpu-continuation-identity-includes-generation-eos-settings
[direction-history-026]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-jail-setup-consumes-the-execution-allowance
[direction-history-027]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-checkpoint-capacity-failures-remain-matched-failed-cases
[direction-history-028]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-invalid-final-answer-formats-cannot-count-as-correct
[direction-history-029]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-target-checkpoint-storage-lower-bounds-metadata-only
[direction-history-030]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-explicit-adapter-snapshot-overrides-reach-the-comparison-helper
[direction-history-031]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-target-loader-metadata-supports-the-existing-causal-interface
[direction-history-032]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-pinned-sglang-api-and-checkpoint-source-evidence
[direction-history-033]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-jail-startup-status-is-independent-of-guest-stderr
[direction-history-034]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-matched-synthetic-suites-validate-seeds-before-arithmetic
[direction-history-035]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-checker-result-flags-must-satisfy-their-boolean-contract
[direction-history-036]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-paired-comparison-effects-remain-visible-within-each-family
[direction-history-037]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-pinned-engine-sessions-are-an-integration-candidate-not-a-cache-proof
[direction-history-038]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-append-only-session-record-ownership-traced-at-the-pinned-source
[direction-history-039]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-reject-decode-budgets-before-touching-a-continuation-boundary
[direction-history-040]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-snapshot-overrides-are-admitted-before-prefix-cache-work
[direction-history-041]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-13-native-preparation-shares-the-execution-wall-allowance
[direction-history-042]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-python-importsource-preparation-consumes-the-same-allowance
[direction-history-043]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-cli-source-ingestion-stops-at-the-byte-budget-sentinel
[direction-history-044]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-pinned-internal-stop-token-retention-is-source-confirmed
[direction-history-045]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-pinned-detokenization-separates-text-trimming-from-token-output
[direction-history-046]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-no-tool-records-cannot-include-execution-or-injected-tokens
[direction-history-047]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-injected-totals-reconcile-with-per-call-response-tokens
[direction-history-048]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-execution-result-and-call-labels-use-the-closed-status-contract
[direction-history-049]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-pinned-response-assembly-distinguishes-delta-and-cumulative-ids
[direction-history-050]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-successful-execution-results-cannot-contain-failed-exits
[direction-history-051]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-pinned-pause-controls-are-global-server-controls
[direction-history-052]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-token-ids-are-validated-before-model-or-prefix-cache-work
[direction-history-053]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-outer-workspace-io-failures-remain-explicit-execution-results
[direction-history-054]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-pinned-scheduler-emits-through-stop-token-deltas
[direction-history-055]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-remaining-queue-gates-checked-against-current-resources
[direction-history-056]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-synchronized-result-return-timing-prerequisite
[direction-history-057]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-matched-serving-deltas-including-family-effects
[direction-history-058]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-reject-expired-result-prefill-before-model-work
[direction-history-059]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-per-family-serving-costs-share-the-aggregate-contract
[direction-history-060]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-harmonic-fixture-wording-matches-exact-equivalence
[direction-history-061]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-declare-configured-executors-without-changing-native-framing
[direction-history-062]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-retain-observed-prompt-size-separately-from-generated-tokens
[direction-history-063]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-reject-malformed-samples-before-terminal-boundary-mutation
[direction-history-064]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-enforce-decoder-callbackresult-conformance-before-scoring
[direction-history-065]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-invalidate-sessions-after-potentially-mutating-model-failure
[direction-history-066]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-admit-only-valid-model-logit-column-samples
[direction-history-067]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-capture-independent-serving-logit-evidence
[direction-history-068]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-identify-the-captured-serving-logit-prefix
[direction-history-069]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-validate-causal-logit-shape-before-healthy-cache-commitment
[direction-history-070]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-preflight-serving-settings-before-factory-side-effects
[direction-history-071]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-distinguish-token-limit-cuts-from-malformed-call-termination
[direction-history-072]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-reject-premature-decoder-length-claims
[direction-history-073]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-reject-invalid-template-ids-before-factory-admission
[direction-history-074]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-complete-sampler-factory-input-preflight
[direction-history-075]: PROJECT_DIRECTION_HISTORY_2026-11-12_16.md#2026-11-16-reject-empty-templates-and-reassess-remaining-gates
[direction-history-17-19-map]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md
[direction-history-076]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-reject-nonfinite-greedy-selections-before-token-commitment
[direction-history-077]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-keep-trusted-exec-failures-out-of-guest-error-outcomes
[direction-history-078]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-pin-offline-tokenizer-evidence-and-recheck-next-milestones
[direction-history-079]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-reject-reused-task-labels-with-mismatched-observed-text
[direction-history-080]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-preserve-configured-budgets-in-independently-paired-evidence
[direction-history-081]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-persist-validated-offline-case-evidence
[direction-history-082]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-replay-matched-reports-through-the-public-cli
[direction-history-083]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-reject-invalid-observed-serving-work
[direction-history-084]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-persist-exact-task-specifications-without-executable-checkers
[direction-history-085]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-recheck-saved-outcomes-against-exact-references
[direction-history-086]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-persist-complete-cpu-serving-observations-without-pickle
[direction-history-087]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-replay-saved-serving-reports-through-the-public-cli
[direction-history-088]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-reject-serving-pairs-with-known-prompt-length-mismatches
[direction-history-089]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-explicitly-check-recorded-same-boundary-cpu-logits
[direction-history-090]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-opt-in-numerical-checks-during-serving-report-replay
[direction-history-091]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-reject-boolean-evaluation-times-before-scoring
[direction-history-092]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-share-strict-timeout-admission-across-execution-tiers
[direction-history-093]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-reject-non-callable-stop-callbacks-before-hybrid-state-work
[direction-history-094]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-inspect-declared-developmentevaluation-task-overlaps-offline
[direction-history-095]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-optionally-include-task-cohort-inventory-during-report-replay
[direction-history-096]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-preflight-direct-adapter-sampler-overrides
[direction-history-097]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-prepare-opt-in-kernel-cgroup-pid-and-memory-checks
[direction-history-098]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-guard-live-configuration-without-tensor-version-counters
[direction-history-099]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-remaining-milestone-gates-after-the-new-source-prerequisites
[direction-history-100]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-account-for-independently-materialized-checkpoint-logits
[direction-history-101]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-enforce-the-frozen-syscall-policys-declared-tuple-input
[direction-history-102]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-bounded-trusted-python-startup-syscall-observations
[direction-history-103]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-reject-unrepresentable-native-runtime-work-counters
[direction-history-104]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-apply-counter-admission-to-shared-bridge-policies
[direction-history-105]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-trusted-native-tier-runtime-syscall-summaries
[direction-history-106]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-prepare-a-bounded-trusted-cpu-bandwidth-probe
[direction-history-107]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-remaining-gates-after-the-native-and-cpu-prerequisites
[direction-history-108]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-reject-incomplete-live-forward-cache-boundaries
[direction-history-109]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-preserve-generated-answer-content-and-exact-eos-boundaries
[direction-history-110]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-validate-configured-eos-ids-before-prefill
[direction-history-111]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-17-pinned-pause-controls-are-not-an-exact-tool-boundary
[direction-history-112]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-distinguish-input-construction-from-a-mutating-forward
[direction-history-113]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-pinned-observer-hook-is-a-more-relevant-integration-candidate
[direction-history-114]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-observer-capture-is-after-penalties-not-inherently-raw
[direction-history-115]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-expose-existing-jailed-wasmhex-tiers-through-the-cli
[direction-history-116]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-expose-bounded-runtime-work-controls-without-new-defaults
[direction-history-117]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-separate-jailed-runtime-import-failures-from-guest-errors
[direction-history-118]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-snapshot-the-frozen-dispatch-policys-import-allowlist
[direction-history-119]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-enforce-immutable-typed-call-histories-in-case-evidence
[direction-history-120]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-validate-serving-token-histories-before-evidence-allocation
[direction-history-121]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-18-archive-whole-historical-updates-without-losing-evidence
[direction-history-122]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-close-false-positive-scoring-in-the-native-experiment-path
[direction-history-123]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-preserve-finite-native-call-caps-and-token-limit-classification
[direction-history-124]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-include-prompt-framing-in-native-total-latency
[direction-history-125]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-reconcile-token-counts-in-serving-logit-replay
[direction-history-126]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-make-evaluation-intervals-independent-of-record-order
[direction-history-127]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-cap-evaluation-turns-before-sampling
[direction-history-128]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-apply-the-store-cap-before-copying-a-serving-snapshot
[direction-history-129]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-copy-stateless-serving-logits-only-when-releasing-a-session
[direction-history-130]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-release-comparison-state-before-the-next-mode
[direction-history-131]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-group-validated-offline-report-pairs-once
[direction-history-132]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-avoid-reconstructing-unused-cpu-logits-during-report-replay
[direction-history-133]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-apply-recorded-logit-tolerances-in-float64
[direction-history-134]: PROJECT_DIRECTION_HISTORY_2026-11-17_19.md#2026-11-19-reject-stale-final-logit-boundaries-during-numerical-replay
