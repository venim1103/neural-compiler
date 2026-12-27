#!/usr/bin/env bash
# Reproducible Colab / GPU pipeline for Qwen/Qwen3.5-4B:
#   0. preflight  - Record environment manifest and verify jailed Python + R1 DSL
#   1. cohorts    - Export disjoint core (dev) and held_out (eval) schema-v1 tasks
#   2. baseline   - Matched baseline eval (no_tool vs python_tool vs C/tcc)
#   3. collect    - Collect verified SFT trajectories on dev_tasks.json
#   4. sft        - Masked LoRA SFT cold start (--gradient-checkpointing)
#   5. grpo       - Online iterative GRPO (--gradient-checkpointing + zero-copy KL)
#   6. eval       - Evaluate trained GRPO LoRA adapter on held_out eval_tasks.json
#   7. dsl_eval   - Head-to-head R1 Typed Surface DSL eval (--current-best-lang dsl)
#   8. summary    - Offline replay & comparison table across all saved case files
#
# Safety defaults:
#   - Offline-by-default: never downloads HuggingFace weights unless --allow-download
#   - Never installs system/Python packages unless --setup-colab is explicitly passed
#   - Use --dry-run to inspect every command without executing model or jail work

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"

MODEL="Qwen/Qwen3.5-4B"
RUN_DIR="${REPO_ROOT}/.runs/qwen35_4b"
DTYPE="bfloat16"
DEVICE_MAP="cuda"
PER_FAMILY=20
DEV_PER_FAMILY=""
DEV_FAMILIES="core"
EVAL_FAMILIES="held_out"
DEV_SEED=0
EVAL_SEED=1
TRAIN_SEED=42

MAX_GENERATED_TOKENS=1024
MAX_CALLS=5
WALL_SECONDS=120
EXEC_TIMEOUT=20
COLLECT_MAX_CALLS=""
COLLECT_TIMEOUT=""
BASELINE_BEST_LANG="c"
C_COMPILER="tcc"
SANDBOX="bwrap"
PROMPT_MODE="neutral"
REUSE_NO_TOOL_CASES=""
NUM_WORKERS=1
WORKER_STAGGER_SECONDS=15

NUM_ROLLOUTS=4
TEMPERATURE="0.7"
TOP_P="0.95"

SFT_LANGUAGES="python"
SFT_DSL_FAMILIES=""
ROUTER_SFT=0
SFT_TOP_K_PER_CASE=""
SFT_EPOCHS=2
SFT_BATCH_SIZE=4
SFT_GRAD_ACCUM=4
SFT_LR="5e-5"
ROUTING_TOKEN_WEIGHT="1.0"
SFT_PROBE_PER_FAMILY=4
SFT_PROBE_TEMPERATURE="0.0"
REQUIRE_MULTITIER_SFT=0
COLLECT_TIMEOUT_RECOVERY=0
RECOVERY_FIRST_CALL_TIMEOUT="2.0"
RECOVERY_MAX_TASKS_PER_FAMILY=4
RECOVERY_FAMILIES=""

GRPO_ITERATIONS=5
GRPO_TASKS_PER_ITER=8
GRPO_BATCH_SIZE=4
GRPO_GRAD_ACCUM=2
GRPO_LR="2e-5"
GRPO_LANGUAGES="python,c"
ROUTER_LANGUAGES="python,c,dsl"
LENGTH_PENALTY="0.0"
EXEC_PENALTY="0.0"
EXEC_GRACE_SECONDS="0.0"
GATE_EFFICIENCY_ON_CORRECT=0
KL_BETA="0.02"
CLIP_EPS="0.2"
GRPO_ADV_STD_FLOOR="0.0"

LORA_RANK=16
LORA_ALPHA="32.0"
INIT_LORA=""

GRADIENT_CHECKPOINTING=1
CONSTRAIN_TOOL_SYNTAX=0
CONSTRAIN_DSL_GRAMMAR=0
LOOP_BREAKER=0
LLAMA_SERVER_URL=""
LLAMA_SERVER_GRAMMAR=""
MAX_WALL_HOURS=""
ALLOW_DOWNLOAD=0
SETUP_COLAB=0
DRY_RUN=0
RESUME=0
STAGES="all"

ALL_STAGES=(preflight cohorts baseline collect sft grpo eval dsl_eval summary)
VALID_STAGES=("${ALL_STAGES[@]}" sft_eval sft_router_probe dsl_eval_constrained router_eval)

usage() {
    cat <<'EOF'
Usage: scripts/run_qwen35_pipeline.sh [OPTIONS]

Run the reproducible Qwen/Qwen3.5-4B matched baseline, SFT cold start, online
GRPO (with --gradient-checkpointing and zero-copy LoRA KL), and R1 DSL
evaluation pipeline on a Linux GPU host or Google Colab.

Core options:
  --model MODEL                 HF model ID or local path (default: Qwen/Qwen3.5-4B)
  --run-dir DIR                 Output directory for artifacts/logs (default: .runs/qwen35_4b)
  --dtype DTYPE                 auto|bfloat16|float16|float32 (default: bfloat16)
  --device-map MAP              HF device_map, e.g. cuda or auto (default: cuda)
  --allow-download              Allow HuggingFace Hub downloads (default: local cache only)
  --setup-colab                 Opt-in: install bwrap/tcc/wabt/libseccomp2/wasmtime + editable pkg
  --stages LIST                 'all' or comma list of:
                                preflight,cohorts,baseline,collect,sft,grpo,eval,dsl_eval,summary
                                (plus optional opt-in stages: sft_eval,sft_router_probe,dsl_eval_constrained,router_eval)
  --resume                      Skip stages whose primary output file already exists
  --dry-run                     Print commands without executing them
  -h, --help                    Show this help message and exit

Cohort & budget options:
  --per-family N                Tasks per synthetic family for eval (and dev unless --dev-per-family is set; default: 20)
  --dev-per-family N            Optional override for tasks per family in Stage 1 dev cohort (default: same as --per-family)
  --dev-families LIST           Preset/family mix for Stage 1 dev cohort (default: core)
  --eval-families LIST          Preset/family mix for Stage 1 eval cohort (default: held_out)
  --dev-seed N                  Seed for dev cohort (default: 0)
  --eval-seed N                 Seed for eval cohort (default: 1)
  --train-seed N                Seed for sampling/training (default: 42)
  --max-generated-tokens N      Per-case/turn token budget (default: 1024)
  --max-calls N                 Max serial tool calls per case (default: 5)
  --wall-seconds SEC            Per-case wall-clock budget (default: 120)
  --timeout SEC                 Per-tool execution timeout (default: 20)
  --collect-max-calls N         Optional override for Stage 3 SFT collect --max-calls (default: inherit --max-calls)
  --collect-timeout SEC         Optional override for Stage 3 SFT collect --timeout (default: inherit --timeout)
  --baseline-best-lang LANG     current_best language for baseline/eval (default: c)
  --compiler COMPILER           C compiler inside jail: gcc|tcc (default: tcc)
  --sandbox MODE                Sandbox backend: bwrap (default) | container (explicit opt-in)
  --prompt-mode MODE            System prompt style: neutral|compiler|router|router_plan (default: neutral)
  --reuse-no-tool-cases FILE    Optional pre-validated schema-v1 cases JSON to reuse `no_tool` results in eval stages
  --num-workers N               Data-parallel GPU workers for Stages 2/3/6/7 (default: 1)
  --worker-stagger-seconds SEC  Delay between launching parallel GPU workers (default: 15)
  --constrain-tool-syntax       Enable ToolCallSyntaxConstraint during baseline/collect/grpo/eval
  --constrain-dsl-grammar       Enable DslGrammarConstraint during dsl collect/grpo/eval stages
  --loop-breaker                Opt-in: inject loop-breaker hints on duplicate tool calls/failures (default: off)
  --llama-server-url URL        Optional OpenAI-compatible llama-server URL for eval stages (e.g. http://127.0.0.1:8081)
  --llama-server-grammar SPEC   Optional GBNF grammar for eval stages with --llama-server-url (auto|tool_call|dsl|FILE)
  --max-wall-hours HOURS        Optional wall-clock budget (hours); stop cleanly (exit 0) before new heavy stages or GRPO iterations

Training options:
  --num-rollouts N              Rollouts per task for collect & online GRPO (default: 4)
  --temperature FLOAT           Sampling temperature (default: 0.7)
  --top-p FLOAT                 Nucleus top-p (default: 0.95)
  --sft-languages LIST          Comma-separated languages for Stage 3 SFT collect (default: python)
  --sft-dsl-families LIST       Optional preset/family list restricting Stage 3 DSL SFT collect (skips loop/fraction families)
  --router-sft                  Opt-in: Best-of-Tiers SFT collect under shared multi-tier prompt + --force-language + top-K merge
  --sft-top-k-per-case N        Keep at most top-N highest-reward verified trajectories per task in Stage 3 (default: 1 with --router-sft)
  --sft-epochs N                SFT epochs (default: 2)
  --sft-batch-size N            SFT microbatch size (default: 4)
  --sft-grad-accum N            SFT gradient accumulation steps (default: 4)
  --sft-lr FLOAT                SFT learning rate (default: 5e-5)
  --routing-token-weight FLOAT  Loss weight multiplier (>= 1.0) on <parameter=language> tokens in Stage 4 SFT (default: 1.0)
  --sft-probe-per-family N      Max dev tasks per family for opt-in sft_router_probe stage (default: 4)
  --sft-probe-temperature FLOAT Sampling temperature for sft_router_probe (default: 0.0 greedy)
  --require-multitier-sft       Fail fast in sft_router_probe if fewer than 2 tiers are called
  --collect-timeout-recovery    Opt-in: collect masked Turn-1 python timeout -> Turn-2 C recovery SFT trajectories in Stage 3
  --recovery-first-call-timeout SEC  Call-1 timeout cap in seconds for --collect-timeout-recovery (default: 2.0)
  --recovery-max-tasks-per-family N  Max dev tasks per family sampled for --collect-timeout-recovery (default: 4)
  --recovery-families LIST      Optional preset/family list restricting --collect-timeout-recovery (e.g. compute_bound_dev)
  --grpo-iterations N           Online GRPO outer iterations (default: 5)
  --grpo-tasks-per-iter N       Tasks sampled per GRPO iteration (default: 8)
  --grpo-batch-size N           GRPO microbatch size (default: 4)
  --grpo-grad-accum N           GRPO gradient accumulation steps (default: 2)
  --grpo-lr FLOAT               GRPO learning rate (default: 2e-5)
  --grpo-languages LIST         Comma-separated languages for online GRPO (default: python,c)
  --router-languages LIST       Comma-separated languages for opt-in router_eval (default: python,c,dsl)
  --length-penalty FLOAT        Per-generated-token reward penalty for collect/GRPO (default: 0.0)
  --exec-penalty FLOAT          Per-second tool execution reward penalty for collect/GRPO (default: 0.0)
  --exec-grace-seconds FLOAT    Grace threshold (s) subtracted from exec time before --exec-penalty (default: 0.0)
  --gate-efficiency-on-correct  Apply length/exec penalties only on correct rollouts (capped at 0.5*correct_reward)
  --kl-beta FLOAT               GRPO reference KL weight (default: 0.02)
  --clip-eps FLOAT              GRPO clip epsilon (default: 0.2)
  --grpo-adv-std-floor FLOAT    Minimum std denominator floor for GRPO advantages (default: 0.0)
  --lora-rank N                 LoRA rank (default: 16)
  --lora-alpha FLOAT            LoRA alpha (default: 32.0)
  --init-lora FILE              Optional starting LoRA adapter for grpo/eval/dsl_eval
  --no-gradient-checkpointing   Disable --gradient-checkpointing during SFT/GRPO
EOF
}

require_value() {
    local flag="$1"
    local remaining="$2"
    if [[ "$remaining" -lt 2 ]]; then
        printf 'Error: %s requires a value.\n' "$flag" >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) require_value "$1" "$#"; MODEL="$2"; shift 2 ;;
        --run-dir) require_value "$1" "$#"; RUN_DIR="$2"; shift 2 ;;
        --dtype) require_value "$1" "$#"; DTYPE="$2"; shift 2 ;;
        --device-map) require_value "$1" "$#"; DEVICE_MAP="$2"; shift 2 ;;
        --per-family) require_value "$1" "$#"; PER_FAMILY="$2"; shift 2 ;;
        --dev-per-family) require_value "$1" "$#"; DEV_PER_FAMILY="$2"; shift 2 ;;
        --dev-families) require_value "$1" "$#"; DEV_FAMILIES="$2"; shift 2 ;;
        --eval-families) require_value "$1" "$#"; EVAL_FAMILIES="$2"; shift 2 ;;
        --dev-seed) require_value "$1" "$#"; DEV_SEED="$2"; shift 2 ;;
        --eval-seed) require_value "$1" "$#"; EVAL_SEED="$2"; shift 2 ;;
        --train-seed) require_value "$1" "$#"; TRAIN_SEED="$2"; shift 2 ;;
        --max-generated-tokens) require_value "$1" "$#"; MAX_GENERATED_TOKENS="$2"; shift 2 ;;
        --max-calls) require_value "$1" "$#"; MAX_CALLS="$2"; shift 2 ;;
        --wall-seconds) require_value "$1" "$#"; WALL_SECONDS="$2"; shift 2 ;;
        --timeout) require_value "$1" "$#"; EXEC_TIMEOUT="$2"; shift 2 ;;
        --collect-max-calls) require_value "$1" "$#"; COLLECT_MAX_CALLS="$2"; shift 2 ;;
        --collect-timeout) require_value "$1" "$#"; COLLECT_TIMEOUT="$2"; shift 2 ;;
        --baseline-best-lang) require_value "$1" "$#"; BASELINE_BEST_LANG="$2"; shift 2 ;;
        --compiler) require_value "$1" "$#"; C_COMPILER="$2"; shift 2 ;;
        --sandbox) require_value "$1" "$#"; SANDBOX="$2"; shift 2 ;;
        --prompt-mode) require_value "$1" "$#"; PROMPT_MODE="$2"; shift 2 ;;
        --reuse-no-tool-cases) require_value "$1" "$#"; REUSE_NO_TOOL_CASES="$2"; shift 2 ;;
        --num-workers) require_value "$1" "$#"; NUM_WORKERS="$2"; shift 2 ;;
        --worker-stagger-seconds) require_value "$1" "$#"; WORKER_STAGGER_SECONDS="$2"; shift 2 ;;
        --num-rollouts) require_value "$1" "$#"; NUM_ROLLOUTS="$2"; shift 2 ;;
        --temperature) require_value "$1" "$#"; TEMPERATURE="$2"; shift 2 ;;
        --top-p) require_value "$1" "$#"; TOP_P="$2"; shift 2 ;;
        --sft-languages) require_value "$1" "$#"; SFT_LANGUAGES="$2"; shift 2 ;;
        --sft-dsl-families) require_value "$1" "$#"; SFT_DSL_FAMILIES="$2"; shift 2 ;;
        --router-sft) ROUTER_SFT=1; shift ;;
        --sft-top-k-per-case) require_value "$1" "$#"; SFT_TOP_K_PER_CASE="$2"; shift 2 ;;
        --sft-epochs) require_value "$1" "$#"; SFT_EPOCHS="$2"; shift 2 ;;
        --sft-batch-size) require_value "$1" "$#"; SFT_BATCH_SIZE="$2"; shift 2 ;;
        --sft-grad-accum) require_value "$1" "$#"; SFT_GRAD_ACCUM="$2"; shift 2 ;;
        --sft-lr) require_value "$1" "$#"; SFT_LR="$2"; shift 2 ;;
        --routing-token-weight) require_value "$1" "$#"; ROUTING_TOKEN_WEIGHT="$2"; shift 2 ;;
        --sft-probe-per-family) require_value "$1" "$#"; SFT_PROBE_PER_FAMILY="$2"; shift 2 ;;
        --sft-probe-temperature) require_value "$1" "$#"; SFT_PROBE_TEMPERATURE="$2"; shift 2 ;;
        --require-multitier-sft) REQUIRE_MULTITIER_SFT=1; shift ;;
        --collect-timeout-recovery) COLLECT_TIMEOUT_RECOVERY=1; shift ;;
        --recovery-first-call-timeout) require_value "$1" "$#"; RECOVERY_FIRST_CALL_TIMEOUT="$2"; shift 2 ;;
        --recovery-max-tasks-per-family) require_value "$1" "$#"; RECOVERY_MAX_TASKS_PER_FAMILY="$2"; shift 2 ;;
        --recovery-families) require_value "$1" "$#"; RECOVERY_FAMILIES="$2"; shift 2 ;;
        --grpo-iterations) require_value "$1" "$#"; GRPO_ITERATIONS="$2"; shift 2 ;;
        --grpo-tasks-per-iter) require_value "$1" "$#"; GRPO_TASKS_PER_ITER="$2"; shift 2 ;;
        --grpo-batch-size) require_value "$1" "$#"; GRPO_BATCH_SIZE="$2"; shift 2 ;;
        --grpo-grad-accum) require_value "$1" "$#"; GRPO_GRAD_ACCUM="$2"; shift 2 ;;
        --grpo-lr) require_value "$1" "$#"; GRPO_LR="$2"; shift 2 ;;
        --grpo-languages) require_value "$1" "$#"; GRPO_LANGUAGES="$2"; shift 2 ;;
        --router-languages) require_value "$1" "$#"; ROUTER_LANGUAGES="$2"; shift 2 ;;
        --length-penalty) require_value "$1" "$#"; LENGTH_PENALTY="$2"; shift 2 ;;
        --exec-penalty) require_value "$1" "$#"; EXEC_PENALTY="$2"; shift 2 ;;
        --exec-grace-seconds) require_value "$1" "$#"; EXEC_GRACE_SECONDS="$2"; shift 2 ;;
        --gate-efficiency-on-correct) GATE_EFFICIENCY_ON_CORRECT=1; shift ;;
        --kl-beta) require_value "$1" "$#"; KL_BETA="$2"; shift 2 ;;
        --clip-eps) require_value "$1" "$#"; CLIP_EPS="$2"; shift 2 ;;
        --grpo-adv-std-floor) require_value "$1" "$#"; GRPO_ADV_STD_FLOOR="$2"; shift 2 ;;
        --lora-rank) require_value "$1" "$#"; LORA_RANK="$2"; shift 2 ;;
        --lora-alpha) require_value "$1" "$#"; LORA_ALPHA="$2"; shift 2 ;;
        --init-lora) require_value "$1" "$#"; INIT_LORA="$2"; shift 2 ;;
        --stages) require_value "$1" "$#"; STAGES="$2"; shift 2 ;;
        --allow-download) ALLOW_DOWNLOAD=1; shift ;;
        --constrain-tool-syntax) CONSTRAIN_TOOL_SYNTAX=1; shift ;;
        --constrain-dsl-grammar) CONSTRAIN_DSL_GRAMMAR=1; shift ;;
        --loop-breaker) LOOP_BREAKER=1; shift ;;
        --llama-server-url) require_value "$1" "$#"; LLAMA_SERVER_URL="$2"; shift 2 ;;
        --llama-server-grammar) require_value "$1" "$#"; LLAMA_SERVER_GRAMMAR="$2"; shift 2 ;;
        --max-wall-hours) require_value "$1" "$#"; MAX_WALL_HOURS="$2"; shift 2 ;;
        --no-gradient-checkpointing) GRADIENT_CHECKPOINTING=0; shift ;;
        --setup-colab) SETUP_COLAB=1; shift ;;
        --resume) RESUME=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *)
            printf 'Error: unknown option: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$PYTHON_BIN" ]]; then
    printf 'Error: python3/python not found on PATH.\n' >&2
    exit 1
fi

if [[ "$SANDBOX" != "bwrap" && "$SANDBOX" != "container" ]]; then
    printf 'Error: unsupported --sandbox %s (valid: bwrap, container)\n' "$SANDBOX" >&2
    exit 2
fi

if [[ ! "$NUM_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Error: unsupported --num-workers %s (must be a positive integer)\n' "$NUM_WORKERS" >&2
    exit 2
fi

if [[ ! "$WORKER_STAGGER_SECONDS" =~ ^[0-9]+$ ]]; then
    printf 'Error: unsupported --worker-stagger-seconds %s (must be a nonnegative integer)\n' "$WORKER_STAGGER_SECONDS" >&2
    exit 2
fi

if [[ "$PROMPT_MODE" != "neutral" && "$PROMPT_MODE" != "compiler" && "$PROMPT_MODE" != "router" && "$PROMPT_MODE" != "router_plan" ]]; then
    printf 'Error: unsupported --prompt-mode %s (valid: neutral, compiler, router, router_plan)\n' "$PROMPT_MODE" >&2
    exit 2
fi

if [[ -n "$DEV_PER_FAMILY" && ! "$DEV_PER_FAMILY" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Error: unsupported --dev-per-family %s (must be a positive integer)\n' "$DEV_PER_FAMILY" >&2
    exit 2
fi
EFFECTIVE_DEV_PER_FAMILY="${DEV_PER_FAMILY:-$PER_FAMILY}"

if [[ -z "$DEV_FAMILIES" || "$DEV_FAMILIES" == ,* || "$DEV_FAMILIES" == *, || "$DEV_FAMILIES" == *,,* ]]; then
    printf 'Error: invalid --dev-families %s\n' "$DEV_FAMILIES" >&2
    exit 2
fi

if [[ -z "$EVAL_FAMILIES" || "$EVAL_FAMILIES" == ,* || "$EVAL_FAMILIES" == *, || "$EVAL_FAMILIES" == *,,* ]]; then
    printf 'Error: invalid --eval-families %s\n' "$EVAL_FAMILIES" >&2
    exit 2
fi

if [[ -n "$SFT_TOP_K_PER_CASE" && ! "$SFT_TOP_K_PER_CASE" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Error: unsupported --sft-top-k-per-case %s (must be a positive integer)\n' "$SFT_TOP_K_PER_CASE" >&2
    exit 2
fi

if [[ ! "$ROUTING_TOKEN_WEIGHT" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] || ! "$PYTHON_BIN" -c 'import math, sys; v = float(sys.argv[1]); sys.exit(0 if math.isfinite(v) and v >= 1.0 else 1)' "$ROUTING_TOKEN_WEIGHT"; then
    printf 'Error: unsupported --routing-token-weight %s (must be a finite number >= 1.0)\n' "$ROUTING_TOKEN_WEIGHT" >&2
    exit 2
fi

if [[ ! "$SFT_PROBE_PER_FAMILY" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Error: unsupported --sft-probe-per-family %s (must be a positive integer)\n' "$SFT_PROBE_PER_FAMILY" >&2
    exit 2
fi

if [[ ! "$SFT_PROBE_TEMPERATURE" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
    printf 'Error: unsupported --sft-probe-temperature %s (must be a finite nonnegative number)\n' "$SFT_PROBE_TEMPERATURE" >&2
    exit 2
fi

if [[ ! "$RECOVERY_FIRST_CALL_TIMEOUT" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] || ! "$PYTHON_BIN" -c 'import math, sys; v = float(sys.argv[1]); sys.exit(0 if math.isfinite(v) and v > 0.0 else 1)' "$RECOVERY_FIRST_CALL_TIMEOUT"; then
    printf 'Error: unsupported --recovery-first-call-timeout %s (must be a finite positive number)\n' "$RECOVERY_FIRST_CALL_TIMEOUT" >&2
    exit 2
fi

if [[ ! "$RECOVERY_MAX_TASKS_PER_FAMILY" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Error: unsupported --recovery-max-tasks-per-family %s (must be a positive integer)\n' "$RECOVERY_MAX_TASKS_PER_FAMILY" >&2
    exit 2
fi

if [[ -n "$COLLECT_MAX_CALLS" && ! "$COLLECT_MAX_CALLS" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Error: unsupported --collect-max-calls %s (must be a positive integer)\n' "$COLLECT_MAX_CALLS" >&2
    exit 2
fi

if [[ -n "$COLLECT_TIMEOUT" ]]; then
    if [[ ! "$COLLECT_TIMEOUT" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] || ! "$PYTHON_BIN" -c 'import math, sys; v = float(sys.argv[1]); sys.exit(0 if math.isfinite(v) and v > 0.0 else 1)' "$COLLECT_TIMEOUT"; then
        printf 'Error: unsupported --collect-timeout %s (must be a finite positive number)\n' "$COLLECT_TIMEOUT" >&2
        exit 2
    fi
fi

if [[ -n "$SFT_DSL_FAMILIES" && ( "$SFT_DSL_FAMILIES" == ,* || "$SFT_DSL_FAMILIES" == *, || "$SFT_DSL_FAMILIES" == *,,* ) ]]; then
    printf 'Error: invalid --sft-dsl-families %s\n' "$SFT_DSL_FAMILIES" >&2
    exit 2
fi

if [[ -n "$RECOVERY_FAMILIES" && ( "$RECOVERY_FAMILIES" == ,* || "$RECOVERY_FAMILIES" == *, || "$RECOVERY_FAMILIES" == *,,* ) ]]; then
    printf 'Error: invalid --recovery-families %s\n' "$RECOVERY_FAMILIES" >&2
    exit 2
fi

if [[ "$DRY_RUN" -eq 0 && -n "$REUSE_NO_TOOL_CASES" && ! -f "$REUSE_NO_TOOL_CASES" ]]; then
    printf 'Error: --reuse-no-tool-cases file not found: %s\n' "$REUSE_NO_TOOL_CASES" >&2
    exit 2
fi

if [[ -n "$LLAMA_SERVER_GRAMMAR" && -z "$LLAMA_SERVER_URL" ]]; then
    printf 'Error: --llama-server-grammar requires --llama-server-url\n' >&2
    exit 2
fi

if [[ -n "$LLAMA_SERVER_URL" && ! "$LLAMA_SERVER_URL" =~ ^https?://[^[:space:]/]+ ]]; then
    printf 'Error: invalid --llama-server-url %s (expected http:// or https:// URL)\n' "$LLAMA_SERVER_URL" >&2
    exit 2
fi

if [[ "$DRY_RUN" -eq 0 && -n "$LLAMA_SERVER_GRAMMAR" \
    && "$LLAMA_SERVER_GRAMMAR" != "auto" \
    && "$LLAMA_SERVER_GRAMMAR" != "tool_call" \
    && "$LLAMA_SERVER_GRAMMAR" != "dsl" \
    && ! -f "$LLAMA_SERVER_GRAMMAR" ]]; then
    printf 'Error: --llama-server-grammar file not found: %s (expected auto, tool_call, dsl, or existing .gbnf file)\n' "$LLAMA_SERVER_GRAMMAR" >&2
    exit 2
fi

if [[ -n "$MAX_WALL_HOURS" ]]; then
    if [[ ! "$MAX_WALL_HOURS" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]] || ! "$PYTHON_BIN" -c 'import math, sys; v = float(sys.argv[1]); sys.exit(0 if math.isfinite(v) and v > 0.0 else 1)' "$MAX_WALL_HOURS"; then
        printf 'Error: unsupported --max-wall-hours %s (must be a finite positive number)\n' "$MAX_WALL_HOURS" >&2
        exit 2
    fi
fi

if [[ -z "$SFT_LANGUAGES" || "$SFT_LANGUAGES" == ,* || "$SFT_LANGUAGES" == *, || "$SFT_LANGUAGES" == *,,* ]]; then
    printf 'Error: invalid --sft-languages %s (must be comma-separated list from: python,c,asm,wat,hex,dsl)\n' "$SFT_LANGUAGES" >&2
    exit 2
fi
IFS=',' read -r -a SFT_LANG_LIST <<< "$SFT_LANGUAGES"
for lang in "${SFT_LANG_LIST[@]}"; do
    case "$lang" in
        python|c|asm|wat|hex|dsl) ;;
        *)
            printf 'Error: unsupported language %s in --sft-languages (valid: python,c,asm,wat,hex,dsl)\n' "$lang" >&2
            exit 2
            ;;
    esac
done

if [[ "$ROUTER_SFT" -eq 1 && ${#SFT_LANG_LIST[@]} -lt 2 ]]; then
    printf 'Error: --router-sft requires at least two languages in --sft-languages (got: %s)\n' "$SFT_LANGUAGES" >&2
    exit 2
fi

if [[ "$COLLECT_TIMEOUT_RECOVERY" -eq 1 ]]; then
    has_py_sft=0
    has_c_sft=0
    for lang in "${SFT_LANG_LIST[@]}"; do
        if [[ "$lang" == "python" ]]; then
            has_py_sft=1
        elif [[ "$lang" == "c" ]]; then
            has_c_sft=1
        fi
    done
    if [[ "$has_py_sft" -ne 1 || "$has_c_sft" -ne 1 ]]; then
        printf 'Error: --collect-timeout-recovery requires both python and c in --sft-languages (got: %s)\n' "$SFT_LANGUAGES" >&2
        exit 2
    fi
fi

if [[ -z "$GRPO_LANGUAGES" || "$GRPO_LANGUAGES" == ,* || "$GRPO_LANGUAGES" == *, || "$GRPO_LANGUAGES" == *,,* ]]; then
    printf 'Error: invalid --grpo-languages %s (must be comma-separated list from: python,c,asm,wat,hex,dsl)\n' "$GRPO_LANGUAGES" >&2
    exit 2
fi
IFS=',' read -r -a raw_grpo_langs <<< "$GRPO_LANGUAGES"
for lang in "${raw_grpo_langs[@]}"; do
    case "$lang" in
        python|c|asm|wat|hex|dsl) ;;
        *)
            printf 'Error: unsupported language %s in --grpo-languages (valid: python,c,asm,wat,hex,dsl)\n' "$lang" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$ROUTER_LANGUAGES" || "$ROUTER_LANGUAGES" == ,* || "$ROUTER_LANGUAGES" == *, || "$ROUTER_LANGUAGES" == *,,* ]]; then
    printf 'Error: invalid --router-languages %s (must be comma-separated list from: python,c,asm,wat,hex,dsl)\n' "$ROUTER_LANGUAGES" >&2
    exit 2
fi
IFS=',' read -r -a raw_router_langs <<< "$ROUTER_LANGUAGES"
for lang in "${raw_router_langs[@]}"; do
    case "$lang" in
        python|c|asm|wat|hex|dsl) ;;
        *)
            printf 'Error: unsupported language %s in --router-languages (valid: python,c,asm,wat,hex,dsl)\n' "$lang" >&2
            exit 2
            ;;
    esac
done

if [[ ! "$LENGTH_PENALTY" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
    printf 'Error: unsupported --length-penalty %s (must be a finite nonnegative number)\n' "$LENGTH_PENALTY" >&2
    exit 2
fi

if [[ ! "$EXEC_PENALTY" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
    printf 'Error: unsupported --exec-penalty %s (must be a finite nonnegative number)\n' "$EXEC_PENALTY" >&2
    exit 2
fi

if [[ ! "$EXEC_GRACE_SECONDS" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
    printf 'Error: unsupported --exec-grace-seconds %s (must be a finite nonnegative number)\n' "$EXEC_GRACE_SECONDS" >&2
    exit 2
fi

if [[ ! "$GRPO_ADV_STD_FLOOR" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
    printf 'Error: unsupported --grpo-adv-std-floor %s (must be a finite nonnegative number)\n' "$GRPO_ADV_STD_FLOOR" >&2
    exit 2
fi

is_valid_stage() {
    local candidate="$1"
    local known
    for known in "${VALID_STAGES[@]}"; do
        if [[ "$known" == "$candidate" ]]; then
            return 0
        fi
    done
    return 1
}

SELECTED_STAGES=()
if [[ "$STAGES" == "all" ]]; then
    SELECTED_STAGES=("${ALL_STAGES[@]}")
else
    IFS=',' read -r -a raw_stages <<< "$STAGES"
    if [[ ${#raw_stages[@]} -eq 0 ]]; then
        printf 'Error: --stages must not be empty.\n' >&2
        exit 2
    fi
    for stage in "${raw_stages[@]}"; do
        if ! is_valid_stage "$stage"; then
            printf 'Error: unknown stage %s (valid: %s)\n' "$stage" "${VALID_STAGES[*]}" >&2
            exit 2
        fi
        SELECTED_STAGES+=("$stage")
    done
fi

stage_enabled() {
    local target="$1"
    local item
    for item in "${SELECTED_STAGES[@]}"; do
        if [[ "$item" == "$target" ]]; then
            return 0
        fi
    done
    return 1
}

log_section() {
    printf '\n=== [%s] %s ===\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1"
}

STAGE_START_EPOCH=0
STAGE_START_UTC=""
PIPELINE_START_EPOCH="$("$PYTHON_BIN" -c 'import math, os, time
raw = os.environ.get("NEURAL_COMPILER_PIPELINE_START_EPOCH", "").strip()
now = time.time()
val = now
if raw:
    try:
        parsed = float(raw)
        if math.isfinite(parsed) and 0.0 < parsed <= now:
            val = parsed
    except ValueError:
        pass
print(f"{val:.6f}")')"
WALL_STOP_TRIGGERED=0

record_wall_stop() {
    local next_stage="$1"
    local reason="$2"
    if [[ "$WALL_STOP_TRIGGERED" -eq 1 ]]; then
        return 0
    fi
    WALL_STOP_TRIGGERED=1
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$PYTHON_BIN" - "$WALL_STOP_FILE" "$PIPELINE_START_EPOCH" "$MAX_WALL_HOURS" "$next_stage" "$reason" <<'PY'
import json
import os
import sys
import time
from datetime import datetime, timezone

path, start_s, budget_h, next_stage, reason = sys.argv[1:6]
elapsed_s = max(0.0, time.time() - float(start_s))
payload = {
    "schema_version": 1,
    "stopped_utc": datetime.now(timezone.utc).isoformat(),
    "max_wall_hours": float(budget_h),
    "elapsed_seconds": round(elapsed_s, 2),
    "elapsed_hours": round(elapsed_s / 3600.0, 4),
    "next_stage": next_stage,
    "reason": reason,
}
tmp_path = f"{path}.tmp"
with open(tmp_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, sort_keys=True)
    fh.write("\n")
os.replace(tmp_path, path)
print(
    f"[wall-guard] Clean stop recorded: elapsed={elapsed_s / 3600.0:.2f}h / "
    f"{float(budget_h):g}h before stage={next_stage} ({reason})"
)
PY
}

check_wall_budget() {
    local next_stage="$1"
    if [[ "$DRY_RUN" -eq 1 || -z "$MAX_WALL_HOURS" ]]; then
        return 0
    fi
    if [[ "$WALL_STOP_TRIGGERED" -eq 1 ]]; then
        return 1
    fi
    if ! "$PYTHON_BIN" - "$PIPELINE_START_EPOCH" "$MAX_WALL_HOURS" <<'PY'
import sys
import time

elapsed = max(0.0, time.time() - float(sys.argv[1]))
budget_s = float(sys.argv[2]) * 3600.0
sys.exit(0 if elapsed < budget_s else 1)
PY
    then
        record_wall_stop "$next_stage" "max_wall_hours (${MAX_WALL_HOURS}h) reached before stage ${next_stage}"
        return 1
    fi
    return 0
}

stage_timer_start() {
    STAGE_START_EPOCH="$(date -u +%s)"
    STAGE_START_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

stage_timer_end() {
    local stage_name="$1"
    local status="${2:-ok}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    local end_epoch end_utc elapsed
    end_epoch="$(date -u +%s)"
    end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    elapsed=$(( end_epoch - STAGE_START_EPOCH ))
    if [[ "$elapsed" -lt 0 ]]; then
        elapsed=0
    fi
    "$PYTHON_BIN" - "$STAGE_TIMINGS_FILE" "$stage_name" "$status" "$STAGE_START_UTC" "$end_utc" "$elapsed" <<'PY'
import json
import os
import sys

path, stage, status, start_utc, end_utc, elapsed_s = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
    sys.argv[5],
    int(sys.argv[6]),
)
payload = {
    "schema_version": 1,
    "order": [],
    "stages": {},
    "total_seconds": 0,
    "total_minutes": 0.0,
}
if os.path.isfile(path):
    try:
        with open(path, encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict) and isinstance(loaded.get("stages"), dict):
            payload = loaded
    except Exception:
        pass
stages = payload.setdefault("stages", {})
order = payload.setdefault("order", [])
if stage not in order:
    order.append(stage)
elapsed_min = round(elapsed_s / 60.0, 2)
stages[stage] = {
    "status": status,
    "started_utc": start_utc,
    "finished_utc": end_utc,
    "elapsed_seconds": elapsed_s,
    "elapsed_minutes": elapsed_min,
}
total_s = sum(
    int(entry.get("elapsed_seconds", 0))
    for entry in stages.values()
    if isinstance(entry, dict)
)
payload["total_seconds"] = total_s
payload["total_minutes"] = round(total_s / 60.0, 2)
tmp_path = f"{path}.tmp"
with open(tmp_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, sort_keys=True)
    fh.write("\n")
os.replace(tmp_path, path)
print(f"[timing] stage={stage} status={status} elapsed={elapsed_s}s ({elapsed_min:.2f} min)")
PY
}

run_cmd() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi
    "$@"
}

run_cli_logged() {
    local log_file="$1"
    shift
    local cmd=("$PYTHON_BIN" -m neural_compiler.cli "$@")
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "${cmd[@]}"
        printf ' > %q\n' "$log_file"
        return 0
    fi
    "${cmd[@]}" | tee "$log_file"
}

resolve_worker_gpus() {
    WORKER_GPU_IDS=()
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        IFS=',' read -r -a WORKER_GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
    else
        local i
        for ((i = 0; i < NUM_WORKERS; i++)); do
            WORKER_GPU_IDS+=("$i")
        done
    fi
}

run_sharded_eval() {
    local log_file="$1"
    local output_file="$2"
    local checkpoint_file="$3"
    local transcript_file="$4"
    shift 4
    local base_args=("$@")

    if [[ "$NUM_WORKERS" -le 1 ]]; then
        if [[ "$RESUME" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
            rm -f "$checkpoint_file"
        fi
        run_cli_logged "$log_file" \
            "${base_args[@]}" \
            --checkpoint "$checkpoint_file" \
            --dump-transcripts "$transcript_file" \
            --output "$output_file"
        return 0
    fi

    resolve_worker_gpus
    local pids=()
    local shard_outs=()
    local shard_ckpts=()
    local shard_transcripts=()
    local launched=0
    local i gpu_id shard_out shard_ckpt shard_trans shard_log

    for ((i = 0; i < NUM_WORKERS; i++)); do
        gpu_id="${WORKER_GPU_IDS[$((i % ${#WORKER_GPU_IDS[@]}))]}"
        shard_out="${output_file%.json}.shard${i}.json"
        shard_ckpt="${checkpoint_file%.json}.shard${i}.json"
        shard_trans="${transcript_file%.json}.shard${i}.json"
        shard_log="${log_file%.json}.shard${i}.json"
        shard_outs+=("$shard_out")
        shard_ckpts+=("$shard_ckpt")
        shard_transcripts+=("$shard_trans")

        if [[ "$RESUME" -eq 1 && "$DRY_RUN" -eq 0 && -s "$shard_out" ]]; then
            printf 'Skipping shard %d/%d (--resume): %s already exists.\n' "$i" "$NUM_WORKERS" "$shard_out"
            continue
        fi
        if [[ "$RESUME" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
            rm -f "$shard_out" "$shard_ckpt" "$shard_trans"
        fi

        local worker_cmd=(
            "$PYTHON_BIN" -m neural_compiler.cli
            "${base_args[@]}"
            --shard-index "$i"
            --num-shards "$NUM_WORKERS"
            --checkpoint "$shard_ckpt"
            --dump-transcripts "$shard_trans"
            --output "$shard_out"
        )
        if [[ "$DRY_RUN" -eq 1 ]]; then
            printf '[dry-run] CUDA_VISIBLE_DEVICES=%q' "$gpu_id"
            printf ' %q' "${worker_cmd[@]}"
            printf ' > %q\n' "$shard_log"
        else
            if [[ "$launched" -gt 0 && "$WORKER_STAGGER_SECONDS" -gt 0 ]]; then
                printf 'Staggering worker %d launch by %ds to bound host RAM...\n' "$i" "$WORKER_STAGGER_SECONDS" >&2
                sleep "$WORKER_STAGGER_SECONDS"
            fi
            printf 'Launching eval shard %d/%d on CUDA_VISIBLE_DEVICES=%s...\n' "$i" "$NUM_WORKERS" "$gpu_id" >&2
            CUDA_VISIBLE_DEVICES="$gpu_id" "${worker_cmd[@]}" > "$shard_log" &
            pids+=("$!")
            launched=$((launched + 1))
        fi
    done

    if [[ "$DRY_RUN" -eq 0 && ${#pids[@]} -gt 0 ]]; then
        local failed=0
        local pid
        for pid in "${pids[@]}"; do
            if ! wait "$pid"; then
                failed=1
            fi
        done
        if [[ "$failed" -ne 0 ]]; then
            printf 'Error: one or more sharded eval workers failed (partial shard checkpoints preserved for --resume).\n' >&2
            return 1
        fi
    fi

    run_cli_logged "$log_file" \
        --merge-eval-shards "${shard_outs[@]}" \
        --eval-tasks "$EVAL_TASKS" \
        --merge-transcripts "${shard_transcripts[@]}" \
        --dump-transcripts "$transcript_file" \
        --output "$output_file"

    if [[ "$DRY_RUN" -eq 0 ]]; then
        rm -f "${shard_outs[@]}" "${shard_ckpts[@]}" "${shard_transcripts[@]}"
    fi
}

run_sharded_collect() {
    local log_file="$1"
    local output_file="$2"
    shift 2
    local base_args=("$@")

    if [[ "$NUM_WORKERS" -le 1 ]]; then
        run_cli_logged "$log_file" \
            "${base_args[@]}" \
            --output "$output_file"
        return 0
    fi

    resolve_worker_gpus
    local pids=()
    local shard_outs=()
    local launched=0
    local i gpu_id shard_out shard_log

    for ((i = 0; i < NUM_WORKERS; i++)); do
        gpu_id="${WORKER_GPU_IDS[$((i % ${#WORKER_GPU_IDS[@]}))]}"
        shard_out="${output_file%.jsonl}.shard${i}.jsonl"
        shard_log="${log_file%.json}.shard${i}.json"
        shard_outs+=("$shard_out")

        if [[ "$RESUME" -eq 1 && "$DRY_RUN" -eq 0 && -s "$shard_out" ]]; then
            printf 'Skipping collect shard %d/%d (--resume): %s already exists.\n' "$i" "$NUM_WORKERS" "$shard_out"
            continue
        fi
        if [[ "$RESUME" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
            rm -f "$shard_out"
        fi

        local worker_cmd=(
            "$PYTHON_BIN" -m neural_compiler.cli
            "${base_args[@]}"
            --shard-index "$i"
            --num-shards "$NUM_WORKERS"
            --output "$shard_out"
        )
        if [[ "$DRY_RUN" -eq 1 ]]; then
            printf '[dry-run] CUDA_VISIBLE_DEVICES=%q' "$gpu_id"
            printf ' %q' "${worker_cmd[@]}"
            printf ' > %q\n' "$shard_log"
        else
            if [[ "$launched" -gt 0 && "$WORKER_STAGGER_SECONDS" -gt 0 ]]; then
                printf 'Staggering collect worker %d launch by %ds to bound host RAM...\n' "$i" "$WORKER_STAGGER_SECONDS" >&2
                sleep "$WORKER_STAGGER_SECONDS"
            fi
            printf 'Launching collect shard %d/%d on CUDA_VISIBLE_DEVICES=%s...\n' "$i" "$NUM_WORKERS" "$gpu_id" >&2
            CUDA_VISIBLE_DEVICES="$gpu_id" "${worker_cmd[@]}" > "$shard_log" &
            pids+=("$!")
            launched=$((launched + 1))
        fi
    done

    if [[ "$DRY_RUN" -eq 0 && ${#pids[@]} -gt 0 ]]; then
        local failed=0
        local pid
        for pid in "${pids[@]}"; do
            if ! wait "$pid"; then
                failed=1
            fi
        done
        if [[ "$failed" -ne 0 ]]; then
            printf 'Error: one or more sharded collect workers failed (completed shards preserved for --resume).\n' >&2
            return 1
        fi
    fi

    run_cli_logged "$log_file" \
        --merge-trajectories "${shard_outs[@]}" \
        --eval-tasks "$DEV_TASKS" \
        --output "$output_file"

    if [[ "$DRY_RUN" -eq 0 ]]; then
        rm -f "${shard_outs[@]}"
    fi
}

COMMON_MODEL_FLAGS=(--model "$MODEL" --dtype "$DTYPE" --device-map "$DEVICE_MAP")
if [[ "$ALLOW_DOWNLOAD" -eq 1 ]]; then
    COMMON_MODEL_FLAGS+=(--allow-download)
fi

if [[ -n "$LLAMA_SERVER_URL" ]]; then
    EVAL_MODEL_FLAGS=(--model "$MODEL" --llama-server-url "$LLAMA_SERVER_URL")
    if [[ -n "$LLAMA_SERVER_GRAMMAR" ]]; then
        EVAL_MODEL_FLAGS+=(--llama-server-grammar "$LLAMA_SERVER_GRAMMAR")
    fi
    if [[ "$ALLOW_DOWNLOAD" -eq 1 ]]; then
        EVAL_MODEL_FLAGS+=(--allow-download)
    fi
else
    EVAL_MODEL_FLAGS=("${COMMON_MODEL_FLAGS[@]}")
fi

COMMON_BUDGET_FLAGS=(
    --max-generated-tokens "$MAX_GENERATED_TOKENS"
    --max-calls "$MAX_CALLS"
    --wall-seconds "$WALL_SECONDS"
    --timeout "$EXEC_TIMEOUT"
    --sandbox "$SANDBOX"
    --prompt-mode "$PROMPT_MODE"
)

EFFECTIVE_COLLECT_MAX_CALLS="${COLLECT_MAX_CALLS:-$MAX_CALLS}"
EFFECTIVE_COLLECT_TIMEOUT="${COLLECT_TIMEOUT:-$EXEC_TIMEOUT}"
COLLECT_BUDGET_FLAGS=(
    --max-generated-tokens "$MAX_GENERATED_TOKENS"
    --max-calls "$EFFECTIVE_COLLECT_MAX_CALLS"
    --wall-seconds "$WALL_SECONDS"
    --timeout "$EFFECTIVE_COLLECT_TIMEOUT"
    --sandbox "$SANDBOX"
    --prompt-mode "$PROMPT_MODE"
)
if [[ "$LOOP_BREAKER" -eq 1 ]]; then
    COMMON_BUDGET_FLAGS+=(--loop-breaker)
    COLLECT_BUDGET_FLAGS+=(--loop-breaker)
fi

REUSE_NO_TOOL_FLAGS=()
if [[ -n "$REUSE_NO_TOOL_CASES" ]]; then
    REUSE_NO_TOOL_FLAGS+=(--reuse-no-tool-cases "$REUSE_NO_TOOL_CASES")
fi

CONSTRAIN_FLAGS=()
if [[ "$CONSTRAIN_TOOL_SYNTAX" -eq 1 ]]; then
    CONSTRAIN_FLAGS+=(--constrain-tool-syntax)
fi
if [[ "$CONSTRAIN_DSL_GRAMMAR" -eq 1 ]]; then
    CONSTRAIN_FLAGS+=(--constrain-dsl-grammar)
fi

GC_FLAGS=()
if [[ "$GRADIENT_CHECKPOINTING" -eq 1 ]]; then
    GC_FLAGS+=(--gradient-checkpointing)
fi

REWARD_GATE_FLAGS=()
if [[ "$EXEC_GRACE_SECONDS" != "0.0" && "$EXEC_GRACE_SECONDS" != "0" ]]; then
    REWARD_GATE_FLAGS+=(--exec-grace-seconds "$EXEC_GRACE_SECONDS")
fi
if [[ "$GATE_EFFICIENCY_ON_CORRECT" -eq 1 ]]; then
    REWARD_GATE_FLAGS+=(--gate-efficiency-on-correct)
fi

DEV_TASKS="${RUN_DIR}/dev_tasks.json"
EVAL_TASKS="${RUN_DIR}/eval_tasks.json"
BASELINE_CASES="${RUN_DIR}/baseline_cases.json"
BASELINE_CHECKPOINT="${RUN_DIR}/baseline_cases.checkpoint.json"
BASELINE_TRANSCRIPTS="${RUN_DIR}/baseline_transcripts.json"
SFT_TRAJ="${RUN_DIR}/sft_trajectories.jsonl"
SFT_LORA="${RUN_DIR}/sft_lora.safetensors"
SFT_EVAL_CASES="${RUN_DIR}/sft_eval_cases.json"
SFT_EVAL_CHECKPOINT="${RUN_DIR}/sft_eval_cases.checkpoint.json"
SFT_EVAL_TRANSCRIPTS="${RUN_DIR}/sft_eval_transcripts.json"
SFT_ROUTER_PROBE_TRAJ="${RUN_DIR}/sft_router_probe.jsonl"
GRPO_ROLLOUTS="${RUN_DIR}/grpo_rollouts.jsonl"
GRPO_LORA="${RUN_DIR}/grpo_lora.safetensors"
GRPO_STATE="${GRPO_LORA}.state.json"
GRPO_CASES="${RUN_DIR}/grpo_cases.json"
GRPO_CHECKPOINT="${RUN_DIR}/grpo_cases.checkpoint.json"
GRPO_TRANSCRIPTS="${RUN_DIR}/grpo_transcripts.json"
DSL_EVAL_CASES="${RUN_DIR}/dsl_eval_cases.json"
DSL_EVAL_CHECKPOINT="${RUN_DIR}/dsl_eval_cases.checkpoint.json"
DSL_EVAL_TRANSCRIPTS="${RUN_DIR}/dsl_eval_transcripts.json"
DSL_CONSTRAINED_CASES="${RUN_DIR}/dsl_constrained_cases.json"
DSL_CONSTRAINED_CHECKPOINT="${RUN_DIR}/dsl_constrained_cases.checkpoint.json"
DSL_CONSTRAINED_TRANSCRIPTS="${RUN_DIR}/dsl_constrained_transcripts.json"
ROUTER_EVAL_CASES="${RUN_DIR}/router_eval_cases.json"
ROUTER_EVAL_CHECKPOINT="${RUN_DIR}/router_eval_cases.checkpoint.json"
ROUTER_EVAL_TRANSCRIPTS="${RUN_DIR}/router_eval_transcripts.json"
LOG_DIR="${RUN_DIR}/logs"
STAGE_TIMINGS_FILE="${LOG_DIR}/stage_timings.json"
WALL_STOP_FILE="${LOG_DIR}/wall_clock_stop.json"

if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$RUN_DIR" "$LOG_DIR"
    rm -f "$WALL_STOP_FILE"
else
    printf '[dry-run] mkdir -p %q %q\n' "$RUN_DIR" "$LOG_DIR"
fi

if [[ "$SETUP_COLAB" -eq 1 ]]; then
    log_section "Colab / Linux GPU toolchain setup (opt-in)"
    SUDO_PREFIX=()
    if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        SUDO_PREFIX=(sudo)
    fi
    run_cmd "${SUDO_PREFIX[@]+"${SUDO_PREFIX[@]}"}" apt-get update
    run_cmd "${SUDO_PREFIX[@]+"${SUDO_PREFIX[@]}"}" apt-get install -y --no-install-recommends \
        bubblewrap gcc tcc wabt libseccomp2
    run_cmd "$PYTHON_BIN" -m pip install --upgrade wasmtime
    run_cmd "$PYTHON_BIN" -m pip install --no-deps -e "$REPO_ROOT"
fi

if stage_enabled preflight; then
    stage_timer_start
    log_section "Stage 0: Environment & jail preflight"
    MANIFEST_PATH="${RUN_DIR}/run_manifest.json"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] write manifest -> %q\n' "$MANIFEST_PATH"
        printf '[dry-run] %q -m neural_compiler.cli --sandbox %q --run-python <probe.py>\n' "$PYTHON_BIN" "$SANDBOX"
        printf '[dry-run] %q -m neural_compiler.cli --sandbox %q --run-dsl <probe.dsl>\n' "$PYTHON_BIN" "$SANDBOX"
    else
        "$PYTHON_BIN" - \
            "$MANIFEST_PATH" \
            "$REPO_ROOT" \
            "$MODEL" \
            "$DTYPE" \
            "$DEVICE_MAP" \
            "$SANDBOX" \
            "$NUM_WORKERS" \
            "$LLAMA_SERVER_URL" \
            "$LLAMA_SERVER_GRAMMAR" \
            "$MAX_WALL_HOURS" \
            "$PROMPT_MODE" \
            "$LOOP_BREAKER" \
            "$CONSTRAIN_DSL_GRAMMAR" <<'PY'
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

(
    manifest_path,
    repo_root,
    model_ref,
    dtype,
    device_map,
    sandbox_mode,
    num_workers,
    llama_server_url,
    llama_server_grammar,
    max_wall_hours,
    prompt_mode,
    loop_breaker,
    constrain_dsl_grammar,
) = sys.argv[1:14]
import torch
import transformers
import neural_compiler

git_sha = None
try:
    git_sha = subprocess.check_output(
        ["git", "-C", repo_root, "rev-parse", "HEAD"], text=True
    ).strip()
except Exception:
    pass

gpu_name = None
gpu_vram_gb = None
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    gpu_vram_gb = round(props.total_memory / (1024 ** 3), 2)

manifest = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "git_sha": git_sha,
    "neural_compiler_version": neural_compiler.__version__,
    "python": platform.python_version(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    "gpu_name": gpu_name,
    "gpu_vram_gb": gpu_vram_gb,
    "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    "bwrap_path": shutil.which("bwrap"),
    "gcc_path": shutil.which("gcc"),
    "tcc_path": shutil.which("tcc"),
    "model": model_ref,
    "dtype": dtype,
    "device_map": device_map,
    "sandbox": sandbox_mode,
    "num_workers": int(num_workers),
    "prompt_mode": prompt_mode,
    "loop_breaker": loop_breaker == "1",
    "constrain_dsl_grammar": constrain_dsl_grammar == "1",
    "llama_server_url": llama_server_url or None,
    "llama_server_grammar": llama_server_grammar or None,
    "max_wall_hours": float(max_wall_hours) if max_wall_hours else None,
}
with open(manifest_path, "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(manifest, indent=2, sort_keys=True))
PY

        PROBE_DIR="$(mktemp -d)"
        cleanup_probe() {
            if [[ -n "${PROBE_DIR:-}" && -d "$PROBE_DIR" ]]; then
                rm -rf "$PROBE_DIR"
            fi
        }
        trap cleanup_probe EXIT
        printf 'print(6 * 7)\n' > "${PROBE_DIR}/probe.py"
        printf 'powmod(2, 10, 1000)\n' > "${PROBE_DIR}/probe.dsl"

        if ! "$PYTHON_BIN" -m neural_compiler.cli --sandbox "$SANDBOX" --run-python "${PROBE_DIR}/probe.py" > "${LOG_DIR}/preflight_python.json"; then
            printf 'Error: jailed Python probe failed (sandbox=%s). Output from %s:\n' "$SANDBOX" "${LOG_DIR}/preflight_python.json" >&2
            cat "${LOG_DIR}/preflight_python.json" >&2 || true
            printf 'Hint: on Ubuntu 24.04/Colab, verify bubblewrap user namespaces (AppArmor bwrap profile); on Kaggle containers without CLONE_NEWUSER, pass --sandbox container.\n' >&2
            exit 1
        fi
        if ! "$PYTHON_BIN" -m neural_compiler.cli --sandbox "$SANDBOX" --run-dsl "${PROBE_DIR}/probe.dsl" > "${LOG_DIR}/preflight_dsl.json"; then
            printf 'Error: jailed R1 DSL (Wasmtime) probe failed (sandbox=%s). Output from %s:\n' "$SANDBOX" "${LOG_DIR}/preflight_dsl.json" >&2
            cat "${LOG_DIR}/preflight_dsl.json" >&2 || true
            printf 'Hint: install wasmtime (pip install wasmtime) or run with --setup-colab.\n' >&2
            exit 1
        fi
        cleanup_probe
        trap - EXIT
    fi
    stage_timer_end preflight ok
fi

if stage_enabled cohorts; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 1: Export disjoint dev (${DEV_FAMILIES}) and eval (${EVAL_FAMILIES}) cohorts"
    if [[ "$RESUME" -eq 1 && -s "$DEV_TASKS" && -s "$EVAL_TASKS" ]]; then
        printf 'Skipping cohorts (--resume): %s and %s already exist.\n' "$DEV_TASKS" "$EVAL_TASKS"
        STAGE_STATUS="skipped"
    else
        run_cli_logged "${LOG_DIR}/export_dev.json" \
            --export-tasks "$DEV_TASKS" \
            --families "$DEV_FAMILIES" \
            --per-family "$EFFECTIVE_DEV_PER_FAMILY" \
            --seed "$DEV_SEED"
        run_cli_logged "${LOG_DIR}/export_eval.json" \
            --export-tasks "$EVAL_TASKS" \
            --families "$EVAL_FAMILIES" \
            --per-family "$PER_FAMILY" \
            --seed "$EVAL_SEED" \
            --check-overlap "$DEV_TASKS"
    fi
    stage_timer_end cohorts "$STAGE_STATUS"
fi

if stage_enabled baseline; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 2: Matched baseline evaluation (no_tool vs python_tool vs ${BASELINE_BEST_LANG})"
    if [[ "$RESUME" -eq 1 && -s "$BASELINE_CASES" ]]; then
        printf 'Skipping baseline (--resume): %s already exists.\n' "$BASELINE_CASES"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget baseline; then
        printf 'Skipping baseline (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        run_sharded_eval \
            "${LOG_DIR}/baseline_report.json" \
            "$BASELINE_CASES" \
            "$BASELINE_CHECKPOINT" \
            "$BASELINE_TRANSCRIPTS" \
            --run-eval "$EVAL_TASKS" \
            "${EVAL_MODEL_FLAGS[@]}" \
            "${COMMON_BUDGET_FLAGS[@]}" \
            "${CONSTRAIN_FLAGS[@]+"${CONSTRAIN_FLAGS[@]}"}" \
            "${REUSE_NO_TOOL_FLAGS[@]+"${REUSE_NO_TOOL_FLAGS[@]}"}" \
            --current-best-lang "$BASELINE_BEST_LANG" \
            --compiler "$C_COMPILER"
    fi
    stage_timer_end baseline "$STAGE_STATUS"
fi

if stage_enabled collect; then
    stage_timer_start
    STAGE_STATUS="ok"
    if [[ "$ROUTER_SFT" -eq 1 ]]; then
        log_section "Stage 3: Collect Best-of-Tiers router SFT trajectories on dev cohort (${SFT_LANGUAGES})"
    else
        log_section "Stage 3: Collect verified SFT trajectories on dev cohort (${SFT_LANGUAGES})"
    fi
    if [[ "$RESUME" -eq 1 && -s "$SFT_TRAJ" ]]; then
        printf 'Skipping collect (--resume): %s already exists.\n' "$SFT_TRAJ"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget collect; then
        printf 'Skipping collect (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    elif [[ ${#SFT_LANG_LIST[@]} -eq 1 ]]; then
        SFT_SINGLE_LANG="${SFT_LANG_LIST[0]}"
        SFT_COLLECT_LANG_FLAGS=()
        if [[ "$SFT_SINGLE_LANG" != "python" ]]; then
            SFT_COLLECT_LANG_FLAGS+=(--languages "$SFT_SINGLE_LANG" --path current_best)
        fi
        if [[ "$SFT_SINGLE_LANG" == "dsl" && -n "$SFT_DSL_FAMILIES" ]]; then
            SFT_COLLECT_LANG_FLAGS+=(--families "$SFT_DSL_FAMILIES")
        fi
        SFT_TOPK_FLAGS=()
        if [[ -n "$SFT_TOP_K_PER_CASE" ]]; then
            SFT_TOPK_FLAGS+=(--top-k-per-case "$SFT_TOP_K_PER_CASE")
        fi
        run_sharded_collect \
            "${LOG_DIR}/collect_sft.json" \
            "$SFT_TRAJ" \
            --collect-trajectories "$DEV_TASKS" \
            "${COMMON_MODEL_FLAGS[@]}" \
            "${COLLECT_BUDGET_FLAGS[@]}" \
            "${CONSTRAIN_FLAGS[@]+"${CONSTRAIN_FLAGS[@]}"}" \
            "${SFT_COLLECT_LANG_FLAGS[@]+"${SFT_COLLECT_LANG_FLAGS[@]}"}" \
            "${SFT_TOPK_FLAGS[@]+"${SFT_TOPK_FLAGS[@]}"}" \
            --compiler "$C_COMPILER" \
            --length-penalty "$LENGTH_PENALTY" \
            --exec-penalty "$EXEC_PENALTY" \
            "${REWARD_GATE_FLAGS[@]+"${REWARD_GATE_FLAGS[@]}"}" \
            --num-rollouts "$NUM_ROLLOUTS" \
            --temperature "$TEMPERATURE" \
            --top-p "$TOP_P" \
            --seed "$TRAIN_SEED" \
            --sft-only \
            --require-tool-call
    else
        SFT_LANG_OUTS=()
        SFT_N_LANGS="${#SFT_LANG_LIST[@]}"
        SFT_LANG_IDX=0
        COLLECT_WALL_STOPPED=0
        for sft_lang in "${SFT_LANG_LIST[@]}"; do
            lang_out="${SFT_TRAJ%.jsonl}.${sft_lang}.jsonl"
            SFT_LANG_OUTS+=("$lang_out")
            lang_rollouts=$(( NUM_ROLLOUTS / SFT_N_LANGS ))
            if [[ "$SFT_LANG_IDX" -lt $(( NUM_ROLLOUTS % SFT_N_LANGS )) ]]; then
                lang_rollouts=$(( lang_rollouts + 1 ))
            fi
            if [[ "$lang_rollouts" -lt 1 ]]; then
                lang_rollouts=1
            fi
            lang_seed=$(( TRAIN_SEED + SFT_LANG_IDX * 10000 ))
            lang_collect_flags=()
            if [[ "$ROUTER_SFT" -eq 1 ]]; then
                lang_collect_flags+=(--languages "$SFT_LANGUAGES" --force-language "$sft_lang" --path current_best)
            else
                lang_collect_flags+=(--languages "$sft_lang")
                if [[ "$sft_lang" != "python" ]]; then
                    lang_collect_flags+=(--path current_best)
                fi
            fi
            if [[ "$sft_lang" == "dsl" && -n "$SFT_DSL_FAMILIES" ]]; then
                lang_collect_flags+=(--families "$SFT_DSL_FAMILIES")
            fi
            if [[ "$RESUME" -eq 1 && "$DRY_RUN" -eq 0 && -s "$lang_out" ]]; then
                printf 'Skipping collect (%s, --resume): %s already exists.\n' "$sft_lang" "$lang_out"
            elif ! check_wall_budget "collect:${sft_lang}"; then
                printf 'Stopping collect before %s leg (--max-wall-hours); completed language shards preserved for --resume.\n' "$sft_lang"
                COLLECT_WALL_STOPPED=1
                STAGE_STATUS="stopped_wall_limit"
                break
            else
                if [[ "$RESUME" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
                    rm -f "$lang_out"
                fi
                run_sharded_collect \
                    "${LOG_DIR}/collect_sft_${sft_lang}.json" \
                    "$lang_out" \
                    --collect-trajectories "$DEV_TASKS" \
                    "${COMMON_MODEL_FLAGS[@]}" \
                    "${COLLECT_BUDGET_FLAGS[@]}" \
                    "${CONSTRAIN_FLAGS[@]+"${CONSTRAIN_FLAGS[@]}"}" \
                    "${lang_collect_flags[@]}" \
                    --compiler "$C_COMPILER" \
                    --length-penalty "$LENGTH_PENALTY" \
                    --exec-penalty "$EXEC_PENALTY" \
                    "${REWARD_GATE_FLAGS[@]+"${REWARD_GATE_FLAGS[@]}"}" \
                    --num-rollouts "$lang_rollouts" \
                    --temperature "$TEMPERATURE" \
                    --top-p "$TOP_P" \
                    --seed "$lang_seed" \
                    --sft-only \
                    --require-tool-call
            fi
            SFT_LANG_IDX=$(( SFT_LANG_IDX + 1 ))
        done
        SFT_MERGE_TOPK_FLAGS=()
        if [[ -n "$SFT_TOP_K_PER_CASE" ]]; then
            SFT_MERGE_TOPK_FLAGS+=(--top-k-per-case "$SFT_TOP_K_PER_CASE")
        elif [[ "$ROUTER_SFT" -eq 1 ]]; then
            SFT_MERGE_TOPK_FLAGS+=(--top-k-per-case 1)
        fi
        if [[ "$COLLECT_WALL_STOPPED" -eq 1 ]]; then
            true
        elif [[ "$COLLECT_TIMEOUT_RECOVERY" -eq 1 ]]; then
            SFT_BEST_TRAJ="${SFT_TRAJ%.jsonl}.best.jsonl"
            SFT_RECOVERY_TRAJ="${SFT_TRAJ%.jsonl}.timeout_recovery.jsonl"
            RECOVERY_FAMILY_FLAGS=()
            if [[ -n "$RECOVERY_FAMILIES" ]]; then
                RECOVERY_FAMILY_FLAGS+=(--families "$RECOVERY_FAMILIES")
            fi
            run_cli_logged "${LOG_DIR}/collect_sft_best.json" \
                --merge-trajectories "${SFT_LANG_OUTS[@]}" \
                --eval-tasks "$DEV_TASKS" \
                "${SFT_MERGE_TOPK_FLAGS[@]+"${SFT_MERGE_TOPK_FLAGS[@]}"}" \
                --output "$SFT_BEST_TRAJ"
            if [[ "$RESUME" -eq 1 && "$DRY_RUN" -eq 0 && -f "$SFT_RECOVERY_TRAJ" && -s "${LOG_DIR}/collect_sft_timeout_recovery.json" ]]; then
                printf 'Skipping timeout recovery collect (--resume): %s already exists.\n' "$SFT_RECOVERY_TRAJ"
            elif ! check_wall_budget "collect:timeout_recovery"; then
                printf 'Stopping collect before timeout recovery (--max-wall-hours); completed language shards preserved for --resume.\n'
                COLLECT_WALL_STOPPED=1
                STAGE_STATUS="stopped_wall_limit"
            else
                if [[ "$RESUME" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
                    rm -f "$SFT_RECOVERY_TRAJ"
                fi
                run_sharded_collect \
                    "${LOG_DIR}/collect_sft_timeout_recovery.json" \
                    "$SFT_RECOVERY_TRAJ" \
                    --collect-trajectories "$DEV_TASKS" \
                    "${COMMON_MODEL_FLAGS[@]}" \
                    "${COMMON_BUDGET_FLAGS[@]}" \
                    "${CONSTRAIN_FLAGS[@]+"${CONSTRAIN_FLAGS[@]}"}" \
                    "${RECOVERY_FAMILY_FLAGS[@]+"${RECOVERY_FAMILY_FLAGS[@]}"}" \
                    --languages "$SFT_LANGUAGES" \
                    --force-language python \
                    --retry-language c \
                    --first-call-timeout "$RECOVERY_FIRST_CALL_TIMEOUT" \
                    --max-tasks-per-family "$RECOVERY_MAX_TASKS_PER_FAMILY" \
                    --path current_best \
                    --compiler "$C_COMPILER" \
                    --length-penalty "$LENGTH_PENALTY" \
                    --exec-penalty "$EXEC_PENALTY" \
                    "${REWARD_GATE_FLAGS[@]+"${REWARD_GATE_FLAGS[@]}"}" \
                    --num-rollouts 1 \
                    --temperature "$TEMPERATURE" \
                    --top-p "$TOP_P" \
                    --seed "$(( TRAIN_SEED + 90000 ))" \
                    --timeout-recovery-only \
                    --top-k-per-case 1
            fi
            if [[ "$COLLECT_WALL_STOPPED" -eq 0 ]]; then
                run_cli_logged "${LOG_DIR}/collect_sft.json" \
                    --merge-trajectories "$SFT_BEST_TRAJ" "$SFT_RECOVERY_TRAJ" \
                    --eval-tasks "$DEV_TASKS" \
                    --output "$SFT_TRAJ"
                if [[ "$DRY_RUN" -eq 0 ]]; then
                    rm -f "${SFT_LANG_OUTS[@]}" "$SFT_BEST_TRAJ" "$SFT_RECOVERY_TRAJ"
                fi
            fi
        else
            run_cli_logged "${LOG_DIR}/collect_sft.json" \
                --merge-trajectories "${SFT_LANG_OUTS[@]}" \
                --eval-tasks "$DEV_TASKS" \
                "${SFT_MERGE_TOPK_FLAGS[@]+"${SFT_MERGE_TOPK_FLAGS[@]}"}" \
                --output "$SFT_TRAJ"
            if [[ "$DRY_RUN" -eq 0 ]]; then
                rm -f "${SFT_LANG_OUTS[@]}"
            fi
        fi
    fi
    stage_timer_end collect "$STAGE_STATUS"
fi

if stage_enabled sft; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 4: Masked LoRA SFT cold start"
    if [[ "$RESUME" -eq 1 && -s "$SFT_LORA" ]]; then
        printf 'Skipping sft (--resume): %s already exists.\n' "$SFT_LORA"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget sft; then
        printf 'Skipping sft (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        if [[ "$DRY_RUN" -eq 0 && ! -s "$SFT_TRAJ" ]]; then
            printf 'Error: %s is missing or empty (zero verified SFT trajectories collected).\n' "$SFT_TRAJ" >&2
            printf 'Hint: inspect %s or increase --num-rollouts / --per-family.\n' "${LOG_DIR}/collect_sft.json" >&2
            exit 1
        fi
        EFFECTIVE_SFT_GRAD_ACCUM="$SFT_GRAD_ACCUM"
        if [[ "$DRY_RUN" -eq 0 && -s "$SFT_TRAJ" ]]; then
            SFT_RECORDS="$(wc -l < "$SFT_TRAJ" | tr -d '[:space:]')"
            SFT_MICROBATCHES=$(( (SFT_RECORDS + SFT_BATCH_SIZE - 1) / SFT_BATCH_SIZE ))
            if [[ "$SFT_MICROBATCHES" -gt 0 && "$EFFECTIVE_SFT_GRAD_ACCUM" -gt 1 ]]; then
                if [[ "$SFT_MICROBATCHES" -le 4 ]]; then
                    EFFECTIVE_SFT_GRAD_ACCUM=1
                elif [[ $(( SFT_MICROBATCHES / EFFECTIVE_SFT_GRAD_ACCUM )) -lt 2 ]]; then
                    EFFECTIVE_SFT_GRAD_ACCUM=$(( SFT_MICROBATCHES / 2 ))
                fi
                if [[ "$EFFECTIVE_SFT_GRAD_ACCUM" -ne "$SFT_GRAD_ACCUM" ]]; then
                    printf 'Auto-capping SFT grad_accum %d -> %d for %d trajectories (batch_size=%d)\n' \
                        "$SFT_GRAD_ACCUM" "$EFFECTIVE_SFT_GRAD_ACCUM" "$SFT_RECORDS" "$SFT_BATCH_SIZE"
                fi
            fi
        fi
        SFT_ROUTING_WEIGHT_FLAGS=()
        if [[ "$ROUTING_TOKEN_WEIGHT" != "1.0" && "$ROUTING_TOKEN_WEIGHT" != "1" ]]; then
            SFT_ROUTING_WEIGHT_FLAGS+=(--routing-token-weight "$ROUTING_TOKEN_WEIGHT")
        fi
        run_cli_logged "${LOG_DIR}/train_sft.json" \
            --train-sft "$SFT_TRAJ" \
            "${COMMON_MODEL_FLAGS[@]}" \
            "${GC_FLAGS[@]+"${GC_FLAGS[@]}"}" \
            "${SFT_ROUTING_WEIGHT_FLAGS[@]+"${SFT_ROUTING_WEIGHT_FLAGS[@]}"}" \
            --epochs "$SFT_EPOCHS" \
            --batch-size "$SFT_BATCH_SIZE" \
            --grad-accum-steps "$EFFECTIVE_SFT_GRAD_ACCUM" \
            --lr "$SFT_LR" \
            --lora-rank "$LORA_RANK" \
            --lora-alpha "$LORA_ALPHA" \
            --seed "$TRAIN_SEED" \
            --output "$SFT_LORA"
    fi
    stage_timer_end sft "$STAGE_STATUS"
fi

if stage_enabled sft_eval; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 4b (opt-in): Held-out evaluation of SFT-only LoRA adapter"
    if [[ "$RESUME" -eq 1 && -s "$SFT_EVAL_CASES" ]]; then
        printf 'Skipping sft_eval (--resume): %s already exists.\n' "$SFT_EVAL_CASES"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget sft_eval; then
        printf 'Skipping sft_eval (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        SFT_EVAL_LORA_FLAGS=()
        if [[ -z "$LLAMA_SERVER_URL" ]]; then
            SFT_EVAL_LORA_PATH="$SFT_LORA"
            if [[ -n "$INIT_LORA" && ! -s "$SFT_LORA" ]]; then
                SFT_EVAL_LORA_PATH="$INIT_LORA"
            fi
            SFT_EVAL_LORA_FLAGS+=(--lora "$SFT_EVAL_LORA_PATH")
        fi
        run_sharded_eval \
            "${LOG_DIR}/sft_eval_report.json" \
            "$SFT_EVAL_CASES" \
            "$SFT_EVAL_CHECKPOINT" \
            "$SFT_EVAL_TRANSCRIPTS" \
            --run-eval "$EVAL_TASKS" \
            "${EVAL_MODEL_FLAGS[@]}" \
            "${COMMON_BUDGET_FLAGS[@]}" \
            "${CONSTRAIN_FLAGS[@]+"${CONSTRAIN_FLAGS[@]}"}" \
            "${REUSE_NO_TOOL_FLAGS[@]+"${REUSE_NO_TOOL_FLAGS[@]}"}" \
            "${SFT_EVAL_LORA_FLAGS[@]+"${SFT_EVAL_LORA_FLAGS[@]}"}" \
            --current-best-lang "$BASELINE_BEST_LANG" \
            --compiler "$C_COMPILER"
    fi
    stage_timer_end sft_eval "$STAGE_STATUS"
fi

if stage_enabled sft_router_probe; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 4c (opt-in): Post-SFT dev tier-distribution probe (${GRPO_LANGUAGES}, <=${SFT_PROBE_PER_FAMILY}/family, temp=${SFT_PROBE_TEMPERATURE})"
    if [[ "$RESUME" -eq 1 && -s "$SFT_ROUTER_PROBE_TRAJ" && -s "${LOG_DIR}/sft_router_probe.json" ]]; then
        printf 'Skipping sft_router_probe (--resume): %s already exists.\n' "$SFT_ROUTER_PROBE_TRAJ"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget sft_router_probe; then
        printf 'Skipping sft_router_probe (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        SFT_PROBE_LORA_FLAGS=()
        if [[ "$DRY_RUN" -eq 1 ]] || [[ -s "$SFT_LORA" ]]; then
            SFT_PROBE_LORA_FLAGS+=(--lora "$SFT_LORA")
        elif [[ -n "$INIT_LORA" ]]; then
            SFT_PROBE_LORA_FLAGS+=(--lora "$INIT_LORA")
        fi
        SFT_PROBE_PATH_FLAGS=()
        if [[ "$GRPO_LANGUAGES" != "python" ]]; then
            SFT_PROBE_PATH_FLAGS+=(--path current_best)
        fi
        run_sharded_collect \
            "${LOG_DIR}/sft_router_probe.json" \
            "$SFT_ROUTER_PROBE_TRAJ" \
            --collect-trajectories "$DEV_TASKS" \
            "${COMMON_MODEL_FLAGS[@]}" \
            "${COMMON_BUDGET_FLAGS[@]}" \
            "${CONSTRAIN_FLAGS[@]+"${CONSTRAIN_FLAGS[@]}"}" \
            "${SFT_PROBE_LORA_FLAGS[@]+"${SFT_PROBE_LORA_FLAGS[@]}"}" \
            "${SFT_PROBE_PATH_FLAGS[@]+"${SFT_PROBE_PATH_FLAGS[@]}"}" \
            --languages "$GRPO_LANGUAGES" \
            --compiler "$C_COMPILER" \
            --length-penalty "$LENGTH_PENALTY" \
            --exec-penalty "$EXEC_PENALTY" \
            "${REWARD_GATE_FLAGS[@]+"${REWARD_GATE_FLAGS[@]}"}" \
            --max-tasks-per-family "$SFT_PROBE_PER_FAMILY" \
            --num-rollouts 1 \
            --temperature "$SFT_PROBE_TEMPERATURE" \
            --top-p "$TOP_P" \
            --seed "$TRAIN_SEED"
    fi
    if [[ "$DRY_RUN" -eq 0 && "$STAGE_STATUS" != "stopped_wall_limit" && -s "${LOG_DIR}/sft_router_probe.json" ]]; then
        PROBE_GATE_RC=0
        "$PYTHON_BIN" - "${LOG_DIR}/sft_router_probe.json" "$SFT_ROUTER_PROBE_TRAJ" "$REQUIRE_MULTITIER_SFT" <<'PY' || PROBE_GATE_RC=$?
import json
import os
import sys

log_path, traj_path, require_multi = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(log_path, encoding="utf-8") as fh:
    summary = json.load(fh)
calls_by_lang = summary.get("calls_by_language", {})
active_tiers = [lang for lang, count in calls_by_lang.items() if count > 0]
by_family = {}
if os.path.isfile(traj_path):
    with open(traj_path, encoding="utf-8") as tfh:
        for raw_line in tfh:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fam = rec.get("family") or "unknown"
            fam_counts = by_family.setdefault(fam, {})
            for call in rec.get("calls", ()):
                lang = call.get("language") or "unknown"
                fam_counts[lang] = fam_counts.get(lang, 0) + 1
if by_family:
    sorted_by_family = {
        fam: dict(sorted(by_family[fam].items())) for fam in sorted(by_family)
    }
    summary["calls_by_family_language"] = sorted_by_family
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
print(
    f"Post-SFT router probe: saved={summary.get('saved')} "
    f"correct={summary.get('correct')} "
    f"mean_reward={summary.get('mean_reward', 0.0):.4f} "
    f"calls_by_language={calls_by_lang}"
)
if by_family:
    print("Post-SFT router probe by family:")
    for fam in sorted(by_family):
        print(f"  {fam}: {dict(sorted(by_family[fam].items()))}")
if require_multi and len(active_tiers) < 2:
    print(
        f"Error: --require-multitier-sft failed — post-SFT probe used fewer than 2 tiers ({calls_by_lang}). "
        "Increase --routing-token-weight or --sft-epochs/--sft-lr before running GRPO.",
        file=sys.stderr,
    )
    sys.exit(1)
PY
        if [[ "$PROBE_GATE_RC" -ne 0 ]]; then
            stage_timer_end sft_router_probe failed
            exit "$PROBE_GATE_RC"
        fi
    fi
    stage_timer_end sft_router_probe "$STAGE_STATUS"
fi

grpo_checkpoint_status() {
    "$PYTHON_BIN" - "$GRPO_STATE" "${LOG_DIR}/train_online_grpo.json" "$GRPO_ITERATIONS" <<'PY'
import json
import os
import sys

state_path, log_path, target_iters_raw = sys.argv[1:4]
target_iters = int(target_iters_raw)

if os.path.isfile(state_path):
    try:
        with open(state_path, encoding="utf-8") as fh:
            state = json.load(fh)
    except Exception as exc:
        print(f"partial (unreadable GRPO state sentinel {state_path}: {exc})")
        sys.exit(1)
    if not isinstance(state, dict):
        print(f"partial (invalid GRPO state sentinel {state_path})")
        sys.exit(1)
    completed = state.get("completed") is True
    done_iters = state.get("completed_iterations")
    state_target = state.get("target_iterations")
    stopped_early = bool(state.get("stopped_early"))
    stop_reason = state.get("stop_reason")
    if (
        completed
        and not stopped_early
        and type(done_iters) is int
        and type(state_target) is int
    ):
        if done_iters >= state_target and done_iters >= target_iters:
            print(f"{done_iters}/{state_target} iterations")
            sys.exit(0)
        if done_iters >= state_target and done_iters < target_iters:
            print(
                f"incomplete for requested --grpo-iterations {target_iters} "
                f"(checkpoint completed {done_iters}/{state_target})"
            )
            sys.exit(1)
    detail = f"{done_iters}/{state_target} iterations"
    if stop_reason:
        detail = f"{detail}; {stop_reason}"
    print(f"partial ({detail})")
    sys.exit(1)

# Legacy pre-sentinel fallback: skip only if logs/train_online_grpo.json parses cleanly,
# did not stop early, and completed at least target_iters iterations.
if os.path.isfile(log_path) and os.path.getsize(log_path) > 0:
    try:
        with open(log_path, encoding="utf-8") as fh:
            log_data = json.load(fh)
    except Exception:
        log_data = None
    if isinstance(log_data, dict):
        log_iters = log_data.get("iterations")
        if (
            not log_data.get("stopped_early")
            and type(log_iters) is int
            and log_iters >= target_iters
        ):
            print(f"legacy log: {log_iters} iterations")
            sys.exit(0)
        if log_data.get("stopped_early"):
            reason = log_data.get("stop_reason") or "stopped_early=true"
            print(
                f"partial (legacy log: {log_iters}/{target_iters} iterations; {reason})"
            )
            sys.exit(1)

print("partial (missing GRPO completion sentinel and completed train_online_grpo.json)")
sys.exit(1)
PY
}

if stage_enabled grpo; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 5: Iterative online GRPO (zero-copy LoRA KL + gradient checkpointing)"
    GRPO_SKIP=0
    if [[ "$RESUME" -eq 1 && -s "$GRPO_LORA" ]]; then
        if GRPO_RESUME_STATUS="$(grpo_checkpoint_status)"; then
            printf 'Skipping grpo (--resume): %s already complete (%s).\n' "$GRPO_LORA" "$GRPO_RESUME_STATUS"
            STAGE_STATUS="skipped"
            GRPO_SKIP=1
        else
            printf 'Resuming grpo (--resume): %s is %s; re-running Stage 5 from SFT/init anchor.\n' "$GRPO_LORA" "$GRPO_RESUME_STATUS"
        fi
    fi
    if [[ "$GRPO_SKIP" -eq 1 ]]; then
        :
    elif ! check_wall_budget grpo; then
        printf 'Skipping grpo (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        if [[ "$DRY_RUN" -eq 0 ]]; then
            rm -f "${LOG_DIR}/train_online_grpo.json"
        fi
        GRPO_LORA_FLAGS=()
        if [[ -n "$INIT_LORA" ]]; then
            GRPO_LORA_FLAGS+=(--lora "$INIT_LORA")
        elif [[ "$DRY_RUN" -eq 1 ]] || [[ -s "$SFT_LORA" ]]; then
            GRPO_LORA_FLAGS+=(--lora "$SFT_LORA")
        fi
        GRPO_PATH_FLAGS=()
        if [[ "$GRPO_LANGUAGES" != "python" ]]; then
            GRPO_PATH_FLAGS+=(--path current_best)
        fi
        GRPO_WALL_FLAGS=()
        if [[ -n "$MAX_WALL_HOURS" ]]; then
            if [[ "$DRY_RUN" -eq 1 ]]; then
                GRPO_WALL_FLAGS+=(--max-wall-hours "$MAX_WALL_HOURS")
            else
                GRPO_REMAINING_HOURS="$("$PYTHON_BIN" - "$PIPELINE_START_EPOCH" "$MAX_WALL_HOURS" <<'PY'
import sys
import time

elapsed = max(0.0, time.time() - float(sys.argv[1]))
rem_h = max(0.0001, (float(sys.argv[2]) * 3600.0 - elapsed) / 3600.0)
print(f"{rem_h:.4f}")
PY
                )"
                GRPO_WALL_FLAGS+=(--max-wall-hours "$GRPO_REMAINING_HOURS")
            fi
        fi
        run_cli_logged "${LOG_DIR}/train_online_grpo.json" \
            --train-online-grpo "$DEV_TASKS" \
            "${COMMON_MODEL_FLAGS[@]}" \
            "${COMMON_BUDGET_FLAGS[@]}" \
            "${GC_FLAGS[@]+"${GC_FLAGS[@]}"}" \
            "${CONSTRAIN_FLAGS[@]+"${CONSTRAIN_FLAGS[@]}"}" \
            "${GRPO_LORA_FLAGS[@]+"${GRPO_LORA_FLAGS[@]}"}" \
            "${GRPO_PATH_FLAGS[@]+"${GRPO_PATH_FLAGS[@]}"}" \
            "${GRPO_WALL_FLAGS[@]+"${GRPO_WALL_FLAGS[@]}"}" \
            --languages "$GRPO_LANGUAGES" \
            --compiler "$C_COMPILER" \
            --length-penalty "$LENGTH_PENALTY" \
            --exec-penalty "$EXEC_PENALTY" \
            "${REWARD_GATE_FLAGS[@]+"${REWARD_GATE_FLAGS[@]}"}" \
            --iterations "$GRPO_ITERATIONS" \
            --tasks-per-iter "$GRPO_TASKS_PER_ITER" \
            --num-rollouts "$NUM_ROLLOUTS" \
            --temperature "$TEMPERATURE" \
            --top-p "$TOP_P" \
            --batch-size "$GRPO_BATCH_SIZE" \
            --grad-accum-steps "$GRPO_GRAD_ACCUM" \
            --lr "$GRPO_LR" \
            --clip-eps "$CLIP_EPS" \
            --kl-beta "$KL_BETA" \
            --adv-std-floor "$GRPO_ADV_STD_FLOOR" \
            --lora-rank "$LORA_RANK" \
            --lora-alpha "$LORA_ALPHA" \
            --seed "$TRAIN_SEED" \
            --rollout-log "$GRPO_ROLLOUTS" \
            --output "$GRPO_LORA"
        if [[ "$DRY_RUN" -eq 0 && -s "${LOG_DIR}/train_online_grpo.json" ]]; then
            GRPO_STOP_REASON="$("$PYTHON_BIN" - "${LOG_DIR}/train_online_grpo.json" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as fh:
        data = json.load(fh)
except Exception:
    sys.exit(0)
if data.get("stopped_early"):
    print(data.get("stop_reason") or "online GRPO stopped early at max_wall_hours")
PY
            )"
            if [[ -n "$GRPO_STOP_REASON" ]]; then
                STAGE_STATUS="stopped_wall_limit"
                record_wall_stop "eval" "$GRPO_STOP_REASON"
            fi
        fi
    fi
    stage_timer_end grpo "$STAGE_STATUS"
fi

if stage_enabled eval; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 6: Held-out evaluation of trained GRPO LoRA adapter"
    if [[ "$RESUME" -eq 1 && -s "$GRPO_CASES" ]]; then
        printf 'Skipping eval (--resume): %s already exists.\n' "$GRPO_CASES"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget eval; then
        printf 'Skipping eval (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        EVAL_LORA_FLAGS=()
        if [[ -z "$LLAMA_SERVER_URL" ]]; then
            EVAL_LORA_PATH="$GRPO_LORA"
            if [[ -n "$INIT_LORA" && ! -s "$GRPO_LORA" ]]; then
                EVAL_LORA_PATH="$INIT_LORA"
            fi
            EVAL_LORA_FLAGS+=(--lora "$EVAL_LORA_PATH")
        fi
        run_sharded_eval \
            "${LOG_DIR}/grpo_eval_report.json" \
            "$GRPO_CASES" \
            "$GRPO_CHECKPOINT" \
            "$GRPO_TRANSCRIPTS" \
            --run-eval "$EVAL_TASKS" \
            "${EVAL_MODEL_FLAGS[@]}" \
            "${COMMON_BUDGET_FLAGS[@]}" \
            "${CONSTRAIN_FLAGS[@]+"${CONSTRAIN_FLAGS[@]}"}" \
            "${REUSE_NO_TOOL_FLAGS[@]+"${REUSE_NO_TOOL_FLAGS[@]}"}" \
            "${EVAL_LORA_FLAGS[@]+"${EVAL_LORA_FLAGS[@]}"}" \
            --current-best-lang "$BASELINE_BEST_LANG" \
            --compiler "$C_COMPILER"
    fi
    stage_timer_end eval "$STAGE_STATUS"
fi

if stage_enabled dsl_eval; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 7: Head-to-head R1 Typed Surface DSL evaluation (--current-best-lang dsl)"
    if [[ "$RESUME" -eq 1 && -s "$DSL_EVAL_CASES" ]]; then
        printf 'Skipping dsl_eval (--resume): %s already exists.\n' "$DSL_EVAL_CASES"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget dsl_eval; then
        printf 'Skipping dsl_eval (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        DSL_LORA_FLAGS=()
        if [[ -z "$LLAMA_SERVER_URL" ]]; then
            if [[ "$DRY_RUN" -eq 1 ]] || [[ -s "$GRPO_LORA" ]]; then
                DSL_LORA_FLAGS+=(--lora "$GRPO_LORA")
            elif [[ -n "$INIT_LORA" ]]; then
                DSL_LORA_FLAGS+=(--lora "$INIT_LORA")
            fi
        fi
        DSL_REUSE_FLAGS=()
        if [[ -s "$GRPO_CASES" ]] || { [[ "$DRY_RUN" -eq 1 ]] && stage_enabled eval; }; then
            DSL_REUSE_FLAGS+=(--reuse-no-tool-cases "$GRPO_CASES" --reuse-python-cases "$GRPO_CASES")
        elif [[ -n "$REUSE_NO_TOOL_CASES" ]]; then
            DSL_REUSE_FLAGS+=(--reuse-no-tool-cases "$REUSE_NO_TOOL_CASES")
        fi
        DSL_GRAMMAR_FLAGS=()
        if [[ "$CONSTRAIN_DSL_GRAMMAR" -eq 1 ]]; then
            DSL_GRAMMAR_FLAGS+=(--constrain-dsl-grammar)
        fi
        run_sharded_eval \
            "${LOG_DIR}/dsl_eval_report.json" \
            "$DSL_EVAL_CASES" \
            "$DSL_EVAL_CHECKPOINT" \
            "$DSL_EVAL_TRANSCRIPTS" \
            --run-eval "$EVAL_TASKS" \
            "${EVAL_MODEL_FLAGS[@]}" \
            "${COMMON_BUDGET_FLAGS[@]}" \
            "${DSL_LORA_FLAGS[@]+"${DSL_LORA_FLAGS[@]}"}" \
            "${DSL_REUSE_FLAGS[@]+"${DSL_REUSE_FLAGS[@]}"}" \
            "${DSL_GRAMMAR_FLAGS[@]+"${DSL_GRAMMAR_FLAGS[@]}"}" \
            --current-best-lang dsl \
            --constrain-tool-syntax
    fi
    stage_timer_end dsl_eval "$STAGE_STATUS"
fi

if stage_enabled dsl_eval_constrained; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 7b (opt-in): Grammar-constrained R1 DSL evaluation (--constrain-dsl-grammar)"
    if [[ "$RESUME" -eq 1 && -s "$DSL_CONSTRAINED_CASES" ]]; then
        printf 'Skipping dsl_eval_constrained (--resume): %s already exists.\n' "$DSL_CONSTRAINED_CASES"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget dsl_eval_constrained; then
        printf 'Skipping dsl_eval_constrained (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        DSL_CONSTR_LORA_FLAGS=()
        if [[ -z "$LLAMA_SERVER_URL" ]]; then
            if [[ "$DRY_RUN" -eq 1 ]] || [[ -s "$GRPO_LORA" ]]; then
                DSL_CONSTR_LORA_FLAGS+=(--lora "$GRPO_LORA")
            elif [[ -n "$INIT_LORA" ]]; then
                DSL_CONSTR_LORA_FLAGS+=(--lora "$INIT_LORA")
            fi
        fi
        DSL_CONSTR_REUSE_FLAGS=()
        if [[ -s "$GRPO_CASES" ]] || { [[ "$DRY_RUN" -eq 1 ]] && stage_enabled eval; }; then
            DSL_CONSTR_REUSE_FLAGS+=(--reuse-no-tool-cases "$GRPO_CASES" --reuse-python-cases "$GRPO_CASES")
        elif [[ -s "$DSL_EVAL_CASES" ]] || { [[ "$DRY_RUN" -eq 1 ]] && stage_enabled dsl_eval; }; then
            DSL_CONSTR_REUSE_FLAGS+=(--reuse-no-tool-cases "$DSL_EVAL_CASES" --reuse-python-cases "$DSL_EVAL_CASES")
        elif [[ -n "$REUSE_NO_TOOL_CASES" ]]; then
            DSL_CONSTR_REUSE_FLAGS+=(--reuse-no-tool-cases "$REUSE_NO_TOOL_CASES")
        fi
        run_sharded_eval \
            "${LOG_DIR}/dsl_constrained_report.json" \
            "$DSL_CONSTRAINED_CASES" \
            "$DSL_CONSTRAINED_CHECKPOINT" \
            "$DSL_CONSTRAINED_TRANSCRIPTS" \
            --run-eval "$EVAL_TASKS" \
            "${EVAL_MODEL_FLAGS[@]}" \
            "${COMMON_BUDGET_FLAGS[@]}" \
            "${DSL_CONSTR_LORA_FLAGS[@]+"${DSL_CONSTR_LORA_FLAGS[@]}"}" \
            "${DSL_CONSTR_REUSE_FLAGS[@]+"${DSL_CONSTR_REUSE_FLAGS[@]}"}" \
            --current-best-lang dsl \
            --constrain-tool-syntax \
            --constrain-dsl-grammar
    fi
    stage_timer_end dsl_eval_constrained "$STAGE_STATUS"
fi

if stage_enabled router_eval; then
    stage_timer_start
    STAGE_STATUS="ok"
    log_section "Stage 7c (opt-in): Autonomous multi-tier routing evaluation (--current-best-langs ${ROUTER_LANGUAGES})"
    if [[ "$RESUME" -eq 1 && -s "$ROUTER_EVAL_CASES" ]]; then
        printf 'Skipping router_eval (--resume): %s already exists.\n' "$ROUTER_EVAL_CASES"
        STAGE_STATUS="skipped"
    elif ! check_wall_budget router_eval; then
        printf 'Skipping router_eval (--max-wall-hours): wall-clock budget reached.\n'
        STAGE_STATUS="stopped_wall_limit"
    else
        ROUTER_LORA_FLAGS=()
        if [[ -z "$LLAMA_SERVER_URL" ]]; then
            if [[ "$DRY_RUN" -eq 1 ]] || [[ -s "$GRPO_LORA" ]]; then
                ROUTER_LORA_FLAGS+=(--lora "$GRPO_LORA")
            elif [[ -n "$INIT_LORA" ]]; then
                ROUTER_LORA_FLAGS+=(--lora "$INIT_LORA")
            fi
        fi
        ROUTER_REUSE_FLAGS=()
        if [[ -s "$GRPO_CASES" ]] || { [[ "$DRY_RUN" -eq 1 ]] && stage_enabled eval; }; then
            ROUTER_REUSE_FLAGS+=(--reuse-no-tool-cases "$GRPO_CASES" --reuse-python-cases "$GRPO_CASES")
        elif [[ -s "$DSL_EVAL_CASES" ]] || { [[ "$DRY_RUN" -eq 1 ]] && stage_enabled dsl_eval; }; then
            ROUTER_REUSE_FLAGS+=(--reuse-no-tool-cases "$DSL_EVAL_CASES" --reuse-python-cases "$DSL_EVAL_CASES")
        elif [[ -n "$REUSE_NO_TOOL_CASES" ]]; then
            ROUTER_REUSE_FLAGS+=(--reuse-no-tool-cases "$REUSE_NO_TOOL_CASES")
        fi
        ROUTER_GRAMMAR_FLAGS=()
        if [[ "$CONSTRAIN_DSL_GRAMMAR" -eq 1 ]]; then
            ROUTER_GRAMMAR_FLAGS+=(--constrain-dsl-grammar)
        fi
        run_sharded_eval \
            "${LOG_DIR}/router_eval_report.json" \
            "$ROUTER_EVAL_CASES" \
            "$ROUTER_EVAL_CHECKPOINT" \
            "$ROUTER_EVAL_TRANSCRIPTS" \
            --run-eval "$EVAL_TASKS" \
            "${EVAL_MODEL_FLAGS[@]}" \
            "${COMMON_BUDGET_FLAGS[@]}" \
            "${ROUTER_LORA_FLAGS[@]+"${ROUTER_LORA_FLAGS[@]}"}" \
            "${ROUTER_REUSE_FLAGS[@]+"${ROUTER_REUSE_FLAGS[@]}"}" \
            "${ROUTER_GRAMMAR_FLAGS[@]+"${ROUTER_GRAMMAR_FLAGS[@]}"}" \
            --current-best-langs "$ROUTER_LANGUAGES" \
            --compiler "$C_COMPILER" \
            --constrain-tool-syntax
    fi
    stage_timer_end router_eval "$STAGE_STATUS"
fi

if stage_enabled summary; then
    stage_timer_start
    log_section "Stage 8: Offline reference-checked report replay"
    SUMMARY_PAIRS=(
        "baseline:${BASELINE_CASES}"
        "grpo:${GRPO_CASES}"
        "dsl_eval:${DSL_EVAL_CASES}"
    )
    if [[ -s "$SFT_EVAL_CASES" ]] || { [[ "$DRY_RUN" -eq 1 ]] && stage_enabled sft_eval; }; then
        SUMMARY_PAIRS=("baseline:${BASELINE_CASES}" "sft_eval:${SFT_EVAL_CASES}" "grpo:${GRPO_CASES}" "dsl_eval:${DSL_EVAL_CASES}")
    fi
    if [[ -s "$DSL_CONSTRAINED_CASES" ]] || { [[ "$DRY_RUN" -eq 1 ]] && stage_enabled dsl_eval_constrained; }; then
        SUMMARY_PAIRS+=("dsl_constrained:${DSL_CONSTRAINED_CASES}")
    fi
    if [[ -s "$ROUTER_EVAL_CASES" ]] || { [[ "$DRY_RUN" -eq 1 ]] && stage_enabled router_eval; }; then
        SUMMARY_PAIRS+=("router_eval:${ROUTER_EVAL_CASES}")
    fi
    for pair in "${SUMMARY_PAIRS[@]}"; do
        label="${pair%%:*}"
        cases_file="${pair#*:}"
        if [[ "$DRY_RUN" -eq 1 ]] || [[ -s "$cases_file" ]]; then
            run_cli_logged "${LOG_DIR}/replay_${label}.json" \
                --eval-report "$cases_file" \
                --eval-tasks "$EVAL_TASKS" \
                --eval-development-tasks "$DEV_TASKS"
        fi
    done
    stage_timer_end summary ok
fi

if [[ "$WALL_STOP_TRIGGERED" -eq 1 ]]; then
    printf '\nPipeline stopped cleanly at --max-wall-hours %sh guard (exit 0). Artifacts saved under: %s\n' "$MAX_WALL_HOURS" "$RUN_DIR"
else
    printf '\nPipeline finished. Artifacts saved under: %s\n' "$RUN_DIR"
fi
