"""Bounded matched-model evaluation runner and task-cohort exporter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from neural_compiler.bridge.llama_server import (
    LlamaServerClient,
    LlamaServerSession,
    make_llama_server_session_factory,
)
from neural_compiler.bridge.native import (
    ALL_LANGUAGES,
    BridgePolicy,
    Language,
    execute_program,
)
from neural_compiler.bridge.protocol import _validate_allowed_languages
from neural_compiler.bridge.session import LiveSession, SamplingConfig

from .families import generate_matched_suite
from .harness import (
    Budgets,
    CaseResult,
    EvaluationHarness,
    Executor,
    Path as EvalPath,
    PromptMode,
    Task,
    _answer_outcome,
    _task_text_digest,
    _validate_prompt_mode,
    inspect_task_overlap,
    run_matched,
)
from .records import dump_tasks

_DTYPE_MAP: dict[str, torch.dtype | str] = {
    "auto": "auto",
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def make_device_synchronizer(model: PreTrainedModel) -> Callable[[], None]:
    """Return a device-appropriate synchronization barrier across all model devices."""
    cuda_devices: set[torch.device] = set()
    has_mps = False

    def _record(dev: torch.device | None) -> None:
        nonlocal has_mps
        if dev is None:
            return
        if dev.type == "cuda":
            cuda_devices.add(dev)
        elif dev.type == "mps":
            has_mps = True

    if hasattr(model, "parameters"):
        for param in model.parameters():
            _record(param.device)
    if hasattr(model, "buffers"):
        for buf in model.buffers():
            _record(buf.device)
    if not cuda_devices and not has_mps:
        _record(getattr(model, "device", None))

    if cuda_devices:
        ordered = tuple(
            sorted(
                cuda_devices,
                key=lambda d: (-1 if d.index is None else d.index),
            )
        )

        def _sync_cuda() -> None:
            for dev in ordered:
                torch.cuda.synchronize(dev)

        return _sync_cuda
    if has_mps and hasattr(torch, "mps"):
        return torch.mps.synchronize
    return lambda: None


def _ensure_chat_eos_tokens(
    tokenizer: PreTrainedTokenizerBase, model: PreTrainedModel
) -> None:
    """Ensure `model.generation_config.eos_token_id` includes chat turn-end EOS.

    Models such as `Qwen/Qwen3.5-4B` can ship `generation_config.eos_token_id`
    with only `<|endoftext|>` while terminating assistant turns with `<|im_end|>`
    (`tokenizer.eos_token_id`). Merging both lets `LiveSession` stop at the
    assistant turn boundary without leaving `<|im_end|>` in the final answer.
    """
    gen_config = getattr(model, "generation_config", None)
    if gen_config is None:
        return
    raw_eos = getattr(gen_config, "eos_token_id", None)
    eos_ids: list[int] = []
    if type(raw_eos) is int:
        eos_ids.append(raw_eos)
    elif isinstance(raw_eos, list):
        if not all(type(item) is int for item in raw_eos):
            return
        eos_ids.extend(raw_eos)
    elif raw_eos is not None:
        return

    extra_ids: list[int] = []
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if type(tok_eos) is int:
        extra_ids.append(tok_eos)
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        im_end = encode("<|im_end|>", add_special_tokens=False)
        if isinstance(im_end, list) and len(im_end) == 1 and type(im_end[0]) is int:
            extra_ids.append(im_end[0])

    merged = list(dict.fromkeys([*eos_ids, *extra_ids]))
    if merged and merged != eos_ids:
        gen_config.eos_token_id = merged[0] if len(merged) == 1 else merged


def load_local_tokenizer(
    model_path: str | Path,
    *,
    local_files_only: bool = True,
) -> PreTrainedTokenizerBase:
    """Load a tokenizer with `trust_remote_code=False` and offline-first defaults."""
    model_ref = str(model_path).strip()
    if not model_ref:
        raise ValueError("model_path must not be empty")
    if type(local_files_only) is not bool:
        raise ValueError("local_files_only must be a boolean")
    return AutoTokenizer.from_pretrained(
        model_ref,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )


def load_local_causal_lm(
    model_path: str | Path,
    *,
    device_map: str | None = None,
    dtype: str = "auto",
    local_files_only: bool = True,
    lora_path: str | Path | None = None,
    merge_adapter: bool = True,
) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Load a causal LM and tokenizer with `trust_remote_code=False`.

    Defaults to `local_files_only=True` so offline/CI environments never trigger
    accidental network downloads unless callers explicitly opt in. When
    `lora_path` is supplied, loads the safetensors LoRA adapter and optionally
    merges it into the base linear layers for zero-overhead inference.
    """
    model_ref = str(model_path).strip()
    if not model_ref:
        raise ValueError("model_path must not be empty")
    if dtype not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; expected one of {tuple(_DTYPE_MAP)}"
        )
    if type(local_files_only) is not bool:
        raise ValueError("local_files_only must be a boolean")
    if type(merge_adapter) is not bool:
        raise ValueError("merge_adapter must be a boolean")
    tokenizer = load_local_tokenizer(
        model_ref,
        local_files_only=local_files_only,
    )
    load_kwargs: dict[str, object] = {
        "dtype": _DTYPE_MAP[dtype],
        "local_files_only": local_files_only,
        "trust_remote_code": False,
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_ref, **load_kwargs).eval()
    _ensure_chat_eos_tokens(tokenizer, model)
    if lora_path is not None:
        from neural_compiler.train.lora import load_lora_weights, merge_lora

        load_lora_weights(model, lora_path, inject_if_needed=True)
        if merge_adapter:
            merge_lora(model)
        model.eval()
    return tokenizer, model


def _policy_executor(language: Language, policy: BridgePolicy) -> Executor:
    def _run(code: str, timeout: float = 20):
        return execute_program(language, code, policy, timeout=timeout)

    return _run


def _policy_language_executor(
    policy: BridgePolicy,
) -> Callable[[Language, str, float], object]:
    def _run(language: Language, code: str, timeout: float):
        return execute_program(language, code, policy, timeout=timeout)

    return _run


def _index_reusable_cases(
    tasks: Sequence[Task],
    cases: Sequence[CaseResult],
    budgets: Budgets,
    *,
    path: EvalPath,
    param_name: str,
) -> dict[str, CaseResult]:
    """Validate and index saved `path` results for reuse against `tasks` and `budgets`."""
    if not tasks:
        raise ValueError(f"Reusable {path} validation requires at least one task")
    reused_by_id: dict[str, CaseResult] = {}
    for case in cases:
        if not isinstance(case, CaseResult):
            raise TypeError(f"{param_name} must contain CaseResult instances")
        if case.path != path:
            continue
        if case.case_id in reused_by_id:
            raise ValueError(
                f"Duplicate {path} result for {case.case_id} in {param_name}"
            )
        reused_by_id[case.case_id] = case

    indexed: dict[str, CaseResult] = {}
    for task in tasks:
        reused = reused_by_id.get(task.case_id)
        if reused is None:
            raise ValueError(
                f"Missing reusable {path} result for task {task.case_id}"
            )
        if reused.family != task.family:
            raise ValueError(
                f"Reusable {path} family differs for {task.case_id}: "
                f"{reused.family!r} != {task.family!r}"
            )
        expected_digest = _task_text_digest(task)
        if reused.task_text_sha256 != expected_digest:
            raise ValueError(
                f"Reusable {path} task_text_sha256 mismatch for {task.case_id}"
            )
        if reused.budgets != budgets:
            raise ValueError(
                f"Reusable {path} budgets differ from active budgets for {task.case_id}"
            )
        if reused.outcome in ("correct", "wrong_answer", "invalid_answer"):
            expected_outcome = _answer_outcome(task.checker(reused.answer))
            if reused.outcome != expected_outcome:
                raise ValueError(
                    f"Reusable {path} outcome differs from reference for "
                    f"{task.case_id}: {reused.outcome} != {expected_outcome}"
                )
        indexed[task.case_id] = reused
    return indexed


def _index_reusable_no_tool_cases(
    tasks: Sequence[Task],
    cases: Sequence[CaseResult],
    budgets: Budgets,
) -> dict[str, CaseResult]:
    """Validate and index saved `no_tool` results for reuse against `tasks` and `budgets`."""
    return _index_reusable_cases(
        tasks,
        cases,
        budgets,
        path="no_tool",
        param_name="reuse_no_tool_cases",
    )


def _index_reusable_python_cases(
    tasks: Sequence[Task],
    cases: Sequence[CaseResult],
    budgets: Budgets,
) -> dict[str, CaseResult]:
    """Validate and index saved `python_tool` results for reuse against `tasks` and `budgets`."""
    return _index_reusable_cases(
        tasks,
        cases,
        budgets,
        path="python_tool",
        param_name="reuse_python_cases",
    )


class _ReusedPathHarness:
    """Replay pre-validated CaseResults for a single path without running inference."""

    def __init__(
        self,
        expected_path: EvalPath,
        budgets: Budgets,
        reused_by_id: dict[str, CaseResult],
        transcript_sink: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self._expected_path = expected_path
        self.budgets = budgets
        self._reused_by_id = reused_by_id
        self._transcript_sink = transcript_sink

    def run(self, task: Task, path: EvalPath) -> CaseResult:
        if path != self._expected_path:
            raise ValueError(
                f"_ReusedPathHarness only supports {self._expected_path}, got {path!r}"
            )
        reused = self._reused_by_id[task.case_id]
        if self._transcript_sink is not None:
            self._transcript_sink(
                {
                    "schema_version": 1,
                    "case_id": task.case_id,
                    "family": task.family,
                    "path": path,
                    "prompt": task.prompt,
                    "outcome": reused.outcome,
                    "diagnostic": reused.diagnostic,
                    "answer": reused.answer,
                    "elapsed_seconds": reused.elapsed_seconds,
                    "generated_tokens": reused.generated_tokens,
                    "injected_tokens": reused.injected_tokens,
                    "calls": [],
                    "reused": True,
                }
            )
        return reused


def _index_resumed_cases(
    tasks: Sequence[Task],
    cases: Sequence[CaseResult],
    budgets: Budgets,
    *,
    reused_no_tool_index: dict[str, CaseResult] | None = None,
    reused_python_index: dict[str, CaseResult] | None = None,
) -> dict[tuple[str, EvalPath], CaseResult]:
    """Validate and index partial saved CaseResults for mid-eval checkpoint resume."""
    if not tasks:
        raise ValueError("Resumed case validation requires at least one task")
    tasks_by_id = {task.case_id: task for task in tasks}
    if len(tasks_by_id) != len(tasks):
        raise ValueError("Matched tasks must have unique case IDs")
    digests = {case_id: _task_text_digest(task) for case_id, task in tasks_by_id.items()}

    indexed: dict[tuple[str, EvalPath], CaseResult] = {}
    for case in cases:
        if not isinstance(case, CaseResult):
            raise TypeError("resume_cases must contain CaseResult instances")
        task = tasks_by_id.get(case.case_id)
        if task is None:
            raise ValueError(
                f"Checkpoint case {case.case_id} is not present in active tasks"
            )
        key: tuple[str, EvalPath] = (case.case_id, case.path)
        if key in indexed:
            raise ValueError(
                f"Duplicate checkpoint result for {case.case_id}/{case.path}"
            )
        if case.family != task.family:
            raise ValueError(
                f"Checkpoint family differs for {case.case_id}/{case.path}: "
                f"{case.family!r} != {task.family!r}"
            )
        if case.task_text_sha256 != digests[case.case_id]:
            raise ValueError(
                f"Checkpoint task_text_sha256 mismatch for {case.case_id}/{case.path}"
            )
        if case.budgets != budgets:
            raise ValueError(
                f"Checkpoint budgets differ from active budgets for "
                f"{case.case_id}/{case.path}"
            )
        if case.outcome in ("correct", "wrong_answer", "invalid_answer"):
            expected_outcome = _answer_outcome(task.checker(case.answer))
            if case.outcome != expected_outcome:
                raise ValueError(
                    f"Checkpoint outcome differs from reference for "
                    f"{case.case_id}/{case.path}: {case.outcome} != {expected_outcome}"
                )
        if (
            reused_no_tool_index is not None
            and case.path == "no_tool"
            and reused_no_tool_index[case.case_id] != case
        ):
            raise ValueError(
                f"Checkpoint no_tool result differs from --reuse-no-tool-cases for "
                f"{case.case_id}"
            )
        if (
            reused_python_index is not None
            and case.path == "python_tool"
            and reused_python_index[case.case_id] != case
        ):
            raise ValueError(
                f"Checkpoint python_tool result differs from --reuse-python-cases for "
                f"{case.case_id}"
            )
        indexed[key] = case
    return indexed


class _ResumedHarness:
    """Return pre-validated checkpoint CaseResults without re-running inference."""

    def __init__(
        self,
        inner: EvaluationHarness,
        resumed_by_key: dict[tuple[str, EvalPath], CaseResult],
    ) -> None:
        self.budgets = inner.budgets
        self._inner = inner
        self._resumed_by_key = resumed_by_key

    def run(self, task: Task, path: EvalPath) -> CaseResult:
        cached = self._resumed_by_key.get((task.case_id, path))
        if cached is not None:
            return cached
        return self._inner.run(task, path)


def run_matched_model(
    tasks: Sequence[Task],
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    *,
    budgets: Budgets = Budgets(),
    python_policy: BridgePolicy = BridgePolicy(),
    current_best_language: Language = "python",
    current_best_languages: Sequence[Language] | None = None,
    current_best_policy: BridgePolicy | None = None,
    current_best_tool_description: str | None = None,
    python_executor: Executor | None = None,
    current_best_executor: Executor | None = None,
    current_best_language_executor: Callable[[Language, str, float], object]
    | None = None,
    tool_logit_processor: Callable[[tuple[int, ...], torch.Tensor], torch.Tensor]
    | None = None,
    current_best_logit_processor: Callable[
        [tuple[int, ...], torch.Tensor], torch.Tensor
    ]
    | None = None,
    prompt_mode: PromptMode = "neutral",
    transcript_sink: Callable[[dict[str, object]], None] | None = None,
    loop_breaker: bool = False,
    reuse_no_tool_cases: Sequence[CaseResult] | None = None,
    reuse_python_cases: Sequence[CaseResult] | None = None,
    resume_cases: Sequence[CaseResult] | None = None,
    on_result: Callable[[CaseResult], None] | None = None,
    synchronize: Callable[[], None] | None = None,
) -> tuple[CaseResult, ...]:
    """Run matched `no_tool`, `python_tool`, and `current_best` paths on `model`.

    The caller owns model loading and execution budgets; every path shares the
    same eval-mode model, tokenizer, synchronization barrier, and budgets.
    Optional `tool_logit_processor` / `current_best_logit_processor` hooks apply
    only to tool-enabled paths (`no_tool` remains unconstrained).
    """
    if not tasks:
        raise ValueError("Matched model evaluation requires at least one task")
    if not all(not module.training for module in model.modules()):
        raise ValueError("run_matched_model requires a model in eval mode")
    if not isinstance(budgets, Budgets):
        raise TypeError("budgets must be a Budgets instance")
    if not isinstance(python_policy, BridgePolicy):
        raise TypeError("python_policy must be a BridgePolicy instance")
    if current_best_language not in ALL_LANGUAGES:
        raise ValueError(f"Unsupported execution language: {current_best_language!r}")
    if tool_logit_processor is not None and not callable(tool_logit_processor):
        raise ValueError("tool_logit_processor must be callable or None")
    if current_best_logit_processor is not None and not callable(
        current_best_logit_processor
    ):
        raise ValueError("current_best_logit_processor must be callable or None")
    if transcript_sink is not None and not callable(transcript_sink):
        raise ValueError("transcript_sink must be callable or None")
    if on_result is not None and not callable(on_result):
        raise ValueError("on_result must be callable or None")
    if type(loop_breaker) is not bool:
        raise ValueError("loop_breaker must be a boolean")
    resolved_prompt_mode = _validate_prompt_mode(prompt_mode)
    reused_no_tool_index = (
        None
        if reuse_no_tool_cases is None
        else _index_reusable_no_tool_cases(tasks, reuse_no_tool_cases, budgets)
    )
    reused_python_index = (
        None
        if reuse_python_cases is None
        else _index_reusable_python_cases(tasks, reuse_python_cases, budgets)
    )
    resumed_index = (
        None
        if resume_cases is None
        else _index_resumed_cases(
            tasks,
            resume_cases,
            budgets,
            reused_no_tool_index=reused_no_tool_index,
            reused_python_index=reused_python_index,
        )
    )
    best_languages = (
        (current_best_language,)
        if current_best_languages is None
        else _validate_allowed_languages(current_best_languages)
    )
    best_policy = (
        python_policy if current_best_policy is None else current_best_policy
    )
    if not isinstance(best_policy, BridgePolicy):
        raise TypeError("current_best_policy must be a BridgePolicy instance")

    sync = make_device_synchronizer(model) if synchronize is None else synchronize
    py_exec = (
        _policy_executor("python", python_policy)
        if python_executor is None
        else python_executor
    )
    best_exec = (
        _policy_executor(best_languages[0], best_policy)
        if current_best_executor is None
        else current_best_executor
    )
    best_lang_exec = current_best_language_executor
    if best_lang_exec is None and len(best_languages) > 1:
        if current_best_executor is not None:
            raise ValueError(
                "Multi-tier current_best_languages requires "
                "current_best_language_executor instead of current_best_executor"
            )
        best_lang_exec = _policy_language_executor(best_policy)

    best_processor = (
        tool_logit_processor
        if current_best_logit_processor is None
        else current_best_logit_processor
    )

    def make_factory(
        processor: Callable[[tuple[int, ...], torch.Tensor], torch.Tensor] | None,
    ) -> Callable[[Sequence[int]], LiveSession]:
        def _factory(prompt_ids: Sequence[int]) -> LiveSession:
            if processor is None:
                return LiveSession(model, prompt_ids)
            return LiveSession(model, prompt_ids, logit_processor=processor)

        return _factory

    no_tool_runner: EvaluationHarness = (
        _ReusedPathHarness("no_tool", budgets, reused_no_tool_index, transcript_sink)  # type: ignore[assignment]
        if reused_no_tool_index is not None
        else EvaluationHarness(
            tokenizer,
            make_factory(None),
            sync,
            budgets=budgets,
            executor=py_exec,
            prompt_mode=resolved_prompt_mode,
            transcript_sink=transcript_sink,
        )
    )
    python_runner: EvaluationHarness = (
        _ReusedPathHarness("python_tool", budgets, reused_python_index, transcript_sink)  # type: ignore[assignment]
        if reused_python_index is not None
        else EvaluationHarness(
            tokenizer,
            make_factory(tool_logit_processor),
            sync,
            budgets=budgets,
            executor=py_exec,
            prompt_mode=resolved_prompt_mode,
            transcript_sink=transcript_sink,
            loop_breaker=loop_breaker,
        )
    )
    runners: dict[EvalPath, EvaluationHarness] = {
        "no_tool": no_tool_runner,
        "python_tool": python_runner,
        "current_best": EvaluationHarness(
            tokenizer,
            make_factory(best_processor),
            sync,
            budgets=budgets,
            executor=best_exec,
            tool_description=current_best_tool_description,
            allowed_languages=best_languages,
            language_executor=best_lang_exec,  # type: ignore[arg-type]
            prompt_mode=resolved_prompt_mode,
            transcript_sink=transcript_sink,
            loop_breaker=loop_breaker,
        ),
    }
    if resumed_index:
        runners = {
            path: _ResumedHarness(runner, resumed_index)  # type: ignore[misc]
            for path, runner in runners.items()
        }
    return run_matched(tasks, runners, on_result=on_result)


def run_matched_llama_server(
    tasks: Sequence[Task],
    tokenizer: PreTrainedTokenizerBase,
    client: LlamaServerClient,
    *,
    budgets: Budgets = Budgets(),
    python_policy: BridgePolicy = BridgePolicy(),
    current_best_language: Language = "python",
    current_best_languages: Sequence[Language] | None = None,
    current_best_policy: BridgePolicy | None = None,
    current_best_tool_description: str | None = None,
    python_executor: Executor | None = None,
    current_best_executor: Executor | None = None,
    current_best_language_executor: Callable[[Language, str, float], object]
    | None = None,
    sampling: SamplingConfig | None = None,
    tool_grammar: str | None = None,
    current_best_grammar: str | None = None,
    prompt_mode: PromptMode = "neutral",
    transcript_sink: Callable[[dict[str, object]], None] | None = None,
    loop_breaker: bool = False,
    reuse_no_tool_cases: Sequence[CaseResult] | None = None,
    reuse_python_cases: Sequence[CaseResult] | None = None,
    resume_cases: Sequence[CaseResult] | None = None,
    on_result: Callable[[CaseResult], None] | None = None,
    on_session: Callable[[LlamaServerSession], None] | None = None,
) -> tuple[CaseResult, ...]:
    """Run matched `no_tool`, `python_tool`, and `current_best` paths via `llama-server`.

    Mirrors `run_matched_model` without loading a local PyTorch model. Optional
    `tool_grammar` / `current_best_grammar` GBNF strings apply only to
    tool-enabled paths (`no_tool` remains unconstrained).
    """
    if not tasks:
        raise ValueError("Matched llama-server evaluation requires at least one task")
    if not isinstance(client, LlamaServerClient):
        raise TypeError("client must be a LlamaServerClient instance")
    if not isinstance(budgets, Budgets):
        raise TypeError("budgets must be a Budgets instance")
    if not isinstance(python_policy, BridgePolicy):
        raise TypeError("python_policy must be a BridgePolicy instance")
    if current_best_language not in ALL_LANGUAGES:
        raise ValueError(f"Unsupported execution language: {current_best_language!r}")
    if sampling is not None and not isinstance(sampling, SamplingConfig):
        raise TypeError("sampling must be a SamplingConfig instance or None")
    if tool_grammar is not None and (
        not isinstance(tool_grammar, str) or not tool_grammar.strip()
    ):
        raise ValueError("tool_grammar must be a non-empty GBNF string or None")
    if current_best_grammar is not None and (
        not isinstance(current_best_grammar, str) or not current_best_grammar.strip()
    ):
        raise ValueError("current_best_grammar must be a non-empty GBNF string or None")
    if transcript_sink is not None and not callable(transcript_sink):
        raise ValueError("transcript_sink must be callable or None")
    if on_result is not None and not callable(on_result):
        raise ValueError("on_result must be callable or None")
    if on_session is not None and not callable(on_session):
        raise ValueError("on_session must be callable or None")
    if type(loop_breaker) is not bool:
        raise ValueError("loop_breaker must be a boolean")
    resolved_prompt_mode = _validate_prompt_mode(prompt_mode)
    reused_no_tool_index = (
        None
        if reuse_no_tool_cases is None
        else _index_reusable_no_tool_cases(tasks, reuse_no_tool_cases, budgets)
    )
    reused_python_index = (
        None
        if reuse_python_cases is None
        else _index_reusable_python_cases(tasks, reuse_python_cases, budgets)
    )
    resumed_index = (
        None
        if resume_cases is None
        else _index_resumed_cases(
            tasks,
            resume_cases,
            budgets,
            reused_no_tool_index=reused_no_tool_index,
            reused_python_index=reused_python_index,
        )
    )
    best_languages = (
        (current_best_language,)
        if current_best_languages is None
        else _validate_allowed_languages(current_best_languages)
    )
    best_policy = (
        python_policy if current_best_policy is None else current_best_policy
    )
    if not isinstance(best_policy, BridgePolicy):
        raise TypeError("current_best_policy must be a BridgePolicy instance")

    py_exec = (
        _policy_executor("python", python_policy)
        if python_executor is None
        else python_executor
    )
    best_exec = (
        _policy_executor(best_languages[0], best_policy)
        if current_best_executor is None
        else current_best_executor
    )
    best_lang_exec = current_best_language_executor
    if best_lang_exec is None and len(best_languages) > 1:
        if current_best_executor is not None:
            raise ValueError(
                "Multi-tier current_best_languages requires "
                "current_best_language_executor instead of current_best_executor"
            )
        best_lang_exec = _policy_language_executor(best_policy)

    best_grammar = (
        tool_grammar if current_best_grammar is None else current_best_grammar
    )
    noop_sync = lambda: None  # noqa: E731

    no_tool_factory = make_llama_server_session_factory(
        client,
        tokenizer,
        sampling=sampling,
        grammar=None,
        stop_sequences=(),
        on_session=on_session,
    )
    python_factory = make_llama_server_session_factory(
        client,
        tokenizer,
        sampling=sampling,
        grammar=tool_grammar,
        stop_sequences=("</tool_call>",),
        on_session=on_session,
    )
    best_factory = make_llama_server_session_factory(
        client,
        tokenizer,
        sampling=sampling,
        grammar=best_grammar,
        stop_sequences=("</tool_call>",),
        on_session=on_session,
    )

    no_tool_runner: EvaluationHarness = (
        _ReusedPathHarness("no_tool", budgets, reused_no_tool_index, transcript_sink)  # type: ignore[assignment]
        if reused_no_tool_index is not None
        else EvaluationHarness(
            tokenizer,
            no_tool_factory,
            noop_sync,
            budgets=budgets,
            executor=py_exec,
            prompt_mode=resolved_prompt_mode,
            transcript_sink=transcript_sink,
        )
    )
    python_runner: EvaluationHarness = (
        _ReusedPathHarness("python_tool", budgets, reused_python_index, transcript_sink)  # type: ignore[assignment]
        if reused_python_index is not None
        else EvaluationHarness(
            tokenizer,
            python_factory,
            noop_sync,
            budgets=budgets,
            executor=py_exec,
            prompt_mode=resolved_prompt_mode,
            transcript_sink=transcript_sink,
            loop_breaker=loop_breaker,
        )
    )
    runners: dict[EvalPath, EvaluationHarness] = {
        "no_tool": no_tool_runner,
        "python_tool": python_runner,
        "current_best": EvaluationHarness(
            tokenizer,
            best_factory,
            noop_sync,
            budgets=budgets,
            executor=best_exec,
            tool_description=current_best_tool_description,
            allowed_languages=best_languages,
            language_executor=best_lang_exec,  # type: ignore[arg-type]
            prompt_mode=resolved_prompt_mode,
            transcript_sink=transcript_sink,
            loop_breaker=loop_breaker,
        ),
    }
    if resumed_index:
        runners = {
            path: _ResumedHarness(runner, resumed_index)  # type: ignore[misc]
            for path, runner in runners.items()
        }
    return run_matched(tasks, runners, on_result=on_result)


def export_task_cohort(
    destination: Path,
    *,
    families: Sequence[str] | None = None,
    per_family: int = 20,
    seed: int = 0,
    check_overlap_tasks: Sequence[Task] | None = None,
) -> dict[str, object]:
    """Generate and persist a deterministic schema-v1 task cohort JSON file."""
    tasks = generate_matched_suite(
        families=families, per_family=per_family, seed=seed
    )
    overlap = (
        inspect_task_overlap(check_overlap_tasks, tasks)
        if check_overlap_tasks is not None
        else None
    )
    with destination.open("w", encoding="utf-8") as handle:
        dump_tasks(tasks, handle)
    summary: dict[str, object] = {
        "output": str(destination),
        "tasks": len(tasks),
        "families": sorted({task.family for task in tasks}),
        "per_family": per_family,
        "seed": seed,
    }
    if overlap is not None:
        summary["task_overlap"] = overlap
    return summary
