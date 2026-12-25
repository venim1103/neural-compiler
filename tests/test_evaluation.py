"""Synthetic evaluation fixtures, not accepted task data or accuracy evidence."""

from __future__ import annotations

import random
from dataclasses import replace
from fractions import Fraction

import pytest

from neural_compiler.bridge import ExecutionResult, run_python
from neural_compiler.bridge.protocol import (
    RUN_TOOL,
    ProtocolError,
    QwenToolProtocol,
    ToolCall,
)
from neural_compiler.bridge.session import (
    CheckpointBudgetError,
    DecodeResult,
    LiveSession,
)
from neural_compiler.eval import (
    ALL_OUTCOMES,
    SYNTHETIC_FAMILIES,
    generate_family_tasks,
    generate_matched_suite,
    inspect_task_overlap,
)
from neural_compiler.eval.harness import (
    Budgets,
    CallRecord,
    CaseResult,
    CheckResult,
    EvaluationHarness,
    IntegerChecker,
    IntegerSequenceChecker,
    RationalChecker,
    Task,
    _build_system_prompt,
    matched_report,
    run_matched,
    summarize,
)


def call_text(code: str) -> str:
    return f"<tool_call>\n<function=run>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"


def harness_for(tokenizer, hybrid_model, monkeypatch, text, **kwargs):
    scripted = iter(tokenizer.encode(text, add_special_tokens=False))
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(scripted))
    return EvaluationHarness(
        tokenizer,
        lambda ids: LiveSession(hybrid_model, ids),
        lambda: None,
        **kwargs,
    )


@pytest.mark.parametrize(
    "answer,correct,valid",
    [
        ("Reasoning.\nFinal answer: +00042", True, True),
        ("Final answer: 41", False, True),
        ("Final answer: 42 trailing text", False, False),
        ("Final answer: 42\nFinal answer: 41", False, True),
        ("Final answer: 42\n42", False, False),
        ("Final answer: 4,2", False, False),
    ],
)
def test_checker_rejects_partial_or_lucky_earlier_answers(answer, correct, valid):
    checked = IntegerChecker(42)(answer)
    assert (checked.correct, checked.valid) == (correct, valid)
    if not correct:
        assert checked.diagnostic


@pytest.mark.parametrize("sign", [1, -1])
def test_checker_handles_large_integer_references(sign):
    digits = "1" + "0" * 4499
    prefix = "-" if sign < 0 else "+000"
    checked = IntegerChecker(sign * 10**4499)(f"Final answer: {prefix}{digits}")
    assert checked.correct and checked.valid


def test_checker_retains_valid_wrong_large_integer_answer():
    checked = IntegerChecker(10**4499)("Final answer: " + "2" + "0" * 4499)
    assert checked.valid and not checked.correct
    assert checked.diagnostic


def test_invalid_format_is_not_scored_as_correct(tokenizer, hybrid_model, monkeypatch):
    diagnostic = "Correct value, but invalid final-answer format"
    task = Task(
        "invalid-format",
        "unit-checker",
        "Compute six times seven.",
        lambda answer: CheckResult(True, False, diagnostic),
    )
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        "Final answer: 42 trailing text<|im_end|>",
    )
    result = runner.run(task, "no_tool")
    assert result.outcome == "invalid_answer"
    assert result.diagnostic == diagnostic
    assert result.generated_tokens > 0


@pytest.mark.parametrize(
    "path,payload,termination",
    [
        ("no_tool", "Final answer: 4<tool_response>2", "eos"),
        ("python_tool", "Final answer: 42<|im_start|>", "length"),
    ],
)
def test_final_answer_preserves_generated_special_tokens(
    tokenizer, hybrid_model, monkeypatch, path, payload, termination
):
    text = payload + ("<|im_end|>" if termination == "eos" else "")
    count = len(tokenizer.encode(text, add_special_tokens=False))
    assert count <= 64
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        text,
        budgets=replace(
            Budgets(),
            generated_tokens=count,
            turn_tokens=count,
            prompt_tokens=512,
            context_tokens=1024,
            wall_seconds=5,
        ),
        executor=lambda *args, **kwargs: pytest.fail("Must not execute"),
    )
    result = runner.run(
        Task("marked-answer", "unit", "Compute six times seven.", IntegerChecker(42)),
        path,
    )
    assert result.outcome == (
        "invalid_answer" if termination == "eos" else "budget_exhausted"
    )
    assert result.answer == payload
    assert result.generated_tokens == count
    assert result.calls == () and result.injected_tokens == 0


@pytest.mark.parametrize("terminal", ["<tool_response>", "!"])
def test_final_answer_respects_the_sampled_eos_boundary(
    tokenizer, hybrid_model, monkeypatch, terminal
):
    terminal_ids = tokenizer.encode(terminal, add_special_tokens=False)
    assert len(terminal_ids) == 1
    hybrid_model.generation_config.eos_token_id = terminal_ids[0]
    text = f"Final answer: 42{terminal}"
    count = len(tokenizer.encode(text, add_special_tokens=False))
    assert count <= 64
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        text,
        budgets=replace(
            Budgets(),
            generated_tokens=count,
            turn_tokens=count,
            prompt_tokens=512,
            context_tokens=1024,
            wall_seconds=5,
        ),
    )
    result = runner.run(
        Task("alternate-eos", "unit", "Compute six times seven.", IntegerChecker(42)),
        "no_tool",
    )
    assert result.outcome == "correct"
    assert result.answer == "Final answer: 42"
    assert result.generated_tokens == count


@pytest.mark.parametrize("correct,valid", [("false", True), (True, "false")])
def test_nonboolean_checker_flags_cannot_count_as_correct(
    tokenizer, hybrid_model, monkeypatch, correct, valid
):
    task = Task(
        "malformed-checker",
        "unit-checker",
        "Compute six times seven.",
        lambda answer: CheckResult(correct, valid, "Malformed checker flags"),
    )
    runner = harness_for(
        tokenizer, hybrid_model, monkeypatch, "Final answer: 42<|im_end|>"
    )
    with pytest.raises(ValueError, match="boolean"):
        runner.run(task, "no_tool")


def test_checker_handles_large_mixed_decimal_blocks():
    expected = ((10**4500 - 1) // 9 * 7) * 10 + 3
    checked = IntegerChecker(expected)("Final answer: " + "7" * 4500 + "3")
    assert checked.correct and checked.valid


def test_matched_paths_share_tasks_and_budgets(tokenizer, hybrid_model, monkeypatch):
    rng = random.Random(7)
    for index in range(3):
        a, b = rng.randrange(2, 9), rng.randrange(2, 9)
        task = Task(
            f"synthetic-{index}",
            "unit-multiply",
            f"Compute {a} * {b}.",
            IntegerChecker(a * b),
        )
        for path in ("no_tool", "python_tool", "current_best"):
            runner = harness_for(
                tokenizer, hybrid_model, monkeypatch, f"Final answer: {a * b}<|im_end|>"
            )
            result = runner.run(task, path)
            assert result.outcome == "correct"
            assert result.generated_tokens > 0 and result.calls == ()
            assert result.family == task.family and result.elapsed_seconds > 0


def test_python_path_retains_failed_repairs_and_does_not_leak_reference(
    tokenizer, hybrid_model, monkeypatch
):
    probe = run_python("print(0)")
    if probe.status == "sandbox_error":
        pytest.skip(f"Namespaces unavailable: {probe.stderr}")
    assert probe.status == "ok", probe
    task = Task("repair", "unit-repair", "Compute six times seven.", IntegerChecker(42))
    text = (
        call_text("raise ValueError('repair')")
        + call_text("print(6 * 7)")
        + "Final answer: 42<|im_end|>"
    )
    prompts = []
    scripted = iter(tokenizer.encode(text, add_special_tokens=False))
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(scripted))

    def factory(ids):
        prompts.append(tokenizer.decode(ids, skip_special_tokens=False))
        return LiveSession(hybrid_model, ids)

    result = EvaluationHarness(tokenizer, factory, lambda: None).run(
        task, "python_tool"
    )
    assert result.outcome == "correct"
    assert [call.status for call in result.calls] == ["runtime_error", "ok"]
    assert result.injected_tokens == sum(call.response_tokens for call in result.calls)
    assert result.elapsed_seconds >= sum(
        call.execution_seconds for call in result.calls
    )
    assert "42" not in prompts[0]


@pytest.mark.parametrize("path", ["no_tool", "python_tool"])
def test_bad_calls_do_not_execute(tokenizer, hybrid_model, monkeypatch, path):
    text = call_text("print(42)") if path == "no_tool" else "<tool_call>bad</tool_call>"
    runner = harness_for(tokenizer, hybrid_model, monkeypatch, text)
    monkeypatch.setattr(
        runner, "executor", lambda *args, **kwargs: pytest.fail("Must not execute")
    )
    result = runner.run(Task("bad", "unit", "Compute.", IntegerChecker(42)), path)
    assert result.outcome == "protocol_error" and result.calls == ()
    assert result.diagnostic


@pytest.mark.parametrize("path", ["no_tool", "python_tool"])
@pytest.mark.parametrize("termination", ["length", "eos"])
def test_incomplete_call_distinguishes_host_limit_from_eos(
    tokenizer, hybrid_model, monkeypatch, path, termination
):
    partial = call_text("print(42)").removesuffix("</tool_call>")
    text = partial + ("<|im_end|>" if termination == "eos" else "")
    count = len(tokenizer.encode(text, add_special_tokens=False))
    assert count <= 200
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        text,
        budgets=replace(Budgets(), generated_tokens=count, turn_tokens=count),
        executor=lambda *args: pytest.fail("Incomplete call must not execute"),
    )
    result = runner.run(
        Task(
            "incomplete-call",
            "unit",
            "Compute.",
            lambda answer: pytest.fail("Incomplete response must not be scored"),
        ),
        path,
    )
    assert result.outcome == (
        "budget_exhausted" if termination == "length" else "protocol_error"
    )
    assert result.generated_tokens == count
    assert result.calls == () and result.injected_tokens == 0
    assert result.diagnostic
    if termination == "length":
        assert "generation-token limit" in result.diagnostic


def test_total_token_budget_does_not_reset_after_a_tool_call(
    tokenizer, hybrid_model, monkeypatch
):
    text = call_text("print(42)") + "Final answer: 42<|im_end|>"
    limit = len(tokenizer.encode(call_text("print(42)"), add_special_tokens=False)) + 2
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        text,
        budgets=replace(Budgets(), generated_tokens=limit),
        executor=lambda code, timeout: ExecutionResult("ok", "42\n"),
    )
    result = runner.run(
        Task("bounded", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == "budget_exhausted"
    assert result.generated_tokens == limit and len(result.calls) == 1


@pytest.mark.parametrize(
    "fault",
    [
        "returned_ids",
        "finish_reason",
        "spurious_stop",
        "ignored_stop",
        "overrun",
        "missing_callback",
        "short_length",
        "empty_length",
        "empty_eos",
    ],
)
def test_decoder_faults_cannot_be_scored_or_execute(
    tokenizer, hybrid_model, monkeypatch, fault
):
    text = f"Final answer: {41 if fault == 'returned_ids' else 42}<|im_end|>"
    if fault == "ignored_stop":
        text = call_text("print(6 * 7)") + text
    budgets = Budgets()
    if fault == "overrun":
        budgets = replace(
            budgets,
            turn_tokens=len(tokenizer.encode(text, add_special_tokens=False)) - 1,
        )
    events = []
    original_decode = LiveSession.decode_until

    def decode(session, max_new_tokens, on_token=None):
        events.append("decode-started")
        callback = on_token
        if fault == "missing_callback":
            callback = None
        elif fault == "ignored_stop":

            def ignore_stop(token):
                if on_token is not None:
                    on_token(token)
                return False

            callback = ignore_stop
        limit = max_new_tokens + 1 if fault == "overrun" else max_new_tokens
        if fault == "short_length":
            limit = 1
        try:
            if fault in ("empty_length", "empty_eos"):
                return DecodeResult((), "eos" if fault == "empty_eos" else "length")
            result = original_decode(session, limit, callback)
            if fault == "returned_ids":
                return replace(
                    result,
                    token_ids=tuple(
                        tokenizer.encode(
                            "Final answer: 42<|im_end|>", add_special_tokens=False
                        )
                    ),
                )
            if fault == "finish_reason":
                return replace(result, reason="unexpected")
            if fault == "spurious_stop":
                return replace(result, reason="stop")
            return result
        finally:
            events.append("decode-ended")

    monkeypatch.setattr(LiveSession, "decode_until", decode)
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        text,
        budgets=budgets,
        executor=lambda *args, **kwargs: pytest.fail("Invalid provider executed"),
    )
    runner.synchronize = lambda: events.append("sync")
    with pytest.raises(RuntimeError, match="DecodeSession"):
        runner.run(
            Task("invalid-provider", "unit", "Compute.", IntegerChecker(42)),
            "python_tool",
        )
    assert events[-1] == "sync" and "decode-ended" in events


def test_prompt_limit_prevents_model_prefill(tokenizer, monkeypatch):
    rendered = []
    original_template = tokenizer.apply_chat_template

    def render(*args, **kwargs):
        prompt = original_template(*args, **kwargs)
        rendered.append(prompt)
        return prompt

    monkeypatch.setattr(tokenizer, "apply_chat_template", render)
    runner = EvaluationHarness(
        tokenizer,
        lambda ids: pytest.fail("Model must not run"),
        lambda: None,
        budgets=replace(Budgets(), prompt_tokens=1),
    )
    result = runner.run(
        Task("prompt", "unit", "Compute.", IntegerChecker(42)), "no_tool"
    )
    assert result.outcome == "budget_exhausted" and result.generated_tokens == 0
    assert len(rendered) == 1
    assert result.prompt_tokens == len(rendered[0]) > runner.budgets.prompt_tokens
    assert result.budgets == runner.budgets


@pytest.mark.parametrize("prompt", ["bad", [True], [1.5], []])
def test_invalid_template_does_not_impute_prompt_tokens(tokenizer, monkeypatch, prompt):
    monkeypatch.setattr(
        tokenizer, "apply_chat_template", lambda *args, **kwargs: prompt
    )
    runner = EvaluationHarness(
        tokenizer,
        lambda ids: pytest.fail("Must not prefill"),
        lambda: None,
    )
    result = runner.run(
        Task("bad-template", "unit", "Compute.", IntegerChecker(42)), "no_tool"
    )
    assert result.outcome == "protocol_error" and result.prompt_tokens is None
    assert summarize([result])["prompt_token_samples"] == 0


def test_prompt_summary_keeps_observations_separate_from_generated_totals():
    first = CaseResult(
        "first",
        "unit",
        "no_tool",
        "wrong_answer",
        "",
        "Final answer: 0",
        1,
        3,
        0,
        (),
        prompt_tokens=7,
    )
    second = replace(first, case_id="second", generated_tokens=5, prompt_tokens=11)
    legacy = replace(first, case_id="legacy", generated_tokens=4, prompt_tokens=None)
    summary = summarize([first, second, legacy])
    assert summary["prompt_tokens"] == 18
    assert summary["prompt_token_samples"] == 2
    assert summary["total_tokens"] == summary["generated_tokens"] == 12
    assert summarize([legacy])["prompt_token_samples"] == 0


@pytest.mark.parametrize("count", [-1, 1.5, True])
def test_invalid_prompt_count_is_explicit(count):
    with pytest.raises(ValueError, match="prompt_tokens"):
        CaseResult(
            "bad-count",
            "unit",
            "no_tool",
            "invalid_answer",
            "",
            "",
            0,
            0,
            0,
            (),
            prompt_tokens=count,
        )


@pytest.mark.parametrize("path", ["python_tool", "no_tool"])
def test_executor_description_preserves_baseline_prompts(
    tokenizer, hybrid_model, monkeypatch, path
):
    task = Task("declaration", "unit", "Compute six times seven.", IntegerChecker(42))
    expected = tokenizer.apply_chat_template(
        [
            {
                "role": "system",
                "content": "Solve the task. End your response with Final answer: <integer>.",
            },
            {"role": "user", "content": task.prompt},
        ],
        tools=[RUN_TOOL] if path == "python_tool" else None,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompts = []
    scripted = iter(
        tokenizer.encode("Final answer: 42<|im_end|>", add_special_tokens=False)
    )
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(scripted))

    def factory(ids):
        prompts.append(list(ids))
        return LiveSession(hybrid_model, ids)

    kwargs = (
        {"tool_description": "Compile and run C99 code."} if path == "no_tool" else {}
    )
    runner = EvaluationHarness(tokenizer, factory, lambda: None, **kwargs)
    result = runner.run(task, path)
    assert result.outcome == "correct" and result.calls == ()
    assert prompts == [expected]


@pytest.mark.parametrize("description", ["", "   ", 3])
def test_invalid_executor_description_is_explicit(tokenizer, description):
    with pytest.raises(ValueError, match="tool_description"):
        EvaluationHarness(
            tokenizer,
            lambda ids: pytest.fail("Must not prefill"),
            lambda: None,
            tool_description=description,
        )


def test_call_budget_prevents_an_extra_execution(tokenizer, hybrid_model, monkeypatch):
    text = call_text("print(42)") * 2
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        text,
        budgets=replace(Budgets(), calls=1),
        executor=lambda code, timeout: ExecutionResult("ok", "42"),
    )
    result = runner.run(
        Task("cap", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == "budget_exhausted" and len(result.calls) == 1
    assert "Serial tool-call" in result.diagnostic


def test_context_limit_prevents_oversized_result_prefill(
    tokenizer, hybrid_model, monkeypatch
):
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        call_text("print(42)"),
        budgets=replace(Budgets(), context_tokens=200),
        executor=lambda code, timeout: ExecutionResult("ok", "x" * 100),
    )
    result = runner.run(
        Task("context", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == "budget_exhausted" and result.injected_tokens == 0
    assert "response would exceed" in result.diagnostic
    assert len(result.calls) == 1


@pytest.mark.parametrize("boundary", ["prompt", "length", "eos", "tool"])
def test_context_limit_caps_requested_generation(tokenizer, monkeypatch, boundary):
    task = Task("context-boundary", "unit", "Compute.", IntegerChecker(42))
    path = "python_tool" if boundary == "tool" else "no_tool"
    text = (
        call_text("print(42)") if boundary == "tool" else "Final answer: 42<|im_end|>"
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    prompt_ids = [1, 2, 3]
    monkeypatch.setattr(tokenizer, "apply_chat_template", lambda *_a, **_kw: prompt_ids)
    capacity = 0 if boundary == "prompt" else len(ids) - (boundary == "length")
    requested = []

    class ScriptedSession:
        def decode_until(self, max_new_tokens, on_token):
            requested.append(max_new_tokens)
            sampled = []
            for token in ids[:max_new_tokens]:
                sampled.append(token)
                if on_token(token):
                    return DecodeResult(tuple(sampled), "stop")
                if token == tokenizer.eos_token_id:
                    return DecodeResult(tuple(sampled), "eos")
            return DecodeResult(tuple(sampled), "length")

        def inject(self, _response_ids):
            pytest.fail("No tool response can be injected at the context cap")

    def factory(_ids):
        if boundary == "prompt":
            pytest.fail("A prompt that fills the context must not prefill")
        return ScriptedSession()

    result = EvaluationHarness(
        tokenizer,
        factory,
        lambda: None,
        budgets=replace(Budgets(), context_tokens=len(prompt_ids) + capacity),
        executor=lambda *_a, **_kw: pytest.fail("No context remains for a tool reply"),
    ).run(task, path)

    assert result.prompt_tokens == len(prompt_ids)
    assert result.generated_tokens == capacity
    assert requested == ([capacity] if capacity else [])
    assert result.calls == () and result.injected_tokens == 0
    if boundary == "eos":
        assert result.outcome == "correct"
    else:
        assert result.outcome == "budget_exhausted"
        assert "context-token" in result.diagnostic.lower()
        if boundary == "length":
            assert result.answer == "Final answer: 42"


@pytest.mark.parametrize("final_slots", [-1, 0, 1])
def test_tool_return_leaves_context_for_final_generation(
    tokenizer, monkeypatch, final_slots
):
    task = Task("return-context", "unit", "Compute.", IntegerChecker(42))
    call_ids = tokenizer.encode(call_text("print(42)"), add_special_tokens=False)
    prompt_ids, response_ids = [1, 2, 3], [4, 5, 6]
    monkeypatch.setattr(tokenizer, "apply_chat_template", lambda *_a, **_kw: prompt_ids)
    monkeypatch.setattr(QwenToolProtocol, "response_ids", lambda *_: response_ids)
    requested = []
    injected = []
    stream = iter([*call_ids, tokenizer.eos_token_id])

    class ScriptedSession:
        def decode_until(self, max_new_tokens, on_token):
            requested.append(max_new_tokens)
            sampled = []
            for _ in range(max_new_tokens):
                token = next(stream)
                sampled.append(token)
                if on_token(token):
                    return DecodeResult(tuple(sampled), "stop")
                if token == tokenizer.eos_token_id:
                    return DecodeResult(tuple(sampled), "eos")
            return DecodeResult(tuple(sampled), "length")

        def inject(self, ids):
            injected.append(ids)

    context = len(prompt_ids) + len(call_ids) + len(response_ids) + final_slots
    result = EvaluationHarness(
        tokenizer,
        lambda _ids: ScriptedSession(),
        lambda: None,
        budgets=replace(Budgets(), context_tokens=context),
        executor=lambda code, timeout: ExecutionResult("ok", "42"),
    ).run(task, "python_tool")

    assert len(result.calls) == 1
    assert result.calls[0].status == "ok"
    assert result.calls[0].response_seconds is not None
    assert result.calls[0].response_tokens == result.injected_tokens
    if final_slots == 1:
        assert requested == [context - len(prompt_ids), 1]
        assert injected == [response_ids]
        assert result.injected_tokens == len(response_ids)
        assert result.generated_tokens == len(call_ids) + 1
        assert result.outcome == "invalid_answer"  # EOS completes an empty answer.
    else:
        assert requested == [context - len(prompt_ids)]
        assert injected == [] and result.injected_tokens == 0
        assert result.generated_tokens == len(call_ids)
        assert result.outcome == "budget_exhausted"
        expected = "would exceed" if final_slots < 0 else "for a final answer"
        assert expected in result.diagnostic


def test_isolation_failure_is_not_a_model_repair_or_success(
    tokenizer, hybrid_model, monkeypatch
):
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        call_text("print(42)"),
        executor=lambda code, timeout: ExecutionResult(
            "sandbox_error", stderr="Namespace unavailable"
        ),
    )
    result = runner.run(
        Task("isolation", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == "sandbox_error" and result.injected_tokens == 0
    assert result.diagnostic == "Namespace unavailable" and len(result.calls) == 1


def test_complete_answer_at_generation_limit_is_not_accepted(
    tokenizer, hybrid_model, monkeypatch
):
    text = "Final answer: 42"
    count = len(tokenizer.encode(text, add_special_tokens=False))
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        text,
        budgets=replace(Budgets(), generated_tokens=count),
    )
    result = runner.run(Task("cut", "unit", "Compute.", IntegerChecker(42)), "no_tool")
    assert result.outcome == "budget_exhausted"


def test_wall_budget_is_counted_across_execution(tokenizer, hybrid_model, monkeypatch):
    from neural_compiler.eval import harness

    now = [0.0]
    monkeypatch.setattr(harness.time, "perf_counter", lambda: now[0])

    def execute(code, timeout):
        assert timeout == 1
        now[0] = 2
        return ExecutionResult("timeout", stderr="Deadline exceeded")

    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        call_text("print(42)"),
        budgets=replace(Budgets(), wall_seconds=1),
        executor=execute,
    )
    result = runner.run(
        Task("timeout", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == "timeout" and result.elapsed_seconds == 2
    assert len(result.calls) == 1 and result.calls[0].status == "timeout"


@pytest.mark.parametrize("failed", [False, True])
def test_response_timing_includes_prefill_completion(
    tokenizer, hybrid_model, monkeypatch, failed
):
    from neural_compiler.eval import harness

    now = [0.0]
    pending = [0.0]
    monkeypatch.setattr(harness.time, "perf_counter", lambda: now[0])
    original_response = QwenToolProtocol.response_ids
    original_inject = LiveSession.inject

    def response_ids(self, call, result):
        now[0] += 0.25
        return original_response(self, call, result)

    def inject(self, ids):
        now[0] += 2
        pending[0] += 3
        if failed:
            raise CheckpointBudgetError("Synthetic restore capacity exhausted")
        original_inject(self, ids)

    def synchronize():
        now[0] += pending[0]
        pending[0] = 0

    def execute(code, timeout):
        now[0] += 1
        return ExecutionResult("ok", "42\n")

    monkeypatch.setattr(QwenToolProtocol, "response_ids", response_ids)
    monkeypatch.setattr(LiveSession, "inject", inject)
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        call_text("print(42)") + "Final answer: 42<|im_end|>",
        executor=execute,
    )
    runner.synchronize = synchronize
    result = runner.run(
        Task("return-time", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == ("budget_exhausted" if failed else "correct")
    assert len(result.calls) == 1
    call = result.calls[0]
    assert call.execution_seconds == 1
    assert call.response_seconds == 5.25
    assert result.elapsed_seconds == 6.25
    assert result.injected_tokens == call.response_tokens
    assert (call.response_tokens == 0) == failed


@pytest.mark.parametrize("stage", ["framing", "context"])
def test_response_timing_retains_rejected_return_attempts(
    tokenizer, hybrid_model, monkeypatch, stage
):
    from neural_compiler.eval import harness

    now = [0.0]
    monkeypatch.setattr(harness.time, "perf_counter", lambda: now[0])
    original_response = QwenToolProtocol.response_ids

    def response_ids(self, call, result):
        now[0] += 0.75
        if stage == "framing":
            raise ProtocolError("Synthetic response framing failure")
        return original_response(self, call, result)

    monkeypatch.setattr(QwenToolProtocol, "response_ids", response_ids)
    monkeypatch.setattr(
        LiveSession, "inject", lambda *args: pytest.fail("Must not prefill")
    )
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        call_text("print(42)"),
        budgets=replace(Budgets(), context_tokens=200),
        executor=lambda code, timeout: ExecutionResult("ok", "x" * 100),
    )
    result = runner.run(
        Task("rejected-return", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == (
        "protocol_error" if stage == "framing" else "budget_exhausted"
    )
    assert result.calls[0].response_seconds == 0.75
    assert result.calls[0].response_tokens == result.injected_tokens == 0


@pytest.mark.parametrize("expired", [True, False])
def test_response_framing_deadline_is_checked_before_prefill(
    tokenizer, hybrid_model, monkeypatch, expired
):
    from neural_compiler.eval import harness

    now = [0.0]
    injections = []
    monkeypatch.setattr(harness.time, "perf_counter", lambda: now[0])
    original_response = QwenToolProtocol.response_ids
    original_inject = LiveSession.inject

    def response_ids(self, call, result):
        now[0] += 2 if expired else 0.5
        return original_response(self, call, result)

    def inject(self, ids):
        if expired:
            pytest.fail("An expired return must not prefill the model")
        injections.append(tuple(ids))
        original_inject(self, ids)

    monkeypatch.setattr(QwenToolProtocol, "response_ids", response_ids)
    monkeypatch.setattr(LiveSession, "inject", inject)
    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        call_text("print(42)") + "Final answer: 42<|im_end|>",
        budgets=replace(Budgets(), wall_seconds=1),
        executor=lambda code, timeout: ExecutionResult("ok", "42\n"),
    )
    result = runner.run(
        Task("return-deadline", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == ("timeout" if expired else "correct")
    assert len(injections) == (0 if expired else 1)
    assert result.calls[0].response_seconds == (2 if expired else 0.5)
    assert result.calls[0].response_tokens == result.injected_tokens
    assert (result.injected_tokens == 0) == expired


def test_response_timing_summary_keeps_unmeasured_calls_explicit():
    measured = CaseResult(
        "measured",
        "unit",
        "python_tool",
        "correct",
        "",
        "Final answer: 42",
        5,
        10,
        3,
        (CallRecord("ok", 1, 3, response_seconds=2),),
    )
    rejected = replace(
        measured,
        case_id="rejected",
        outcome="protocol_error",
        injected_tokens=0,
        calls=(CallRecord("ok", 1, 0, response_seconds=4),),
    )
    unmeasured = replace(
        measured,
        case_id="unmeasured",
        outcome="sandbox_error",
        injected_tokens=0,
        calls=(CallRecord("sandbox_error", 1, 0),),
    )
    summary = summarize([measured, rejected, unmeasured])
    assert summary["tool_calls"] == 3
    assert summary["response_timing_samples"] == 2
    assert summary["response_seconds"] == 6
    assert summary["response_p50_seconds"] == 3
    assert summary["response_p95_seconds"] == pytest.approx(3.9)
    missing = summarize([unmeasured])
    assert missing["response_timing_samples"] == 0
    assert missing["response_p95_seconds"] is None


@pytest.mark.parametrize("seconds", [-1, float("inf"), float("nan")])
def test_invalid_response_timing_is_explicit(seconds):
    with pytest.raises(ValueError, match="response time"):
        CallRecord("ok", 0, 0, response_seconds=seconds)


@pytest.mark.parametrize("stage", ["checker", "synchronize"])
def test_wall_budget_includes_terminal_work(
    tokenizer, hybrid_model, monkeypatch, stage
):
    from neural_compiler.eval import harness

    now = [0.0]
    sync_calls = 0
    monkeypatch.setattr(harness.time, "perf_counter", lambda: now[0])

    def synchronize():
        nonlocal sync_calls
        sync_calls += 1
        if stage == "synchronize" and sync_calls == 3:
            now[0] = 2

    def check(answer):
        checked = IntegerChecker(42)(answer)
        if stage == "checker":
            now[0] = 2
        return checked

    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        "Final answer: 42<|im_end|>",
        budgets=replace(Budgets(), wall_seconds=1),
    )
    runner.synchronize = synchronize
    result = runner.run(Task("terminal", "unit", "Compute.", check), "no_tool")
    assert result.outcome == "timeout"
    assert result.elapsed_seconds == 2 and result.answer == "Final answer: 42"
    assert result.diagnostic


def test_terminal_wall_check_preserves_explicit_protocol_failure(
    tokenizer, hybrid_model, monkeypatch
):
    from neural_compiler.eval import harness

    now = [0.0]
    sync_calls = 0
    monkeypatch.setattr(harness.time, "perf_counter", lambda: now[0])

    def synchronize():
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 2:
            now[0] = 2

    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        "<tool_call>bad</tool_call>",
        budgets=replace(Budgets(), wall_seconds=1),
    )
    runner.synchronize = synchronize
    result = runner.run(
        Task("protocol", "unit", "Compute.", IntegerChecker(42)), "python_tool"
    )
    assert result.outcome == "protocol_error" and result.diagnostic
    assert result.elapsed_seconds == 2


def test_zero_success_ratio_is_explicit_and_failed_time_counts():
    good = CaseResult("a", "unit", "no_tool", "correct", "", "42", 2, 3, 0, ())
    bad = replace(good, case_id="b", outcome="wrong_answer", elapsed_seconds=6)
    assert summarize([good, bad])["seconds_per_correct"] == 8
    assert summarize([bad])["seconds_per_correct"] is None
    assert summarize([bad])["ratio_status"] == "no_correct_answers"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"calls": 0},
        {"generated_tokens": True},
        {"wall_seconds": float("nan")},
    ],
)
def test_invalid_budgets_are_explicit(kwargs):
    with pytest.raises(ValueError):
        Budgets(**kwargs)


def test_matched_report_preserves_family_failures_and_rejects_missing_pairs():
    rows = []
    for path in ("no_tool", "python_tool", "current_best"):
        good = CaseResult("a", "arithmetic", path, "correct", "", "42", 2, 3, 0, ())
        bad = replace(
            good,
            case_id="b",
            family="sequences",
            outcome="wrong_answer",
            elapsed_seconds=6,
        )
        rows.extend([good, bad])
    report = matched_report(rows)
    assert report["by_path"]["python_tool"]["seconds_per_correct"] == 8
    assert (
        report["by_family"]["sequences"]["python_tool"]["seconds_per_correct"] is None
    )
    with pytest.raises(ValueError, match="Missing"):
        matched_report(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        matched_report([*rows, rows[0]])
    with pytest.raises(ValueError, match="Family identity"):
        matched_report([*rows[:-1], replace(rows[-1], family="arithmetic")])
    with pytest.raises(ValueError, match="one evaluation path"):
        summarize(rows)


@pytest.mark.parametrize("changed", ["prompt", "answer_format", "budgets"])
@pytest.mark.parametrize("reporter", ["matched", "serving"])
def test_paired_reports_reject_reused_ids_with_different_observed_inputs(
    tokenizer, hybrid_model, monkeypatch, changed, reporter
):
    from neural_compiler.eval.serving import (
        ALL_SERVING_MODES,
        ServingCaseResult,
        summarize_serving,
    )

    task = Task("reused-id", "unit", "Compute six times seven.", IntegerChecker(42))
    alternate = (
        task
        if changed == "budgets"
        else replace(
            task,
            **{
                changed: "Compute 7 * 6." if changed == "prompt" else "<signed integer>"
            },
        )
    )
    rows = []
    for path in ("no_tool", "python_tool", "current_best"):
        runner = harness_for(
            tokenizer,
            hybrid_model,
            monkeypatch,
            "Final answer: 42<|im_end|>",
            budgets=replace(Budgets(), calls=1)
            if changed == "budgets" and path == "current_best"
            else Budgets(),
        )
        rows.append(runner.run(alternate if path == "current_best" else task, path))
    assert all(row.outcome == "correct" for row in rows)
    with pytest.raises(ValueError, match="Task text|Resource budgets"):
        if reporter == "matched":
            matched_report(rows)
        else:
            summarize_serving(
                [
                    ServingCaseResult(
                        mode, replace(row, path="python_tool"), (), None, 0, 0, 0, 0, 0
                    )
                    for mode, row in zip(ALL_SERVING_MODES, rows)
                ]
            )


@pytest.mark.parametrize("digest", ["invalid", "g" * 64, True])
def test_invalid_task_text_fingerprint_is_explicit(digest):
    with pytest.raises(ValueError, match="task_text_sha256"):
        CaseResult(
            "bad-digest",
            "unit",
            "no_tool",
            "correct",
            "",
            "",
            1,
            0,
            0,
            (),
            task_text_sha256=digest,
        )


@pytest.mark.parametrize("budgets", [{}, False])
def test_invalid_configured_budget_observation_is_explicit(budgets):
    with pytest.raises(ValueError, match="budgets must be a Budgets"):
        CaseResult(
            "bad-budgets",
            "unit",
            "no_tool",
            "correct",
            "",
            "",
            1,
            0,
            0,
            (),
            budgets=budgets,
        )


@pytest.mark.parametrize(
    "observation,values,complete",
    [
        ("task_text_sha256", (None, None, None), 0),
        ("task_text_sha256", ("a" * 64, None, None), 0),
        ("task_text_sha256", ("a" * 64,) * 3, 1),
        ("task_text_sha256", ("a" * 64, "b" * 64, None), None),
        ("budgets", (None, None, None), 0),
        ("budgets", (Budgets(), None, None), 0),
        ("budgets", (Budgets(),) * 3, 1),
        ("budgets", (Budgets(), replace(Budgets(), calls=1), None), None),
    ],
)
def test_paired_coverage_preserves_legacy_unknowns_and_partial_mismatches(
    observation, values, complete
):
    from neural_compiler.eval.serving import (
        ALL_SERVING_MODES,
        ServingCaseResult,
        summarize_serving,
    )

    rows = [
        CaseResult(
            "coverage",
            "unit",
            path,
            "correct",
            "",
            "",
            1,
            0,
            0,
            (),
            **{observation: value},
        )
        for path, value in zip(("no_tool", "python_tool", "current_best"), values)
    ]
    serving_rows = [
        ServingCaseResult(
            mode, replace(row, path="python_tool"), (), None, 0, 0, 0, 0, 0
        )
        for mode, row in zip(ALL_SERVING_MODES, rows)
    ]
    for report in (
        lambda: matched_report(rows),
        lambda: summarize_serving(serving_rows),
    ):
        if complete is None:
            with pytest.raises(ValueError, match="Task text|Resource budgets"):
                report()
        else:
            field = (
                "task_text_complete_pairs"
                if observation == "task_text_sha256"
                else "budget_complete_pairs"
            )
            assert report()[field] == complete
    sample_field = (
        "task_text_samples" if observation == "task_text_sha256" else "budget_samples"
    )
    assert summarize([rows[0]])[sample_field] == (values[0] is not None)


def test_matched_preflight_rejects_budget_mismatch_before_inference(tokenizer):
    def factory(ids):
        pytest.fail("Preflight must precede model execution")

    base = EvaluationHarness(tokenizer, factory, lambda: None)
    different = EvaluationHarness(
        tokenizer,
        factory,
        lambda: None,
        budgets=replace(Budgets(), calls=1),
    )
    tasks = [Task("a", "unit", "Compute.", IntegerChecker(42))]
    with pytest.raises(ValueError, match="identical resource"):
        run_matched(
            tasks, {"no_tool": base, "python_tool": base, "current_best": different}
        )
    with pytest.raises(ValueError, match="all three"):
        run_matched(tasks, {"python_tool": base})
    with pytest.raises(ValueError, match="unique case"):
        run_matched(
            tasks * 2, {"no_tool": base, "python_tool": base, "current_best": base}
        )


def test_matched_runner_produces_all_three_report_paths(
    tokenizer, hybrid_model, monkeypatch
):
    task = Task("synthetic", "unit", "Compute six times seven.", IntegerChecker(42))

    def factory(ids):
        scripted = iter(
            tokenizer.encode("Final answer: 42<|im_end|>", add_special_tokens=False)
        )
        session = LiveSession(hybrid_model, ids)
        monkeypatch.setattr(session, "_next_token", lambda: next(scripted))
        return session

    runner = EvaluationHarness(tokenizer, factory, lambda: None)
    rows = run_matched(
        [task], {"no_tool": runner, "python_tool": runner, "current_best": runner}
    )
    assert len(rows) == 3
    report = matched_report(rows)
    assert set(report["by_path"]) == {"no_tool", "python_tool", "current_best"}
    assert all(summary["correct"] == 1 for summary in report["by_path"].values())
    assert report["task_text_complete_pairs"] == 1
    assert report["budget_complete_pairs"] == 1
    assert len({row.task_text_sha256 for row in rows}) == 1
    assert all(row.budgets == runner.budgets for row in rows)
    assert all(
        summary["task_text_samples"] == 1 for summary in report["by_path"].values()
    )


def test_task_overlap_keeps_identity_family_and_prompt_signals_separate():
    def forbidden_checker(_answer: str) -> CheckResult:
        raise AssertionError("Cohort inspection must not check or label answers")

    development = [
        Task("shared", "alpha", "First question.", forbidden_checker),
        Task("dev", "beta", "Second question.", forbidden_checker),
    ]
    evaluation = [
        Task("shared", "beta", "Third question.", forbidden_checker),
        Task(
            "eval",
            "gamma",
            "First question.",
            forbidden_checker,
            answer_format="<numerator>/<denominator>",
        ),
    ]
    expected = {
        "development_tasks": 2,
        "evaluation_tasks": 2,
        "overlapping_case_ids": ["shared"],
        "overlapping_families": ["beta"],
        "evaluation_prompt_overlap_ids": ["eval"],
    }
    assert inspect_task_overlap(development, evaluation) == expected
    assert inspect_task_overlap(development[::-1], evaluation[::-1]) == expected


@pytest.mark.parametrize(
    "development_count,evaluation_count", [(1, 1), (0, 1), (1, 0), (0, 0)]
)
def test_task_overlap_reports_disjoint_or_empty_cohorts(
    development_count, evaluation_count
):
    development = [
        Task("dev", "development", "Development question.", IntegerChecker(42))
    ][:development_count]
    evaluation = [
        Task("eval", "evaluation", "Evaluation question.", IntegerChecker(42))
    ][:evaluation_count]
    assert inspect_task_overlap(development, evaluation) == {
        "development_tasks": development_count,
        "evaluation_tasks": evaluation_count,
        "overlapping_case_ids": [],
        "overlapping_families": [],
        "evaluation_prompt_overlap_ids": [],
    }


@pytest.mark.parametrize("duplicate_side", ["development", "evaluation"])
def test_task_overlap_rejects_ambiguous_within_cohort_ids(duplicate_side):
    task = Task("case", "unit", "A synthetic question.", IntegerChecker(42))
    development = [task] * (2 if duplicate_side == "development" else 1)
    evaluation = [task] * (2 if duplicate_side == "evaluation" else 1)
    with pytest.raises(
        ValueError, match=f"{duplicate_side.capitalize()} tasks.*unique"
    ):
        inspect_task_overlap(development, evaluation)


@pytest.mark.parametrize("elapsed", [-1, float("nan"), float("inf")])
def test_invalid_time_cannot_produce_a_success_shaped_cost(elapsed):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        CaseResult("a", "unit", "no_tool", "correct", "", "42", elapsed, 3, 0, ())


@pytest.mark.parametrize("value", [False, True])
@pytest.mark.parametrize(
    "record,field",
    [
        (Budgets(), "wall_seconds"),
        (Budgets(), "execution_seconds"),
        (CallRecord("ok", 0, 0), "execution_seconds"),
        (CallRecord("ok", 0, 0), "response_seconds"),
        (
            CaseResult("a", "unit", "no_tool", "correct", "", "42", 0, 3, 0, ()),
            "elapsed_seconds",
        ),
    ],
)
def test_boolean_times_cannot_enter_evaluation_costs(record, field, value):
    with pytest.raises(ValueError, match="finite and"):
        replace(record, **{field: value})


def test_bootstrap_does_not_discard_zero_success_resamples():
    good = CaseResult("good", "unit", "no_tool", "correct", "", "", 1, 3, 0, ())
    bad = replace(good, case_id="bad", outcome="wrong_answer", elapsed_seconds=10)
    summary = summarize([good, bad])
    assert summary["seconds_per_correct"] == 11
    low, high = summary["seconds_per_correct_ci_95"]
    assert low == 1 and high is None
    assert summary["seconds_per_correct_ci_status"] == "unbounded_upper"


def test_matched_report_is_independent_of_case_record_order():
    rows = [
        CaseResult(
            str(index),
            "unit",
            path,
            "correct" if index % 3 != 0 else "wrong_answer",
            "",
            "",
            elapsed,
            0,
            0,
            (),
        )
        for index, elapsed in enumerate((0.3, 10.1, 0.6, 12.5, 1.7, 1.2, 0.5, 5.7))
        for path in ("no_tool", "python_tool", "current_best")
    ]
    report = matched_report(rows)
    reordered = matched_report(rows[::-1])
    summary = report["by_path"]["no_tool"]
    assert summary["seconds_per_correct_ci_status"] == "defined"
    assert (
        summary["seconds_per_correct_ci_95"]
        == reordered["by_path"]["no_tool"]["seconds_per_correct_ci_95"]
    )
    assert reordered == report


def test_execution_time_cannot_produce_nonfinite_report_metrics():
    with pytest.raises(ValueError, match="finite and nonnegative"):
        CallRecord("ok", float("nan"), 0)


def test_unknown_execution_result_status_cannot_enter_a_tool_response():
    with pytest.raises(ValueError, match="execution status"):
        ExecutionResult("success")


def test_unknown_call_status_cannot_enter_execution_metrics():
    with pytest.raises(ValueError, match="execution status"):
        CallRecord("unrecorded_failure", 0.1, 0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("generated_tokens", -1),
        ("generated_tokens", True),
        ("injected_tokens", 0.5),
        ("outcome", "unrecorded_failure"),
        ("path", "unknown_backend"),
    ],
)
def test_impossible_case_records_cannot_enter_aggregates(field, value):
    record = CaseResult("a", "unit", "python_tool", "correct", "", "", 1, 3, 0, ())
    with pytest.raises(ValueError, match=field):
        summarize([replace(record, **{field: value})])


@pytest.mark.parametrize(
    "calls",
    [[], [CallRecord("ok", 0.1, 0)], iter(()), (object(),)],
    ids=["empty-list", "mutable-list", "iterator", "non-record"],
)
def test_case_call_records_require_an_immutable_typed_tuple(calls):
    with pytest.raises(ValueError, match="calls must be a tuple of CallRecord"):
        CaseResult("a", "unit", "python_tool", "correct", "", "42", 1, 3, 0, calls)


@pytest.mark.parametrize(
    "field,value",
    [("calls", (CallRecord("runtime_error", 0.1, 0),)), ("injected_tokens", 1)],
)
def test_no_tool_records_cannot_include_execution_or_injection(field, value):
    record = CaseResult("a", "unit", "no_tool", "correct", "", "", 1, 3, 0, ())
    with pytest.raises(ValueError, match="no_tool"):
        summarize([replace(record, **{field: value})])


@pytest.mark.parametrize("injected", [3, 5])
def test_case_injected_tokens_must_match_recorded_responses(injected):
    with pytest.raises(ValueError, match="injected_tokens.*response_tokens"):
        summarize(
            [
                CaseResult(
                    "a",
                    "unit",
                    "python_tool",
                    "wrong_answer",
                    "",
                    "",
                    1,
                    3,
                    injected,
                    (CallRecord("runtime_error", 0.1, 4),),
                )
            ]
        )


def test_negative_response_count_cannot_enter_execution_metrics():
    with pytest.raises(ValueError, match="response_tokens"):
        call = CallRecord("ok", 0.1, -1)
        summarize(
            [
                CaseResult(
                    "a", "unit", "python_tool", "correct", "", "", 1, 3, 0, (call,)
                )
            ]
        )


@pytest.mark.parametrize(
    "expected,answer,correct,valid",
    [
        (Fraction(11, 6), "Work.\nFinal answer: 11/6", True, True),
        (Fraction(11, 6), "Final answer: +22 / +12", True, True),
        (Fraction(-5, 1), "Final answer: -5", True, True),
        (Fraction(11, 6), "Final answer: 10/6", False, True),
        (Fraction(11, 6), "Final answer: 11/0", False, False),
        (Fraction(11, 6), "Final answer: 11/6\nFinal answer: 10/6", False, True),
        (Fraction(11, 6), "Final answer: 11/6 trailing", False, False),
    ],
)
def test_rational_checker_validates_exact_fractions_on_last_line(
    expected, answer, correct, valid
):
    checked = RationalChecker(expected)(answer)
    assert (checked.correct, checked.valid) == (correct, valid)
    if not correct:
        assert checked.diagnostic


def test_rational_checker_handles_large_numbers_and_rejects_booleans():
    big = 10**4500 + 1
    digits = "1" + "0" * 4499 + "1"
    checked = RationalChecker(Fraction(big, 3))(f"Final answer: {digits}/3")
    assert checked.correct and checked.valid
    with pytest.raises(ValueError, match="boolean"):
        RationalChecker(True)


@pytest.mark.parametrize(
    "expected,answer,correct,valid",
    [
        ((3, -1, 0, 42), "Steps.\nFinal answer: 3, -1, 0, +042", True, True),
        ((3, -1, 0, 42), "Final answer: 3, -1, 42, 0", False, True),
        ((3, -1, 0, 42), "Final answer: 3, -1, 0", False, False),
        ((3, -1, 0, 42), "Final answer: 3, -1, 0, 42\n3, -1, 0, 42", False, False),
        ((3, -1, 0, 42), "Final answer: 3, a, 0, 42", False, False),
    ],
)
def test_integer_sequence_checker_validates_exact_tuples(
    expected, answer, correct, valid
):
    checked = IntegerSequenceChecker(expected)(answer)
    assert (checked.correct, checked.valid) == (correct, valid)
    if not correct:
        assert checked.diagnostic


def test_integer_sequence_checker_rejects_empty_or_boolean_references():
    with pytest.raises(ValueError, match="non-empty tuple"):
        IntegerSequenceChecker(())
    with pytest.raises(ValueError, match="non-empty tuple"):
        IntegerSequenceChecker((1, True))


def test_synthetic_family_generators_are_deterministic_and_self_consistent():
    assert len(SYNTHETIC_FAMILIES) == 5
    for family in SYNTHETIC_FAMILIES:
        batch_a = generate_family_tasks(family, count=4, seed=17)
        batch_b = generate_family_tasks(family, count=4, seed=17)
        batch_c = generate_family_tasks(family, count=4, seed=99)
        assert batch_a == batch_b
        assert [t.prompt for t in batch_a] != [t.prompt for t in batch_c]
        assert len({t.case_id for t in batch_a}) == 4
        assert len({t.prompt for t in batch_a}) == 4
        for task in batch_a:
            assert task.family == family
            checker = task.checker
            if isinstance(checker, IntegerChecker):
                assert checker(f"Final answer: {checker.expected}").correct
                assert not checker(f"Final answer: {checker.expected + 1}").correct
            elif isinstance(checker, RationalChecker):
                num, den = checker.expected.numerator, checker.expected.denominator
                assert checker(f"Final answer: {num}/{den}").correct
                assert not checker(f"Final answer: {num + 1}/{den}").correct
            elif isinstance(checker, IntegerSequenceChecker):
                formatted = ", ".join(str(x) for x in checker.expected)
                wrong = ", ".join(str(x + 1) for x in checker.expected)
                assert checker(f"Final answer: {formatted}").correct
                assert not checker(f"Final answer: {wrong}").correct


@pytest.mark.parametrize(
    "fn,args,kwargs",
    [
        (generate_family_tasks, ("unknown_family", 2), {}),
        (generate_family_tasks, ("binomial_coefficient", 0), {}),
        (generate_family_tasks, ("binomial_coefficient", True), {}),
        (generate_matched_suite, (), {"families": ()}),
        (generate_matched_suite, (), {"seed": True}),
        (generate_matched_suite, (), {"seed": False}),
        (generate_matched_suite, (), {"seed": "0"}),
        (
            generate_matched_suite,
            (),
            {"families": ("binomial_coefficient", "binomial_coefficient")},
        ),
    ],
)
def test_family_generator_validation(fn, args, kwargs):
    with pytest.raises(ValueError):
        fn(*args, **kwargs)


def test_matched_report_aggregates_tokens_calls_and_outcome_matrix():
    c1 = CaseResult(
        "c1",
        "binomial_coefficient",
        "python_tool",
        "correct",
        "",
        "Final answer: 10",
        1.5,
        generated_tokens=20,
        injected_tokens=8,
        calls=(CallRecord("ok", 0.25, 8),),
    )
    c2 = CaseResult(
        "c2",
        "harmonic_partial_sum",
        "python_tool",
        "protocol_error",
        "Malformed tool call",
        "",
        0.5,
        generated_tokens=12,
        injected_tokens=0,
        calls=(),
    )
    summary = summarize([c1, c2])
    assert summary["generated_tokens"] == 32
    assert summary["injected_tokens"] == 8
    assert summary["total_tokens"] == 40
    assert summary["tool_calls"] == 1
    assert summary["execution_seconds"] == pytest.approx(0.25)
    assert summary["outcomes"]["correct"] == 1
    assert summary["outcomes"]["protocol_error"] == 1
    assert set(summary["outcomes"]) == set(ALL_OUTCOMES)

    rows = []
    for path in ("no_tool", "python_tool", "current_best"):
        if path == "no_tool":
            good = replace(c1, path=path, calls=(), injected_tokens=0)
        else:
            good = replace(c1, path=path)
        rows.extend([good, replace(c2, path=path)])
    report = matched_report(rows)
    assert report["paired_cases"] == 2
    assert report["by_path"]["no_tool"]["execution_seconds"] == 0
    assert report["by_outcome"]["correct"]["python_tool"] == 1
    assert report["by_outcome"]["protocol_error"]["no_tool"] == 1
    assert (
        report["by_family"]["harmonic_partial_sum"]["current_best"]["tool_calls"] == 0
    )


def test_end_to_end_multi_family_suite_on_tiny_cpu_model(
    tokenizer, hybrid_model, monkeypatch
):
    suite = generate_matched_suite(per_family=1, seed=5)
    seen_system_prompts: dict[str, str] = {}

    def format_expected(task: Task) -> str:
        checker = task.checker
        if isinstance(checker, IntegerChecker):
            return str(checker.expected)
        if isinstance(checker, RationalChecker):
            return f"{checker.expected.numerator}/{checker.expected.denominator}"
        if isinstance(checker, IntegerSequenceChecker):
            return ", ".join(str(x) for x in checker.expected)
        raise AssertionError("Unexpected checker")

    def make_runner(path_name: str) -> EvaluationHarness:
        def factory(ids):
            decoded_prompt = tokenizer.decode(ids, skip_special_tokens=False)
            matching = [t for t in suite if t.prompt in decoded_prompt]
            assert len(matching) == 1
            task = matching[0]
            seen_system_prompts[task.family] = decoded_prompt.split("<|im_end|>")[0]
            expected_str = format_expected(task)
            if path_name == "no_tool":
                reply = f"Final answer: {expected_str}<|im_end|>"
            else:
                reply = (
                    call_text(f"print({expected_str!r})")
                    + f"Final answer: {expected_str}<|im_end|>"
                )
            scripted = iter(tokenizer.encode(reply, add_special_tokens=False))
            session = LiveSession(hybrid_model, ids)
            monkeypatch.setattr(session, "_next_token", lambda: next(scripted))
            return session

        return EvaluationHarness(
            tokenizer,
            factory,
            lambda: None,
            executor=lambda code, timeout: ExecutionResult("ok", "42\n"),
        )

    rows = run_matched(
        suite,
        {
            "no_tool": make_runner("no_tool"),
            "python_tool": make_runner("python_tool"),
            "current_best": make_runner("current_best"),
        },
    )
    report = matched_report(rows)
    assert report["paired_cases"] == len(SYNTHETIC_FAMILIES)
    assert "<numerator>/<denominator>" in seen_system_prompts["harmonic_partial_sum"]
    assert "<n1>, <n2>, ..." in seen_system_prompts["recurrence_prefix"]
    assert "<integer>" in seen_system_prompts["binomial_coefficient"]
    assert report["by_path"]["no_tool"]["tool_calls"] == 0
    assert report["by_path"]["python_tool"]["tool_calls"] == len(SYNTHETIC_FAMILIES)
    assert report["by_path"]["python_tool"]["injected_tokens"] > 0
    assert all(
        report["by_path"][p]["correct"] == len(SYNTHETIC_FAMILIES)
        for p in ("no_tool", "python_tool", "current_best")
    )


def test_matched_report_preserves_opposing_family_comparisons():
    arithmetic = CaseResult(
        "a", "arithmetic", "no_tool", "wrong_answer", "", "", 8, 5, 0, ()
    )
    sequence = CaseResult("b", "sequences", "no_tool", "correct", "", "", 2, 5, 0, ())
    rows = [
        arithmetic,
        replace(arithmetic, path="python_tool", outcome="correct", elapsed_seconds=3),
        replace(arithmetic, path="current_best", elapsed_seconds=5),
        sequence,
        replace(
            sequence, path="python_tool", outcome="wrong_answer", elapsed_seconds=6
        ),
        replace(sequence, path="current_best", elapsed_seconds=1),
    ]
    report = matched_report(rows)
    families = report["paired_deltas_by_family"]
    assert set(families) == {"arithmetic", "sequences"}
    for family, python_accuracy, python_time, best_accuracy, best_time in [
        ("arithmetic", 1, -5, -1, 2),
        ("sequences", -1, 4, 1, -5),
    ]:
        comparisons = families[family]
        assert set(comparisons) == {
            "python_tool_vs_no_tool",
            "current_best_vs_python_tool",
        }
        for name, accuracy, elapsed in [
            ("python_tool_vs_no_tool", python_accuracy, python_time),
            ("current_best_vs_python_tool", best_accuracy, best_time),
        ]:
            delta = comparisons[name]
            assert delta["pairs"] == 1
            assert delta["accuracy_delta"] == accuracy
            assert delta["target_only_correct"] == (accuracy > 0)
            assert delta["baseline_only_correct"] == (accuracy < 0)
            assert delta["both_correct"] == delta["neither_correct"] == 0
            assert delta["elapsed_delta_mean_seconds"] == elapsed
            assert delta["elapsed_delta_p50_seconds"] == elapsed
    aggregate = report["paired_deltas"]
    assert aggregate["python_tool_vs_no_tool"]["accuracy_delta"] == 0
    assert aggregate["python_tool_vs_no_tool"]["elapsed_delta_mean_seconds"] == -0.5
    assert aggregate["current_best_vs_python_tool"]["accuracy_delta"] == 0
    assert (
        aggregate["current_best_vs_python_tool"]["elapsed_delta_mean_seconds"] == -1.5
    )
    assert report["by_path"]["python_tool"]["seconds_per_correct"] == 9


def test_summarize_quantiles_wilson_ci_and_paired_deltas():
    rows: list[CaseResult] = []
    # 4 paired cases:
    # - c1: both correct (no_tool 4.0s, python_tool 1.0s)
    # - c2: python_tool only correct (no_tool 5.0s, python_tool 2.0s)
    # - c3: python_tool only correct (no_tool 6.0s, python_tool 3.0s)
    # - c4: neither correct (no_tool 10.0s, python_tool 4.0s)
    specs = [
        ("c1", "correct", 4.0, "correct", 1.0),
        ("c2", "wrong_answer", 5.0, "correct", 2.0),
        ("c3", "wrong_answer", 6.0, "correct", 3.0),
        ("c4", "timeout", 10.0, "wrong_answer", 4.0),
    ]
    for cid, nt_out, nt_t, py_out, py_t in specs:
        rows.append(
            CaseResult(cid, "arithmetic", "no_tool", nt_out, "", "", nt_t, 5, 0, ())
        )
        rows.append(
            CaseResult(
                cid,
                "arithmetic",
                "python_tool",
                py_out,
                "",
                "",
                py_t,
                5,
                2,
                (CallRecord("ok", py_t * 0.5, 2),),
            )
        )
        rows.append(
            CaseResult(
                cid,
                "arithmetic",
                "current_best",
                py_out,
                "",
                "",
                py_t * 0.5,
                5,
                2,
                (CallRecord("ok", py_t * 0.25, 2),),
            )
        )

    report = matched_report(rows)
    py_sum = report["by_path"]["python_tool"]
    assert py_sum["accuracy"] == pytest.approx(0.75)
    lo, hi = py_sum["accuracy_ci_95"]
    assert 0.0 < lo < 0.75 < hi < 1.0
    assert py_sum["elapsed_p50_seconds"] == pytest.approx(2.5)
    assert py_sum["elapsed_p95_seconds"] == pytest.approx(3.85)
    assert py_sum["execution_p50_seconds"] == pytest.approx(1.25)
    spc_lo, spc_hi = py_sum["seconds_per_correct_ci_95"]
    assert spc_lo <= py_sum["seconds_per_correct"] <= spc_hi

    nt_sum = report["by_path"]["no_tool"]
    assert nt_sum["execution_p50_seconds"] is None
    assert nt_sum["execution_p95_seconds"] is None

    delta = report["paired_deltas"]["python_tool_vs_no_tool"]
    assert delta["pairs"] == 4
    assert delta["both_correct"] == 1
    assert delta["target_only_correct"] == 2
    assert delta["baseline_only_correct"] == 0
    assert delta["neither_correct"] == 1
    assert delta["accuracy_delta"] == pytest.approx(0.5)
    assert delta["elapsed_delta_mean_seconds"] == pytest.approx(-3.75)
    assert delta["elapsed_delta_p50_seconds"] == pytest.approx(-3.0)


def test_compiler_prompt_mode_guides_tool_paths_and_validates_mode(
    tokenizer, hybrid_model, monkeypatch
):
    task = Task("prompt-mode", "unit", "Compute 6 * 7.", IntegerChecker(42))
    seen_prompts: dict[str, str] = {}

    def run_path(path: str, allowed_languages: tuple[str, ...] = ("python",)) -> None:
        scripted = iter(
            tokenizer.encode("Final answer: 42<|im_end|>", add_special_tokens=False)
        )
        monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(scripted))

        def factory(ids):
            seen_prompts[f"{path}:{','.join(allowed_languages)}"] = tokenizer.decode(
                ids, skip_special_tokens=False
            )
            return LiveSession(hybrid_model, ids)

        runner = EvaluationHarness(
            tokenizer,
            factory,
            lambda: None,
            allowed_languages=allowed_languages,  # type: ignore[arg-type]
            language_executor=(
                (lambda lang, code, timeout: ExecutionResult("ok", "42\n"))
                if len(allowed_languages) > 1
                else None
            ),
            prompt_mode="compiler",
        )
        res = runner.run(task, path)  # type: ignore[arg-type]
        assert res.outcome == "correct"

    run_path("no_tool")
    run_path("python_tool")
    run_path("current_best", ("c",))
    run_path("current_best", ("python", "c"))
    run_path("current_best", ("dsl",))
    run_path("current_best", ("python", "dsl"))

    assert "Solve the task concisely." in seen_prompts["no_tool:python"]
    assert "calling the run tool" not in seen_prompts["no_tool:python"]
    assert "short python program" in seen_prompts["python_tool:python"]
    assert "fractions.Fraction" in seen_prompts["python_tool:python"]
    assert "short c program" in seen_prompts["current_best:c"]
    assert "do not use __int128" in seen_prompts["current_best:c"]
    assert "keep helpers like gcd separate" in seen_prompts["current_best:c"]
    assert "one of (python, c)" in seen_prompts["current_best:python,c"]
    assert "fractions.Fraction" in seen_prompts["current_best:python,c"]
    assert "do not use __int128" in seen_prompts["current_best:python,c"]
    assert "For dsl," not in seen_prompts["current_best:python,c"]

    dsl_only = seen_prompts["current_best:dsl"]
    assert "top-level dsl script" in dsl_only
    assert "print(result)" in dsl_only
    assert "print(a, b)" in dsl_only
    assert "print(xs)" in dsl_only
    assert "a, b = b, a % b" in dsl_only
    assert "1D integer lists" in dsl_only
    assert "no def helpers, imports, floats, tuple values, dicts, or strings" in dsl_only
    assert "If the task asks for a result modulo M, apply % M" in dsl_only
    assert "def solve():" not in dsl_only
    assert (
        "powmod(a, e, m)" in dsl_only
        and "mulmod(a, b, m)" in dsl_only
        and "modinv(a, m)" in dsl_only
        and "fibmod(n, m)" in dsl_only
    )

    py_dsl = seen_prompts["current_best:python,dsl"]
    assert "one of (python, dsl)" in py_dsl
    assert "For dsl, write a top-level script" in py_dsl
    assert "print(a, b)" in py_dsl
    assert "print(xs)" in py_dsl
    assert "a, b = b, a % b" in py_dsl
    assert "1D integer lists" in py_dsl
    assert "no def helpers, imports, floats, tuple values, dicts, or strings" in py_dsl
    assert "if the task asks for a result modulo M, apply % M" in py_dsl
    assert "def solve():" not in py_dsl
    assert (
        "powmod(a, e, m)" in py_dsl
        and "mulmod(a, b, m)" in py_dsl
        and "modinv(a, m)" in py_dsl
        and "fibmod(n, m)" in py_dsl
    )

    with pytest.raises(ValueError, match="Unsupported prompt_mode"):
        EvaluationHarness(
            tokenizer,
            lambda ids: pytest.fail("Must not prefill"),
            lambda: None,
            prompt_mode="bogus",  # type: ignore[arg-type]
        )


def _lang_call_text(language: str, code: str) -> str:
    return (
        "<tool_call>\n<function=run>\n"
        f"<parameter=language>\n{language}\n</parameter>\n"
        f"<parameter=code>\n{code}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


def test_duplicate_loop_telemetry_is_non_invasive_by_default(
    tokenizer, hybrid_model, monkeypatch
):
    task = Task("dup-default", "unit", "Compute 6*7.", IntegerChecker(42))
    script = (
        call_text("print(1/0)")
        + call_text("\nprint(1/0)   \n")
        + call_text("print(2/0)")
        + call_text("print(42)")
        + call_text("print(42)  ")
        + "Final answer: 42<|im_end|>"
    )
    seen_responses: list[str] = []
    transcripts: list[dict[str, object]] = []

    orig_inject = LiveSession.inject

    def spy_inject(self, response_ids):
        seen_responses.append(tokenizer.decode(response_ids, skip_special_tokens=False))
        return orig_inject(self, response_ids)

    monkeypatch.setattr(LiveSession, "inject", spy_inject)

    def fake_exec(code: str, timeout: float = 20) -> ExecutionResult:
        if "/0" in code:
            return ExecutionResult("runtime_error", "", "ZeroDivisionError: division by zero\n", 1)
        return ExecutionResult("ok", "42\n", "", 0)

    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        script,
        budgets=replace(Budgets(), calls=6),
        executor=fake_exec,
        transcript_sink=transcripts.append,
    )
    res = runner.run(task, "python_tool")
    assert res.outcome == "correct"
    assert len(res.calls) == 5
    # Call 1: first failing call
    assert (
        res.calls[0].duplicate_call,
        res.calls[0].duplicate_failure,
        res.calls[0].loop_breaker_triggered,
    ) == (False, False, False)
    # Call 2: whitespace-normalized duplicate code AND identical failure signature
    assert (
        res.calls[1].duplicate_call,
        res.calls[1].duplicate_failure,
        res.calls[1].loop_breaker_triggered,
    ) == (True, True, False)
    # Call 3: different code, identical failure signature
    assert (
        res.calls[2].duplicate_call,
        res.calls[2].duplicate_failure,
        res.calls[2].loop_breaker_triggered,
    ) == (False, True, False)
    # Call 4: new ok call
    assert (
        res.calls[3].duplicate_call,
        res.calls[3].duplicate_failure,
        res.calls[3].loop_breaker_triggered,
    ) == (False, False, False)
    # Call 5: duplicate ok call (not a failure)
    assert (
        res.calls[4].duplicate_call,
        res.calls[4].duplicate_failure,
        res.calls[4].loop_breaker_triggered,
    ) == (True, False, False)

    # Default loop_breaker=False must never alter injected tool responses.
    assert len(seen_responses) == 5
    assert all("Loop warning:" not in text for text in seen_responses)
    assert seen_responses[0] == seen_responses[1] == seen_responses[2]
    assert seen_responses[3] == seen_responses[4]

    # Transcript mirrors per-call loop flags.
    assert len(transcripts) == 1
    t_calls = transcripts[0]["calls"]
    assert isinstance(t_calls, list) and len(t_calls) == 5
    assert [c["duplicate_call"] for c in t_calls] == [False, True, False, False, True]
    assert [c["duplicate_failure"] for c in t_calls] == [
        False,
        True,
        True,
        False,
        False,
    ]
    assert [c["loop_breaker_triggered"] for c in t_calls] == [False] * 5


def test_opt_in_loop_breaker_injects_hint_and_respects_language_and_budget(
    tokenizer, hybrid_model, monkeypatch
):
    task = Task("dup-breaker", "unit", "Compute 6*7.", IntegerChecker(42))
    script = (
        _lang_call_text("python", "while True: pass")
        + _lang_call_text("c", "while True: pass")
        + _lang_call_text("python", "while True: pass")
        + _lang_call_text("python", "for _ in range(10**9): pass")
        + "Final answer: 42<|im_end|>"
    )
    seen_responses: list[str] = []
    transcripts: list[dict[str, object]] = []
    orig_inject = LiveSession.inject

    def spy_inject(self, response_ids):
        seen_responses.append(tokenizer.decode(response_ids, skip_special_tokens=False))
        return orig_inject(self, response_ids)

    monkeypatch.setattr(LiveSession, "inject", spy_inject)

    def fake_lang_exec(lang: str, code: str, timeout: float) -> ExecutionResult:
        if lang == "c":
            return ExecutionResult("compile_error", "", "syntax error", 1)
        return ExecutionResult("timeout", "", "Wall-clock deadline exceeded", 124)

    runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        script,
        budgets=replace(Budgets(), calls=5),
        allowed_languages=("python", "c"),
        language_executor=fake_lang_exec,
        transcript_sink=transcripts.append,
        loop_breaker=True,
    )
    res = runner.run(task, "current_best")
    assert res.outcome == "correct"
    assert len(res.calls) == 4
    # Call 1 (python timeout): first occurrence -> no loop warning, protocol timeout hint only
    assert res.calls[0].loop_breaker_triggered is False
    assert "Loop warning:" not in seen_responses[0]
    assert "retry with language='c'" in seen_responses[0]
    # Call 2 (c compile_error): different language -> NOT duplicate of python call
    assert (
        res.calls[1].duplicate_call,
        res.calls[1].duplicate_failure,
        res.calls[1].loop_breaker_triggered,
    ) == (False, False, False)
    assert "Loop warning:" not in seen_responses[1]
    # Call 3 (same python code + same timeout): duplicate_call & duplicate_failure -> loop hint
    assert (
        res.calls[2].duplicate_call,
        res.calls[2].duplicate_failure,
        res.calls[2].loop_breaker_triggered,
    ) == (True, True, True)
    assert "Loop warning: duplicate failing python tool call (timeout)" in seen_responses[2]
    assert "switch language to one of (c)" in seen_responses[2]
    assert "retry with language='c'" in seen_responses[2]
    # Call 4 (different python code + same timeout stderr): duplicate_failure -> loop hint
    assert (
        res.calls[3].duplicate_call,
        res.calls[3].duplicate_failure,
        res.calls[3].loop_breaker_triggered,
    ) == (False, True, True)
    assert "Loop warning: repeated identical python failure (timeout)" in seen_responses[3]
    assert transcripts[0]["calls"][2]["loop_breaker_triggered"] is True  # type: ignore[index]
    assert transcripts[0]["calls"][3]["loop_breaker_triggered"] is True  # type: ignore[index]

    # When context budget rejects the loop-breaker response, loop_breaker_triggered stays False.
    tight_script = call_text("print(1/0)") + call_text("print(1/0)") + "Final answer: 42<|im_end|>"
    prompt_len = len(
        tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": _build_system_prompt(
                        task, "python_tool", "neutral", ("python",)
                    ),
                },
                {"role": "user", "content": task.prompt},
            ],
            tools=[RUN_TOOL],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    first_call_ids = tokenizer.encode(call_text("print(1/0)"), add_special_tokens=False)
    # Give room for call 1 + response 1 + call 2, but not response 2 with the loop warning.
    first_resp_ids = QwenToolProtocol(tokenizer, 4096, 2048).response_ids(
        ToolCall("print(1/0)", "python"),
        ExecutionResult("runtime_error", "", "boom", 1),
    )
    tight_ctx = prompt_len + len(first_call_ids) + len(first_resp_ids) + len(first_call_ids) + 5
    tight_runner = harness_for(
        tokenizer,
        hybrid_model,
        monkeypatch,
        tight_script,
        budgets=replace(Budgets(), context_tokens=tight_ctx, calls=3),
        executor=lambda code, timeout: ExecutionResult("runtime_error", "", "boom", 1),
        loop_breaker=True,
    )
    tight_res = tight_runner.run(task, "python_tool")
    assert tight_res.outcome == "budget_exhausted"
    assert len(tight_res.calls) == 2
    assert tight_res.calls[1].duplicate_call is True
    assert tight_res.calls[1].duplicate_failure is True
    assert tight_res.calls[1].loop_breaker_triggered is False

    with pytest.raises(ValueError, match="loop_breaker must be a boolean"):
        EvaluationHarness(
            tokenizer,
            lambda ids: pytest.fail("Must not prefill"),
            lambda: None,
            loop_breaker=1,  # type: ignore[arg-type]
        )


def test_summarize_aggregates_duplicate_loop_telemetry_without_imputing_legacy():
    legacy = CaseResult(
        "c-legacy",
        "arithmetic",
        "python_tool",
        "correct",
        "",
        "Final answer: 1",
        1.0,
        5,
        2,
        (CallRecord("ok", 0.1, 2, 0.05, language="python"),),
    )
    looped = CaseResult(
        "c-looped",
        "arithmetic",
        "python_tool",
        "wrong_answer",
        "mismatch",
        "Final answer: 0",
        2.0,
        10,
        6,
        (
            CallRecord(
                "runtime_error",
                0.2,
                2,
                0.05,
                language="python",
                duplicate_call=False,
                duplicate_failure=False,
                loop_breaker_triggered=False,
            ),
            CallRecord(
                "runtime_error",
                0.2,
                4,
                0.06,
                language="python",
                duplicate_call=True,
                duplicate_failure=True,
                loop_breaker_triggered=True,
            ),
        ),
    )
    summary = summarize([looped, legacy])
    assert summary["tool_calls"] == 3
    assert summary["duplicate_call_samples"] == 2
    assert summary["duplicate_calls"] == 1
    assert summary["duplicate_failure_samples"] == 2
    assert summary["duplicate_failures"] == 1
    assert summary["cases_with_duplicate_loops"] == 1
    assert summary["loop_breaker_triggers"] == 1


