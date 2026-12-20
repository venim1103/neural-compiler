"""Offline tests for stochastic sampling, logprob capture, and masked trajectory collection."""

from __future__ import annotations

import io
import math

import pytest
import torch

from neural_compiler.bridge import ExecutionResult, LiveSession, SamplingConfig
from neural_compiler.eval import (
    Budgets,
    CallRecord,
    CaseResult,
    IntegerChecker,
    RewardConfig,
    Task,
    TrajectoryRecord,
    collect_trajectories,
    compute_execution_reward,
    dump_trajectories,
    filter_sft_trajectories,
    load_trajectories,
)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"temperature": True}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.1}, "top_p"),
        ({"top_p": False}, "top_p"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": True}, "top_k"),
        ({"seed": True}, "seed"),
    ],
)
def test_sampling_config_rejects_invalid_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SamplingConfig(**kwargs)


def test_seeded_stochastic_sampling_is_deterministic_and_captures_exact_logprobs(
    tokenizer, hybrid_model
):
    prompt = tokenizer.encode("Hello", add_special_tokens=False)
    cfg = SamplingConfig(temperature=0.8, top_p=0.9, top_k=16, seed=1234)

    session_a = LiveSession(hybrid_model, prompt, sampling=cfg, record_logprobs=True)
    res_a = session_a.decode_until(6)

    session_b = LiveSession(hybrid_model, prompt, sampling=cfg, record_logprobs=True)
    res_b = session_b.decode_until(6)

    assert res_a == res_b
    assert session_a.tokens == session_b.tokens
    assert session_a.loss_mask == (0,) * len(prompt) + (1,) * len(res_a.token_ids)
    assert session_a.token_logprobs[: len(prompt)] == (None,) * len(prompt)

    # Verify first generated token's logprob against direct log_softmax on prompt logits.
    with torch.no_grad():
        ref = hybrid_model(
            input_ids=torch.tensor([prompt], dtype=torch.long),
            use_cache=False,
            logits_to_keep=1,
        )
        expected_lp = float(
            torch.log_softmax(ref.logits[0, -1].float(), dim=-1)[res_a.token_ids[0]].item()
        )
    recorded_lp = session_a.token_logprobs[len(prompt)]
    assert recorded_lp is not None
    assert math.isclose(recorded_lp, expected_lp, rel_tol=1e-5, abs_tol=1e-6)


def test_collect_trajectories_masks_prompt_and_tool_responses_across_multi_call(
    tokenizer, hybrid_model, monkeypatch
):
    call_1 = (
        "<tool_call>\n<function=run>\n<parameter=code>\n"
        "raise ValueError('oops')\n</parameter>\n</function>\n</tool_call>"
    )
    call_2 = (
        "<tool_call>\n<function=run>\n<parameter=code>\n"
        "print(6 * 7)\n</parameter>\n</function>\n</tool_call>"
    )
    script = call_1 + call_2 + "Final answer: 42<|im_end|>"
    stream = iter(tokenizer.encode(script, add_special_tokens=False))
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(stream))

    call_count = 0

    def fake_exec(code: str, timeout: float = 20) -> ExecutionResult:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ExecutionResult("runtime_error", "", "ValueError: oops", 1)
        return ExecutionResult("ok", "42\n", "", 0)

    task = Task("traj-1", "unit", "Compute 6 * 7.", IntegerChecker(42))
    budgets = Budgets(
        generated_tokens=256,
        turn_tokens=256,
        calls=3,
        wall_seconds=30.0,
        execution_seconds=5.0,
    )
    reward_cfg = RewardConfig(
        correct_reward=1.0,
        valid_format_bonus=0.1,
        tool_error_penalty=0.05,
        length_penalty_per_token=0.0,
    )
    records = collect_trajectories(
        [task],
        tokenizer,
        hybrid_model,
        path="python_tool",
        num_rollouts=1,
        sampling=SamplingConfig(temperature=0.7, top_p=0.95, seed=42),
        budgets=budgets,
        executor=fake_exec,
        record_logprobs=True,
        reward_config=reward_cfg,
    )
    assert len(records) == 1
    rec = records[0]
    assert rec.outcome == "correct"
    assert len(rec.calls) == 2
    assert [c.status for c in rec.calls] == ["runtime_error", "ok"]
    # 1.0 (correct) + 0.1 (valid format) - 0.05 (1 failed call) = 1.05
    assert math.isclose(rec.reward, 1.05, rel_tol=1e-9, abs_tol=1e-9)

    # Verify exact mask alignment: prompt=0, model turns=1, injected tool_response=0.
    assert rec.prompt_tokens > 0
    assert rec.injected_tokens == sum(c.response_tokens for c in rec.calls)
    assert rec.injected_tokens > 0
    assert len(rec.token_ids) == (
        rec.prompt_tokens + rec.generated_tokens + rec.injected_tokens
    )
    assert sum(rec.loss_mask) == rec.generated_tokens
    assert all(bit == 0 for bit in rec.loss_mask[: rec.prompt_tokens])
    for bit, lp in zip(rec.loss_mask, rec.token_logprobs):
        if bit == 1:
            assert lp is not None and math.isfinite(lp) and lp <= 0.0
        else:
            assert lp is None

    # Strict JSONL round-trip preserves all fields identically.
    buf = io.StringIO()
    dump_trajectories(records, buf)
    buf.seek(0)
    reloaded = load_trajectories(buf)
    assert reloaded == records


def test_reward_scoring_and_sft_filtering():
    ok_case = CaseResult(
        "t1",
        "unit",
        "python_tool",
        "correct",
        "",
        "Final answer: 42",
        1.0,
        20,
        10,
        (CallRecord("ok", 0.05, 10, 0.02),),
        prompt_tokens=15,
    )
    wrong_case = CaseResult(
        "t2",
        "unit",
        "python_tool",
        "wrong_answer",
        "mismatch",
        "Final answer: 0",
        1.0,
        20,
        0,
        (),
        prompt_tokens=15,
    )
    proto_case = CaseResult(
        "t3",
        "unit",
        "python_tool",
        "protocol_error",
        "bad tag",
        "",
        1.0,
        10,
        0,
        (),
        prompt_tokens=15,
    )
    cfg = RewardConfig(
        correct_reward=1.0,
        valid_format_bonus=0.1,
        tool_error_penalty=0.05,
        protocol_error_penalty=0.25,
        length_penalty_per_token=0.001,
    )
    assert math.isclose(compute_execution_reward(ok_case, cfg), 1.08)
    assert math.isclose(compute_execution_reward(wrong_case, cfg), 0.08)
    assert math.isclose(compute_execution_reward(proto_case, cfg), -0.26)

    slow_case = CaseResult(
        "t1-slow",
        "unit",
        "python_tool",
        "correct",
        "",
        "Final answer: 42",
        4.0,
        20,
        10,
        (
            CallRecord("ok", 1.5, 5, 0.02),
            CallRecord("ok", 2.0, 5, 0.02),
        ),
        prompt_tokens=15,
    )
    exec_cfg = RewardConfig(
        correct_reward=1.0,
        valid_format_bonus=0.1,
        length_penalty_per_token=0.001,
        execution_penalty_per_second=0.05,
    )
    # 1.0 + 0.1 - 0.001*20 - 0.05*(1.5 + 2.0) = 0.905
    assert math.isclose(compute_execution_reward(slow_case, exec_cfg), 0.905)
    with pytest.raises(ValueError, match="execution_penalty_per_second"):
        RewardConfig(execution_penalty_per_second=-0.01)
    with pytest.raises(ValueError, match="execution_penalty_per_second"):
        RewardConfig(execution_penalty_per_second=float("nan"))

    rec_ok = TrajectoryRecord(
        case_id="t1",
        family="unit",
        path="python_tool",
        rollout_index=0,
        outcome="correct",
        reward=1.0,
        token_ids=(1, 2, 3, 4),
        loss_mask=(0, 1, 0, 1),
        token_logprobs=(None, -0.5, None, -0.2),
        prompt_tokens=1,
        generated_tokens=2,
        injected_tokens=1,
        calls=(CallRecord("ok", 0.05, 1, 0.01),),
        answer="Final answer: 42",
        diagnostic="",
        elapsed_seconds=0.5,
    )
    rec_no_call = TrajectoryRecord(
        case_id="t2",
        family="unit",
        path="python_tool",
        rollout_index=0,
        outcome="correct",
        reward=1.0,
        token_ids=(1, 2),
        loss_mask=(0, 1),
        token_logprobs=(None, -0.3),
        prompt_tokens=1,
        generated_tokens=1,
        injected_tokens=0,
        calls=(),
        answer="Final answer: 42",
        diagnostic="",
        elapsed_seconds=0.2,
    )
    rec_wrong = TrajectoryRecord(
        case_id="t3",
        family="unit",
        path="python_tool",
        rollout_index=0,
        outcome="wrong_answer",
        reward=0.0,
        token_ids=(1, 2),
        loss_mask=(0, 1),
        token_logprobs=(None, -0.3),
        prompt_tokens=1,
        generated_tokens=1,
        injected_tokens=0,
        calls=(),
        answer="Final answer: 0",
        diagnostic="mismatch",
        elapsed_seconds=0.2,
    )
    assert filter_sft_trajectories((rec_ok, rec_no_call, rec_wrong)) == (
        rec_ok,
        rec_no_call,
    )
    assert filter_sft_trajectories(
        (rec_ok, rec_no_call, rec_wrong), require_tool_call=True
    ) == (rec_ok,)
    assert filter_sft_trajectories(
        (rec_ok, rec_no_call, rec_wrong), max_calls=0
    ) == (rec_no_call,)


def test_trajectory_jsonl_rejects_corrupt_records():
    with pytest.raises(ValueError, match="Unsupported trajectory schema_version"):
        load_trajectories(io.StringIO('{"schema_version":2}\n'))
    with pytest.raises(ValueError, match="Nonfinite JSON number"):
        load_trajectories(io.StringIO('{"schema_version":1,"reward":NaN}\n'))
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        load_trajectories(
            io.StringIO('{"schema_version":1,"schema_version":1}\n')
        )
    with pytest.raises(ValueError, match="Masked position"):
        TrajectoryRecord(
            case_id="bad",
            family="unit",
            path="python_tool",
            rollout_index=0,
            outcome="correct",
            reward=1.0,
            token_ids=(1, 2),
            loss_mask=(0, 1),
            token_logprobs=(-0.1, -0.2),
            prompt_tokens=1,
            generated_tokens=1,
            injected_tokens=0,
            calls=(),
            answer="42",
            diagnostic="",
            elapsed_seconds=0.1,
        )


def test_live_session_record_logprobs_handles_masked_raw_neg_inf(
    tokenizer, hybrid_model
):
    prompt = tokenizer.encode("Hello", add_special_tokens=False)

    # 1. If raw logits have -inf at token 0 and a custom logit_processor unmasks
    # token 0 as the sole valid option, decode_until records the finite processed
    # logprob (0.0) rather than poisoning _token_logprobs with -inf.
    def unmask_zero(_tokens, logits):
        out = torch.full_like(logits, float("-inf"))
        out[:, 0] = 0.0
        return out

    session = LiveSession(
        hybrid_model,
        prompt,
        record_logprobs=True,
        logit_processor=unmask_zero,
    )
    session.logits = session.logits.clone()
    session.logits[:, 0] = float("-inf")
    res = session.decode_until(1)
    assert res.token_ids == (0,)
    lp = session.token_logprobs[-1]
    assert lp is not None and math.isfinite(lp) and math.isclose(lp, 0.0, abs_tol=1e-6)

    # 2. If a custom sampler selects a -inf raw logit with no finite fallback,
    # decode_until fails explicitly before mutating session state.
    bad_session = LiveSession(hybrid_model, prompt, record_logprobs=True)
    bad_session.logits = bad_session.logits.clone()
    bad_session.logits[:, 0] = float("-inf")
    bad_session._sampler_override = lambda _s: 0
    before_tokens = bad_session.tokens
    with pytest.raises(RuntimeError, match="must be finite"):
        bad_session.decode_until(1)
    assert bad_session.tokens == before_tokens
    assert len(bad_session.loss_mask) == len(before_tokens)
    assert len(bad_session.token_logprobs) == len(before_tokens)


def test_correctness_gated_efficiency_reward_preserves_ordering_and_prevents_abstention():
    cfg = RewardConfig(
        correct_reward=1.0,
        tool_error_penalty=0.05,
        length_penalty_per_token=0.005,
        execution_penalty_per_second=0.1,
        gate_efficiency_on_correct=True,
    )
    fast_correct = CaseResult(
        "c1",
        "unit",
        "current_best",
        "correct",
        "",
        "Final answer: 42",
        0.5,
        20,
        5,
        (CallRecord("ok", 0.05, 5, 0.01, language="dsl"),),
        prompt_tokens=10,
    )
    slow_correct = CaseResult(
        "c1",
        "unit",
        "current_best",
        "correct",
        "",
        "Final answer: 42",
        10.0,
        500,
        10,
        (CallRecord("ok", 9.0, 10, 0.01, language="python"),),
        prompt_tokens=10,
    )
    long_wrong = CaseResult(
        "c1",
        "unit",
        "current_best",
        "wrong_answer",
        "mismatch",
        "Final answer: 0",
        10.0,
        500,
        10,
        (CallRecord("ok", 9.0, 10, 0.01, language="python"),),
        prompt_tokens=10,
    )
    short_wrong = CaseResult(
        "c1",
        "unit",
        "current_best",
        "wrong_answer",
        "mismatch",
        "Final answer: 0",
        0.1,
        5,
        0,
        (),
        prompt_tokens=10,
    )

    r_fast = compute_execution_reward(fast_correct, cfg)
    r_slow = compute_execution_reward(slow_correct, cfg)
    r_long_wrong = compute_execution_reward(long_wrong, cfg)
    r_short_wrong = compute_execution_reward(short_wrong, cfg)

    # Fast correct beats slow correct (1.0 - 0.105 = 0.895 vs capped 1.0 - 0.5 = 0.5).
    assert math.isclose(r_fast, 0.895)
    assert math.isclose(r_slow, 0.5)
    # Efficiency penalties are gated off for wrong rollouts, preventing short-abstention hacking.
    assert r_long_wrong == 0.0
    assert r_short_wrong == 0.0
    assert r_fast > r_slow > r_short_wrong

    with pytest.raises(ValueError, match="gate_efficiency_on_correct"):
        RewardConfig(gate_efficiency_on_correct="yes")  # type: ignore[arg-type]


def test_filter_sft_top_k_per_case_and_router_prompt_mode():
    from neural_compiler.eval import summarize_trajectory_languages
    from neural_compiler.eval.harness import ALL_PROMPT_MODES, _build_system_prompt

    def _traj(
        case_id: str,
        rollout_index: int,
        reward: float,
        gen_tokens: int,
        elapsed: float,
        lang: str | None,
        outcome: str = "correct",
    ) -> TrajectoryRecord:
        calls = (
            ()
            if lang is None
            else (CallRecord("ok", 0.05, 4, 0.01, language=lang),)  # type: ignore[arg-type]
        )
        return TrajectoryRecord(
            case_id=case_id,
            family="prime_sum_sieve",
            path="current_best",
            rollout_index=rollout_index,
            outcome=outcome,  # type: ignore[arg-type]
            reward=reward,
            token_ids=tuple(range(1, 3 + gen_tokens)),
            loss_mask=(0, 0) + (1,) * gen_tokens,
            token_logprobs=(None, None) + (-0.1,) * gen_tokens,
            prompt_tokens=2,
            generated_tokens=gen_tokens,
            injected_tokens=0,
            calls=calls,
            answer="Final answer: 17",
            diagnostic="",
            elapsed_seconds=elapsed,
        )

    records = (
        _traj("t1", 0, 0.72, 120, 4.0, "python"),
        _traj("t1", 1, 0.91, 90, 0.5, "c"),
        _traj("t1", 2, 0.0, 40, 0.3, "dsl", outcome="wrong_answer"),
        # Tie on reward for t2: fewer generated_tokens wins (dsl over python).
        _traj("t2", 0, 0.95, 80, 1.0, "python"),
        _traj("t2", 1, 0.95, 35, 1.2, "dsl"),
        _traj("t3", 0, 0.85, 50, 1.0, None),
    )
    assert summarize_trajectory_languages(records) == {
        "python": 2,
        "c": 1,
        "dsl": 2,
    }
    top1 = filter_sft_trajectories(records, top_k_per_case=1)
    assert [(r.case_id, r.rollout_index) for r in top1] == [
        ("t1", 1),
        ("t2", 1),
        ("t3", 0),
    ]
    assert summarize_trajectory_languages(top1) == {"c": 1, "dsl": 1}

    with pytest.raises(ValueError, match="top_k_per_case"):
        filter_sft_trajectories(records, top_k_per_case=0)
    with pytest.raises(ValueError, match="top_k_per_case"):
        filter_sft_trajectories(records, top_k_per_case=True)  # type: ignore[arg-type]

    assert ALL_PROMPT_MODES == ("neutral", "compiler", "router", "router_plan")
    sample_task = Task("p0", "prime_sum_sieve", "Sum primes <= 10.", IntegerChecker(17))
    router_prompt = _build_system_prompt(
        sample_task,
        "current_best",
        prompt_mode="router",
        allowed_languages=("python", "c", "dsl"),
    )
    router_plan_prompt = _build_system_prompt(
        sample_task,
        "current_best",
        prompt_mode="router_plan",
        allowed_languages=("python", "c", "dsl"),
    )
    compiler_prompt = _build_system_prompt(
        sample_task,
        "current_best",
        prompt_mode="compiler",
        allowed_languages=("python", "c", "dsl"),
    )
    assert "Tier guide:" in router_prompt
    assert "dsl:" in router_prompt and "c:" in router_prompt and "python:" in router_prompt
    assert ">= 10^5 steps" in router_prompt
    assert "timeout retries" in router_prompt
    assert len(router_prompt) < len(compiler_prompt) * 0.65
    assert "Plan: scale=<N>, work=<O(...)>, fits_i64=<yes|no>" in router_plan_prompt
    assert "without naming a language" in router_plan_prompt
    assert "Tier guide:" in router_plan_prompt
    # Single-tier and no_tool router/router_plan prompts delegate cleanly to compiler mode.
    for mode in ("router", "router_plan"):
        assert _build_system_prompt(
            sample_task, "current_best", prompt_mode=mode, allowed_languages=("dsl",)
        ) == _build_system_prompt(
            sample_task, "current_best", prompt_mode="compiler", allowed_languages=("dsl",)
        )
        assert _build_system_prompt(
            sample_task, "no_tool", prompt_mode=mode, allowed_languages=("python",)
        ) == _build_system_prompt(
            sample_task, "no_tool", prompt_mode="compiler", allowed_languages=("python",)
        )


def test_execution_grace_seconds_and_timeout_recovery_masking(
    tokenizer, hybrid_model, monkeypatch
):
    from neural_compiler.eval import (
        filter_timeout_recovery_trajectories,
        mask_failed_first_turn,
    )
    from neural_compiler.train import build_routing_token_weights

    # 1. execution_grace_seconds eliminates cold-start exec skew while penalizing slow compute.
    grace_cfg = RewardConfig(
        length_penalty_per_token=0.0,
        execution_penalty_per_second=0.25,
        execution_grace_seconds=0.25,
        gate_efficiency_on_correct=True,
    )
    fast_c = CaseResult(
        case_id="c1",
        family="binomial_coefficient",
        path="current_best",
        outcome="correct",
        elapsed_seconds=0.3,
        prompt_tokens=10,
        generated_tokens=90,
        injected_tokens=4,
        calls=(CallRecord("ok", 0.008, 4, 0.008, language="c"),),
        answer="Final answer: 10",
        diagnostic="",
    )
    fast_dsl = CaseResult(
        case_id="c1",
        family="binomial_coefficient",
        path="current_best",
        outcome="correct",
        elapsed_seconds=0.3,
        prompt_tokens=10,
        generated_tokens=45,
        injected_tokens=4,
        calls=(CallRecord("ok", 0.148, 4, 0.148, language="dsl"),),
        answer="Final answer: 10",
        diagnostic="",
    )
    slow_py = CaseResult(
        case_id="c2",
        family="divisor_sum_prefix",
        path="current_best",
        outcome="correct",
        elapsed_seconds=2.5,
        prompt_tokens=10,
        generated_tokens=80,
        injected_tokens=4,
        calls=(CallRecord("ok", 2.25, 4, 2.25, language="python"),),
        answer="Final answer: 10",
        diagnostic="",
    )
    assert math.isclose(compute_execution_reward(fast_c, grace_cfg), 1.0)
    assert math.isclose(compute_execution_reward(fast_dsl, grace_cfg), 1.0)
    assert math.isclose(compute_execution_reward(slow_py, grace_cfg), 0.5)

    for bad_grace in (-0.1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="execution_grace_seconds"):
            RewardConfig(execution_grace_seconds=bad_grace)  # type: ignore[arg-type]

    # 2. collect_trajectories first_call_timeout_seconds + filter_timeout_recovery_trajectories.
    script = (
        "<tool_call>\n<function=run>\n<parameter=language>\npython\n</parameter>\n"
        "<parameter=code>\nwhile True: pass\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=run>\n<parameter=language>\nc\n</parameter>\n"
        "<parameter=code>\nint main(){return 0;}\n</parameter>\n</function>\n</tool_call>"
        "Final answer: 42<|im_end|>"
    )
    stream = iter(tokenizer.encode(script, add_special_tokens=False))
    monkeypatch.setattr(LiveSession, "_next_token", lambda _: next(stream))

    observed_timeouts: list[tuple[str, float]] = []

    def fake_lang_exec(lang: str, code: str, timeout: float) -> ExecutionResult:
        observed_timeouts.append((lang, timeout))
        if lang == "python":
            return ExecutionResult("timeout", "", "CPU time limit exceeded", None)
        return ExecutionResult("ok", "42\n", "", 0)

    task = Task("rec-1", "divisor_sum_prefix", "Compute 42.", IntegerChecker(42))
    records = collect_trajectories(
        (task,),
        tokenizer,
        hybrid_model,
        path="current_best",
        num_rollouts=1,
        sampling=SamplingConfig(temperature=0.0, seed=0),
        budgets=Budgets(
            generated_tokens=256,
            turn_tokens=256,
            calls=3,
            wall_seconds=30.0,
            execution_seconds=5.0,
        ),
        allowed_languages=("python", "c", "dsl"),
        language_executor=fake_lang_exec,
        reward_config=grace_cfg,
        prompt_mode="router",
        first_call_timeout_seconds=1.5,
    )
    assert len(records) == 1
    assert observed_timeouts == [("python", 1.5), ("c", 5.0)]
    raw_rec = records[0]
    assert raw_rec.outcome == "correct"
    assert [c.status for c in raw_rec.calls] == ["timeout", "ok"]
    assert [c.language for c in raw_rec.calls] == ["python", "c"]

    filtered = filter_timeout_recovery_trajectories(
        records, recovery_language="c", top_k_per_case=1
    )
    assert len(filtered) == 1
    masked_rec = filtered[0]
    assert masked_rec.prompt_tokens > raw_rec.prompt_tokens
    assert masked_rec.generated_tokens < raw_rec.generated_tokens
    assert (
        masked_rec.prompt_tokens
        + masked_rec.generated_tokens
        + masked_rec.injected_tokens
        == len(masked_rec.token_ids)
    )
    assert sum(masked_rec.loss_mask) == masked_rec.generated_tokens

    # Routing-token weights upweight ONLY Turn 2's `c` token (Turn 1 `python` is masked out).
    weights = build_routing_token_weights(
        masked_rec, tokenizer, routing_token_weight=25.0
    )
    upweighted = [
        tokenizer.decode([tid], skip_special_tokens=False)
        for tid, w in zip(masked_rec.token_ids, weights)
        if w == 25.0
    ]
    assert upweighted == ["c"]

    # Non-matching recovery language or single-turn records are excluded cleanly.
    assert filter_timeout_recovery_trajectories(records, recovery_language="dsl") == ()
    assert mask_failed_first_turn(masked_rec).generated_tokens > 0
    with pytest.raises(ValueError, match="first_call_timeout_seconds"):
        collect_trajectories(
            (task,),
            tokenizer,
            hybrid_model,
            first_call_timeout_seconds=0.0,
        )



