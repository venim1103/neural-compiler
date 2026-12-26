"""Offline tests for masked SFT, GRPO objectives, pure-PyTorch LoRA, and trajectory CLI."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
import torch

from neural_compiler.cli import main
from neural_compiler.eval import (
    CallRecord,
    TrajectoryRecord,
    dump_trajectories,
    export_task_cohort,
    load_local_causal_lm,
    load_trajectories,
)
from neural_compiler.train import (
    GRPOConfig,
    LoRAConfig,
    LoRALinear,
    OnlineGRPOConfig,
    TrainConfig,
    build_routing_token_weights,
    compute_group_advantages,
    count_trainable_parameters,
    grpo_backward,
    grpo_checkpoint_state_path,
    grpo_loss,
    inject_lora,
    load_lora_weights,
    lora_parameters,
    lora_reference_context,
    lora_state_dict,
    masked_sft_backward,
    masked_sft_loss,
    merge_lora,
    run_grpo_training,
    run_online_grpo,
    run_sft_training,
    save_lora_weights,
)


def _make_record(
    *,
    case_id: str,
    rollout_index: int,
    token_ids: tuple[int, ...],
    loss_mask: tuple[int, ...],
    reward: float,
    token_logprobs: tuple[float | None, ...] | None = None,
) -> TrajectoryRecord:
    prompt_tokens = 0
    for bit in loss_mask:
        if bit == 0:
            prompt_tokens += 1
        else:
            break
    generated_tokens = sum(loss_mask)
    injected_tokens = len(token_ids) - prompt_tokens - generated_tokens
    calls = (
        (CallRecord("ok", 0.01, injected_tokens, 0.01),)
        if injected_tokens > 0
        else ()
    )
    if token_logprobs is None:
        token_logprobs = tuple(-0.5 if bit == 1 else None for bit in loss_mask)
    return TrajectoryRecord(
        case_id=case_id,
        family="unit",
        path="python_tool",
        rollout_index=rollout_index,
        outcome="correct" if reward > 0 else "wrong_answer",
        reward=reward,
        token_ids=token_ids,
        loss_mask=loss_mask,
        token_logprobs=token_logprobs,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        injected_tokens=injected_tokens,
        calls=calls,
        answer="Final answer: 42",
        diagnostic="",
        elapsed_seconds=0.1,
    )


def test_masked_sft_loss_ignores_prompt_and_injected_tool_tokens(hybrid_model):
    model = copy.deepcopy(hybrid_model).train()
    # Two trajectories identical everywhere except the injected tool_response token at index 4.
    # Mask: [0, 0, 1, 1, 0, 0, 1] -> positions 2, 3, 6 supervised; 0, 1 (prompt) and 4, 5 (tool) masked.
    # Wait: changing token 4 changes hidden state for token 6, so instead verify exact match
    # against manual NLL on positions [2, 3, 6] AND zero sensitivity to target ID at masked position 4
    # when supervising only positions before 4.
    rec_a = _make_record(
        case_id="c1",
        rollout_index=0,
        token_ids=(5, 6, 7, 8, 9, 10),
        loss_mask=(0, 0, 1, 1, 0, 0),
        reward=1.0,
    )
    rec_b = _make_record(
        case_id="c1",
        rollout_index=0,
        token_ids=(5, 6, 7, 8, 12, 14),
        loss_mask=(0, 0, 1, 1, 0, 0),
        reward=1.0,
    )

    out_a = masked_sft_loss(model, [rec_a])
    out_b = masked_sft_loss(model, [rec_b])
    assert out_a.active_tokens == 2
    assert out_b.active_tokens == 2
    # Causal LM + masked tail tokens 4,5 must have zero effect on loss over tokens 2,3.
    assert math.isclose(out_a.mean_nll, out_b.mean_nll, rel_tol=1e-6, abs_tol=1e-6)

    # Also verify exact gradient equality when only masked trailing tool tokens differ.
    model.zero_grad()
    out_a.loss.backward()
    grads_a = [
        p.grad.detach().clone()
        for p in model.parameters()
        if p.grad is not None
    ]
    model.zero_grad()
    out_b.loss.backward()
    grads_b = [
        p.grad.detach().clone()
        for p in model.parameters()
        if p.grad is not None
    ]
    assert len(grads_a) == len(grads_b) and len(grads_a) > 0
    for ga, gb in zip(grads_a, grads_b):
        assert torch.allclose(ga, gb, atol=1e-6, rtol=1e-5)

    # Verify zero-active-token batch raises explicitly.
    all_masked = _make_record(
        case_id="c2",
        rollout_index=0,
        token_ids=(5, 6, 7),
        loss_mask=(0, 0, 0),
        reward=0.0,
    )
    with pytest.raises(ValueError, match="zero unmasked tokens"):
        masked_sft_loss(model, [all_masked])


def test_grpo_group_advantages_clipping_and_kl(hybrid_model):
    rec_hi = _make_record(
        case_id="g1",
        rollout_index=0,
        token_ids=(5, 6, 7, 8),
        loss_mask=(0, 0, 1, 1),
        reward=1.0,
    )
    rec_lo = _make_record(
        case_id="g1",
        rollout_index=1,
        token_ids=(5, 6, 9, 10),
        loss_mask=(0, 0, 1, 1),
        reward=0.0,
    )
    rec_tie_a = _make_record(
        case_id="g2",
        rollout_index=0,
        token_ids=(5, 6, 7),
        loss_mask=(0, 0, 1),
        reward=0.5,
    )
    rec_tie_b = _make_record(
        case_id="g2",
        rollout_index=1,
        token_ids=(5, 6, 8),
        loss_mask=(0, 0, 1),
        reward=0.5,
    )
    advs = compute_group_advantages([rec_hi, rec_lo, rec_tie_a, rec_tie_b])
    assert advs[0] > 0.99 and advs[1] < -0.99
    assert math.isclose(advs[0] + advs[1], 0.0, abs_tol=1e-9)
    assert advs[2] == 0.0 and advs[3] == 0.0

    # Populate exact on-policy old logprobs so initial ratio == 1.0 and KL == 0.0.
    model = copy.deepcopy(hybrid_model).train()
    ref_model = copy.deepcopy(hybrid_model).eval()

    def with_exact_old_lps(rec: TrajectoryRecord) -> TrajectoryRecord:
        with torch.no_grad():
            ids = torch.tensor([rec.token_ids], dtype=torch.long)
            lps = torch.log_softmax(
                model(input_ids=ids[:, :-1], use_cache=False).logits[0].float(),
                dim=-1,
            )
            gathered = lps.gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1).tolist()
        token_lps = tuple(
            gathered[i - 1] if i > 0 and rec.loss_mask[i] == 1 else None
            for i in range(len(rec.token_ids))
        )
        return _make_record(
            case_id=rec.case_id,
            rollout_index=rec.rollout_index,
            token_ids=rec.token_ids,
            loss_mask=rec.loss_mask,
            reward=rec.reward,
            token_logprobs=token_lps,
        )

    batch = [with_exact_old_lps(rec_hi), with_exact_old_lps(rec_lo)]
    cfg = GRPOConfig(clip_eps=0.2, kl_beta=0.1)
    out = grpo_loss(model, batch, cfg, ref_model=ref_model)
    assert out.active_tokens == 4
    assert math.isclose(out.mean_ratio, 1.0, abs_tol=1e-5)
    assert out.clip_fraction == 0.0
    assert math.isclose(out.mean_kl, 0.0, abs_tol=1e-6)
    out.loss.backward()

    # Missing ref_model when kl_beta > 0 fails explicitly.
    with pytest.raises(ValueError, match="ref_model"):
        grpo_loss(model, batch, GRPOConfig(kl_beta=0.05))


def test_grpo_sequence_level_normalization_and_adv_std_floor(
    hybrid_model, tmp_path: Path, tokenizer, monkeypatch
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.train as train_pkg
    from neural_compiler.train import OnlineGRPOSummary

    # 1. adv_std_floor damps tiny all-correct length spread without shrinking real 1-vs-0 spread.
    with pytest.raises(ValueError, match="adv_std_floor"):
        GRPOConfig(adv_std_floor=-0.1)
    with pytest.raises(ValueError, match="adv_std_floor"):
        compute_group_advantages(
            [
                _make_record(
                    case_id="x",
                    rollout_index=0,
                    token_ids=(5, 6, 7),
                    loss_mask=(0, 0, 1),
                    reward=1.0,
                )
            ],
            adv_std_floor=-0.01,
        )

    rec_tiny_hi = _make_record(
        case_id="tiny",
        rollout_index=0,
        token_ids=(5, 6, 7),
        loss_mask=(0, 0, 1),
        reward=0.955,
    )
    rec_tiny_lo = _make_record(
        case_id="tiny",
        rollout_index=1,
        token_ids=(5, 6, 7, 8, 9, 10),
        loss_mask=(0, 0, 1, 1, 1, 1),
        reward=0.945,
    )
    rec_real_hi = _make_record(
        case_id="real",
        rollout_index=0,
        token_ids=(5, 6, 7),
        loss_mask=(0, 0, 1),
        reward=1.0,
    )
    rec_real_lo = _make_record(
        case_id="real",
        rollout_index=1,
        token_ids=(5, 6, 8),
        loss_mask=(0, 0, 1),
        reward=0.0,
    )
    unfloored = compute_group_advantages([rec_tiny_hi, rec_tiny_lo], adv_std_floor=0.0)
    floored = compute_group_advantages(
        [rec_tiny_hi, rec_tiny_lo, rec_real_hi, rec_real_lo], adv_std_floor=0.1
    )
    assert unfloored[0] > 0.99 and unfloored[1] < -0.99
    assert math.isclose(floored[0], 0.05, abs_tol=1e-4)
    assert math.isclose(floored[1], -0.05, abs_tol=1e-4)
    assert floored[2] > 0.99 and floored[3] < -0.99

    # 2. Per-sequence normalization eliminates unequal-length loss bias at ratio=1.0, kl_beta=0.0
    # and preserves exact gradient parity between grpo_loss and grpo_backward.
    model = copy.deepcopy(hybrid_model).train()
    ref_model = copy.deepcopy(hybrid_model).eval()

    def with_exact_old_lps(rec: TrajectoryRecord) -> TrajectoryRecord:
        with torch.no_grad():
            ids = torch.tensor([rec.token_ids], dtype=torch.long)
            lps = torch.log_softmax(
                model(input_ids=ids[:, :-1], use_cache=False).logits[0].float(),
                dim=-1,
            )
            gathered = lps.gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1).tolist()
        token_lps = tuple(
            gathered[i - 1] if i > 0 and rec.loss_mask[i] == 1 else None
            for i in range(len(rec.token_ids))
        )
        return _make_record(
            case_id=rec.case_id,
            rollout_index=rec.rollout_index,
            token_ids=rec.token_ids,
            loss_mask=rec.loss_mask,
            reward=rec.reward,
            token_logprobs=token_lps,
        )

    unequal_batch = [
        with_exact_old_lps(rec_tiny_hi),  # 1 active token, adv > 0
        with_exact_old_lps(rec_tiny_lo),  # 4 active tokens, adv < 0
    ]
    out_unbiased = grpo_loss(
        model, unequal_batch, GRPOConfig(clip_eps=0.2, kl_beta=0.0, adv_std_floor=0.1)
    )
    assert out_unbiased.active_tokens == 5
    # Under sequence-level averaging: (-adv - (-adv)) / 2 == 0.0 (not +0.6 * |adv|).
    assert math.isclose(float(out_unbiased.loss.item()), 0.0, abs_tol=1e-5)

    # Perturb weights so ratio != 1 and KL > 0, then verify grpo_loss vs grpo_backward parity.
    inject_lora(model, LoRAConfig(rank=4, alpha=8.0))
    with torch.no_grad():
        for p in lora_parameters(model):
            p.add_(0.05)
    gcfg = GRPOConfig(clip_eps=0.2, kl_beta=0.05, adv_std_floor=0.1)

    model.zero_grad()
    out_loss = grpo_loss(model, unequal_batch, gcfg, ref_model=ref_model)
    out_loss.loss.backward()
    grads_loss = [p.grad.detach().clone() for p in lora_parameters(model)]

    model.zero_grad()
    out_bwd = grpo_backward(model, unequal_batch, gcfg, ref_model=ref_model)
    grads_bwd = [p.grad.detach().clone() for p in lora_parameters(model)]

    assert math.isclose(float(out_loss.loss.item()), float(out_bwd.loss.item()), rel_tol=1e-5, abs_tol=1e-6)
    for g1, g2 in zip(grads_loss, grads_bwd):
        assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-4)

    # 3. CLI --adv-std-floor validation and forwarding on --train-online-grpo.
    tasks_file = tmp_path / "tasks.json"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=0)
    seen_floors: list[float] = []

    def spy_online_grpo(tasks, tok, mdl, config, **kwargs):
        seen_floors.append(config.grpo.adv_std_floor)
        return OnlineGRPOSummary(
            iterations=1,
            total_rollouts=0,
            total_steps=0,
            total_active_tokens=0,
            trainable_params=1,
            total_params=2,
            initial_mean_reward=0.0,
            final_mean_reward=0.0,
            lora_modules=(),
            history=(),
            output_path=str(tmp_path / "out.safetensors"),
            rollout_log_path=None,
        )

    monkeypatch.setattr(
        eval_pkg, "load_local_causal_lm", lambda ref, **kw: (tokenizer, hybrid_model)
    )
    monkeypatch.setattr(train_pkg, "run_online_grpo", spy_online_grpo)
    rc = main(
        [
            "--train-online-grpo",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--adv-std-floor",
            "0.1",
            "--output",
            str(tmp_path / "out.safetensors"),
        ]
    )
    assert rc == 0
    assert seen_floors == [0.1]


def test_lora_inject_train_save_reload_and_merge_parity(hybrid_model, tmp_path: Path):
    base_eval = copy.deepcopy(hybrid_model).eval()
    model = copy.deepcopy(hybrid_model).eval()
    cfg = LoRAConfig(rank=4, alpha=8.0, dropout=0.0)
    replaced = inject_lora(model, cfg)
    assert len(replaced) > 0
    trainable, total = count_trainable_parameters(model)
    assert 0 < trainable < total

    # Zero-initialized lora_b means injected model matches base logits identically at init.
    probe = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        base_logits = base_eval(input_ids=probe, use_cache=False).logits
        init_logits = model(input_ids=probe, use_cache=False).logits
    assert torch.allclose(base_logits, init_logits, atol=1e-6, rtol=1e-5)

    # 3 steps of masked SFT on LoRA parameters must strictly reduce NLL.
    rec = _make_record(
        case_id="sft-1",
        rollout_index=0,
        token_ids=(5, 6, 7, 8, 9, 10),
        loss_mask=(0, 0, 1, 1, 0, 1),
        reward=1.0,
    )
    model.train()
    opt = torch.optim.AdamW(lora_parameters(model), lr=5e-2)
    initial_nll = masked_sft_loss(model, [rec]).mean_nll
    for _ in range(4):
        opt.zero_grad()
        step = masked_sft_loss(model, [rec])
        step.loss.backward()
        opt.step()
    final_nll = masked_sft_loss(model, [rec]).mean_nll
    assert final_nll < initial_nll

    # Save LoRA safetensors, reload into a fresh base model, and verify identical logits.
    model.eval()
    adapter_path = save_lora_weights(model, tmp_path / "adapter.safetensors", cfg)
    reloaded = copy.deepcopy(hybrid_model).eval()
    loaded_cfg = load_lora_weights(reloaded, adapter_path, inject_if_needed=True)
    assert loaded_cfg == cfg
    with torch.no_grad():
        trained_logits = model(input_ids=probe, use_cache=False).logits
        reloaded_logits = reloaded(input_ids=probe, use_cache=False).logits
    assert torch.allclose(trained_logits, reloaded_logits, atol=1e-6, rtol=1e-5)

    # Merging folds LoRA back into plain nn.Linear layers with exact logit parity.
    merged_names = merge_lora(reloaded)
    assert merged_names == replaced
    assert not any(isinstance(m, LoRALinear) for m in reloaded.modules())
    with torch.no_grad():
        merged_logits = reloaded(input_ids=probe, use_cache=False).logits
    assert torch.allclose(trained_logits, merged_logits, atol=1e-5, rtol=1e-4)


def test_cli_collect_trajectories_round_trip_and_guards(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg

    tasks_file = tmp_path / "tasks.json"
    out_file = tmp_path / "trajectories.jsonl"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=2)

    monkeypatch.setattr(
        eval_pkg, "load_local_causal_lm", lambda ref, **kw: (tokenizer, hybrid_model)
    )
    rc = main(
        [
            "--collect-trajectories",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(out_file),
            "--num-rollouts",
            "2",
            "--temperature",
            "0.7",
            "--top-p",
            "0.9",
            "--top-k",
            "16",
            "--seed",
            "11",
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["tasks"] == 1
    assert summary["collected"] == 2
    assert summary["saved"] == 2
    assert out_file.is_file()

    with out_file.open(encoding="utf-8") as source:
        loaded = load_trajectories(source)
    assert len(loaded) == 2
    assert [r.rollout_index for r in loaded] == [0, 1]
    assert [r.sampling.seed for r in loaded] == [11, 12]

    # Flag guards reject mismatched or incomplete CLI combinations.
    for argv, expected in (
        (["--num-rollouts", "2"], "--num-rollouts requires --collect-trajectories"),
        (["--sft-only"], "--sft-only requires --collect-trajectories"),
        (["--require-tool-call"], "--require-tool-call requires --sft-only"),
        (
            ["--collect-trajectories", str(tasks_file), "--output", str(out_file)],
            "--collect-trajectories requires --model",
        ),
        (
            ["--collect-trajectories", str(tasks_file), "--model", "/m"],
            "--collect-trajectories requires --output",
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err


def test_run_sft_training_loop_converges_and_saves_adapter(hybrid_model, tmp_path: Path):
    model = copy.deepcopy(hybrid_model).eval()
    records = [
        _make_record(
            case_id="s1",
            rollout_index=0,
            token_ids=(5, 6, 7, 8, 9, 10),
            loss_mask=(0, 0, 1, 1, 0, 1),
            reward=1.0,
        ),
        _make_record(
            case_id="s2",
            rollout_index=0,
            token_ids=(5, 6, 11, 12, 13, 14),
            loss_mask=(0, 0, 1, 1, 0, 1),
            reward=1.0,
        ),
    ]
    out_adapter = tmp_path / "sft_lora.safetensors"
    cfg = TrainConfig(
        epochs=4,
        batch_size=1,
        grad_accum_steps=2,
        learning_rate=5e-2,
        max_grad_norm=1.0,
        seed=7,
        lora=LoRAConfig(rank=4, alpha=8.0),
    )
    summary = run_sft_training(model, records, cfg, output_path=out_adapter)
    assert summary.mode == "sft"
    assert summary.steps == 4
    assert summary.total_active_tokens == 4 * 6
    assert summary.final_loss < summary.initial_loss
    assert out_adapter.is_file()
    assert not model.training

    # Reload into a fresh model and verify identical logits.
    reloaded = copy.deepcopy(hybrid_model).eval()
    loaded_cfg = load_lora_weights(reloaded, out_adapter, inject_if_needed=True)
    assert loaded_cfg == cfg.lora
    probe = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(
            model(input_ids=probe, use_cache=False).logits,
            reloaded(input_ids=probe, use_cache=False).logits,
            atol=1e-6,
            rtol=1e-5,
        )


def test_run_grpo_training_preserves_groups_and_runs_kl(hybrid_model, tmp_path: Path):
    model = copy.deepcopy(hybrid_model).eval()
    ref_model = copy.deepcopy(hybrid_model).eval()

    def build_on_policy(case_id: str, rollout: int, tids: tuple[int, ...], reward: float):
        mask = (0, 0, 1, 1)
        with torch.no_grad():
            ids = torch.tensor([tids], dtype=torch.long)
            lps = torch.log_softmax(
                model(input_ids=ids[:, :-1], use_cache=False).logits[0].float(),
                dim=-1,
            )
            gathered = lps.gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1).tolist()
        token_lps = tuple(
            gathered[i - 1] if i > 0 and mask[i] == 1 else None
            for i in range(len(tids))
        )
        return _make_record(
            case_id=case_id,
            rollout_index=rollout,
            token_ids=tids,
            loss_mask=mask,
            reward=reward,
            token_logprobs=token_lps,
        )

    records = [
        build_on_policy("g1", 0, (5, 6, 7, 8), 1.0),
        build_on_policy("g1", 1, (5, 6, 9, 10), 0.0),
        build_on_policy("g2", 0, (5, 6, 11, 12), 1.0),
        build_on_policy("g2", 1, (5, 6, 13, 14), 0.0),
    ]
    out_adapter = tmp_path / "grpo_lora.safetensors"
    # Even with batch_size=1, complete case_id groups (2 records each) stay intact.
    train_cfg = TrainConfig(
        epochs=2,
        batch_size=1,
        grad_accum_steps=1,
        learning_rate=2e-2,
        seed=3,
        lora=LoRAConfig(rank=4, alpha=8.0),
    )
    grpo_cfg = GRPOConfig(clip_eps=0.2, kl_beta=0.05)
    summary = run_grpo_training(
        model,
        records,
        train_cfg,
        grpo_cfg,
        ref_model=ref_model,
        output_path=out_adapter,
    )
    assert summary.mode == "grpo"
    assert summary.steps == 4
    assert out_adapter.is_file()
    assert summary.history[0].mean_kl is not None
    assert math.isclose(summary.history[0].mean_kl, 0.0, abs_tol=1e-5)
    assert summary.history[-1].mean_kl is not None and summary.history[-1].mean_kl >= 0.0


def test_load_local_causal_lm_with_lora_and_cli_training_round_trip(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod

    traj_path = tmp_path / "train.jsonl"
    sft_out = tmp_path / "sft.safetensors"
    grpo_out = tmp_path / "grpo.safetensors"

    # Build 2 valid on-policy records for one case_id so both SFT and GRPO CLI work.
    def make_on_policy(rollout: int, tids: tuple[int, ...], reward: float):
        mask = (0, 0, 1, 1)
        with torch.no_grad():
            ids = torch.tensor([tids], dtype=torch.long)
            lps = torch.log_softmax(
                hybrid_model(input_ids=ids[:, :-1], use_cache=False).logits[0].float(),
                dim=-1,
            )
            gathered = lps.gather(-1, ids[0, 1:].unsqueeze(-1)).squeeze(-1).tolist()
        token_lps = tuple(
            gathered[i - 1] if i > 0 and mask[i] == 1 else None
            for i in range(len(tids))
        )
        return _make_record(
            case_id="cli-case",
            rollout_index=rollout,
            token_ids=tids,
            loss_mask=mask,
            reward=reward,
            token_logprobs=token_lps,
        )

    recs = [
        make_on_policy(0, (5, 6, 7, 8), 1.0),
        make_on_policy(1, (5, 6, 9, 10), 0.0),
    ]
    with traj_path.open("w", encoding="utf-8") as handle:
        dump_trajectories(recs, handle)

    monkeypatch.setattr(
        eval_pkg,
        "load_local_causal_lm",
        lambda ref, **kw: (tokenizer, copy.deepcopy(hybrid_model).eval()),
    )

    rc_sft = main(
        [
            "--train-sft",
            str(traj_path),
            "--model",
            "/fake/qwen",
            "--output",
            str(sft_out),
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--lr",
            "0.05",
            "--lora-rank",
            "4",
            "--lora-alpha",
            "8",
        ]
    )
    assert rc_sft == 0
    sft_summary = json.loads(capsys.readouterr().out)
    assert sft_summary["mode"] == "sft" and sft_summary["steps"] == 2
    assert sft_out.is_file()

    # Continue into GRPO initialized from the saved SFT LoRA adapter with KL > 0.
    rc_grpo = main(
        [
            "--train-grpo",
            str(traj_path),
            "--model",
            "/fake/qwen",
            "--lora",
            str(sft_out),
            "--output",
            str(grpo_out),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--lr",
            "0.01",
            "--clip-eps",
            "0.2",
            "--kl-beta",
            "0.05",
        ]
    )
    assert rc_grpo == 0
    grpo_summary = json.loads(capsys.readouterr().out)
    assert grpo_summary["mode"] == "grpo" and grpo_summary["steps"] == 1
    assert grpo_out.is_file()

    # Verify load_local_causal_lm loads and merges LoRA when lora_path is passed.
    monkeypatch.setattr(
        runner_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda ref, **kw: tokenizer),
    )
    monkeypatch.setattr(
        runner_mod.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda ref, **kw: copy.deepcopy(hybrid_model).eval()),
    )
    _, merged_model = load_local_causal_lm(
        "/fake/qwen", lora_path=sft_out, merge_adapter=True
    )
    _, unmerged_model = load_local_causal_lm(
        "/fake/qwen", lora_path=sft_out, merge_adapter=False
    )
    assert not any(isinstance(m, LoRALinear) for m in merged_model.modules())
    assert any(isinstance(m, LoRALinear) for m in unmerged_model.modules())
    probe = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(
            merged_model(input_ids=probe, use_cache=False).logits,
            unmerged_model(input_ids=probe, use_cache=False).logits,
            atol=1e-5,
            rtol=1e-4,
        )

    # CLI flag guards for training options.
    for argv, expected in (
        (["--epochs", "2"], "--epochs requires --train-sft or --train-grpo"),
        (["--kl-beta", "0.1"], "--kl-beta requires --train-grpo"),
        (["--no-merge-lora"], "--no-merge-lora requires --run-eval or --collect-trajectories"),
        (["--train-sft", str(traj_path), "--output", str(sft_out)], "--train-sft requires --model"),
        (["--train-grpo", str(traj_path), "--model", "/m"], "--train-grpo requires --output"),
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err


def test_run_online_grpo_multi_iteration_kl_and_rollout_log(
    tokenizer, hybrid_model, tmp_path: Path
):
    from neural_compiler.bridge import ExecutionResult, SamplingConfig
    from neural_compiler.eval import Budgets, generate_family_tasks

    tasks = generate_family_tasks("gcd_lcm_pair", count=2, seed=5)
    model = copy.deepcopy(hybrid_model).eval()
    ref_model = copy.deepcopy(hybrid_model).eval()
    out_adapter = tmp_path / "online_grpo.safetensors"
    rollout_log = tmp_path / "online_rollouts.jsonl"

    cfg = OnlineGRPOConfig(
        iterations=2,
        tasks_per_iter=1,
        num_rollouts=2,
        sampling=SamplingConfig(temperature=0.8, top_p=0.95, top_k=16, seed=19),
        budgets=Budgets(
            generated_tokens=4,
            turn_tokens=4,
            calls=1,
            wall_seconds=30.0,
            execution_seconds=5.0,
        ),
        train=TrainConfig(
            epochs=1,
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=1e-2,
            seed=3,
            lora=LoRAConfig(rank=4, alpha=8.0),
        ),
        grpo=GRPOConfig(clip_eps=0.2, kl_beta=0.05),
    )

    summary = run_online_grpo(
        tasks,
        tokenizer,
        model,
        cfg,
        executor=lambda code, timeout=20: ExecutionResult("ok", "42\n", "", 0),
        ref_model=ref_model,
        output_path=out_adapter,
        rollout_log_path=rollout_log,
    )
    assert summary.iterations == 2
    assert summary.total_rollouts == 4
    assert summary.total_steps == 2
    assert summary.total_active_tokens > 0
    assert not model.training
    assert out_adapter.is_file()
    assert rollout_log.is_file()
    assert all(not entry.skipped_update for entry in summary.history)
    assert all(
        entry.mean_kl is not None and entry.mean_kl >= 0.0
        for entry in summary.history
    )

    with rollout_log.open(encoding="utf-8") as handle:
        logged = load_trajectories(handle)
    assert len(logged) == 4
    assert all(
        all(lp is not None for bit, lp in zip(r.loss_mask, r.token_logprobs) if bit == 1)
        for r in logged
    )

    reloaded = copy.deepcopy(hybrid_model).eval()
    assert load_lora_weights(reloaded, out_adapter, inject_if_needed=True) == cfg.train.lora


def test_cli_train_online_grpo_round_trip_and_guards(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg

    tasks_file = tmp_path / "tasks.json"
    out_adapter = tmp_path / "cli_online.safetensors"
    log_file = tmp_path / "cli_rollouts.jsonl"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=4)

    monkeypatch.setattr(
        eval_pkg,
        "load_local_causal_lm",
        lambda ref, **kw: (tokenizer, copy.deepcopy(hybrid_model).eval()),
    )

    rc = main(
        [
            "--train-online-grpo",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(out_adapter),
            "--rollout-log",
            str(log_file),
            "--iterations",
            "2",
            "--tasks-per-iter",
            "1",
            "--num-rollouts",
            "2",
            "--temperature",
            "0.7",
            "--top-p",
            "0.95",
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
            "--lr",
            "0.01",
            "--lora-rank",
            "4",
            "--lora-alpha",
            "8",
            "--kl-beta",
            "0.05",
            "--seed",
            "9",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["iterations"] == 2
    assert payload["total_rollouts"] == 4
    assert payload["total_steps"] == 2
    assert out_adapter.is_file()
    assert log_file.is_file()

    # Flag guards for --train-online-grpo.
    for argv, expected in (
        (["--iterations", "2"], "--iterations requires --train-online-grpo"),
        (["--tasks-per-iter", "2"], "--tasks-per-iter requires --train-online-grpo"),
        (["--rollout-log", str(log_file)], "--rollout-log requires --train-online-grpo"),
        (
            ["--max-wall-hours", "11.5"],
            "--max-wall-hours requires --train-online-grpo",
        ),
        (
            [
                "--train-online-grpo",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_adapter),
                "--max-wall-hours",
                "0",
            ],
            "--max-wall-hours must be a finite positive number",
        ),
        (
            [
                "--train-online-grpo",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_adapter),
                "--max-wall-hours",
                "-1.5",
            ],
            "--max-wall-hours must be a finite positive number",
        ),
        (
            ["--train-online-grpo", str(tasks_file), "--output", str(out_adapter)],
            "--train-online-grpo requires --model",
        ),
        (
            ["--train-online-grpo", str(tasks_file), "--model", "/m"],
            "--train-online-grpo requires --output",
        ),
        (
            ["--gradient-checkpointing"],
            "--gradient-checkpointing requires --train-sft",
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err


def test_run_online_grpo_max_wall_hours_clean_stop_and_cli_passthrough(
    tokenizer, hybrid_model, tmp_path: Path, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg
    from neural_compiler.bridge import ExecutionResult, SamplingConfig
    from neural_compiler.eval import Budgets, generate_family_tasks

    # 1. Config validation rejects non-positive, non-finite, and boolean values.
    for bad in (0, 0.0, -1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="max_wall_hours"):
            OnlineGRPOConfig(max_wall_hours=bad)  # type: ignore[arg-type]

    # 2. Deterministic clock stops cleanly after iteration 1 of 3 with atomic checkpoint saved.
    tasks = generate_family_tasks("gcd_lcm_pair", count=2, seed=5)
    model = copy.deepcopy(hybrid_model).eval()
    out_adapter = tmp_path / "wall_stop.safetensors"
    rollout_log = tmp_path / "wall_stop_rollouts.jsonl"

    ticks = iter([1000.0, 1000.0 + 3600.0])  # start=1000s, after iter 1=+1.0h >= 0.5h

    cfg = OnlineGRPOConfig(
        iterations=3,
        tasks_per_iter=1,
        num_rollouts=2,
        sampling=SamplingConfig(temperature=0.8, top_p=0.95, top_k=16, seed=19),
        budgets=Budgets(
            generated_tokens=4,
            turn_tokens=4,
            calls=1,
            wall_seconds=30.0,
            execution_seconds=5.0,
        ),
        train=TrainConfig(
            epochs=1,
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=1e-2,
            seed=3,
            lora=LoRAConfig(rank=4, alpha=8.0),
        ),
        grpo=GRPOConfig(clip_eps=0.2, kl_beta=0.0),
        max_wall_hours=0.5,
    )

    summary = run_online_grpo(
        tasks,
        tokenizer,
        model,
        cfg,
        executor=lambda code, timeout=20: ExecutionResult("ok", "42\n", "", 0),
        output_path=out_adapter,
        rollout_log_path=rollout_log,
        clock=lambda: next(ticks),
    )
    assert summary.iterations == 1
    assert len(summary.history) == 1
    assert summary.total_rollouts == 2
    assert summary.stopped_early is True
    assert summary.stop_reason is not None
    assert "max_wall_hours (0.5h)" in summary.stop_reason
    assert "1/3" in summary.stop_reason
    assert not model.training
    assert out_adapter.is_file()
    state_file = grpo_checkpoint_state_path(out_adapter)
    assert state_file.is_file()
    state_payload = json.loads(state_file.read_text(encoding="utf-8"))
    assert state_payload["schema_version"] == 1
    assert state_payload["completed"] is False
    assert state_payload["completed_iterations"] == 1
    assert state_payload["target_iterations"] == 3
    assert state_payload["stopped_early"] is True
    assert state_payload["stop_reason"] == summary.stop_reason
    assert rollout_log.is_file()
    with rollout_log.open(encoding="utf-8") as handle:
        assert len(load_trajectories(handle)) == 2
    reloaded = copy.deepcopy(hybrid_model).eval()
    assert load_lora_weights(reloaded, out_adapter, inject_if_needed=True) == cfg.train.lora

    # 3. CLI passes --max-wall-hours through to OnlineGRPOConfig and exits 0 on clean stop.
    tasks_file = tmp_path / "wall_tasks.json"
    cli_adapter = tmp_path / "cli_wall_stop.safetensors"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=4)
    monkeypatch.setattr(
        eval_pkg,
        "load_local_causal_lm",
        lambda ref, **kw: (tokenizer, copy.deepcopy(hybrid_model).eval()),
    )
    rc = main(
        [
            "--train-online-grpo",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(cli_adapter),
            "--iterations",
            "3",
            "--tasks-per-iter",
            "1",
            "--num-rollouts",
            "1",
            "--max-generated-tokens",
            "4",
            "--max-calls",
            "1",
            "--wall-seconds",
            "30",
            "--lora-rank",
            "4",
            "--lora-alpha",
            "8",
            "--max-wall-hours",
            "0.000001",
            "--seed",
            "9",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["iterations"] == 1
    assert payload["stopped_early"] is True
    assert payload["stop_reason"] is not None
    assert cli_adapter.is_file()
    cli_state = json.loads(
        grpo_checkpoint_state_path(cli_adapter).read_text(encoding="utf-8")
    )
    assert cli_state["completed"] is False
    assert cli_state["completed_iterations"] == 1
    assert cli_state["target_iterations"] == 3
    assert cli_state["stopped_early"] is True


def test_run_online_grpo_completion_sentinel_full_crash_and_stale_cleanup(
    tokenizer, hybrid_model, tmp_path: Path
):
    from neural_compiler.bridge import ExecutionResult, SamplingConfig
    from neural_compiler.eval import Budgets, generate_family_tasks

    tasks = generate_family_tasks("gcd_lcm_pair", count=2, seed=7)
    base_cfg = OnlineGRPOConfig(
        iterations=2,
        tasks_per_iter=1,
        num_rollouts=2,
        sampling=SamplingConfig(temperature=0.8, top_p=0.95, top_k=16, seed=11),
        budgets=Budgets(
            generated_tokens=4,
            turn_tokens=4,
            calls=1,
            wall_seconds=30.0,
            execution_seconds=5.0,
        ),
        train=TrainConfig(
            epochs=1,
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=1e-2,
            seed=5,
            lora=LoRAConfig(rank=4, alpha=8.0),
        ),
        grpo=GRPOConfig(clip_eps=0.2, kl_beta=0.0),
    )

    # 1. Full 2-iteration run writes completed=True sentinel.
    full_adapter = tmp_path / "full_grpo.safetensors"
    full_summary = run_online_grpo(
        tasks,
        tokenizer,
        copy.deepcopy(hybrid_model).eval(),
        base_cfg,
        executor=lambda code, timeout=20: ExecutionResult("ok", "42\n", "", 0),
        output_path=full_adapter,
    )
    assert full_summary.iterations == 2
    assert full_summary.stopped_early is False
    full_state_path = grpo_checkpoint_state_path(full_adapter)
    assert full_state_path.name == "full_grpo.safetensors.state.json"
    full_state = json.loads(full_state_path.read_text(encoding="utf-8"))
    assert full_state == {
        "schema_version": 1,
        "completed": True,
        "completed_iterations": 2,
        "target_iterations": 2,
        "stopped_early": False,
        "stop_reason": None,
    }

    # 2. Mid-run crash on iteration 2 leaves partial sentinel (completed=False, 1/2).
    crash_adapter = tmp_path / "crash_iter2.safetensors"

    def _ok_exec(code: str, timeout: float = 20.0) -> ExecutionResult:
        return ExecutionResult("ok", "42\n", "", 0)

    def _crash_on_iter2_sync() -> None:
        # Wait until iteration 1 has written its sentinel before simulating an iter-2 crash.
        if grpo_checkpoint_state_path(crash_adapter).is_file():
            raise RuntimeError("simulated iter-2 crash")

    with pytest.raises(RuntimeError, match="simulated iter-2 crash"):
        run_online_grpo(
            tasks,
            tokenizer,
            copy.deepcopy(hybrid_model).eval(),
            base_cfg,
            executor=_ok_exec,
            output_path=crash_adapter,
            synchronize=_crash_on_iter2_sync,
        )
    assert crash_adapter.is_file()
    crash_state = json.loads(
        grpo_checkpoint_state_path(crash_adapter).read_text(encoding="utf-8")
    )
    assert crash_state == {
        "schema_version": 1,
        "completed": False,
        "completed_iterations": 1,
        "target_iterations": 2,
        "stopped_early": False,
        "stop_reason": None,
    }

    # 3. Re-running over a previously completed output removes stale sentinel before iter 1.
    def _crash_immediately() -> None:
        raise RuntimeError("simulated iter-1 crash")

    with pytest.raises(RuntimeError, match="simulated iter-1 crash"):
        run_online_grpo(
            tasks,
            tokenizer,
            copy.deepcopy(hybrid_model).eval(),
            base_cfg,
            executor=_ok_exec,
            output_path=full_adapter,
            synchronize=_crash_immediately,
        )
    assert not full_state_path.exists()


def test_lora_trains_in_float32_over_bfloat16_base_and_merges_cleanly(hybrid_model):
    model = copy.deepcopy(hybrid_model).to(dtype=torch.bfloat16).eval()
    cfg = LoRAConfig(rank=4, alpha=8.0, dropout=0.0)
    inject_lora(model, cfg)

    adapters = [m for m in model.modules() if isinstance(m, LoRALinear)]
    assert len(adapters) > 0
    for adapter in adapters:
        assert adapter.base.weight.dtype == torch.bfloat16
        assert adapter.lora_a.dtype == torch.float32
        assert adapter.lora_b.dtype == torch.float32

    rec = _make_record(
        case_id="bf16-1",
        rollout_index=0,
        token_ids=(5, 6, 7, 8, 9, 10),
        loss_mask=(0, 0, 1, 1, 0, 1),
        reward=1.0,
    )
    model.train()
    opt = torch.optim.AdamW(lora_parameters(model), lr=2e-5)
    for _ in range(3):
        opt.zero_grad()
        out = masked_sft_backward(model, [rec])
        assert math.isfinite(out.mean_nll)
        opt.step()

    # Small lr=2e-5 updates must actually move fp32 LoRA weights without bf16 underflow.
    max_b = max(float(a.lora_b.detach().abs().max().item()) for a in adapters)
    assert max_b > 0.0

    model.eval()
    probe = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        unmerged_logits = model(input_ids=probe, use_cache=False).logits.clone()
    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    with torch.no_grad():
        merged_logits = model(input_ids=probe, use_cache=False).logits
    assert merged_logits.dtype == torch.bfloat16
    assert torch.allclose(unmerged_logits.float(), merged_logits.float(), atol=2e-2, rtol=2e-2)


def test_per_sequence_backward_matches_batch_loss_and_zero_copy_lora_kl(hybrid_model):
    # 1. Exact gradient parity between masked_sft_loss and per-sequence masked_sft_backward.
    recs = [
        _make_record(
            case_id="p1",
            rollout_index=0,
            token_ids=(5, 6, 7, 8, 9),
            loss_mask=(0, 0, 1, 1, 1),
            reward=1.0,
        ),
        _make_record(
            case_id="p2",
            rollout_index=0,
            token_ids=(5, 6, 10, 11, 12, 13),
            loss_mask=(0, 0, 1, 0, 1, 1),
            reward=0.0,
        ),
    ]
    model_a = copy.deepcopy(hybrid_model).train()
    model_b = copy.deepcopy(hybrid_model).train()
    inject_lora(model_a, LoRAConfig(rank=4, alpha=8.0))
    load_state = lora_state_dict(model_a)
    inject_lora(model_b, LoRAConfig(rank=4, alpha=8.0))
    with torch.no_grad():
        for name, mod in model_b.named_modules():
            if isinstance(mod, LoRALinear):
                mod.lora_a.copy_(load_state[f"{name}.lora_a"])
                mod.lora_b.copy_(load_state[f"{name}.lora_b"])

    out_batch = masked_sft_loss(model_a, recs)
    (out_batch.loss / 2.0).backward()
    out_seq = masked_sft_backward(model_b, recs, loss_scale=2.0)

    assert math.isclose(out_batch.mean_nll, out_seq.mean_nll, rel_tol=1e-6, abs_tol=1e-6)
    assert out_batch.active_tokens == out_seq.active_tokens
    for pa, pb in zip(lora_parameters(model_a), lora_parameters(model_b)):
        assert pa.grad is not None and pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6, rtol=1e-5)

    # 2. Zero-copy LoRA reference KL (both base-as-ref and saved SFT-adapter ref)
    # must match an explicit full-copy ref_model identically without mutating versions.
    model_zero = copy.deepcopy(hybrid_model).train()
    inject_lora(model_zero, LoRAConfig(rank=4, alpha=8.0))
    # Perturb lora_b so model differs from base (non-zero KL).
    with torch.no_grad():
        for p in lora_parameters(model_zero):
            p.add_(0.05)
    sft_snapshot = lora_state_dict(model_zero)
    # Perturb further so current policy differs from both base and sft_snapshot.
    with torch.no_grad():
        for p in lora_parameters(model_zero):
            p.add_(0.05)

    ref_base = copy.deepcopy(hybrid_model).eval()
    ref_sft = copy.deepcopy(hybrid_model).eval()
    inject_lora(ref_sft, LoRAConfig(rank=4, alpha=8.0))
    with torch.no_grad():
        for name, mod in ref_sft.named_modules():
            if isinstance(mod, LoRALinear):
                mod.lora_a.copy_(sft_snapshot[f"{name}.lora_a"])
                mod.lora_b.copy_(sft_snapshot[f"{name}.lora_b"])
    merge_lora(ref_sft)
    ref_sft.eval()

    grpo_recs = [
        _make_record(
            case_id="z1",
            rollout_index=0,
            token_ids=(5, 6, 7, 8),
            loss_mask=(0, 0, 1, 1),
            reward=1.0,
        ),
        _make_record(
            case_id="z1",
            rollout_index=1,
            token_ids=(5, 6, 9, 10),
            loss_mask=(0, 0, 1, 1),
            reward=0.0,
        ),
    ]
    gcfg = GRPOConfig(clip_eps=0.2, kl_beta=0.1)

    # Compare base-as-ref vs explicit ref_base.
    model_zero.zero_grad()
    out_ref_base = grpo_loss(model_zero, grpo_recs, gcfg, ref_model=ref_base)
    out_ref_base.loss.backward()
    grads_ref_base = [p.grad.detach().clone() for p in lora_parameters(model_zero)]

    model_zero.zero_grad()
    out_zero_base = grpo_backward(model_zero, grpo_recs, gcfg, use_base_as_ref=True)
    grads_zero_base = [p.grad.detach().clone() for p in lora_parameters(model_zero)]

    assert out_ref_base.mean_kl > 0.0
    assert math.isclose(out_ref_base.mean_kl, out_zero_base.mean_kl, rel_tol=1e-5, abs_tol=1e-6)
    for g1, g2 in zip(grads_ref_base, grads_zero_base):
        assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-4)

    # Compare ref_lora_state=sft_snapshot vs explicit merged ref_sft.
    model_zero.zero_grad()
    out_ref_sft = grpo_loss(model_zero, grpo_recs, gcfg, ref_model=ref_sft)
    out_ref_sft.loss.backward()
    grads_ref_sft = [p.grad.detach().clone() for p in lora_parameters(model_zero)]

    model_zero.zero_grad()
    out_zero_sft = grpo_backward(model_zero, grpo_recs, gcfg, ref_lora_state=sft_snapshot)
    grads_zero_sft = [p.grad.detach().clone() for p in lora_parameters(model_zero)]

    assert out_ref_sft.mean_kl > 0.0
    assert math.isclose(out_ref_sft.mean_kl, out_zero_sft.mean_kl, rel_tol=1e-4, abs_tol=1e-5)
    for g1, g2 in zip(grads_ref_sft, grads_zero_sft):
        assert torch.allclose(g1, g2, atol=1e-4, rtol=1e-3)

    # Verify lora_reference_context restores training mode cleanly.
    assert model_zero.training
    with lora_reference_context(model_zero, None):
        assert not model_zero.training
    assert model_zero.training


def test_gradient_checkpointing_toggles_cleanly_and_zero_copy_grpo_loops(
    tokenizer, hybrid_model, tmp_path: Path
):
    from neural_compiler.bridge import ExecutionResult, SamplingConfig
    from neural_compiler.eval import Budgets, generate_family_tasks

    model = copy.deepcopy(hybrid_model).eval()
    events: list[str] = []
    orig_enable = model.gradient_checkpointing_enable
    orig_disable = model.gradient_checkpointing_disable

    def tracked_enable(*args, **kwargs):
        events.append("enable")
        return orig_enable(*args, **kwargs)

    def tracked_disable(*args, **kwargs):
        events.append("disable")
        return orig_disable(*args, **kwargs)

    model.gradient_checkpointing_enable = tracked_enable  # type: ignore[method-assign]
    model.gradient_checkpointing_disable = tracked_disable  # type: ignore[method-assign]

    tasks = generate_family_tasks("gcd_lcm_pair", count=1, seed=6)
    cfg = OnlineGRPOConfig(
        iterations=1,
        tasks_per_iter=1,
        num_rollouts=2,
        sampling=SamplingConfig(temperature=0.7, top_p=0.95, top_k=16, seed=13),
        budgets=Budgets(
            generated_tokens=4,
            turn_tokens=4,
            calls=1,
            wall_seconds=30.0,
            execution_seconds=5.0,
        ),
        train=TrainConfig(
            epochs=1,
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=1e-2,
            seed=2,
            lora=LoRAConfig(rank=4, alpha=8.0),
            gradient_checkpointing=True,
        ),
        # No explicit ref_model passed: must automatically use zero-copy LoRA reference!
        grpo=GRPOConfig(clip_eps=0.2, kl_beta=0.05),
    )
    prev_use_cache = model.config.use_cache
    summary = run_online_grpo(
        tasks,
        tokenizer,
        model,
        cfg,
        executor=lambda code, timeout=20: ExecutionResult("ok", "42\n", "", 0),
        output_path=tmp_path / "gc_online.safetensors",
    )
    assert summary.total_steps == 1
    assert events == ["enable", "disable"]
    assert model.config.use_cache == prev_use_cache
    assert not model.training

    # Without LoRA, kl_beta > 0 still requires an explicit ref_model.
    plain = copy.deepcopy(hybrid_model).eval()
    rec = _make_record(
        case_id="plain-1",
        rollout_index=0,
        token_ids=(5, 6, 7, 8),
        loss_mask=(0, 0, 1, 1),
        reward=1.0,
    )
    with pytest.raises(ValueError, match="ref_model"):
        run_grpo_training(
            plain,
            [rec],
            TrainConfig(lora=None),
            GRPOConfig(kl_beta=0.05),
        )


def test_active_target_logprobs_respects_embedding_and_logit_devices():
    from types import SimpleNamespace

    from neural_compiler.train.objectives import _active_target_logprobs

    seen_input_devices: list[torch.device] = []

    class FakeEmbedding(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(32, 4))

    class SplitDeviceModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = FakeEmbedding()
            self.head = torch.nn.Linear(4, 32)
            # Deliberately advertise a bogus top-level `.device` to prove we use
            # `get_input_embeddings()` and `outputs.logits.device` instead.
            self.device = torch.device("meta")

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            seen_input_devices.append(input_ids.device)
            hidden = self.emb.weight[input_ids]
            return SimpleNamespace(logits=self.head(hidden))

    split = SplitDeviceModel()
    # Exercise chunked path with chunk_tokens=2 across 5 active positions.
    lps = _active_target_logprobs(
        split,  # type: ignore[arg-type]
        (1, 2, 3, 4, 5, 6, 7),
        [0, 1, 2, 4, 5],
        chunk_tokens=2,
    )
    assert seen_input_devices == [torch.device("cpu")]
    assert lps.shape == (5,)
    assert lps.dtype == torch.float32
    assert torch.isfinite(lps).all().item()


def test_offline_sft_and_grpo_loops_filter_zero_token_failed_rollouts(hybrid_model):
    # Prompt-overflow (empty token_ids) and 0-generated-token failed rollouts
    # mixed into raw trajectory JSONL must be skipped cleanly instead of crashing.
    empty_overflow = TrajectoryRecord(
        case_id="overflow-1",
        family="unit",
        path="python_tool",
        rollout_index=0,
        outcome="budget_exhausted",
        reward=0.0,
        token_ids=(),
        loss_mask=(),
        token_logprobs=(),
        prompt_tokens=10,
        generated_tokens=0,
        injected_tokens=0,
        calls=(),
        answer="",
        diagnostic="Prompt-token budget exhausted",
        elapsed_seconds=0.01,
    )
    zero_gen = _make_record(
        case_id="zero-gen-1",
        rollout_index=0,
        token_ids=(5, 6, 7),
        loss_mask=(0, 0, 0),
        reward=0.0,
    )
    valid_hi = _make_record(
        case_id="g1",
        rollout_index=0,
        token_ids=(5, 6, 7, 8),
        loss_mask=(0, 0, 1, 1),
        reward=1.0,
    )
    valid_lo = _make_record(
        case_id="g1",
        rollout_index=1,
        token_ids=(5, 6, 9, 10),
        loss_mask=(0, 0, 1, 1),
        reward=0.0,
    )

    sft_model = copy.deepcopy(hybrid_model).eval()
    sft_summary = run_sft_training(
        sft_model,
        [empty_overflow, zero_gen, valid_hi, valid_lo],
        TrainConfig(epochs=1, batch_size=1, lora=LoRAConfig(rank=4, alpha=8.0)),
    )
    assert sft_summary.records == 2
    assert sft_summary.steps == 2

    grpo_model = copy.deepcopy(hybrid_model).eval()
    grpo_summary = run_grpo_training(
        grpo_model,
        [empty_overflow, zero_gen, valid_hi, valid_lo],
        TrainConfig(epochs=1, batch_size=2, lora=LoRAConfig(rank=4, alpha=8.0)),
        GRPOConfig(clip_eps=0.2, kl_beta=0.0),
    )
    assert grpo_summary.records == 2
    assert grpo_summary.steps == 1

    with pytest.raises(ValueError, match="zero unmasked tokens"):
        run_sft_training(
            copy.deepcopy(hybrid_model).eval(),
            [empty_overflow, zero_gen],
            TrainConfig(lora=LoRAConfig(rank=4, alpha=8.0)),
        )
    with pytest.raises(ValueError, match="zero unmasked tokens"):
        run_grpo_training(
            copy.deepcopy(hybrid_model).eval(),
            [empty_overflow, zero_gen],
            TrainConfig(lora=LoRAConfig(rank=4, alpha=8.0)),
        )


def test_online_grpo_flushes_checkpoint_and_rollouts_per_iteration(
    tokenizer, hybrid_model, tmp_path: Path, monkeypatch
):
    import neural_compiler.train.online as online_mod
    from neural_compiler.bridge import ExecutionResult, SamplingConfig
    from neural_compiler.eval import Budgets, generate_family_tasks, load_trajectories
    from neural_compiler.train.lora import load_lora_weights

    model = copy.deepcopy(hybrid_model).eval()
    tasks = generate_family_tasks("gcd_lcm_pair", count=1, seed=9)
    adapter_path = tmp_path / "grpo_checkpoint.safetensors"
    rollout_log = tmp_path / "grpo_rollouts.jsonl"

    orig_collect = online_mod.collect_trajectories
    calls = 0

    def flaky_collect(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated mid-run disconnect")
        return orig_collect(*args, **kwargs)

    monkeypatch.setattr(online_mod, "collect_trajectories", flaky_collect)

    cfg = OnlineGRPOConfig(
        iterations=2,
        tasks_per_iter=1,
        num_rollouts=2,
        sampling=SamplingConfig(temperature=0.7, top_p=0.95, top_k=16, seed=11),
        budgets=Budgets(
            generated_tokens=4,
            turn_tokens=4,
            calls=1,
            wall_seconds=30.0,
            execution_seconds=5.0,
        ),
        train=TrainConfig(
            epochs=1,
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=1e-2,
            seed=3,
            lora=LoRAConfig(rank=4, alpha=8.0),
        ),
        grpo=GRPOConfig(clip_eps=0.2, kl_beta=0.02),
    )

    with pytest.raises(RuntimeError, match="simulated mid-run disconnect"):
        run_online_grpo(
            tasks,
            tokenizer,
            model,
            cfg,
            executor=lambda code, timeout=20: ExecutionResult("ok", "42\n", "", 0),
            output_path=adapter_path,
            rollout_log_path=rollout_log,
        )

    assert not model.training
    assert adapter_path.is_file()
    assert not list(tmp_path.glob(".*.tmp.*"))
    reloaded_model = copy.deepcopy(hybrid_model).eval()
    load_lora_weights(reloaded_model, adapter_path, inject_if_needed=True)

    assert rollout_log.is_file()
    with rollout_log.open(encoding="utf-8") as handle:
        saved_records = load_trajectories(handle)
    assert len(saved_records) == 2


def test_partial_trailing_accum_chunk_scales_by_full_accum_divisor(
    tokenizer, hybrid_model, monkeypatch
):
    import neural_compiler.train.loops as loops_mod
    import neural_compiler.train.online as online_mod
    from neural_compiler.bridge import SamplingConfig
    from neural_compiler.eval import Budgets, generate_family_tasks

    records = [
        _make_record(
            case_id=f"c{i // 2}",
            rollout_index=i % 2,
            token_ids=(5, 6, 7 + (i % 3), 8),
            loss_mask=(0, 0, 1, 1),
            reward=float(i % 2),
        )
        for i in range(6)
    ]

    seen_sft_scales: list[float] = []
    orig_sft = loops_mod.masked_sft_backward

    def spy_sft(model, batch, **kwargs):
        seen_sft_scales.append(kwargs["loss_scale"])
        return orig_sft(model, batch, **kwargs)

    monkeypatch.setattr(loops_mod, "masked_sft_backward", spy_sft)
    # 6 records, batch_size=2 => 3 microbatches; grad_accum_steps=2 => chunks of [2, 1].
    sft_summary = run_sft_training(
        copy.deepcopy(hybrid_model).eval(),
        records,
        TrainConfig(
            epochs=1,
            batch_size=2,
            grad_accum_steps=2,
            lora=LoRAConfig(rank=4, alpha=8.0),
        ),
    )
    assert sft_summary.steps == 2
    assert seen_sft_scales == [2.0, 2.0, 2.0]

    seen_grpo_scales: list[float] = []
    orig_grpo = loops_mod.grpo_backward

    def spy_grpo(model, batch, config, **kwargs):
        seen_grpo_scales.append(kwargs["loss_scale"])
        return orig_grpo(model, batch, config, **kwargs)

    monkeypatch.setattr(loops_mod, "grpo_backward", spy_grpo)
    # 3 groups of 2 records, batch_size=2 => 3 microbatches; grad_accum_steps=2 => chunks [2, 1].
    grpo_summary = run_grpo_training(
        copy.deepcopy(hybrid_model).eval(),
        records,
        TrainConfig(
            epochs=1,
            batch_size=2,
            grad_accum_steps=2,
            lora=LoRAConfig(rank=4, alpha=8.0),
        ),
        GRPOConfig(clip_eps=0.2, kl_beta=0.0),
    )
    assert grpo_summary.steps == 2
    assert seen_grpo_scales == [2.0, 2.0, 2.0]

    seen_online_scales: list[float] = []
    orig_online_grpo = online_mod.grpo_backward

    def spy_online_grpo(model, batch, config, **kwargs):
        seen_online_scales.append(kwargs["loss_scale"])
        return orig_online_grpo(model, batch, config, **kwargs)

    monkeypatch.setattr(online_mod, "grpo_backward", spy_online_grpo)
    monkeypatch.setattr(online_mod, "collect_trajectories", lambda *a, **kw: tuple(records))
    online_tasks = generate_family_tasks("gcd_lcm_pair", count=3, seed=5)
    online_summary = run_online_grpo(
        online_tasks,
        tokenizer,
        copy.deepcopy(hybrid_model).eval(),
        OnlineGRPOConfig(
            iterations=1,
            tasks_per_iter=3,
            num_rollouts=2,
            sampling=SamplingConfig(temperature=0.7, top_p=0.95, top_k=16, seed=1),
            budgets=Budgets(generated_tokens=4, turn_tokens=4, calls=1),
            train=TrainConfig(
                epochs=1,
                batch_size=2,
                grad_accum_steps=2,
                lora=LoRAConfig(rank=4, alpha=8.0),
            ),
            grpo=GRPOConfig(clip_eps=0.2, kl_beta=0.0),
        ),
    )
    assert online_summary.total_steps == 2
    assert seen_online_scales == [2.0, 2.0, 2.0]
    assert online_summary.history[0].calls_by_language == {}
    # Verify non-empty calls_by_language aggregation when rollouts contain language-tagged calls.
    from dataclasses import replace

    tagged_records = tuple(
        replace(
            r,
            calls=(
                CallRecord(
                    "ok",
                    0.02,
                    4,
                    0.01,
                    language="dsl" if i % 2 == 0 else "c",
                ),
            ),
        )
        for i, r in enumerate(records)
    )
    monkeypatch.setattr(online_mod, "collect_trajectories", lambda *a, **kw: tagged_records)
    tagged_summary = run_online_grpo(
        online_tasks,
        tokenizer,
        copy.deepcopy(hybrid_model).eval(),
        OnlineGRPOConfig(
            iterations=1,
            tasks_per_iter=3,
            num_rollouts=2,
            sampling=SamplingConfig(temperature=0.7, top_p=0.95, top_k=16, seed=1),
            budgets=Budgets(generated_tokens=4, turn_tokens=4, calls=1),
            train=TrainConfig(
                epochs=1,
                batch_size=2,
                grad_accum_steps=2,
                lora=LoRAConfig(rank=4, alpha=8.0),
            ),
            grpo=GRPOConfig(clip_eps=0.2, kl_beta=0.0),
        ),
    )
    assert tagged_summary.history[0].calls_by_language == {"c": 3, "dsl": 3}
    assert tagged_summary.reward_config["gate_efficiency_on_correct"] is False
    assert tagged_summary.reward_config["length_penalty_per_token"] == 0.0
    assert tagged_summary.reward_config["execution_penalty_per_second"] == 0.0


def test_routing_token_weight_sft_loss_backward_training_and_cli(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
):
    import neural_compiler.eval as eval_pkg

    def _build_text_record(
        case_id: str, segments: list[tuple[str, int]], language: str
    ) -> TrajectoryRecord:
        token_ids: list[int] = []
        loss_mask: list[int] = []
        for text, mask_bit in segments:
            ids = tokenizer.encode(text, add_special_tokens=False)
            token_ids.extend(ids)
            loss_mask.extend([mask_bit] * len(ids))
        rec = _make_record(
            case_id=case_id,
            rollout_index=0,
            token_ids=tuple(token_ids),
            loss_mask=tuple(loss_mask),
            reward=1.0,
        )
        from dataclasses import replace

        return replace(
            rec, calls=(CallRecord("ok", 0.01, 2, 0.01, language=language),)  # type: ignore[arg-type]
        )

    # 1. Verify build_routing_token_weights targets strictly active valid-tier tokens
    #    inside `<parameter=language>...</parameter>` and ignores prompt, tool_response,
    #    and unknown language names.
    rec_c = _build_text_record(
        "rt-c",
        [
            ("System <parameter=language>\npython\n</parameter>\n", 0),
            (
                "<tool_call>\n<function=run>\n<parameter=language>\nc\n</parameter>\n"
                "<parameter=code>\nint main(){return 0;}\n</parameter>\n</function>\n</tool_call>",
                1,
            ),
            ("<tool_response>\n<parameter=language>\ndsl\n</parameter>\n42\n</tool_response>", 0),
            ("<parameter=language>\nrust\n</parameter>\nFinal answer: 42", 1),
        ],
        language="c",
    )
    rec_dsl = _build_text_record(
        "rt-dsl",
        [
            ("Solve task:\n", 0),
            (
                "<tool_call>\n<function=run>\n<parameter=language>\ndsl\n</parameter>\n"
                "<parameter=code>\nprint(42)\n</parameter>\n</function>\n</tool_call>",
                1,
            ),
            ("<tool_response>\n42\n</tool_response>", 0),
            ("Final answer: 42", 1),
        ],
        language="dsl",
    )

    weights_c = build_routing_token_weights(rec_c, tokenizer, routing_token_weight=20.0)
    weights_dsl = build_routing_token_weights(rec_dsl, tokenizer, routing_token_weight=20.0)
    assert len(weights_c) == len(rec_c.token_ids)
    assert all(w == 0.0 for w, m in zip(weights_c, rec_c.loss_mask) if m == 0)
    upweighted_c = [
        tokenizer.decode([tid], skip_special_tokens=False)
        for tid, w in zip(rec_c.token_ids, weights_c)
        if w == 20.0
    ]
    assert upweighted_c == ["c"]
    assert all(w in (1.0, 20.0) for w, m in zip(weights_c, rec_c.loss_mask) if m == 1)

    upweighted_dsl = [
        tokenizer.decode([tid], skip_special_tokens=False)
        for tid, w in zip(rec_dsl.token_ids, weights_dsl)
        if w == 20.0
    ]
    assert "".join(upweighted_dsl) == "dsl"
    assert len(upweighted_dsl) == 3

    for bad_weight in (0.5, 0.0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="routing_token_weight"):
            build_routing_token_weights(
                rec_c, tokenizer, routing_token_weight=bad_weight  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="routing_token_weight"):
            TrainConfig(routing_token_weight=bad_weight)  # type: ignore[arg-type]

    # 2. Exact loss, routing NLL, and gradient parity between masked_sft_loss and
    #    masked_sft_backward when token_weights are supplied.
    model_a = copy.deepcopy(hybrid_model).train()
    model_b = copy.deepcopy(hybrid_model).train()
    inject_lora(model_a, LoRAConfig(rank=4, alpha=8.0))
    init_state = lora_state_dict(model_a)
    inject_lora(model_b, LoRAConfig(rank=4, alpha=8.0))
    with torch.no_grad():
        for name, mod in model_b.named_modules():
            if isinstance(mod, LoRALinear):
                mod.lora_a.copy_(init_state[f"{name}.lora_a"])
                mod.lora_b.copy_(init_state[f"{name}.lora_b"])

    out_batch = masked_sft_loss(
        model_a, [rec_c, rec_dsl], token_weights=[weights_c, weights_dsl]
    )
    (out_batch.loss / 2.0).backward()
    out_seq = masked_sft_backward(
        model_b,
        [rec_c, rec_dsl],
        loss_scale=2.0,
        token_weights=[weights_c, weights_dsl],
    )
    assert out_batch.routing_tokens == 4
    assert out_seq.routing_tokens == 4
    assert out_batch.mean_routing_nll is not None and out_seq.mean_routing_nll is not None
    assert math.isclose(out_batch.mean_nll, out_seq.mean_nll, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(
        out_batch.mean_routing_nll, out_seq.mean_routing_nll, rel_tol=1e-6, abs_tol=1e-6
    )
    for pa, pb in zip(lora_parameters(model_a), lora_parameters(model_b)):
        assert pa.grad is not None and pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6, rtol=1e-5)

    # 3. run_sft_training requires tokenizer when routing_token_weight > 1.0, and reduces
    #    routing-token NLL while reporting routing diagnostics in TrainSummary.
    with pytest.raises(ValueError, match="routing_token_weight > 1.0 requires a tokenizer"):
        run_sft_training(
            copy.deepcopy(hybrid_model).eval(),
            [rec_c, rec_dsl],
            TrainConfig(epochs=1, batch_size=2, routing_token_weight=10.0),
        )

    sft_summary = run_sft_training(
        copy.deepcopy(hybrid_model).eval(),
        [rec_c, rec_dsl],
        TrainConfig(
            epochs=4,
            batch_size=2,
            learning_rate=5e-2,
            lora=LoRAConfig(rank=4, alpha=8.0),
            routing_token_weight=20.0,
        ),
        tokenizer=tokenizer,
    )
    assert sft_summary.routing_token_weight == 20.0
    assert sft_summary.total_routing_tokens == 16
    assert sft_summary.initial_routing_nll is not None
    assert sft_summary.final_routing_nll is not None
    assert sft_summary.final_routing_nll < sft_summary.initial_routing_nll

    # 4. CLI --train-sft --routing-token-weight and --collect-trajectories --max-tasks-per-family.
    traj_file = tmp_path / "routing_sft.jsonl"
    out_sft = tmp_path / "routing_sft.safetensors"
    with traj_file.open("w", encoding="utf-8") as handle:
        dump_trajectories((rec_c, rec_dsl), handle)

    monkeypatch.setattr(
        eval_pkg,
        "load_local_causal_lm",
        lambda ref, **kw: (tokenizer, copy.deepcopy(hybrid_model).eval()),
    )
    rc = main(
        [
            "--train-sft",
            str(traj_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(out_sft),
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--lr",
            "0.02",
            "--lora-rank",
            "4",
            "--lora-alpha",
            "8",
            "--routing-token-weight",
            "15.0",
        ]
    )
    assert rc == 0
    sft_payload = json.loads(capsys.readouterr().out)
    assert sft_payload["routing_token_weight"] == 15.0
    assert sft_payload["total_routing_tokens"] == 8
    assert sft_payload["initial_routing_nll"] is not None
    assert sft_payload["final_routing_nll"] is not None
    assert out_sft.is_file()

    tasks_file = tmp_path / "probe_tasks.json"
    probe_out = tmp_path / "probe.jsonl"
    export_task_cohort(
        tasks_file,
        families=("gcd_lcm_pair", "modular_exponentiation"),
        per_family=3,
        seed=0,
    )
    seen_probe_families: list[str] = []

    def _fake_collect(tasks, *args, **kwargs):
        seen_probe_families.extend(t.family for t in tasks)
        return (rec_c, rec_dsl)

    monkeypatch.setattr(eval_pkg, "collect_trajectories", _fake_collect)
    rc_probe = main(
        [
            "--collect-trajectories",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(probe_out),
            "--languages",
            "python,c,dsl",
            "--path",
            "current_best",
            "--max-tasks-per-family",
            "1",
            "--num-rollouts",
            "1",
            "--length-penalty",
            "0.0001",
            "--exec-penalty",
            "0.25",
            "--gate-efficiency-on-correct",
        ]
    )
    assert rc_probe == 0
    assert seen_probe_families == ["gcd_lcm_pair", "modular_exponentiation"]
    probe_payload = json.loads(capsys.readouterr().out)
    assert probe_payload["tasks"] == 2
    assert probe_payload["calls_by_language"] == {"c": 1, "dsl": 1}
    assert probe_payload["reward_config"]["execution_penalty_per_second"] == 0.25
    assert probe_payload["reward_config"]["length_penalty_per_token"] == 0.0001
    assert probe_payload["reward_config"]["gate_efficiency_on_correct"] is True

    # 5. CLI flag guards.
    for argv, expected in (
        (
            ["--version", "--routing-token-weight", "5.0"],
            "--routing-token-weight requires --train-sft",
        ),
        (
            [
                "--train-sft",
                str(traj_file),
                "--model",
                "/m",
                "--output",
                str(out_sft),
                "--routing-token-weight",
                "0.5",
            ],
            "--routing-token-weight must be a finite number >= 1.0",
        ),
        (
            ["--version", "--max-tasks-per-family", "2"],
            "--max-tasks-per-family requires --collect-trajectories",
        ),
        (
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/m",
                "--output",
                str(probe_out),
                "--max-tasks-per-family",
                "0",
            ],
            "--max-tasks-per-family must be a positive integer",
        ),
        (
            ["--version", "--exec-grace-seconds", "0.25"],
            "--exec-grace-seconds requires --collect-trajectories or --train-online-grpo",
        ),
        (
            ["--version", "--retry-language", "c"],
            "--retry-language requires --collect-trajectories",
        ),
        (
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/m",
                "--output",
                str(probe_out),
                "--retry-language",
                "c",
            ],
            "--retry-language requires --force-language",
        ),
        (
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/m",
                "--output",
                str(probe_out),
                "--first-call-timeout",
                "0",
            ],
            "--first-call-timeout must be a finite positive number",
        ),
        (
            [
                "--collect-trajectories",
                str(tasks_file),
                "--model",
                "/m",
                "--output",
                str(probe_out),
                "--sft-only",
                "--timeout-recovery-only",
            ],
            "--timeout-recovery-only cannot be combined with --sft-only",
        ),
        (
            ["--version", "--families", "core"],
            "--families requires --export-tasks or --collect-trajectories",
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err

    # 6. CLI --collect-trajectories with v6 timeout-recovery + exec-grace + router_plan + --families wiring.
    captured_collect_kwargs: dict[str, object] = {}
    captured_collect_families: list[str] = []

    def _fake_recovery_collect(tasks, *args, **kwargs):
        captured_collect_families.clear()
        captured_collect_families.extend(t.family for t in tasks)
        captured_collect_kwargs.update(kwargs)
        return ()

    monkeypatch.setattr(eval_pkg, "collect_trajectories", _fake_recovery_collect)
    rec_out = tmp_path / "timeout_recovery.jsonl"
    rc_rec = main(
        [
            "--collect-trajectories",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(rec_out),
            "--families",
            "modular_exponentiation",
            "--languages",
            "python,c,dsl",
            "--force-language",
            "python",
            "--retry-language",
            "c",
            "--first-call-timeout",
            "1.5",
            "--exec-penalty",
            "0.25",
            "--exec-grace-seconds",
            "0.25",
            "--gate-efficiency-on-correct",
            "--prompt-mode",
            "router_plan",
            "--timeout-recovery-only",
            "--top-k-per-case",
            "1",
        ]
    )
    assert rc_rec == 0
    rec_payload = json.loads(capsys.readouterr().out)
    assert rec_payload["reward_config"]["execution_grace_seconds"] == 0.25
    assert captured_collect_families == ["modular_exponentiation"] * 3
    assert captured_collect_kwargs["first_call_timeout_seconds"] == 1.5
    assert captured_collect_kwargs["prompt_mode"] == "router_plan"
    assert captured_collect_kwargs["logit_processor"].retry_language == "c"  # type: ignore[union-attr]

    # Zero matching tasks under --families short-circuits cleanly before model loading.
    def _fail_if_loaded(*args, **kwargs):
        raise AssertionError("load_local_causal_lm must not run on empty --families subset")

    monkeypatch.setattr(eval_pkg, "load_local_causal_lm", _fail_if_loaded)
    empty_out = tmp_path / "empty_family_subset.jsonl"
    rc_empty = main(
        [
            "--collect-trajectories",
            str(tasks_file),
            "--model",
            "/fake/qwen",
            "--output",
            str(empty_out),
            "--families",
            "compute_bound_dev",
            "--languages",
            "python,c,dsl",
            "--path",
            "current_best",
        ]
    )
    assert rc_empty == 0
    empty_payload = json.loads(capsys.readouterr().out)
    assert empty_payload["tasks"] == 0
    assert empty_payload["collected"] == 0
    assert empty_payload["saved"] == 0
    assert empty_out.is_file()
    assert empty_out.read_text(encoding="utf-8") == ""





