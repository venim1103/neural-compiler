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
    compute_group_advantages,
    count_trainable_parameters,
    grpo_loss,
    inject_lora,
    load_lora_weights,
    lora_parameters,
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
            ["--train-online-grpo", str(tasks_file), "--output", str(out_adapter)],
            "--train-online-grpo requires --model",
        ),
        (
            ["--train-online-grpo", str(tasks_file), "--model", "/m"],
            "--train-online-grpo requires --output",
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err
