"""Offline unit tests for scripts/merge_lora_for_gguf.py."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from neural_compiler.train.lora import (
    LoRAConfig,
    LoRALinear,
    inject_lora,
    save_lora_weights,
)


def _load_merge_script_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "merge_lora_for_gguf.py"
    spec = importlib.util.spec_from_file_location("merge_lora_for_gguf", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["merge_lora_for_gguf"] = module
    spec.loader.exec_module(module)
    return module, script


def _build_nontrivial_lora_adapter(
    base_model,
    lora_path: Path,
    *,
    config: LoRAConfig = LoRAConfig(rank=4, alpha=8.0),
) -> tuple[object, tuple[str, ...]]:
    adapted = copy.deepcopy(base_model).eval()
    injected = inject_lora(adapted, config)
    with torch.no_grad():
        for idx, module in enumerate(adapted.modules()):
            if isinstance(module, LoRALinear):
                torch.manual_seed(100 + idx)
                module.lora_a.uniform_(-0.2, 0.2)
                module.lora_b.uniform_(-0.2, 0.2)
    save_lora_weights(adapted, lora_path, config)
    return adapted, injected


def test_merge_lora_for_gguf_dry_run_guards_and_subprocess(
    tmp_path, tokenizer, hybrid_model, monkeypatch, capsys
) -> None:
    mod, script = _load_merge_script_module()

    base_dir = tmp_path / "base_qwen3.5_tiny"
    hybrid_model.save_pretrained(base_dir, safe_serialization=True)
    tokenizer.save_pretrained(base_dir)

    lora_path = tmp_path / "sft_lora.safetensors"
    _, injected = _build_nontrivial_lora_adapter(hybrid_model, lora_path)
    out_dir = tmp_path / "qwen3.5-merged"

    # 1. Dry run validates header + handoff without loading model weights or creating out_dir.
    rc = mod.main(
        [
            "--model",
            str(base_dir),
            "--lora",
            str(lora_path),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["merged_module_count"] == 0
    assert payload["verification"] is None
    assert payload["lora"]["adapter_modules"] == len(injected)
    assert payload["lora"]["tensor_count"] == 2 * len(injected)
    assert len(payload["lora"]["sha256"]) == 64
    assert payload["lora"]["lora_config"]["rank"] == 4
    assert payload["lora"]["lora_config"]["alpha"] == 8.0
    assert not out_dir.exists()

    # Handoff preserves dotted directory name when deriving default .gguf path & uses port 8081.
    handoff = payload["handoff"]
    assert handoff["gguf_outfile"] == str(tmp_path / "qwen3.5-merged.gguf")
    assert handoff["convert_command"][:2] == ["python3", "convert_hf_to_gguf.py"]
    assert "--port" in handoff["llama_server_command"]
    port_idx = handoff["llama_server_command"].index("--port")
    assert handoff["llama_server_command"][port_idx + 1] == "8081"

    # 2. Missing LoRA file fails closed.
    with pytest.raises(FileNotFoundError, match="LoRA adapter file not found"):
        mod.main(
            [
                "--model",
                str(base_dir),
                "--lora",
                str(tmp_path / "missing.safetensors"),
                "--output-dir",
                str(out_dir),
                "--dry-run",
            ]
        )

    # 3. Safetensors file missing neural_compiler_lora_config metadata fails closed.
    bad_lora = tmp_path / "bad.safetensors"
    save_file({"layer.lora_a": torch.zeros((2, 2))}, str(bad_lora))
    with pytest.raises(ValueError, match="neural_compiler_lora_config"):
        mod.main(
            [
                "--model",
                str(base_dir),
                "--lora",
                str(bad_lora),
                "--output-dir",
                str(out_dir),
                "--dry-run",
            ]
        )

    # 4. Non-empty output directory fails without --overwrite; file path rejected even with --overwrite.
    non_empty = tmp_path / "occupied"
    non_empty.mkdir()
    (non_empty / "sentinel.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists and is non-empty"):
        mod.main(
            [
                "--model",
                str(base_dir),
                "--lora",
                str(lora_path),
                "--output-dir",
                str(non_empty),
                "--dry-run",
            ]
        )
    file_target = tmp_path / "not_a_dir.txt"
    file_target.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not an existing file"):
        mod.main(
            [
                "--model",
                str(base_dir),
                "--lora",
                str(lora_path),
                "--output-dir",
                str(file_target),
                "--overwrite",
                "--dry-run",
            ]
        )

    # 5. Colab port 8080 guard fails fast even in --dry-run.
    monkeypatch.setenv("COLAB_GPU", "L4")
    with pytest.raises(ValueError, match="8080.*Colab"):
        mod.main(
            [
                "--model",
                str(base_dir),
                "--lora",
                str(lora_path),
                "--output-dir",
                str(out_dir),
                "--llama-server-port",
                "8080",
                "--dry-run",
            ]
        )
    monkeypatch.delenv("COLAB_GPU", raising=False)

    # 6. Direct subprocess invocation works with PYTHONPATH=src.
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--model",
            str(base_dir),
            "--lora",
            str(lora_path),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    sub_payload = json.loads(proc.stdout)
    assert sub_payload["dry_run"] is True
    assert sub_payload["lora"]["adapter_modules"] == len(injected)


def test_merge_lora_for_gguf_end_to_end_merge_verify_and_reload(
    tmp_path, tokenizer, hybrid_model, capsys
) -> None:
    mod, _ = _load_merge_script_module()

    base_dir = tmp_path / "base_tiny"
    hybrid_model.save_pretrained(base_dir, safe_serialization=True)
    tokenizer.save_pretrained(base_dir)

    lora_path = tmp_path / "grpo_lora.safetensors"
    adapted_model, injected = _build_nontrivial_lora_adapter(hybrid_model, lora_path)

    prompt = "Compute 6 * 7."
    probe_ids = torch.tensor(
        [tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long
    )
    with torch.inference_mode():
        base_logits = hybrid_model(input_ids=probe_ids, use_cache=False).logits.float()
        adapted_logits = adapted_model(input_ids=probe_ids, use_cache=False).logits.float()
    assert float((adapted_logits - base_logits).abs().max().item()) > 1e-3

    out_dir = tmp_path / "merged_hf"
    rc = mod.main(
        [
            "--model",
            str(base_dir),
            "--lora",
            str(lora_path),
            "--output-dir",
            str(out_dir),
            "--dtype",
            "float32",
            "--verify",
            "--verify-prompt",
            prompt,
        ]
    )
    assert rc == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["dry_run"] is False
    assert manifest["merged_module_count"] == len(injected)
    assert manifest["merged_modules"] == list(injected)
    assert manifest["verification"] is not None
    assert manifest["verification"]["prompt"] == prompt
    assert manifest["verification"]["tokens"] == probe_ids.shape[1]
    assert manifest["verification"]["max_abs_logit_diff"] < 1e-4

    # Saved standalone HuggingFace checkpoint + manifest artifacts.
    manifest_file = out_dir / "merge_manifest.json"
    assert manifest_file.is_file()
    assert json.loads(manifest_file.read_text(encoding="utf-8")) == manifest
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()
    assert list(out_dir.glob("*.safetensors"))

    # Reload via standard AutoModelForCausalLM / AutoTokenizer and verify zero LoRALinear + exact logit parity.
    reloaded_tok = AutoTokenizer.from_pretrained(
        out_dir, local_files_only=True, trust_remote_code=False
    )
    reloaded_model = AutoModelForCausalLM.from_pretrained(
        out_dir,
        dtype=torch.float32,
        local_files_only=True,
        trust_remote_code=False,
    ).eval()
    assert not any(isinstance(m, LoRALinear) for m in reloaded_model.modules())
    assert reloaded_tok.encode(prompt, add_special_tokens=False) == probe_ids[0].tolist()

    with torch.inference_mode():
        reloaded_logits = reloaded_model(
            input_ids=probe_ids, use_cache=False
        ).logits.float()
    assert float((reloaded_logits - adapted_logits).abs().max().item()) < 1e-4
    assert float((reloaded_logits - base_logits).abs().max().item()) > 1e-3

    # Re-running against populated out_dir requires --overwrite.
    with pytest.raises(FileExistsError, match="already exists and is non-empty"):
        mod.main(
            [
                "--model",
                str(base_dir),
                "--lora",
                str(lora_path),
                "--output-dir",
                str(out_dir),
                "--dtype",
                "float32",
            ]
        )
    rc_overwrite = mod.main(
        [
            "--model",
            str(base_dir),
            "--lora",
            str(lora_path),
            "--output-dir",
            str(out_dir),
            "--dtype",
            "float32",
            "--overwrite",
        ]
    )
    assert rc_overwrite == 0
    overwritten = json.loads(capsys.readouterr().out)
    assert overwritten["verification"] is None
    assert overwritten["merged_module_count"] == len(injected)
