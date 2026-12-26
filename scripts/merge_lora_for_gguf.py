"""Merge a trained safetensors LoRA adapter into a standalone HuggingFace checkpoint.

Prepares a merged checkpoint directory ready for `llama.cpp` `convert_hf_to_gguf.py`
and P5 `llama-server` (port 8081) serving without requiring PEFT or extra dependencies.

Safety defaults:
- Offline-by-default (`local_files_only=True`, `trust_remote_code=False`) unless
  `--allow-download` is explicitly passed.
- Refuses to write into a non-empty `--output-dir` unless `--overwrite` is passed.
- Enforces Colab port-8081 safety when generating the `llama-server` launch command.
- Use `--dry-run` to inspect and validate the LoRA safetensors header without
  loading base model weights or creating output files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from neural_compiler.bridge.llama_server import (
    DEFAULT_LLAMA_SERVER_HOST,
    DEFAULT_LLAMA_SERVER_PORT,
    build_llama_server_command,
)
from neural_compiler.eval.runner import load_local_causal_lm
from neural_compiler.train.lora import (
    LORA_METADATA_KEY,
    LoRAConfig,
    LoRALinear,
    load_lora_weights,
    merge_lora,
)

_SUPPORTED_DTYPES: tuple[str, ...] = ("auto", "float32", "bfloat16", "float16")
_SUPPORTED_GGUF_OUTTYPES: tuple[str, ...] = ("f32", "f16", "bf16", "q8_0", "auto")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def inspect_lora_file(lora_path: str | Path) -> dict[str, Any]:
    """Validate a `neural_compiler` safetensors LoRA adapter without loading base weights."""
    path = Path(lora_path)
    if not path.is_file():
        raise FileNotFoundError(f"LoRA adapter file not found: {path}")

    with safe_open(str(path), framework="pt", device="cpu") as reader:
        metadata = reader.metadata() or {}
        if LORA_METADATA_KEY not in metadata:
            raise ValueError(f"Missing {LORA_METADATA_KEY} metadata in {path}")
        raw_cfg = json.loads(metadata[LORA_METADATA_KEY])
        config = LoRAConfig(
            rank=raw_cfg["rank"],
            alpha=raw_cfg["alpha"],
            dropout=raw_cfg["dropout"],
            target_modules=tuple(raw_cfg["target_modules"]),
        )
        keys = sorted(reader.keys())

    if not keys:
        raise ValueError(f"LoRA adapter file contains no tensors: {path}")

    a_bases: set[str] = set()
    b_bases: set[str] = set()
    for key in keys:
        if key.endswith(".lora_a"):
            a_bases.add(key[: -len(".lora_a")])
        elif key.endswith(".lora_b"):
            b_bases.add(key[: -len(".lora_b")])
        else:
            raise ValueError(f"Unexpected tensor key in LoRA file {path}: {key!r}")
    if a_bases != b_bases:
        missing_b = sorted(a_bases - b_bases)
        missing_a = sorted(b_bases - a_bases)
        raise ValueError(
            f"Unpaired LoRA tensors in {path} (missing_a={missing_a}, missing_b={missing_b})"
        )

    return {
        "lora_path": str(path),
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
        "tensor_count": len(keys),
        "adapter_modules": len(a_bases),
        "lora_config": {
            "rank": config.rank,
            "alpha": config.alpha,
            "dropout": config.dropout,
            "scaling": config.scaling,
            "target_modules": list(config.target_modules),
        },
    }


def validate_output_dir(output_dir: Path, *, overwrite: bool) -> None:
    """Fail closed if `output_dir` is a file or non-empty without `--overwrite`."""
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(
                f"--output-dir must be a directory path, not an existing file: {output_dir}"
            )
        if not overwrite and any(output_dir.iterdir()):
            raise FileExistsError(
                f"--output-dir already exists and is non-empty: {output_dir} "
                "(pass --overwrite to replace)"
            )


def build_gguf_handoff(
    output_dir: Path,
    *,
    gguf_outfile: Path | None = None,
    gguf_outtype: str = "bf16",
    convert_script: str = "convert_hf_to_gguf.py",
    llama_server_host: str = DEFAULT_LLAMA_SERVER_HOST,
    llama_server_port: int = DEFAULT_LLAMA_SERVER_PORT,
    allow_colab_port_8080: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build exact `convert_hf_to_gguf.py` and P5 `llama-server` handoff commands."""
    if gguf_outtype not in _SUPPORTED_GGUF_OUTTYPES:
        raise ValueError(
            f"Unsupported gguf_outtype {gguf_outtype!r}; "
            f"expected one of {_SUPPORTED_GGUF_OUTTYPES}"
        )
    if not isinstance(convert_script, str) or not convert_script.strip():
        raise ValueError("convert_script must be a non-empty path or script name")

    outfile = (
        output_dir.parent / f"{output_dir.name}.gguf"
        if gguf_outfile is None
        else Path(gguf_outfile)
    )
    convert_cmd = [
        "python3",
        convert_script.strip(),
        str(output_dir),
        "--outfile",
        str(outfile),
        "--outtype",
        gguf_outtype,
    ]
    llama_server_cmd = build_llama_server_command(
        outfile,
        host=llama_server_host,
        port=llama_server_port,
        allow_colab_port_8080=allow_colab_port_8080,
        env=env,
    )
    return {
        "gguf_outfile": str(outfile),
        "gguf_outtype": gguf_outtype,
        "convert_command": convert_cmd,
        "llama_server_command": llama_server_cmd,
    }


def _measure_probe_logits(model: Any, tokenizer: Any, prompt: str) -> torch.Tensor:
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    if not encoded:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if type(eos_id) is int and eos_id >= 0:
            encoded = [eos_id]
        else:
            raise ValueError("verify_prompt encoded to zero tokens and tokenizer has no eos_token_id")
    device = next(model.parameters()).device
    input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=input_ids, use_cache=False).logits
    return logits.detach().to(device="cpu", dtype=torch.float32)


def merge_lora_for_gguf(
    *,
    model_path: str | Path,
    lora_path: str | Path,
    output_dir: str | Path,
    dtype: str = "auto",
    device_map: str | None = None,
    max_shard_size: str = "5GB",
    allow_download: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
    verify: bool = False,
    verify_prompt: str = "Compute 6 * 7.",
    gguf_outfile: Path | None = None,
    gguf_outtype: str = "bf16",
    convert_script: str = "convert_hf_to_gguf.py",
    llama_server_host: str = DEFAULT_LLAMA_SERVER_HOST,
    llama_server_port: int = DEFAULT_LLAMA_SERVER_PORT,
    allow_colab_port_8080: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Merge a trained `neural_compiler` LoRA adapter and save a standalone HF checkpoint."""
    model_ref = str(model_path).strip()
    if not model_ref:
        raise ValueError("model_path must not be empty")
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; expected one of {_SUPPORTED_DTYPES}"
        )
    if not isinstance(max_shard_size, str) or not max_shard_size.strip():
        raise ValueError("max_shard_size must be a non-empty string (e.g. '5GB')")
    if not isinstance(verify_prompt, str) or not verify_prompt:
        raise ValueError("verify_prompt must be a non-empty string")

    out_path = Path(output_dir)
    lora_info = inspect_lora_file(lora_path)
    validate_output_dir(out_path, overwrite=overwrite)
    handoff = build_gguf_handoff(
        out_path,
        gguf_outfile=gguf_outfile,
        gguf_outtype=gguf_outtype,
        convert_script=convert_script,
        llama_server_host=llama_server_host,
        llama_server_port=llama_server_port,
        allow_colab_port_8080=allow_colab_port_8080,
        env=env,
    )

    if dry_run:
        return {
            "dry_run": True,
            "model": model_ref,
            "output_dir": str(out_path),
            "requested_dtype": dtype,
            "resolved_dtype": None,
            "device_map": device_map,
            "max_shard_size": max_shard_size.strip(),
            "local_files_only": not allow_download,
            "lora": lora_info,
            "merged_module_count": 0,
            "merged_modules": [],
            "verification": None,
            "handoff": handoff,
        }

    tokenizer, model = load_local_causal_lm(
        model_ref,
        device_map=device_map,
        dtype=dtype,
        local_files_only=not allow_download,
        lora_path=None,
    )
    load_lora_weights(model, lora_path, inject_if_needed=True)
    model.eval()

    pre_merge_logits: torch.Tensor | None = None
    if verify:
        pre_merge_logits = _measure_probe_logits(model, tokenizer, verify_prompt)

    merged_modules = merge_lora(model)
    remaining_lora = [
        name for name, mod in model.named_modules() if isinstance(mod, LoRALinear)
    ]
    if remaining_lora:
        raise RuntimeError(
            f"merge_lora left unmerged LoRALinear modules: {remaining_lora}"
        )
    if not merged_modules:
        raise RuntimeError("merge_lora reported zero merged modules after loading adapter")
    model.eval()

    verification: dict[str, Any] | None = None
    if verify:
        assert pre_merge_logits is not None
        post_merge_logits = _measure_probe_logits(model, tokenizer, verify_prompt)
        abs_diff = (post_merge_logits - pre_merge_logits).abs()
        verification = {
            "prompt": verify_prompt,
            "tokens": int(post_merge_logits.shape[1]),
            "max_abs_logit_diff": float(abs_diff.max().item()),
            "mean_abs_logit_diff": float(abs_diff.mean().item()),
        }

    resolved_dtype = str(next(model.parameters()).dtype)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        out_path,
        safe_serialization=True,
        max_shard_size=max_shard_size.strip(),
    )
    tokenizer.save_pretrained(out_path)

    manifest: dict[str, Any] = {
        "dry_run": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_ref,
        "output_dir": str(out_path),
        "requested_dtype": dtype,
        "resolved_dtype": resolved_dtype,
        "device_map": device_map,
        "max_shard_size": max_shard_size.strip(),
        "local_files_only": not allow_download,
        "lora": lora_info,
        "merged_module_count": len(merged_modules),
        "merged_modules": list(merged_modules),
        "verification": verification,
        "handoff": handoff,
    }
    _write_json_atomic(out_path / "merge_manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="merge_lora_for_gguf.py",
        description=(
            "Merge a trained neural_compiler safetensors LoRA adapter into a "
            "standalone HuggingFace checkpoint ready for llama.cpp GGUF conversion."
        ),
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Base HuggingFace model ID or local checkpoint directory",
    )
    parser.add_argument(
        "--lora",
        required=True,
        type=Path,
        help="Trained neural_compiler safetensors LoRA adapter path",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Destination directory for the merged HuggingFace checkpoint",
    )
    parser.add_argument(
        "--dtype",
        choices=_SUPPORTED_DTYPES,
        default="auto",
        help="Base model load/export dtype (default: auto)",
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help="Optional HuggingFace device_map (default: None / CPU without accelerate)",
    )
    parser.add_argument(
        "--max-shard-size",
        default="5GB",
        help="Max safetensors shard size for save_pretrained (default: 5GB)",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow HuggingFace Hub downloads (default: offline local cache only)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing non-empty --output-dir",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate LoRA header, output path, and handoff commands without loading weights",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare pre-merge vs. post-merge logits on a probe prompt and record max/mean diff",
    )
    parser.add_argument(
        "--verify-prompt",
        default="Compute 6 * 7.",
        help="Probe prompt used with --verify (default: 'Compute 6 * 7.')",
    )
    parser.add_argument(
        "--gguf-outtype",
        choices=_SUPPORTED_GGUF_OUTTYPES,
        default="bf16",
        help="Outtype printed in the convert_hf_to_gguf.py handoff command (default: bf16)",
    )
    parser.add_argument(
        "--gguf-outfile",
        type=Path,
        default=None,
        help="Optional .gguf path printed in handoff commands (default: <output-dir>.gguf)",
    )
    parser.add_argument(
        "--convert-script",
        default="convert_hf_to_gguf.py",
        help="llama.cpp conversion script path for handoff output (default: convert_hf_to_gguf.py)",
    )
    parser.add_argument(
        "--llama-server-host",
        default=DEFAULT_LLAMA_SERVER_HOST,
        help=f"Bind host in llama-server handoff command (default: {DEFAULT_LLAMA_SERVER_HOST})",
    )
    parser.add_argument(
        "--llama-server-port",
        type=int,
        default=DEFAULT_LLAMA_SERVER_PORT,
        help=f"Bind port in llama-server handoff command (default: {DEFAULT_LLAMA_SERVER_PORT})",
    )
    parser.add_argument(
        "--allow-colab-port-8080",
        action="store_true",
        help="Explicitly override Google Colab's port-8080 collision guard in handoff output",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    device_map = (
        None
        if args.device_map is None or args.device_map.strip().lower() in ("", "none")
        else args.device_map.strip()
    )
    manifest = merge_lora_for_gguf(
        model_path=args.model,
        lora_path=args.lora,
        output_dir=args.output_dir,
        dtype=args.dtype,
        device_map=device_map,
        max_shard_size=args.max_shard_size,
        allow_download=args.allow_download,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        verify=args.verify,
        verify_prompt=args.verify_prompt,
        gguf_outfile=args.gguf_outfile,
        gguf_outtype=args.gguf_outtype,
        convert_script=args.convert_script,
        llama_server_host=args.llama_server_host,
        llama_server_port=args.llama_server_port,
        allow_colab_port_8080=args.allow_colab_port_8080,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
