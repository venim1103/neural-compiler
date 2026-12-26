"""Tests for the reproducible GPU/CPU serving-comparison benchmark script."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import torch

from neural_compiler.bridge import ExecutionResult
from neural_compiler.bridge.session import LiveSession, _snapshot_bytes
from neural_compiler.cli import main as cli_main
from neural_compiler.eval import load_case_results, load_serving_results


def _load_serving_benchmark_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_serving.py"
    spec = importlib.util.spec_from_file_location("benchmark_serving", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_serving"] = module
    spec.loader.exec_module(module)
    return module


def test_benchmark_serving_dry_run_and_argument_guards(
    tmp_path: Path, capsys
) -> None:
    mod = _load_serving_benchmark_module()

    rc = mod.main(
        [
            "--dry-run",
            "--model",
            "/local/qwen35-4b",
            "--families",
            "gcd_lcm_pair",
            "--per-family",
            "2",
            "--modes",
            "live,prefix,full",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["environment"]["tasks"] == 2
    assert payload["environment"]["modes"] == [
        "live_pause_resume",
        "prefix_cached_resubmission",
        "full_reprefill_resubmission",
    ]

    for argv, expected in (
        ([], "--output is required"),
        (
            ["--dry-run", "--omit-logits", "--check-logits"],
            "--omit-logits cannot be combined with --check-logits",
        ),
        (["--dry-run", "--no-merge-lora"], "--no-merge-lora requires --lora"),
        (["--dry-run", "--max-store-mb", "0"], "--max-store-mb"),
        (["--dry-run", "--max-checkpoint-mb", "0"], "--max-checkpoint-mb"),
        (["--dry-run", "--warmup-cases", "-1"], "--warmup-cases"),
    ):
        with pytest.raises(SystemExit) as exc:
            mod.main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err

    with pytest.raises(ValueError, match="Unknown serving mode"):
        mod.resolve_serving_modes("live,bogus")
    with pytest.raises(ValueError, match="Duplicate serving mode"):
        mod.resolve_serving_modes("live,live_pause_resume")
    with pytest.raises(ValueError, match="not a directory"):
        mod.main(["--output", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="Output directory"):
        mod.main(["--output", str(tmp_path / "missing" / "out.json")])


def test_benchmark_serving_end_to_end_schema_v1_and_cli_replay(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
) -> None:
    mod = _load_serving_benchmark_module()
    monkeypatch.setattr(
        mod,
        "load_local_causal_lm",
        lambda ref, **kw: (tokenizer, copy.deepcopy(hybrid_model).eval()),
    )
    monkeypatch.setattr(
        mod,
        "execute_program",
        lambda lang, code, policy, timeout=20.0: ExecutionResult("ok", "42\n", "", 0),
    )

    # Script deterministic one-tool-call + final-answer completions so every mode
    # exercises tool-call pause/checkpoint/resume and ends on an exact boundary.
    call_ids = tokenizer.encode(
        "<tool_call>\n<function=run>\n<parameter=code>\nprint(42)\n"
        "</parameter>\n</function>\n</tool_call>",
        add_special_tokens=False,
    )
    answer_ids = tokenizer.encode("Final answer: 42<|im_end|>", add_special_tokens=False)
    tool_resp_end = tokenizer.encode("</tool_response>", add_special_tokens=False)[0]

    def fake_next_token(self: LiveSession) -> int:
        # Count generated tokens in the current turn (trailing 1s in _loss_mask),
        # which stays identical across live, prefix-cached, and full-reprefill modes.
        turn_offset = 0
        for bit in reversed(self._loss_mask):
            if bit == 1:
                turn_offset += 1
            else:
                break
        active_ids = answer_ids if tool_resp_end in self._tokens else call_ids
        if turn_offset < len(active_ids):
            return active_ids[turn_offset]
        return tokenizer.eos_token_id

    monkeypatch.setattr(LiveSession, "_next_token", fake_next_token)

    tasks_out = tmp_path / "serving_tasks.json"
    cases_out = tmp_path / "serving_cases.json"
    summary_out = tmp_path / "serving_summary.json"

    rc = mod.main(
        [
            "--model",
            "/fake/qwen35-4b",
            "--dtype",
            "float32",
            "--device-map",
            "cpu",
            "--families",
            "gcd_lcm_pair",
            "--per-family",
            "1",
            "--seed",
            "5",
            "--warmup-cases",
            "1",
            "--max-generated-tokens",
            "128",
            "--max-calls",
            "2",
            "--wall-seconds",
            "30",
            "--check-logits",
            "--tasks-out",
            str(tasks_out),
            "--output",
            str(cases_out),
            "--summary-out",
            str(summary_out),
        ]
    )
    assert rc == 0
    table = capsys.readouterr().out
    assert "Serving Strategy Comparison" in table
    assert "live_pause_resume" in table
    assert "prefix_cached_resubmission" in table
    assert "full_reprefill_resubmission" in table
    assert "mean_elapsed_delta=n/a" not in table
    assert "Boundary Token & Logit Agreement" in table

    assert tasks_out.is_file() and cases_out.is_file() and summary_out.is_file()
    saved_summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert saved_summary["schema_version"] == 1
    assert saved_summary["serving_summary"]["paired_cases"] == 1
    assert saved_summary["serving_summary"]["logit_validation"]["cache_live_exact_pairs"] == 1
    assert saved_summary["logit_diagnostics"]["prefix_vs_live"]["exact_logit_tensor_matches"] == 1

    # Saved schema-v1 evidence replays cleanly through the public CLI with strict logit checks.
    replay_rc = cli_main(
        [
            "--serving-report",
            str(cases_out),
            "--eval-tasks",
            str(tasks_out),
            "--check-serving-logits",
        ]
    )
    assert replay_rc == 0
    replay_payload = json.loads(capsys.readouterr().out)
    assert replay_payload["paired_cases"] == 1
    assert replay_payload["logit_validation"]["cache_live_exact_pairs"] == 1
    assert replay_payload["reference_validation"]["tasks"] == 1

    # --omit-logits saves valid schema-v1 serving_cases with null logits (replayable without --check-serving-logits).
    compact_out = tmp_path / "compact_cases.json"
    rc_compact = mod.main(
        [
            "--model",
            "/fake/qwen35-4b",
            "--dtype",
            "float32",
            "--device-map",
            "cpu",
            "--tasks",
            str(tasks_out),
            "--warmup-cases",
            "0",
            "--max-generated-tokens",
            "128",
            "--max-calls",
            "2",
            "--wall-seconds",
            "30",
            "--omit-logits",
            "--format",
            "json",
            "--output",
            str(compact_out),
        ]
    )
    assert rc_compact == 0
    compact_json = json.loads(capsys.readouterr().out)
    assert compact_json["omit_logits"] is True
    with compact_out.open(encoding="utf-8") as handle:
        loaded = load_serving_results(handle, include_logits=True)
    assert len(loaded) == 3
    assert all(row.final_logits is None for row in loaded)

    replay_compact_rc = cli_main(
        ["--serving-report", str(compact_out), "--eval-tasks", str(tasks_out)]
    )
    assert replay_compact_rc == 0
    assert json.loads(capsys.readouterr().out)["paired_cases"] == 1


def test_snapshot_bytes_rejects_meta_and_grad_tensors(hybrid_model) -> None:
    session = LiveSession(hybrid_model, [1, 2, 3])
    assert session.cache is not None
    grad_logits = session.logits.clone().requires_grad_(True)
    with pytest.raises(ValueError, match="cpu, cuda, or mps"):
        _snapshot_bytes(session.cache, grad_logits)

    meta_logits = torch.empty((1, 8), device="meta")
    with pytest.raises(ValueError, match="cpu, cuda, or mps"):
        _snapshot_bytes(session.cache, meta_logits)


def test_benchmark_serving_dry_run_records_prompt_mode(capsys) -> None:
    mod = _load_serving_benchmark_module()
    rc = mod.main(
        [
            "--dry-run",
            "--per-family",
            "1",
            "--prompt-mode",
            "compiler",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["environment"]["prompt_mode"] == "compiler"


class _MockLlamaServer:
    """In-process stdlib HTTP mock for benchmark_serving P5 tests."""

    def __init__(self, handler_fn):
        outer = self
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                outer.requests.append(("POST", self.path, payload))
                status, body = handler_fn("POST", self.path, payload)
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockLlamaServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def test_benchmark_serving_llama_server_dry_run_and_guards(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    mod = _load_serving_benchmark_module()

    # 1. Side-by-side dry run records llama_server URL + grammar alongside PyTorch modes.
    rc = mod.main(
        [
            "--dry-run",
            "--families",
            "gcd_lcm_pair",
            "--per-family",
            "1",
            "--modes",
            "live,prefix",
            "--prompt-mode",
            "router_plan",
            "--llama-server-url",
            "http://127.0.0.1:8081",
            "--llama-server-grammar",
            "auto",
            "--llama-cases-out",
            str(tmp_path / "llama_cases.json"),
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["environment"]["llama_server_url"] == "http://127.0.0.1:8081"
    assert plan["environment"]["llama_server_grammar"] == "auto"
    assert plan["environment"]["llama_server_only"] is False
    assert plan["environment"]["modes"] == [
        "live_pause_resume",
        "prefix_cached_resubmission",
    ]
    assert plan["llama_cases_out"] == str(tmp_path / "llama_cases.json")

    # 2. Standalone --llama-server-only dry run clears PyTorch mode/dtype fields.
    rc_only = mod.main(
        [
            "--dry-run",
            "--families",
            "gcd_lcm_pair",
            "--per-family",
            "1",
            "--llama-server-url",
            "http://127.0.0.1:8081",
            "--llama-server-only",
        ]
    )
    assert rc_only == 0
    only_plan = json.loads(capsys.readouterr().out)
    assert only_plan["environment"]["llama_server_only"] is True
    assert only_plan["environment"]["modes"] == []
    assert only_plan["environment"]["dtype"] is None
    assert only_plan["environment"]["device_map"] is None

    # 3. CLI argument guards fail with exit code 2.
    for argv, expected in (
        (
            ["--dry-run", "--llama-server-grammar", "auto"],
            "--llama-server-grammar requires --llama-server-url",
        ),
        (
            ["--dry-run", "--llama-server-only"],
            "--llama-server-only requires --llama-server-url",
        ),
        (
            ["--dry-run", "--llama-cases-out", str(tmp_path / "c.json")],
            "--llama-cases-out requires --llama-server-url",
        ),
        (
            [
                "--dry-run",
                "--llama-server-url",
                "http://127.0.0.1:8081",
                "--llama-server-only",
                "--output",
                str(tmp_path / "s.json"),
            ],
            "cannot be combined with --llama-server-only",
        ),
        (
            [
                "--dry-run",
                "--llama-server-url",
                "http://127.0.0.1:8081",
                "--llama-server-only",
                "--check-logits",
            ],
            "--check-logits cannot be combined with --llama-server-only",
        ),
        (
            [
                "--dry-run",
                "--llama-server-url",
                "http://127.0.0.1:8081",
                "--llama-server-only",
                "--omit-logits",
            ],
            "--omit-logits cannot be combined with --llama-server-only",
        ),
        (
            [
                "--dry-run",
                "--llama-server-url",
                "http://127.0.0.1:8081",
                "--llama-server-only",
                "--lora",
                str(tmp_path / "a.safetensors"),
            ],
            "--lora cannot be combined with --llama-server-only",
        ),
    ):
        with pytest.raises(SystemExit) as exc:
            mod.main(argv)
        assert exc.value.code == 2
        assert expected in capsys.readouterr().err

    # 4. Grammar & Colab port-8080 validation fail closed even in --dry-run.
    with pytest.raises(ValueError, match="dsl is not supported"):
        mod.main(
            [
                "--dry-run",
                "--llama-server-url",
                "http://127.0.0.1:8081",
                "--llama-server-grammar",
                "dsl",
            ]
        )
    with pytest.raises(FileNotFoundError, match="--llama-server-grammar file not found"):
        mod.main(
            [
                "--dry-run",
                "--llama-server-url",
                "http://127.0.0.1:8081",
                "--llama-server-grammar",
                str(tmp_path / "missing.gbnf"),
            ]
        )
    monkeypatch.setenv("COLAB_GPU", "L4")
    with pytest.raises(ValueError, match="8080.*Colab"):
        mod.main(
            [
                "--dry-run",
                "--llama-server-url",
                "http://127.0.0.1:8080",
            ]
        )
    monkeypatch.delenv("COLAB_GPU", raising=False)


def test_benchmark_serving_side_by_side_pytorch_vs_llama_server(
    tmp_path: Path, tokenizer, hybrid_model, monkeypatch, capsys
) -> None:
    mod = _load_serving_benchmark_module()
    monkeypatch.setattr(
        mod,
        "load_local_causal_lm",
        lambda ref, **kw: (tokenizer, copy.deepcopy(hybrid_model).eval()),
    )
    monkeypatch.setattr(
        mod,
        "execute_program",
        lambda lang, code, policy, timeout=20.0: ExecutionResult("ok", "42\n", "", 0),
    )

    call_text = (
        "<tool_call>\n<function=run>\n<parameter=code>\nprint(42)\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    call_ids = tokenizer.encode(call_text, add_special_tokens=False)
    answer_text = "Final answer: 42"
    answer_ids = tokenizer.encode(answer_text + "<|im_end|>", add_special_tokens=False)
    answer_ids_no_eos = tokenizer.encode(answer_text, add_special_tokens=False)
    tool_resp_end = tokenizer.encode("</tool_response>", add_special_tokens=False)[0]

    def fake_next_token(self: LiveSession) -> int:
        turn_offset = 0
        for bit in reversed(self._loss_mask):
            if bit == 1:
                turn_offset += 1
            else:
                break
        active_ids = answer_ids if tool_resp_end in self._tokens else call_ids
        if turn_offset < len(active_ids):
            return active_ids[turn_offset]
        return tokenizer.eos_token_id

    monkeypatch.setattr(LiveSession, "_next_token", fake_next_token)

    seen_payloads: list[dict[str, Any]] = []

    def handler(method: str, path: str, payload: dict[str, Any] | None):
        assert path == "/v1/completions" and payload is not None
        seen_payloads.append(dict(payload))
        prompt_tokens = payload["prompt"]
        assert isinstance(prompt_tokens, list)
        if tool_resp_end in prompt_tokens:
            return 200, {
                "id_slot": 0,
                "choices": [
                    {
                        "text": answer_text,
                        "tokens": answer_ids_no_eos,
                        "finish_reason": "stop",
                    }
                ],
                "timings": {
                    "prompt_n": 18,
                    "prompt_ms": 4.5,
                    "predicted_n": len(answer_ids_no_eos) + 1,
                    "predicted_ms": 6.0,
                    "cache_n": len(prompt_tokens) - 18,
                },
            }
        return 200, {
            "id_slot": 0,
            "choices": [
                {
                    "text": call_text,
                    "tokens": call_ids,
                    "finish_reason": "stop",
                    "stopped_word": "</tool_call>",
                }
            ],
            "timings": {
                "prompt_n": len(prompt_tokens),
                "prompt_ms": 15.5,
                "predicted_n": len(call_ids),
                "predicted_ms": 12.0,
                "cache_n": 0,
            },
        }

    tasks_out = tmp_path / "serving_tasks.json"
    cases_out = tmp_path / "serving_cases.json"
    llama_cases_out = tmp_path / "llama_cases.json"
    summary_out = tmp_path / "serving_summary.json"

    with _MockLlamaServer(handler) as mock:
        rc = mod.main(
            [
                "--model",
                "/fake/qwen35-4b",
                "--dtype",
                "float32",
                "--device-map",
                "cpu",
                "--families",
                "gcd_lcm_pair",
                "--per-family",
                "1",
                "--seed",
                "5",
                "--prompt-mode",
                "router_plan",
                "--warmup-cases",
                "1",
                "--max-generated-tokens",
                "128",
                "--max-calls",
                "2",
                "--wall-seconds",
                "30",
                "--llama-server-url",
                mock.base_url,
                "--llama-server-grammar",
                "auto",
                "--tasks-out",
                str(tasks_out),
                "--output",
                str(cases_out),
                "--llama-cases-out",
                str(llama_cases_out),
                "--summary-out",
                str(summary_out),
            ]
        )
    assert rc == 0
    table = capsys.readouterr().out
    assert "Serving Strategy Comparison" in table
    assert "P5 llama-server Serving Telemetry" in table
    assert "Paired Deltas (llama-server vs. PyTorch)" in table
    assert "prompt_ms=20.0ms" in table

    # 1 warmup case (2 turns) + 1 timed case (2 turns) = 4 HTTP calls total.
    assert len(seen_payloads) == 4
    for payload in seen_payloads:
        assert payload["repeat_penalty"] == 1.0
        assert payload["min_p"] == 0.0
        assert payload["cache_prompt"] is True
        assert payload["stop"] == ["</tool_call>"]
        assert "plan-line" in payload["grammar"]
        assert "dsl-program" not in payload["grammar"]

    saved = json.loads(summary_out.read_text(encoding="utf-8"))
    ls = saved["llama_server"]
    # Warmup timings must NOT contaminate timed telemetry.
    assert ls["timings"]["turns"] == 2
    assert ls["timings"]["prompt_ms_samples"] == 2
    assert ls["timings"]["total_prompt_ms"] == pytest.approx(20.0)
    assert ls["timings"]["median_prompt_ms"] == pytest.approx(10.0)
    assert ls["timings"]["total_predicted_ms"] == pytest.approx(18.0)
    assert ls["timings"]["cache_hit_turns"] == 1
    assert ls["reference_validation"]["records"] == 1

    paired = ls["paired_vs_pytorch"]
    for mode in (
        "live_pause_resume",
        "prefix_cached_resubmission",
        "full_reprefill_resubmission",
    ):
        delta = paired[f"llama_server_vs_{mode}"]
        assert delta["pairs"] == 1
        assert delta["accuracy_delta"] == pytest.approx(0.0)
        assert delta["exact_token_history_matches"] == 1
        assert delta["speedup_ratio"] is not None and delta["speedup_ratio"] > 0.0

    # PyTorch schema-v1 serving_cases and llama_cases both load/replay cleanly.
    replay_rc = cli_main(
        ["--serving-report", str(cases_out), "--eval-tasks", str(tasks_out)]
    )
    assert replay_rc == 0
    assert json.loads(capsys.readouterr().out)["paired_cases"] == 1
    with llama_cases_out.open(encoding="utf-8") as handle:
        loaded_llama = load_case_results(handle)
    assert len(loaded_llama) == 1
    assert loaded_llama[0].path == "python_tool"


def test_benchmark_serving_llama_server_only_skips_pytorch_and_preserves_missing_prompt_ms(
    tmp_path: Path, tokenizer, monkeypatch, capsys
) -> None:
    mod = _load_serving_benchmark_module()

    def _forbid_pytorch(*args, **kwargs):
        raise AssertionError("load_local_causal_lm must not be called in --llama-server-only mode")

    monkeypatch.setattr(mod, "load_local_causal_lm", _forbid_pytorch)
    monkeypatch.setattr(mod, "load_local_tokenizer", lambda ref, **kw: tokenizer)

    custom_grammar = 'root ::= "Final answer: " [0-9]+\n'
    custom_path = tmp_path / "custom.gbnf"
    custom_path.write_text(custom_grammar, encoding="utf-8")

    seen_grammars: list[str | None] = []

    def handler(method: str, path: str, payload: dict[str, Any] | None):
        assert payload is not None
        seen_grammars.append(payload.get("grammar"))
        ids = tokenizer.encode("Final answer: 1", add_special_tokens=False)
        # Deliberately omit timings.prompt_ms to verify non-imputation.
        return 200, {
            "choices": [{"text": "Final answer: 1", "tokens": ids, "finish_reason": "stop"}],
            "timings": {},
        }

    summary_out = tmp_path / "llama_only_summary.json"
    with _MockLlamaServer(handler) as mock:
        rc = mod.main(
            [
                "--model",
                "/fake/qwen35-4b",
                "--families",
                "gcd_lcm_pair",
                "--per-family",
                "1",
                "--warmup-cases",
                "0",
                "--max-generated-tokens",
                "64",
                "--max-calls",
                "1",
                "--wall-seconds",
                "30",
                "--llama-server-url",
                mock.base_url,
                "--llama-server-grammar",
                str(custom_path),
                "--llama-server-only",
                "--summary-out",
                str(summary_out),
            ]
        )
    assert rc == 0
    table = capsys.readouterr().out
    assert "Backend: llama-server" in table
    assert "P5 llama-server Serving Telemetry" in table
    assert "prompt_ms=n/a" in table
    assert seen_grammars == [custom_grammar]

    saved = json.loads(summary_out.read_text(encoding="utf-8"))
    assert saved["serving_summary"] is None
    assert saved["serving_cases_path"] is None
    assert saved["llama_server"]["timings"]["turns"] == 1
    assert saved["llama_server"]["timings"]["prompt_ms_samples"] == 0
    assert saved["llama_server"]["timings"]["total_prompt_ms"] is None
    assert saved["llama_server"]["timings"]["median_prompt_ms"] is None
    assert saved["llama_server"]["paired_vs_pytorch"] == {}


