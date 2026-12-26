"""Offline unit tests for the P5 llama-server backend and GBNF grammar exporter."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from neural_compiler.bridge import (
    DEFAULT_LLAMA_SERVER_PORT,
    ExecutionResult,
    LlamaServerClient,
    LlamaServerConfig,
    LlamaServerError,
    LlamaServerSession,
    LlamaServerTimings,
    SamplingConfig,
    build_llama_server_command,
    is_colab_environment,
    make_llama_server_session_factory,
    select_safe_llama_server_port,
    summarize_llama_server_timings,
    validate_llama_server_url,
)
from neural_compiler.eval.harness import (
    Budgets,
    EvaluationHarness,
    IntegerChecker,
    Task,
)
from neural_compiler.ir import (
    DSL_INTRINSICS,
    export_dsl_gbnf,
    export_tool_call_gbnf,
    validate_gbnf_syntax,
)


class _MockLlamaServer:
    """In-process stdlib HTTP mock reproducing llama-server endpoints and timings."""

    def __init__(self, handler_fn):
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                outer.requests.append(("GET", self.path, None))
                status, body = handler_fn("GET", self.path, None)
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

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


def test_colab_port_8081_safety_and_command_builder() -> None:
    colab_env = {"COLAB_RELEASE_TAG": "release-colab-20260401"}
    plain_env: dict[str, str] = {}

    assert is_colab_environment(colab_env) is True
    assert is_colab_environment(plain_env) is False
    assert DEFAULT_LLAMA_SERVER_PORT == 8081
    assert select_safe_llama_server_port(8081, env=colab_env) == 8081
    assert select_safe_llama_server_port(8080, env=plain_env) == 8080

    with pytest.raises(ValueError, match="8080.*Colab"):
        select_safe_llama_server_port(8080, env=colab_env)
    assert select_safe_llama_server_port(
        8080, allow_colab_port_8080=True, env=colab_env
    ) == 8080

    assert (
        validate_llama_server_url("http://127.0.0.1:8081/", env=colab_env)
        == "http://127.0.0.1:8081"
    )
    with pytest.raises(ValueError, match="8080.*Colab"):
        validate_llama_server_url("http://localhost:8080", env=colab_env)
    with pytest.raises(ValueError, match="8080.*Colab"):
        validate_llama_server_url("http://127.0.0.1:8080", env=colab_env)
    # Non-loopback port 8080 is not blocked by local Colab proxy guard.
    assert (
        validate_llama_server_url("https://example.internal:8080", env=colab_env)
        == "https://example.internal:8080"
    )

    cmd = build_llama_server_command(
        "/models/qwen35.gguf",
        chat_template_file="/templates/nonthinking_chatml.jinja",
        alias="qwen35-4b",
        env=colab_env,
    )
    assert cmd[:6] == [
        "llama-server",
        "--model",
        "/models/qwen35.gguf",
        "--host",
        "127.0.0.1",
        "--port",
    ]
    assert cmd[6] == "8081"
    assert "--jinja" in cmd
    assert "--chat-template-file" in cmd
    assert "--alias" in cmd

    with pytest.raises(ValueError, match="Colab"):
        build_llama_server_command("/models/qwen35.gguf", port=8080, env=colab_env)


def test_llama_server_config_enforces_colab_guard_via_environ(monkeypatch) -> None:
    monkeypatch.setenv("COLAB_GPU", "L4")
    cfg = LlamaServerConfig()
    assert cfg.base_url == "http://127.0.0.1:8081"
    assert cfg.repeat_penalty == 1.0
    assert cfg.min_p == 0.0
    assert cfg.cache_prompt is True

    with pytest.raises(ValueError, match="8080"):
        LlamaServerConfig(base_url="http://127.0.0.1:8080")
    override_cfg = LlamaServerConfig(
        base_url="http://127.0.0.1:8080", allow_colab_port_8080=True
    )
    assert override_cfg.base_url == "http://127.0.0.1:8080"


def test_client_sends_non_destructive_defaults_grammar_and_parses_timings() -> None:
    def handler(method: str, path: str, payload: dict[str, Any] | None):
        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}
        if path == "/v1/completions":
            return 200, {
                "id": "cmpl-1",
                "id_slot": 0,
                "choices": [
                    {
                        "text": "Final answer: 42",
                        "finish_reason": "stop",
                        "tokens": [10, 11, 12],
                    }
                ],
                "timings": {
                    "prompt_n": 128,
                    "prompt_ms": 14.5,
                    "prompt_per_second": 8827.6,
                    "predicted_n": 3,
                    "predicted_ms": 9.0,
                    "predicted_per_second": 333.3,
                    "cache_n": 64,
                },
            }
        if path == "/v1/chat/completions":
            return 200, {
                "id": "chatcmpl-1",
                "id_slot": 0,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Final answer: 42"},
                        "finish_reason": "stop",
                    }
                ],
                "timings": {
                    "prompt_n": 32,
                    "prompt_ms": 3.25,
                    "predicted_n": 4,
                    "predicted_ms": 8.0,
                    "cache_n": 96,
                },
            }
        return 404, {"error": "not found"}

    grammar = export_dsl_gbnf()
    with _MockLlamaServer(handler) as mock:
        client = LlamaServerClient(LlamaServerConfig(base_url=mock.base_url))
        assert client.health() == {"status": "ok"}

        comp = client.complete(
            [1, 2, 3, 4],
            max_tokens=32,
            sampling=SamplingConfig(temperature=0.0, top_p=1.0),
            stop=("</tool_call>",),
            grammar=grammar,
        )
        assert comp.text == "Final answer: 42"
        assert comp.token_ids == (10, 11, 12)
        assert comp.slot_id == 0
        assert comp.timings.prompt_ms == pytest.approx(14.5)
        assert comp.timings.prompt_n == 128
        assert comp.timings.cache_n == 64
        assert comp.timings.prompt_cache_hit is True
        assert comp.timings.predicted_ms == pytest.approx(9.0)
        assert comp.timings.wall_ms >= 0.0

        chat = client.chat_complete(
            [{"role": "user", "content": "Compute 6*7."}],
            max_tokens=16,
            grammar=grammar,
        )
        assert chat.text == "Final answer: 42"
        assert chat.timings.prompt_ms == pytest.approx(3.25)
        assert chat.timings.cache_n == 96

        # Verify wire payload carried repeat_penalty=1.0, min_p=0.0, cache_prompt=True.
        _, comp_path, comp_body = mock.requests[1]
        assert comp_path == "/v1/completions"
        assert comp_body is not None
        assert comp_body["repeat_penalty"] == 1.0
        assert comp_body["min_p"] == 0.0
        assert comp_body["cache_prompt"] is True
        assert comp_body["id_slot"] == 0
        assert comp_body["grammar"] == grammar
        assert comp_body["stop"] == ["</tool_call>"]
        assert comp_body["prompt"] == [1, 2, 3, 4]
        assert comp_body["return_tokens"] is True

        _, chat_path, chat_body = mock.requests[2]
        assert chat_path == "/v1/chat/completions"
        assert chat_body is not None
        assert chat_body["repeat_penalty"] == 1.0
        assert chat_body["min_p"] == 0.0
        assert chat_body["cache_prompt"] is True
        assert chat_body["chat_template_kwargs"] == {"enable_thinking": False}

        summary = summarize_llama_server_timings([comp.timings, chat.timings])
        assert summary["turns"] == 2
        assert summary["prompt_ms_samples"] == 2
        assert summary["total_prompt_ms"] == pytest.approx(17.75)
        assert summary["total_cache_n"] == 160
        assert summary["cache_hit_turns"] == 2


def test_client_raises_structured_error_on_http_failure() -> None:
    def handler(method: str, path: str, payload: dict[str, Any] | None):
        return 503, {"error": {"message": "Loading model"}}

    with _MockLlamaServer(handler) as mock:
        client = LlamaServerClient(LlamaServerConfig(base_url=mock.base_url))
        with pytest.raises(LlamaServerError) as exc_info:
            client.health()
        assert exc_info.value.status_code == 503
        assert "Loading model" in exc_info.value.response_body


def test_llama_server_session_runs_multi_turn_evaluation_harness(tokenizer) -> None:
    turn_counter = {"n": 0}
    seen_prompts: list[list[int]] = []

    call_body = "<tool_call>\n<function=run>\n<parameter=code>\nprint(6 * 7)\n</parameter>\n</function>\n"
    final_body = "Final answer: 42"

    def handler(method: str, path: str, payload: dict[str, Any] | None):
        assert path == "/v1/completions" and payload is not None
        assert payload["repeat_penalty"] == 1.0
        assert payload["min_p"] == 0.0
        assert payload["cache_prompt"] is True
        seen_prompts.append(list(payload["prompt"]))
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            ids = tokenizer.encode(call_body, add_special_tokens=False)
            return 200, {
                "id_slot": 0,
                "choices": [
                    {
                        "text": call_body,
                        "tokens": ids,
                        "finish_reason": "stop",
                        "stopped_word": "</tool_call>",
                    }
                ],
                "timings": {
                    "prompt_n": len(payload["prompt"]),
                    "prompt_ms": 22.0,
                    "predicted_n": len(ids) + 1,
                    "predicted_ms": 18.0,
                    "cache_n": 0,
                },
            }
        ids = tokenizer.encode(final_body, add_special_tokens=False)
        return 200, {
            "id_slot": 0,
            "choices": [
                {
                    "text": final_body,
                    "tokens": ids,
                    "finish_reason": "stop",
                }
            ],
            "timings": {
                "prompt_n": 24,
                "prompt_ms": 2.5,
                "predicted_n": len(ids) + 1,
                "predicted_ms": 6.0,
                "cache_n": len(payload["prompt"]) - 24,
            },
        }

    sessions: list[LlamaServerSession] = []
    grammar = export_tool_call_gbnf(
        allowed_languages=("python",), allow_final_answer=True
    )
    with _MockLlamaServer(handler) as mock:
        client = LlamaServerClient(LlamaServerConfig(base_url=mock.base_url))
        factory = make_llama_server_session_factory(
            client,
            tokenizer,
            grammar=grammar,
            on_session=sessions.append,
        )
        harness = EvaluationHarness(
            tokenizer,
            factory,
            lambda: None,
            budgets=Budgets(calls=2),
            executor=lambda code, timeout=20: ExecutionResult("ok", "42\n", "", 0),
        )
        task = Task("p5-unit", "unit", "Compute 6*7.", IntegerChecker(42))
        result = harness.run(task, "python_tool")

    assert result.outcome == "correct", result
    assert result.answer == "Final answer: 42"
    assert len(result.calls) == 1
    assert result.calls[0].status == "ok"
    assert len(seen_prompts) == 2
    # Turn 2 prompt strictly extends Turn 1 prompt with generated tool call + tool response.
    assert seen_prompts[1][: len(seen_prompts[0])] == seen_prompts[0]
    assert len(seen_prompts[1]) > len(seen_prompts[0])
    assert len(sessions) == 1
    summary = sessions[0].timings_summary()
    assert summary["turns"] == 2
    assert summary["total_prompt_ms"] == pytest.approx(24.5)
    assert summary["cache_hit_turns"] == 1


def test_llama_server_session_handles_length_finish_reason(tokenizer) -> None:
    def handler(method: str, path: str, payload: dict[str, Any] | None):
        assert payload is not None
        max_toks = payload["max_tokens"]
        token_id = tokenizer.encode("a", add_special_tokens=False)[0]
        return 200, {
            "choices": [
                {
                    "text": "a" * max_toks,
                    "tokens": [token_id] * max_toks,
                    "finish_reason": "length",
                }
            ],
            "timings": {"prompt_n": len(payload["prompt"]), "prompt_ms": 5.0},
        }

    with _MockLlamaServer(handler) as mock:
        client = LlamaServerClient(LlamaServerConfig(base_url=mock.base_url))
        session = LlamaServerSession(client, tokenizer, [1, 2, 3])
        decoded = session.decode_until(4, lambda tid: False)
        assert decoded.reason == "length"
        assert len(decoded.token_ids) == 4
        assert session.turn_timings[0].prompt_ms == pytest.approx(5.0)
        assert session.turn_timings[0].prompt_cache_hit is False


def test_gbnf_exporters_are_syntactically_valid_and_aligned_with_dsl() -> None:
    dsl_gbnf = export_dsl_gbnf(allow_def=True, allow_comments=True)
    dsl_rules = validate_gbnf_syntax(dsl_gbnf)
    assert "root" in dsl_rules
    assert "dsl-program" in dsl_rules
    assert "dsl-def-stmt" in dsl_rules
    for intrinsic in DSL_INTRINSICS:
        assert f'"{intrinsic}"' in dsl_gbnf
    # Integer-only arithmetic: floor division `//` is present, single `/` operator is absent.
    assert '"//"' in dsl_gbnf
    assert '"/"' not in dsl_gbnf
    assert '"/="' not in dsl_gbnf

    dsl_no_def = export_dsl_gbnf(allow_def=False, allow_comments=False)
    no_def_rules = validate_gbnf_syntax(dsl_no_def)
    assert "dsl-def-stmt" not in no_def_rules
    assert '"#"' not in dsl_no_def

    # Single-tier Python tool-call grammar
    py_gbnf = export_tool_call_gbnf(allowed_languages=("python",))
    py_rules = validate_gbnf_syntax(py_gbnf)
    assert "tool-call" in py_rules and "final-answer" in py_rules
    assert "dsl-program" not in py_rules

    # Multi-tier router_plan + DSL-constrained grammar
    router_gbnf = export_tool_call_gbnf(
        allowed_languages=("python", "c", "dsl"),
        constrain_dsl=True,
        allow_plan_prefix=True,
        allow_final_answer=True,
    )
    router_rules = validate_gbnf_syntax(router_gbnf)
    assert "plan-line" in router_rules
    assert "dsl-program" in router_rules
    assert "dsl-params" in router_rules
    assert "generic-params" in router_rules
    assert '"python"' in router_gbnf and '"c"' in router_gbnf

    # Forced DSL without final answer
    forced_dsl = export_tool_call_gbnf(
        allowed_languages=("python", "c", "dsl"),
        forced_language="dsl",
        constrain_dsl=True,
        allow_final_answer=False,
    )
    forced_rules = validate_gbnf_syntax(forced_dsl)
    assert "dsl-program" in forced_rules
    assert "generic-params" not in forced_rules
    assert "final-answer" not in forced_rules

    # Invalid forced_language rejected
    with pytest.raises(ValueError, match="forced_language"):
        export_tool_call_gbnf(allowed_languages=("python",), forced_language="dsl")

    # Validator catches missing root, undefined non-terminal, direct left recursion, bad quotes
    with pytest.raises(ValueError, match="root"):
        validate_gbnf_syntax('a ::= "x"\n')
    with pytest.raises(ValueError, match="undefined"):
        validate_gbnf_syntax("root ::= missing-rule\n")
    with pytest.raises(ValueError, match="left-recursive"):
        validate_gbnf_syntax('root ::= root "a" | "a"\n')
    with pytest.raises(ValueError, match="unterminated string"):
        validate_gbnf_syntax('root ::= "unterminated\n')


def test_timings_summary_does_not_impute_missing_prompt_ms() -> None:
    empty_t = LlamaServerTimings.from_payload({}, wall_ms=12.0)
    assert empty_t.prompt_ms is None
    assert empty_t.cache_n is None
    assert empty_t.prompt_cache_hit is False
    summary = summarize_llama_server_timings([empty_t])
    assert summary["turns"] == 1
    assert summary["prompt_ms_samples"] == 0
    assert summary["total_prompt_ms"] is None
    assert summary["median_prompt_ms"] is None
    assert summary["total_wall_ms"] == pytest.approx(12.0)


def test_cli_export_gbnf_stdout_file_and_argument_guards(tmp_path, capsys) -> None:
    from neural_compiler.cli import main

    # 1. --export-gbnf dsl writes raw GBNF to stdout.
    rc = main(["--export-gbnf", "dsl"])
    assert rc == 0
    stdout_gbnf = capsys.readouterr().out
    rules = validate_gbnf_syntax(stdout_gbnf)
    assert "dsl-program" in rules and "tool-call" not in rules

    # 2. --export-gbnf tool_call with --output writes file atomically and prints JSON summary.
    out_gbnf = tmp_path / "router.gbnf"
    rc = main(
        [
            "--export-gbnf",
            "tool_call",
            "--languages",
            "python,c,dsl",
            "--constrain-dsl-grammar",
            "--prompt-mode",
            "router_plan",
            "--output",
            str(out_gbnf),
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["kind"] == "tool_call"
    assert summary["output"] == str(out_gbnf)
    written = out_gbnf.read_text(encoding="utf-8")
    written_rules = validate_gbnf_syntax(written)
    assert summary["rules"] == len(written_rules)
    assert "plan-line" in written_rules
    assert "dsl-program" in written_rules

    # 3. --export-gbnf tool_call supports --force-language.
    rc = main(
        [
            "--export-gbnf",
            "tool_call",
            "--languages",
            "python,c,dsl",
            "--force-language",
            "dsl",
            "--constrain-dsl-grammar",
        ]
    )
    assert rc == 0
    forced_gbnf = capsys.readouterr().out
    forced_rules = validate_gbnf_syntax(forced_gbnf)
    assert "dsl-program" in forced_rules
    assert "generic-params" not in forced_rules

    # 4. Invalid CLI combinations fail with exit code 2.
    for bad_argv in (
        ["--export-gbnf", "dsl", "--languages", "python"],
        ["--export-gbnf", "dsl", "--constrain-dsl-grammar"],
        ["--export-gbnf", "dsl", "--force-language", "dsl"],
        ["--export-gbnf", "dsl", "--prompt-mode", "router_plan"],
        ["--version", "--llama-server-url", "http://127.0.0.1:8081"],
        ["--version", "--llama-server-grammar", "auto"],
        [
            "--run-eval",
            str(tmp_path / "tasks.json"),
            "--model",
            "/fake/qwen",
            "--output",
            str(tmp_path / "out.json"),
            "--llama-server-url",
            "http://127.0.0.1:8081",
            "--dtype",
            "float16",
        ],
        [
            "--run-eval",
            str(tmp_path / "tasks.json"),
            "--model",
            "/fake/qwen",
            "--output",
            str(tmp_path / "out.json"),
            "--llama-server-url",
            "http://127.0.0.1:8081",
            "--lora",
            str(tmp_path / "adapter.safetensors"),
        ],
    ):
        with pytest.raises(SystemExit) as exc:
            main(bad_argv)
        assert exc.value.code == 2
        capsys.readouterr()


def test_cli_run_eval_with_llama_server_url_and_auto_grammar(
    tmp_path, tokenizer, monkeypatch, capsys
) -> None:
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod
    from neural_compiler.cli import main
    from neural_compiler.eval import (
        export_task_cohort,
        load_case_results,
        load_tasks,
        validate_references,
    )

    tasks_file = tmp_path / "tasks.json"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=0)
    with tasks_file.open(encoding="utf-8") as handle:
        loaded_tasks = load_tasks(handle)
    assert len(loaded_tasks) == 1

    # Mock tokenizer loader so no PyTorch model or HF Hub access happens.
    monkeypatch.setattr(
        eval_pkg,
        "load_local_tokenizer",
        lambda ref, **kw: tokenizer,
    )
    monkeypatch.setattr(
        runner_mod,
        "load_local_tokenizer",
        lambda ref, **kw: tokenizer,
    )

    seen_payloads: list[dict[str, Any]] = []

    def handler(method: str, path: str, payload: dict[str, Any] | None):
        assert path == "/v1/completions" and payload is not None
        seen_payloads.append(dict(payload))
        final_text = "Final answer: 1, 2"
        ids = tokenizer.encode(final_text, add_special_tokens=False)
        return 200, {
            "id_slot": 0,
            "choices": [
                {
                    "text": final_text,
                    "tokens": ids,
                    "finish_reason": "stop",
                }
            ],
            "timings": {
                "prompt_n": len(payload["prompt"]),
                "prompt_ms": 10.0,
                "predicted_n": len(ids) + 1,
                "predicted_ms": 4.0,
                "cache_n": 16 if len(seen_payloads) > 1 else 0,
            },
        }

    out_cases = tmp_path / "cases.json"
    with _MockLlamaServer(handler) as mock:
        rc = main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(out_cases),
                "--llama-server-url",
                mock.base_url,
                "--llama-server-grammar",
                "auto",
                "--current-best-langs",
                "python,c,dsl",
                "--prompt-mode",
                "router_plan",
                "--loop-breaker",
                "--max-generated-tokens",
                "64",
                "--max-calls",
                "1",
                "--wall-seconds",
                "30",
            ]
        )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert "llama_server_timings" in report
    timings = report["llama_server_timings"]
    assert timings["turns"] == 3
    assert timings["total_prompt_ms"] == pytest.approx(30.0)
    assert timings["cache_hit_turns"] == 2

    with out_cases.open(encoding="utf-8") as handle:
        saved = load_case_results(handle)
    assert len(saved) == 3
    ref_check = validate_references(loaded_tasks, saved)
    assert ref_check["records"] == 3
    assert ref_check["answer_checks"] == 3

    # Verify non-destructive defaults and path-scoped GBNF grammar forwarding:
    # Request 0: no_tool (unconstrained, no stop); Request 1: python_tool; Request 2: current_best (router_plan + dsl).
    assert len(seen_payloads) == 3
    for payload in seen_payloads:
        assert payload["repeat_penalty"] == 1.0
        assert payload["min_p"] == 0.0
        assert payload["cache_prompt"] is True
    assert "grammar" not in seen_payloads[0]
    assert "stop" not in seen_payloads[0]
    assert "grammar" in seen_payloads[1]
    assert "dsl-program" not in seen_payloads[1]["grammar"]
    assert "plan-line" in seen_payloads[1]["grammar"]
    assert seen_payloads[1]["stop"] == ["</tool_call>"]
    assert "grammar" in seen_payloads[2]
    assert "dsl-program" in seen_payloads[2]["grammar"]
    assert "plan-line" in seen_payloads[2]["grammar"]
    assert seen_payloads[2]["stop"] == ["</tool_call>"]


def test_cli_llama_server_custom_gbnf_file_and_colab_port_8080_guard(
    tmp_path, tokenizer, monkeypatch, capsys
) -> None:
    import neural_compiler.eval as eval_pkg
    import neural_compiler.eval.runner as runner_mod
    from neural_compiler.cli import main
    from neural_compiler.eval import export_task_cohort

    tasks_file = tmp_path / "tasks.json"
    export_task_cohort(tasks_file, families=("gcd_lcm_pair",), per_family=1, seed=0)

    # 1. Colab port 8080 fails closed before any network call.
    monkeypatch.setenv("COLAB_GPU", "L4")
    with pytest.raises(ValueError, match="8080.*Colab"):
        main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "blocked.json"),
                "--llama-server-url",
                "http://127.0.0.1:8080",
            ]
        )
    monkeypatch.delenv("COLAB_GPU", raising=False)

    # 2. Custom .gbnf file is validated and forwarded to tool-enabled paths only.
    custom_grammar = 'root ::= "Final answer: " [0-9]+\n'
    custom_path = tmp_path / "custom.gbnf"
    custom_path.write_text(custom_grammar, encoding="utf-8")

    monkeypatch.setattr(eval_pkg, "load_local_tokenizer", lambda ref, **kw: tokenizer)
    monkeypatch.setattr(runner_mod, "load_local_tokenizer", lambda ref, **kw: tokenizer)
    seen_grammars: list[str | None] = []

    def handler(method: str, path: str, payload: dict[str, Any] | None):
        assert payload is not None
        seen_grammars.append(payload.get("grammar"))
        ids = tokenizer.encode("Final answer: 1", add_special_tokens=False)
        return 200, {
            "choices": [{"text": "Final answer: 1", "tokens": ids, "finish_reason": "stop"}],
            "timings": {"prompt_n": 10, "prompt_ms": 1.0},
        }

    with _MockLlamaServer(handler) as mock:
        rc = main(
            [
                "--run-eval",
                str(tasks_file),
                "--model",
                "/fake/qwen",
                "--output",
                str(tmp_path / "custom_out.json"),
                "--llama-server-url",
                mock.base_url,
                "--llama-server-grammar",
                str(custom_path),
                "--max-generated-tokens",
                "8",
                "--max-calls",
                "1",
                "--wall-seconds",
                "30",
            ]
        )
    assert rc == 0
    capsys.readouterr()
    assert seen_grammars == [None, custom_grammar, custom_grammar]

