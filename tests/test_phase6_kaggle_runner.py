"""Offline deterministic tests for Phase 6: Kaggle GPU runner & zero-tunnel Ollama bridge."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic import BaseModel, SecretStr

from trialmatch.config import Settings
from trialmatch.gateway import ContextBundle, LLMGateway
from trialmatch.kaggle_runner import (
    KaggleRunner,
    extract_sentinel_json,
    make_kaggle_ollama_caller,
    redact_proxy_url,
    validate_model_name,
)


class _DummyResponse(BaseModel):
    answer: str


class _FakeWebSocket:
    """Minimal async context manager simulating Jupyter Kernel Channels WebSocket."""

    def __init__(self, frames_factory: Any) -> None:
        self._frames_factory = frames_factory
        self._frames: list[str] = []
        self._idx = 0
        self.sent: list[dict[str, Any]] = []

    async def __aenter__(self) -> _FakeWebSocket:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def send(self, data: str) -> None:
        req = json.loads(data)
        self.sent.append(req)
        msg_id = req["header"]["msg_id"]
        self._frames = [json.dumps(f) for f in self._frames_factory(msg_id, req["content"]["code"])]

    async def recv(self) -> str:
        if self._idx >= len(self._frames):
            raise AssertionError("FakeWebSocket exhausted before status=idle.")
        frame = self._frames[self._idx]
        self._idx += 1
        return frame


def _fake_ws_connect(frames_factory: Any) -> Any:
    ws_instances: list[_FakeWebSocket] = []

    def _connect(uri: str, **kwargs: Any) -> _FakeWebSocket:
        ws = _FakeWebSocket(frames_factory)
        ws_instances.append(ws)
        return ws

    _connect.instances = ws_instances  # type: ignore[attr-defined]
    return _connect


def test_missing_kaggle_proxy_url_fails_closed() -> None:
    cfg = Settings(kaggle_proxy_url=SecretStr(""))
    with pytest.raises(RuntimeError, match="KAGGLE_PROXY_URL is required"):
        KaggleRunner(settings=cfg)


def test_redact_proxy_url_masks_jwt() -> None:
    raw = "https://kkb-production.jupyter-proxy.kaggle.net/k/12345/eyJhbGciOiJIUzI1NiJ9.secret/proxy"
    redacted = redact_proxy_url(raw)
    assert "eyJhbGciOiJIUzI1NiJ9.secret" not in redacted
    assert redacted == "https://kkb-production.jupyter-proxy.kaggle.net/k/12345/<REDACTED>/proxy"


def test_validate_model_name_rejects_shell_metacharacters() -> None:
    assert validate_model_name("qwen2.5:7b") == "qwen2.5:7b"
    assert validate_model_name("hf.co/org/model:Q4_K_M") == "hf.co/org/model:Q4_K_M"
    with pytest.raises(ValueError, match="Invalid Ollama model name"):
        validate_model_name("qwen2.5; rm -rf /")
    with pytest.raises(ValueError, match="Invalid Ollama model name"):
        validate_model_name("model $(whoami)")


@respx.mock
async def test_get_kernel_id_sessions_fallback_and_proxy_heal() -> None:
    initial = "https://kkb.kaggle.net/k/100/old-jwt/proxy"
    healed = "https://kkb.kaggle.net/k/100/new-jwt/proxy"
    respx.get(f"{initial}/api/sessions").mock(
        return_value=httpx.Response(
            200,
            json=[],
            headers={"set-cookie": "session=/k/100/new-jwt/proxy; Path=/"},
        )
    )
    respx.get(f"{healed}/api/kernels").mock(
        return_value=httpx.Response(200, json=[{"id": "kernel-abc"}])
    )
    runner = KaggleRunner(proxy_url=initial)
    kid = await runner.get_kernel_id()
    assert kid == "kernel-abc"
    assert runner.redacted_proxy_url == "https://kkb.kaggle.net/k/100/<REDACTED>/proxy"
    assert "new-jwt" not in runner.redacted_proxy_url


async def test_execute_code_streams_stdout_stderr_and_errors() -> None:
    def _ok_frames(msg_id: str, code: str) -> list[dict[str, Any]]:
        return [
            {"parent_header": {"msg_id": "other"}, "msg_type": "stream", "content": {"name": "stdout", "text": "IGNORE"}},
            {"parent_header": {"msg_id": msg_id}, "msg_type": "stream", "content": {"name": "stdout", "text": "hello\n"}},
            {"parent_header": {"msg_id": msg_id}, "msg_type": "stream", "content": {"name": "stderr", "text": "warn\n"}},
            {"parent_header": {"msg_id": msg_id}, "msg_type": "execute_result", "content": {"data": {"text/plain": "42"}}},
            {"parent_header": {"msg_id": msg_id}, "msg_type": "status", "content": {"execution_state": "idle"}},
        ]

    runner = KaggleRunner(
        proxy_url="https://kkb.kaggle.net/k/1/jwt/proxy",
        kernel_id="k-1",
        ws_connect=_fake_ws_connect(_ok_frames),
    )
    res = await runner.execute_code("print('hello'); 42")
    assert res.ok
    assert res.stdout == "hello\n42"
    assert res.stderr == "warn\n"

    def _err_frames(msg_id: str, code: str) -> list[dict[str, Any]]:
        return [
            {"parent_header": {"msg_id": msg_id}, "msg_type": "error", "content": {"ename": "ValueError", "evalue": "boom"}},
            {"parent_header": {"msg_id": msg_id}, "msg_type": "status", "content": {"execution_state": "idle"}},
        ]

    err_runner = KaggleRunner(
        proxy_url="https://kkb.kaggle.net/k/1/jwt/proxy",
        kernel_id="k-1",
        ws_connect=_fake_ws_connect(_err_frames),
    )
    err_res = await err_runner.execute_code("raise ValueError('boom')")
    assert not err_res.ok
    assert err_res.error == "ValueError: boom"


@respx.mock
async def test_push_and_pull_file_via_contents_api(tmp_path: Path) -> None:
    proxy = "https://kkb.kaggle.net/k/7/secret/proxy"
    src = tmp_path / "patient.json"
    raw_bytes = b'{"patient_id":"p1"}'
    src.write_bytes(raw_bytes)
    dst = tmp_path / "out" / "patient.json"

    put_route = respx.put(f"{proxy}/api/contents/work/patient.json").mock(
        return_value=httpx.Response(201, json={"path": "work/patient.json"})
    )
    respx.get(f"{proxy}/api/contents/work/patient.json").mock(
        return_value=httpx.Response(
            200,
            json={"format": "base64", "content": base64.b64encode(raw_bytes).decode("ascii")},
        )
    )

    runner = KaggleRunner(proxy_url=proxy, kernel_id="k-7")
    await runner.push_file(src, "work/patient.json")
    assert put_route.called
    saved_payload = json.loads(put_route.calls[0].request.content)
    assert saved_payload["format"] == "base64"
    assert base64.b64decode(saved_payload["content"]) == raw_bytes

    out = await runner.pull_file("work/patient.json", dst)
    assert out == dst
    assert dst.read_bytes() == raw_bytes


async def test_kaggle_ollama_caller_integrates_with_llm_gateway() -> None:
    def _ollama_frames(msg_id: str, code: str) -> list[dict[str, Any]]:
        body = json.dumps({"message": {"content": '{"answer":"ok"}'}})
        return [
            {
                "parent_header": {"msg_id": msg_id},
                "msg_type": "stream",
                "content": {"name": "stdout", "text": f"__TM_JSON_START__{body}__TM_JSON_END__\n"},
            },
            {"parent_header": {"msg_id": msg_id}, "msg_type": "status", "content": {"execution_state": "idle"}},
        ]

    cfg = Settings(
        llm_provider="kaggle",
        fast_model="qwen2.5:7b",
        llm_privacy_mode="full_consent",
        clinical_data_external_llm_consent=True,
        kaggle_proxy_url=SecretStr("https://kkb.kaggle.net/k/123/secret-jwt/proxy"),
        kaggle_kernel_id="k-1",
    )
    runner = KaggleRunner(settings=cfg, ws_connect=_fake_ws_connect(_ollama_frames))
    gateway = LLMGateway(settings=cfg, caller=make_kaggle_ollama_caller(runner))
    parsed = await gateway.invoke_structured(
        ContextBundle(system="Return JSON", patient="synth"),
        _DummyResponse,
        contains_phi=True,
        node_name="kaggle_test",
    )
    assert parsed.answer == "ok"


async def test_kaggle_provider_still_blocks_unconsented_phi() -> None:
    def _ollama_frames(msg_id: str, code: str) -> list[dict[str, Any]]:
        body = json.dumps({"message": {"content": '{"answer":"ok"}'}})
        return [
            {
                "parent_header": {"msg_id": msg_id},
                "msg_type": "stream",
                "content": {"name": "stdout", "text": f"__TM_JSON_START__{body}__TM_JSON_END__"},
            },
            {"parent_header": {"msg_id": msg_id}, "msg_type": "status", "content": {"execution_state": "idle"}},
        ]

    proxy = SecretStr("https://kkb.kaggle.net/k/123/secret-jwt/proxy")
    for mode, consent in [("local_only", False), ("full_consent", False)]:
        cfg = Settings(
            llm_provider="kaggle",
            llm_privacy_mode=mode,  # type: ignore[arg-type]
            clinical_data_external_llm_consent=consent,
            kaggle_proxy_url=proxy,
            kaggle_kernel_id="k-1",
        )
        runner = KaggleRunner(settings=cfg, ws_connect=_fake_ws_connect(_ollama_frames))
        gateway = LLMGateway(settings=cfg, caller=make_kaggle_ollama_caller(runner))
        with pytest.raises(RuntimeError):
            await gateway.invoke_structured(
                ContextBundle(system="Return JSON", patient="phi"),
                _DummyResponse,
                contains_phi=True,
            )
        # Non-PHI synthetic payloads are allowed
        ok = await gateway.invoke_structured(
            ContextBundle(system="Return JSON", patient="synthetic"),
            _DummyResponse,
            contains_phi=False,
        )
        assert ok.answer == "ok"


@respx.mock
async def test_ollama_direct_http_gateway_call() -> None:
    respx.post("http://127.0.0.1:11434/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": '{"answer":"local-ok"}'}})
    )
    cfg = Settings(llm_provider="ollama", ollama_base_url="http://127.0.0.1:11434", fast_model="llama3.1")
    gateway = LLMGateway(settings=cfg)
    parsed = await gateway.invoke_structured(
        ContextBundle(system="Return JSON", patient="patient"),
        _DummyResponse,
        contains_phi=True,
    )
    assert parsed.answer == "local-ok"


def test_extract_sentinel_json_raises_when_missing() -> None:
    with pytest.raises(RuntimeError, match="sentinel"):
        extract_sentinel_json("no markers here")
