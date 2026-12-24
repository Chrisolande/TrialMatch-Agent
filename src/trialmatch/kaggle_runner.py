"""Library-first async Kaggle Jupyter WebSocket runner and zero-tunnel Ollama bridge."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import websockets.asyncio.client
from loguru import logger

from trialmatch.config import Settings, get_settings

MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
PROXY_PATH_RE = re.compile(r"(/k/\d+/)([^/;,\s]+)(/proxy)")
JSON_START = "__TM_JSON_START__"
JSON_END = "__TM_JSON_END__"

RawCaller = Callable[[list[dict[str, str]], str], Awaitable[str]]


def redact_proxy_url(url: str) -> str:
    """Mask Kaggle JWT proxy token before logging or raising error messages."""
    return PROXY_PATH_RE.sub(r"\1<REDACTED>\3", url)


def validate_model_name(model: str) -> str:
    """Validate an Ollama model identifier to prevent injection."""
    cleaned = model.strip()
    if not MODEL_NAME_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Ollama model name: {cleaned!r}")
    return cleaned


def extract_sentinel_json(stdout: str) -> dict[str, Any]:
    """Parse the last JSON object wrapped between sentinel markers."""
    end_idx = stdout.rfind(JSON_END)
    if end_idx == -1:
        raise RuntimeError("Remote Kaggle execution did not emit expected JSON sentinel.")
    start_idx = stdout.rfind(JSON_START, 0, end_idx)
    if start_idx == -1:
        raise RuntimeError("Remote Kaggle execution did not emit JSON start sentinel.")
    payload = stdout[start_idx + len(JSON_START) : end_idx].strip()
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON payload from Kaggle kernel: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from Kaggle kernel, got {type(parsed).__name__}")
    return parsed


@dataclass(frozen=True)
class KaggleExecResult:
    """Result captured from a single Jupyter Kernel Channels execute_request."""

    stdout: str
    stderr: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class KaggleRunner:
    """Async Jupyter REST + WebSocket client for running workloads on Kaggle GPUs."""

    def __init__(
        self,
        proxy_url: str | None = None,
        kernel_id: str | None = None,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
        ws_connect: Callable[..., Any] | None = None,
    ) -> None:
        cfg = settings or get_settings()
        raw_url = (proxy_url if proxy_url is not None else cfg.kaggle_proxy_url.get_secret_value()).strip()
        if not raw_url:
            raise RuntimeError(
                "KAGGLE_PROXY_URL is required for Kaggle GPU execution (set it in .env or environment)."
            )
        parsed = urlparse(raw_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise RuntimeError(
                f"Invalid KAGGLE_PROXY_URL scheme or host: {redact_proxy_url(raw_url)}"
            )
        self.proxy_url = raw_url.rstrip("/")
        self.kernel_id = (kernel_id if kernel_id is not None else cfg.kaggle_kernel_id).strip()
        self.timeout_seconds = cfg.kaggle_exec_timeout_seconds
        self.http_client = http_client
        self.ws_connect = ws_connect or websockets.asyncio.client.connect
        self.exec_lock = asyncio.Semaphore(2)

    @property
    def redacted_proxy_url(self) -> str:
        return redact_proxy_url(self.proxy_url)

    @asynccontextmanager
    async def http_session(self) -> AsyncIterator[httpx.AsyncClient]:
        if self.http_client is not None:
            yield self.http_client
            return
        async with httpx.AsyncClient(timeout=30.0) as client:
            yield client

    def maybe_heal_proxy_url(self, headers: httpx.Headers) -> None:
        """Update cached proxy URL if Kaggle rotates the JWT path in response headers."""
        candidates: list[str] = []
        candidates.extend(headers.get_list("set-cookie"))
        report_uri = headers.get("report-uri")
        if report_uri:
            candidates.append(report_uri)

        parsed = urlparse(self.proxy_url)
        for header_val in candidates:
            match = PROXY_PATH_RE.search(header_val)
            if not match:
                continue
            new_path = match.group(0)
            new_url = f"{parsed.scheme}://{parsed.netloc}{new_path}"
            if new_url != self.proxy_url:
                self.proxy_url = new_url
                logger.info("Kaggle proxy URL rotated -> {}", self.redacted_proxy_url)
                return

    def build_ws_url(self, kernel_id: str) -> str:
        parsed = urlparse(self.proxy_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        path = parsed.path.rstrip("/")
        return f"{ws_scheme}://{parsed.netloc}{path}/api/kernels/{kernel_id}/channels"

    async def get_kernel_id(self, *, force_refresh: bool = False) -> str:
        """Resolve an active Kaggle Jupyter kernel ID via /api/sessions with /api/kernels fallback."""
        if self.kernel_id and not force_refresh:
            return self.kernel_id

        async with self.http_session() as client:
            sessions_resp = await client.get(f"{self.proxy_url}/api/sessions")
            self.maybe_heal_proxy_url(sessions_resp.headers)
            if sessions_resp.status_code == 200:
                sessions = sessions_resp.json()
                if isinstance(sessions, list):
                    for item in sessions:
                        kernel = item.get("kernel") if isinstance(item, dict) else None
                        kid = kernel.get("id") if isinstance(kernel, dict) else None
                        if isinstance(kid, str) and kid.strip():
                            self.kernel_id = kid.strip()
                            return self.kernel_id

            kernels_resp = await client.get(f"{self.proxy_url}/api/kernels")
            self.maybe_heal_proxy_url(kernels_resp.headers)
            if kernels_resp.status_code == 200:
                kernels = kernels_resp.json()
                if isinstance(kernels, list):
                    for item in kernels:
                        kid = item.get("id") if isinstance(item, dict) else None
                        if isinstance(kid, str) and kid.strip():
                            self.kernel_id = kid.strip()
                            return self.kernel_id

        raise RuntimeError(
            f"No live Kaggle kernel found at {self.redacted_proxy_url}. Ensure the notebook session is active."
        )

    async def execute_code(self, code: str, *, timeout: float | None = None) -> KaggleExecResult:
        """Execute Python code in the remote Kaggle kernel over Jupyter Kernel Channels WebSocket."""
        effective_timeout = self.timeout_seconds if timeout is None else timeout
        async with self.exec_lock:
            kernel_id = await self.get_kernel_id()
            ws_url = self.build_ws_url(kernel_id)
            msg_id = uuid.uuid4().hex
            session_id = uuid.uuid4().hex
            request = {
                "header": {
                    "msg_id": msg_id,
                    "username": "trialmatch",
                    "session": session_id,
                    "msg_type": "execute_request",
                    "version": "5.3",
                },
                "parent_header": {},
                "metadata": {},
                "channel": "shell",
                "content": {
                    "code": code,
                    "silent": False,
                    "store_history": False,
                    "user_expressions": {},
                    "allow_stdin": False,
                    "stop_on_error": True,
                },
            }

            stdout_parts: list[str] = []
            stderr_parts: list[str] = []
            error_msg: str | None = None
            deadline = asyncio.get_running_loop().time() + effective_timeout

            async with self.ws_connect(
                ws_url,
                open_timeout=15.0,
                ping_interval=20.0,
                ping_timeout=20.0,
                max_size=16 * 1024 * 1024,
            ) as ws:
                await ws.send(json.dumps(request))
                while True:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Kaggle execution timed out after {effective_timeout:.1f}s at {self.redacted_proxy_url}."
                        )
                    raw_frame = await asyncio.wait_for(ws.recv(), timeout=remaining)
                    if isinstance(raw_frame, bytes):
                        raw_frame = raw_frame.decode("utf-8", errors="replace")
                    msg = json.loads(raw_frame)
                    if msg.get("parent_header", {}).get("msg_id") != msg_id:
                        continue
                    msg_type = msg.get("msg_type") or msg.get("header", {}).get("msg_type")
                    content = msg.get("content") or {}
                    if msg_type == "stream":
                        text = str(content.get("text", ""))
                        if content.get("name") == "stderr":
                            stderr_parts.append(text)
                        else:
                            stdout_parts.append(text)
                    elif msg_type == "execute_result":
                        data = content.get("data") or {}
                        plain = data.get("text/plain")
                        if plain is not None:
                            stdout_parts.append(str(plain))
                    elif msg_type == "error":
                        ename = str(content.get("ename", "Error"))
                        evalue = str(content.get("evalue", ""))
                        error_msg = f"{ename}: {evalue}" if evalue else ename
                    elif msg_type == "status" and content.get("execution_state") == "idle":
                        break

            return KaggleExecResult(
                stdout="".join(stdout_parts),
                stderr="".join(stderr_parts),
                error=error_msg,
            )

    async def push_file(self, local_path: Path, remote_path: str) -> None:
        """Upload a local file to the Kaggle workspace via Jupyter Contents API."""
        encoded = base64.b64encode(local_path.read_bytes()).decode("ascii")
        target = remote_path.lstrip("/")
        async with self.http_session() as client:
            resp = await client.put(
                f"{self.proxy_url}/api/contents/{target}",
                json={"type": "file", "format": "base64", "content": encoded},
            )
            self.maybe_heal_proxy_url(resp.headers)
            resp.raise_for_status()

    async def pull_file(self, remote_path: str, local_path: Path) -> Path:
        """Download a file from the Kaggle workspace via Jupyter Contents API."""
        target = remote_path.lstrip("/")
        async with self.http_session() as client:
            resp = await client.get(
                f"{self.proxy_url}/api/contents/{target}",
                params={"content": "1"},
            )
            self.maybe_heal_proxy_url(resp.headers)
            resp.raise_for_status()
            data = resp.json()

        fmt = data.get("format")
        content = data.get("content", "")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "base64":
            local_path.write_bytes(base64.b64decode(content))
        else:
            local_path.write_text(str(content), encoding="utf-8")
        return local_path

    async def check_gpu_status(self) -> dict[str, Any]:
        """Inspect Kaggle GPU availability, Ollama server health, and pulled models."""
        snippet = f"""
import json, subprocess, urllib.request
gpu = "unavailable"
try:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        gpu = proc.stdout.strip()
except Exception as exc:
    gpu = f"error: {{exc}}"
ollama_running = False
models = []
try:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        ollama_running = True
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
except Exception:
    pass
print("{JSON_START}" + json.dumps({{"gpu": gpu, "ollama_running": ollama_running, "models": models}}) + "{JSON_END}")
"""
        result = await self.execute_code(snippet, timeout=30.0)
        if not result.ok:
            raise RuntimeError(f"Kaggle GPU status check failed: {result.error}")
        return extract_sentinel_json(result.stdout)

    async def bootstrap_ollama(
        self, model: str = "qwen2.5:7b", *, timeout: float = 600.0
    ) -> dict[str, Any]:
        """Install/start Ollama on the Kaggle GPU kernel and pull the requested open-source model."""
        safe_model = validate_model_name(model)
        snippet = f"""
import json, os, shutil, subprocess, time, urllib.request
model = {safe_model!r}
if shutil.which("ollama") is None:
    if shutil.which("zstd") is None and shutil.which("apt-get") is not None:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], check=True)
    urllib.request.urlretrieve("https://ollama.com/install.sh", "/tmp/install_ollama.sh")
    subprocess.run(["sh", "/tmp/install_ollama.sh"], check=True)
def fetch_ollama_tags():
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))
try:
    fetch_ollama_tags()
except Exception:
    log_fh = open("/tmp/ollama_serve.log", "ab")
    serve_env = {{**os.environ, "OLLAMA_NUM_PARALLEL": "2", "OLLAMA_FLASH_ATTENTION": "1"}}
    subprocess.Popen(["ollama", "serve"], stdout=log_fh, stderr=log_fh, env=serve_env, start_new_session=True)
    for _ in range(30):
        time.sleep(1)
        try:
            fetch_ollama_tags()
            break
        except Exception:
            continue
    else:
        raise RuntimeError("Ollama server failed to start within 30s on Kaggle kernel.")
subprocess.run(["ollama", "pull", model], check=True)
data = fetch_ollama_tags()
models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
print("{JSON_START}" + json.dumps({{"ollama_running": True, "pulled": model, "models": models}}) + "{JSON_END}")
"""
        result = await self.execute_code(snippet, timeout=timeout)
        if not result.ok:
            raise RuntimeError(f"Kaggle Ollama bootstrap failed: {result.error}")
        return extract_sentinel_json(result.stdout)


def make_kaggle_ollama_caller(
    runner: KaggleRunner, *, timeout: float | None = None, think: bool = False
) -> RawCaller:
    """Build an LLMGateway RawCaller that executes Ollama /api/chat inside the Kaggle GPU kernel."""

    async def invoke_kaggle_ollama(messages: list[dict[str, str]], model_name: str) -> str:
        safe_model = validate_model_name(model_name)
        payload = {
            "model": safe_model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "think": think,
            "options": {"temperature": 0.0, "num_ctx": 16384, "num_predict": 1400},
        }
        b64_payload = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        snippet = f"""
import base64, json, urllib.request
raw = base64.b64decode("{b64_payload}")
req = urllib.request.Request(
    "http://127.0.0.1:11434/api/chat",
    data=raw,
    headers={{"Content-Type": "application/json"}},
    method="POST",
)
with urllib.request.urlopen(req, timeout=160) as resp:
    body = resp.read().decode("utf-8")
print("{JSON_START}" + body + "{JSON_END}")
"""
        result = await runner.execute_code(snippet, timeout=timeout)
        if not result.ok:
            raise RuntimeError(f"Kaggle Ollama call failed: {result.error}")
        parsed = extract_sentinel_json(result.stdout)
        message = parsed.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise RuntimeError("Unexpected Ollama /api/chat response format from Kaggle kernel.")
        return message["content"]

    return invoke_kaggle_ollama
