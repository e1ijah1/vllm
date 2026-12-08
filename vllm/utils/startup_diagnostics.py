# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional, process-correlated startup diagnostics for the API server."""

import atexit
import contextlib
import json
import os
import socket
import tempfile
import threading
import time
from functools import lru_cache
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)
_EVENT_PREFIX = "VLLM_STARTUP_EVENT "
_FILE_ENV = "VLLM_STARTUP_DIAGNOSTICS_FILE"
_lock = threading.Lock()
_first_response = False
_initialized = False


@lru_cache(maxsize=1)
def clock_domain() -> str | None:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot_id = f.read().strip()
        namespace = os.readlink("/proc/self/ns/time")
    except OSError:
        return None
    return f"{boot_id}:{namespace}"


def enabled() -> bool:
    return os.environ.get("VLLM_STARTUP_DIAGNOSTICS", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def initialize() -> None:
    global _initialized
    if not enabled() or _initialized:
        return
    _initialized = True
    if os.environ.get(_FILE_ENV):
        startup_event("serve_start", role="launcher", source="cli_entry")
        return
    try:
        fd, path = tempfile.mkstemp(prefix="vllm-startup-", suffix=".jsonl")
        os.close(fd)
    except OSError:
        logger.warning("Unable to create startup diagnostics file", exc_info=True)
        return
    os.environ[_FILE_ENV] = path
    owner = os.getpid()

    def cleanup() -> None:
        if os.getpid() == owner:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)

    atexit.register(cleanup)
    startup_event("serve_start", role="launcher", source="cli_entry")


def startup_event(
    name: str, *, timestamp: float | None = None, **attributes: Any
) -> None:
    if not enabled():
        return
    event = {
        "name": name,
        "time": time.monotonic() if timestamp is None else timestamp,
        "pid": os.getpid(),
        "role": attributes.pop("role", "process"),
        "host": socket.gethostname(),
        "clock_domain": clock_domain(),
        **attributes,
    }
    line = json.dumps(event, separators=(",", ":"), default=str)
    path = os.environ.get(_FILE_ENV)
    if path:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND)
            try:
                os.write(fd, (line + "\n").encode())
            finally:
                os.close(fd)
        except OSError:
            logger.warning("Unable to write startup diagnostic event", exc_info=True)
    logger.info("%s%s", _EVENT_PREFIX, line)


def log_summary() -> None:
    path = os.environ.get(_FILE_ENV)
    if not enabled() or not path:
        return
    events = []
    try:
        with open(path) as stream:
            for line in stream:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        logger.warning("Unable to read startup diagnostic events", exc_info=True)
        return
    host = socket.gethostname()
    domain = clock_domain()
    api_pids = {
        event.get("pid")
        for event in events
        if event.get("name") == "api_worker_start" and event.get("host") == host
    }
    if len(api_pids) > 1:
        logger.info("启动阶段汇总不可用: multiple API workers")
        return
    times: dict[str, list[float]] = {}
    for event in events:
        same_clock = event.get("pid") == os.getpid() or (
            domain is not None and event.get("clock_domain") == domain
        )
        if (
            event.get("host") == host
            and same_clock
            and isinstance(event.get("time"), (int, float))
        ):
            times.setdefault(event.get("name", ""), []).append(event["time"])
    boundaries = {
        "serve_start": min(times.get("serve_start", []), default=None),
        "model_load_start": min(times.get("model_load_start", []), default=None),
        "engine_ready": (
            times["engine_ready"][0]
            if len(times.get("engine_ready", [])) == 1
            else None
        ),
        "http_ready": (
            times["http_ready"][0] if len(times.get("http_ready", [])) == 1 else None
        ),
        "first_response_complete": min(
            times.get("first_response_complete", []), default=None
        ),
    }
    for label, start, end in (
        ("启动准备", "serve_start", "model_load_start"),
        ("模型加载与执行准备", "model_load_start", "engine_ready"),
        ("服务就绪", "engine_ready", "http_ready"),
        ("首次回答", "http_ready", "first_response_complete"),
        ("合计", "serve_start", "first_response_complete"),
    ):
        a, b = boundaries[start], boundaries[end]
        value = (
            f"{b - a:.6f} 秒"
            if a is not None and b is not None and b >= a
            else "pending/unavailable"
        )
        logger.info("启动阶段 %s: %s (%s -> %s)", label, value, start, end)


class StartupResponseMiddleware:
    """Record the first successfully completed generation response."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        global _first_response
        from starlette._utils import get_route_path

        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or get_route_path(scope) not in ("/v1/completions", "/v1/chat/completions")
            or _first_response
        ):
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        status = 0
        streaming = False
        done_marker = False
        stream_error = False
        rolling = b""
        finished = False
        recorded = False
        disconnected = False

        async def receive_recording() -> dict:
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
            return message

        async def send_recording(message: dict) -> None:
            global _first_response
            nonlocal status, streaming, done_marker, stream_error, rolling, finished
            nonlocal recorded
            if message["type"] == "http.response.start":
                status = message["status"]
                streaming = any(
                    key.lower() == b"content-type"
                    and b"text/event-stream" in value.lower()
                    for key, value in message.get("headers", [])
                )
            elif message["type"] == "http.response.body":
                if streaming:
                    rolling += message.get("body", b"")
                    lines = rolling.split(b"\n")
                    rolling = lines.pop()
                    for line in lines:
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            done_marker = True
                        else:
                            try:
                                frame = json.loads(data)
                                stream_error |= (
                                    isinstance(frame, dict) and "error" in frame
                                )
                            except (ValueError, UnicodeDecodeError):
                                stream_error = True
                finished = not message.get("more_body", False)
            await send(message)
            if (
                message["type"] == "http.response.body"
                and finished
                and 200 <= status < 300
                and not disconnected
                and (not streaming or (done_marker and not stream_error))
            ):
                completed_at = time.monotonic()
                with _lock:
                    if not _first_response:
                        _first_response = True
                        recorded = True
                        startup_event(
                            "first_response_complete",
                            timestamp=completed_at,
                            role="api",
                            path=scope["path"],
                            request_duration=completed_at - started,
                            status=status,
                        )
                        log_summary()

        try:
            await self.app(scope, receive_recording, send_recording)
        except BaseException:
            if not recorded:
                startup_event("first_response_failed", role="api", path=scope["path"])
            raise
        if (
            not finished
            or disconnected
            or not 200 <= status < 300
            or (streaming and (not done_marker or stream_error))
        ):
            startup_event(
                "first_response_failed", role="api", path=scope["path"], status=status
            )
