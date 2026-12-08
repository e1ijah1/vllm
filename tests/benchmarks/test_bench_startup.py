# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import io
import json
import logging
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vllm.utils.network_utils import get_open_port


def test_startup_events_require_comparable_unambiguous_boundaries():
    from vllm.benchmarks.startup import _read_startup_events

    def event(name, time, pid=1, **fields):
        return {"name": name, "time": time, "pid": pid, "role": "api", **fields}

    events = [
        event("serve_start", 1),
        event("model_load_start", 3),
        event("engine_ready", 8, pid=2),
        event("http_ready", 9, pid=2),
        event("cache", 4, pid=2, cache="compile", outcome="hit", reason="found"),
    ]
    log = io.BytesIO(
        b"ordinary log\nVLLM_STARTUP_EVENT {bad json}\n"
        + b"".join(
            (b"INFO VLLM_STARTUP_EVENT " if index % 2 else b"")
            + json.dumps(item).encode()
            + b"\n"
            for index, item in enumerate(events)
        )
    )
    result = _read_startup_events(log)
    assert result["startup_events"] == events
    assert result["cache_events"] == [events[-1]]
    assert result["startup_stages"] == {
        "serve_start_to_model_load_start": 2,
        "model_load_start_to_engine_ready": None,
        "engine_ready_to_http_ready": 1,
        "http_ready_to_first_response_complete": None,
    }


def test_startup_events_use_explicit_clock_domain_and_reject_duplicates():
    from vllm.benchmarks.startup import _read_startup_events

    events = [
        {
            "name": name,
            "time": time,
            "pid": pid,
            "role": "worker",
            "host": "host",
            "clock_domain": "boot:namespace",
        }
        for name, time, pid in [
            ("serve_start", 1, 1),
            ("model_load_start", 3, 2),
            ("engine_ready", 8, 1),
            ("http_ready", 9, 1),
            ("http_ready", 10, 1),
        ]
    ]
    log = io.BytesIO(
        b"".join(
            b"VLLM_STARTUP_EVENT " + json.dumps(item).encode() + b"\n"
            for item in events
        )
    )
    stages = _read_startup_events(log)["startup_stages"]
    assert stages["serve_start_to_model_load_start"] == 2
    assert stages["model_load_start_to_engine_ready"] == 5
    assert stages["engine_ready_to_http_ready"] is None
    assert stages["http_ready_to_first_response_complete"] is None


def test_client_stages_use_shared_clock_and_earliest_worker(monkeypatch):
    from vllm.benchmarks import startup

    monkeypatch.setattr(startup.socket, "gethostname", lambda: "host")
    monkeypatch.setattr(startup, "clock_domain", lambda: "clock")
    events = [
        {
            "name": name,
            "time": time,
            "pid": pid,
            "role": "worker",
            "host": "host",
            "clock_domain": "clock",
        }
        for name, time, pid in [
            ("model_load_start", 4, 2),
            ("model_load_start", 3, 3),
            ("engine_ready", 8, 1),
        ]
    ]

    def log():
        return io.BytesIO(
            b"".join(
                b"VLLM_STARTUP_EVENT " + json.dumps(event).encode() + b"\n"
                for event in events
            )
        )

    row = {"launch_time": 1, "ready_time": 9, "completion_time": 12, "verified": True}
    stages = startup._read_startup_events(log(), row)["startup_stages"]
    assert [stages[desc.iter_key] for desc in startup._STAGE_METRICS] == [2, 5, 2, 3]
    events[0]["clock_domain"] = "other"
    stages = startup._read_startup_events(log(), row)["startup_stages"]
    assert stages["launch_to_model_load_start"] is None
    assert stages["model_load_start_to_engine_ready"] is None
    assert stages["engine_ready_to_client_ready"] == 2
    row["verified"] = False
    stages = startup._read_startup_events(log(), row)["startup_stages"]
    assert all(stages[desc.iter_key] is None for desc in startup._STAGE_METRICS)


def test_completion_records_sse_done_and_rejects_truncation():
    import requests

    from vllm.benchmarks.startup import _read_completion
    from vllm.benchmarks.sweep.server import ServerProcess

    class Handler(BaseHTTPRequestHandler):
        complete = True

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"model"}]}')

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b'data: {"choices":[{"index":0,"text":"Paris",'
                b'"token_ids":[1],"finish_reason":"stop"}]}\n\n'
            )
            if self.complete:
                self.wfile.write(b"data: [DONE]\n\n")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with requests.Session() as session:
            server = ServerProcess(
                ["server", "--port", str(httpd.server_port)],
                [],
                show_stdout=False,
                session=session,
            )
            server.launch_time = time.monotonic()
            row = {}
            assert _read_completion(server, row, None) == ("model", "Paris", [1])
            assert row["verified"]
            assert 0 <= row["request_start_time"] <= row["first_token_time"]
            assert row["first_token_time"] <= row["completion_time"]
            assert row["request_latency"] == pytest.approx(
                row["completion_time"] - row["request_start_time"]
            )
            Handler.complete = False
            row = {}
            with pytest.raises(ValueError, match="Incomplete completion stream"):
                _read_completion(server, row, None)
            assert "completion_time" not in row
    finally:
        httpd.shutdown()
        thread.join()
        httpd.server_close()


def _fake_startup_server(port, mismatch):
    from vllm.utils.startup_diagnostics import startup_event

    startup_event("serve_start", role="launcher")
    subprocess.run([sys.executable, __file__, "--fake-worker"], check=True)
    cache = Path(os.environ["VLLM_CACHE_ROOT"]) / "fake-compile-cache"
    outcome = "hit" if cache.exists() else "miss"
    cache.write_text("compiled")
    startup_event("cache", role="engine", cache="compile", outcome=outcome)
    startup_event("engine_ready", role="engine")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            if self.path == "/v1/models":
                self.wfile.write(b'{"data":[{"id":"fake-model"}]}')

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert payload["model"] == "fake-model"
            assert payload["stream"] is True
            assert payload["temperature"] == 0
            assert payload["return_token_ids"] is True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            text = "London" if mismatch and outcome == "hit" else "Paris"
            for chunk, token, finish in [(text[:2], 1, None), (text[2:], 2, "stop")]:
                frame = {
                    "choices": [
                        {
                            "index": 0,
                            "text": chunk,
                            "token_ids": [token],
                            "finish_reason": finish,
                        }
                    ]
                }
                self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            startup_event("first_response_complete", role="api")
            print("fake response complete", flush=True)

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    startup_event("http_ready", role="api")
    print("fake server ready", flush=True)
    httpd.serve_forever()


@pytest.mark.parametrize("mismatch", [False, True])
def test_bench_startup_http_processes_verify_response_cache_and_logs(
    tmp_path, mismatch
):
    """Exercise the CLI against a multi-process HTTP server without a model."""
    from vllm.utils.startup_diagnostics import clock_domain

    port = get_open_port()
    output = tmp_path / "startup.json"
    cache = tmp_path / "cache"
    cache.mkdir()
    serve = shlex.join(
        [sys.executable, __file__, "--fake-server", "--port", str(port), str(mismatch)]
    )
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "startup",
        "--serve-cmd",
        serve,
        "--num-iters-cold",
        "1",
        "--num-iters-warmup",
        "1",
        "--num-iters-warm",
        "1",
        "--server-ready-timeout",
        "30",
        "--output-json",
        str(output),
    ]
    env = os.environ | {
        "VLLM_CACHE_ROOT": str(cache),
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    assert result.returncode == (1 if mismatch else 0), result.stdout + result.stderr
    results = json.loads(output.read_text())
    for phase, outcome in [("cold", "miss"), ("warmup", "miss"), ("warm", "hit")]:
        (row,) = results[f"{phase}_iterations"]
        assert results[f"{phase}_verified_starts"] == (
            0 if mismatch and phase == "warm" else 1
        )
        assert row["verified"] is not (mismatch and phase == "warm")
        assert [
            (event["cache"], event["outcome"]) for event in row["cache_events"]
        ] == [("compile", outcome)]
        events = row["startup_events"]
        assert {"serve_start", "model_load_start", "engine_ready", "http_ready"} <= {
            event["name"] for event in events
        }
        assert len({event["pid"] for event in events}) >= 2
        log = Path(row["server_log"]).read_text()
        assert "fake server ready" in log
        assert "VLLM_STARTUP_EVENT " in log
        assert "fake response complete" in log
        if mismatch and phase == "warm":
            assert row["error"] == "Completion differs from the reference"
            assert all(
                row["startup_stages"][key] is None
                for key in (
                    "launch_to_model_load_start",
                    "model_load_start_to_engine_ready",
                    "engine_ready_to_client_ready",
                    "client_ready_to_completion",
                )
            )
            continue
        assert row["ready_time"] <= row["request_start_time"] <= row["first_token_time"]
        assert row["first_token_time"] <= row["completion_time"]
        stages = row["startup_stages"]
        keys = (
            "launch_to_model_load_start",
            "model_load_start_to_engine_ready",
            "engine_ready_to_client_ready",
            "client_ready_to_completion",
        )
        if clock_domain() is None:
            assert [stages[key] for key in keys[:3]] == [None, None, None]
        else:
            assert all(stages[key] is not None and stages[key] >= 0 for key in keys)
            assert sum(stages[key] for key in keys) == pytest.approx(
                row["completion_time"]
            )
        assert stages[keys[3]] == pytest.approx(
            row["completion_time"] - row["ready_time"]
        )
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


@pytest.mark.benchmark
def test_bench_startup():
    command = [
        "vllm",
        "bench",
        "startup",
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)

    assert result.returncode == 0, f"Benchmark failed: {result.stderr}"


@pytest.mark.benchmark
def test_bench_startup_serves_matching_completion_after_restart(tmp_path):
    port = get_open_port()
    output = tmp_path / "startup.json"
    cmd = [
        "vllm",
        "bench",
        "startup",
        "--serve-cmd",
        f"vllm serve facebook/opt-125m --enforce-eager --port {port}",
        "--num-iters-cold",
        "1",
        "--num-iters-warmup",
        "0",
        "--num-iters-warm",
        "1",
        "--output-json",
        str(output),
    ]
    subprocess.run(cmd, check=True, timeout=900)
    results = json.loads(output.read_text())
    for phase in ("cold", "warm"):
        assert results[f"{phase}_verified_starts"] == 1
        (ready,) = results[f"{phase}_ready_times"]
        (first_token,) = results[f"{phase}_first_token_times"]
        assert 0 < ready < first_token
        (row,) = results[f"{phase}_iterations"]
        assert ready <= row["request_start_time"] <= first_token
        assert first_token <= row["completion_time"]
        assert row["request_latency"] == pytest.approx(
            row["completion_time"] - row["request_start_time"]
        )
        assert results[f"{phase}_completion_times"] == [row["completion_time"]]
        assert results[f"{phase}_request_latency_times"] == [row["request_latency"]]
        names = {event["name"] for event in row["startup_events"]}
        assert {
            "serve_start",
            "model_load_start",
            "engine_ready",
            "http_ready",
        } <= names
        assert "VLLM_STARTUP_EVENT " in Path(row["server_log"]).read_text()
        stages = row["startup_stages"]
        assert stages["client_ready_to_completion"] == pytest.approx(
            row["completion_time"] - ready
        )
        assert all(
            stages[key] is not None
            for key in (
                "launch_to_model_load_start",
                "model_load_start_to_engine_ready",
                "engine_ready_to_client_ready",
                "client_ready_to_completion",
            )
        )
        assert sum(
            stages[key]
            for key in (
                "launch_to_model_load_start",
                "model_load_start_to_engine_ready",
                "engine_ready_to_client_ready",
                "client_ready_to_completion",
            )
        ) == pytest.approx(row["completion_time"])
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if sys.argv[1:] == ["--fake-worker"]:
        from vllm.utils.startup_diagnostics import startup_event

        startup_event("model_load_start", role="worker")
    elif sys.argv[1] == "--fake-server":
        _fake_startup_server(int(sys.argv[3]), sys.argv[4] == "True")
