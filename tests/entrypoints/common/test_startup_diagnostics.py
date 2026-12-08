# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import json

from vllm.utils.startup_diagnostics import StartupResponseMiddleware, initialize


def test_first_response_records_only_successful_complete_stream(tmp_path, monkeypatch):
    event_file = tmp_path / "events.jsonl"
    event_file.touch()
    monkeypatch.setenv("VLLM_STARTUP_DIAGNOSTICS", "1")
    monkeypatch.setenv("VLLM_STARTUP_DIAGNOSTICS_FILE", str(event_file))
    initialize()

    async def run():
        async def send(message):
            pass

        async def receive():
            return {"type": "http.request"}

        async def serve_chunks(chunks):
            async def app(scope, receive, send):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [(b"content-type", b"text/event-stream")],
                    }
                )
                for chunk in chunks:
                    await send(
                        {"type": "http.response.body", "body": chunk, "more_body": True}
                    )
                await send({"type": "http.response.body", "body": b""})

            middleware = StartupResponseMiddleware(app)
            await middleware(
                {"type": "http", "method": "POST", "path": "/v1/completions"},
                receive,
                send,
            )

        await serve_chunks([b'data: {"error": "bad"}\n\ndata: [DONE]\n\n'])

        async def disconnected_app(scope, receive, send):
            assert (await receive())["type"] == "http.disconnect"
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        async def disconnect():
            return {"type": "http.disconnect"}

        await StartupResponseMiddleware(disconnected_app)(
            {"type": "http", "method": "POST", "path": "/v1/completions"},
            disconnect,
            send,
        )

        sent = asyncio.Event()
        release_cleanup = asyncio.Event()

        async def slow_cleanup(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"first"})
            sent.set()
            await release_cleanup.wait()

        first = asyncio.create_task(
            StartupResponseMiddleware(slow_cleanup)(
                {
                    "type": "http",
                    "method": "POST",
                    "root_path": "/llm",
                    "path": "/llm/v1/chat/completions",
                },
                receive,
                send,
            )
        )
        await sent.wait()
        await serve_chunks([b'data: {"choices": []}\n\ndata: [DO', b"NE]\n\n"])
        release_cleanup.set()
        await first
        await serve_chunks([b'data: {"choices": []}\n\ndata: [DONE]\n\n'])

    asyncio.run(run())
    events = [json.loads(line) for line in event_file.read_text().splitlines()]
    assert sum(event["name"] == "first_response_failed" for event in events) == 2
    completed = [
        event for event in events if event["name"] == "first_response_complete"
    ]
    assert len(completed) == 1
    assert completed[0]["path"] == "/llm/v1/chat/completions"
