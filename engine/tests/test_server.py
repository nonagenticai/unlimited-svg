"""Contract tests for the engine's HTTP surface.

No MLX and no model: the engine is given a test double, which is exactly the
seam the front relies on. These run on a Linux CI runner where `mlx` cannot
even install, which is why the MLX stack lives in an optional extra.
"""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request

import pytest

from unlimited_svg_engine.server import SvgEngine, serve

# A valid 1x1 PNG: enough for Pillow to open, which is all the engine parses.
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[float, int]] = []

    def generate(self, image, *, temperature: float, max_tokens: int) -> str:
        self.calls.append((temperature, max_tokens))
        assert image.size == (1, 1)
        return '<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>'


@pytest.fixture()
def server():
    engine = SvgEngine()
    httpd = serve(engine, port=0, start_loader=lambda _fn: None)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield engine, base
    finally:
        httpd.shutdown()
        httpd.server_close()


def get(base: str, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(base + path, timeout=5) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


def post(base: str, path: str, body: bytes) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path, data=body, method="POST", headers={"Content-Type": "image/png"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


def test_health_reports_not_loaded_until_the_model_is_there(server):
    engine, base = server
    status, body = get(base, "/health")
    assert status == 200
    assert body == {"status": "ok", "loaded": False}

    engine.attach(FakeModel())
    status, body = get(base, "/health")
    assert (status, body["loaded"]) == (200, True)


def test_the_image_renders_and_the_envelope_is_unchanged(server):
    engine, base = server
    engine.attach(FakeModel())
    status, body = post(base, "/api/svg?max_tokens=64&temperature=0.25", PNG_1X1)
    assert status == 200
    assert body["svg"].startswith("<svg")
    assert body["bytes"] == len(body["svg"].encode("utf-8"))
    assert isinstance(body["seconds"], float)
    assert engine._model.calls == [(0.25, 64)]  # noqa: SLF001 — the call is the assertion


def test_an_unknown_path_is_404(server):
    _, base = server
    status, body = get(base, "/v1/images/generations")
    assert (status, body) == (404, {"error": "not found"})


def test_an_empty_body_is_400(server):
    engine, base = server
    engine.attach(FakeModel())
    status, body = post(base, "/api/svg", b"")
    assert status == 400
    assert "image body required" in body["error"]


def test_a_generation_failure_is_500_with_the_message(server):
    engine, base = server

    class Exploding:
        def generate(self, image, **_kwargs):
            raise RuntimeError("decoder stopped after 12 tokens")

    engine.attach(Exploding())
    status, body = post(base, "/api/svg", PNG_1X1)
    assert status == 500
    assert body["error"] == "decoder stopped after 12 tokens"
