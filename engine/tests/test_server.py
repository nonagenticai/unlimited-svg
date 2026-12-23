"""Contract tests for the engine's HTTP surface.

No MLX and no model: the engine is given a test double, which is exactly the
seam the front relies on. These run on a Linux CI runner where `mlx` cannot
even install, which is why the MLX stack lives in an optional extra.
"""

from __future__ import annotations

import base64
import fcntl
import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from unlimited_svg_engine.server import GpuBusyError, SvgEngine, install_embedding_cache, serve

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


def test_a_repeated_image_is_answered_from_the_cache(server):
    engine, base = server
    engine.attach(FakeModel())
    status, first = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 200 and first["cached"] is False
    status, second = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 200 and second["cached"] is True
    assert second["svg"] == first["svg"]
    assert len(engine._model.calls) == 1  # noqa: SLF001 — the call count is the assertion


def test_cache_keys_parameters_and_bounds_entries():
    engine = SvgEngine(cache_entries=1, cache_max_bytes=1_000_000)
    engine.attach(FakeModel())
    first, cached = engine.generate_cached(PNG_1X1, 64, 0.0)
    assert (first, cached) == (first, False)
    assert engine.generate_cached(PNG_1X1, 64, 0.0) == (first, True)
    assert engine.generate_cached(PNG_1X1, 128, 0.0)[1] is False
    # One entry only: the 64-token result was evicted by the 128-token one.
    assert engine.generate_cached(PNG_1X1, 64, 0.0)[1] is False
    assert len(engine._model.calls) == 3  # noqa: SLF001


def test_embedding_cache_reuses_multiple_images():
    class Canvas:
        def __init__(self, raw: bytes, size: tuple[int, int]) -> None:
            self._raw = raw
            self.size = size

        def tobytes(self) -> bytes:
            return self._raw

    class EmbeddingModel:
        def __init__(self) -> None:
            self.calls = 0

        def _embed(self, canvas):
            self.calls += 1
            return ("embedding", canvas.tobytes())

    model = install_embedding_cache(EmbeddingModel(), capacity=2)
    a = Canvas(b"a", (1, 1))
    b = Canvas(b"b", (1, 1))
    c = Canvas(b"c", (1, 1))
    assert model._embed(a) == ("embedding", b"a")
    assert model._embed(b) == ("embedding", b"b")
    assert model._embed(a) == ("embedding", b"a")
    assert model.calls == 2
    assert model._embed(c) == ("embedding", b"c")
    assert model.calls == 3
    # `a` was just touched, so `b` is the oldest and was evicted by `c`.
    assert model._embed(a) == ("embedding", b"a")
    assert model.calls == 3
    assert model._embed(b) == ("embedding", b"b")
    assert model.calls == 4


def test_shared_gpu_lock_blocks_a_second_engine(tmp_path):
    path = tmp_path / "gpu.lock"
    started = threading.Event()
    release = threading.Event()

    class BlockingModel(FakeModel):
        def generate(self, image, *, temperature: float, max_tokens: int) -> str:
            started.set()
            release.wait(2)
            return super().generate(image, temperature=temperature, max_tokens=max_tokens)

    engine_a = SvgEngine(gpu_lock_file=str(path), gpu_lock_wait_secs=3)
    engine_b = SvgEngine(gpu_lock_file=str(path), gpu_lock_wait_secs=0)
    engine_a.attach(BlockingModel())
    engine_b.attach(FakeModel())
    result: dict[str, tuple[str, bool]] = {}
    worker = threading.Thread(
        target=lambda: result.setdefault("a", engine_a.generate_cached(PNG_1X1, 64, 0.0))
    )
    worker.start()
    try:
        assert started.wait(1), "first engine reached the model"
        with pytest.raises(GpuBusyError):
            engine_b.generate_cached(PNG_1X1, 64, 0.0)
        release.set()
        worker.join(2)
        assert result["a"][1] is False
        assert engine_b.generate_cached(PNG_1X1, 64, 0.0)[1] is False
    finally:
        release.set()
        worker.join(2)


def test_gpu_lock_timeout_answers_503(tmp_path):
    path = tmp_path / "gpu.lock"
    holder = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    engine = SvgEngine(gpu_lock_file=str(path), gpu_lock_wait_secs=0)
    engine.attach(FakeModel())
    httpd = serve(engine, port=0, start_loader=lambda _fn: None)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        status, body = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
        assert status == 503
        assert "gpu busy" in body["error"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
