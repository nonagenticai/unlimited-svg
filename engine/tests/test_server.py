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
import re
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
import weakref

import pytest

import unlimited_svg_engine.server as server_module
from unlimited_svg_engine.server import GpuBusyError, SvgEngine, install_embedding_cache, serve

# A valid 1x1 PNG: enough for Pillow to open, which is all the engine parses.
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "YPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[float, int]] = []

    def _embed(self, canvas):
        return b"embedding"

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


@pytest.fixture()
def make_server():
    servers = []

    def _make(engine: SvgEngine) -> str:
        httpd = serve(
            engine,
            port=0,
            start_loader=lambda _fn: None,
            start_watchdog=lambda _fn: None,
        )
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield _make
    for httpd in servers:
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


def health_body(state: str, loaded: bool, **extra) -> dict:
    body = {
        "status": "ok",
        "loaded": loaded,
        "state": state,
        "idle_unloads": 0,
        "reloads": 0,
    }
    body.update(extra)
    return body


def test_health_reports_not_loaded_until_the_model_is_there(server):
    engine, base = server
    status, body = get(base, "/health")
    assert status == 200
    assert body == health_body("loading", False)

    engine.attach(FakeModel())
    status, body = get(base, "/health")
    assert (status, body) == (200, health_body("loaded", True))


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


def test_idle_unload_drops_the_model_after_the_timeout():
    engine = SvgEngine(idle_unload_secs=60)
    model = FakeModel()
    ref = weakref.ref(model)
    engine.attach(model)
    del model
    last_used = engine._last_used
    assert engine.maybe_unload_idle(now=last_used + 59) is False
    assert engine.loaded and engine.state == "loaded"
    assert engine.maybe_unload_idle(now=last_used + 60) is True
    assert engine.loaded is False
    assert engine.state == "idle"
    assert ref() is None, "gc.collect breaks the embedding-cache closure cycle"
    assert engine.maybe_unload_idle(now=engine._last_used + 1000) is False


def test_cache_hit_while_unloaded_needs_no_reload(monkeypatch):
    calls = []

    def fake_load(precision):
        calls.append(precision)
        raise AssertionError("a cache hit must not reload the model")

    monkeypatch.setattr(server_module, "load_model", fake_load)
    engine = SvgEngine(idle_unload_secs=60)
    engine.attach(FakeModel())
    first, cached = engine.generate_cached(PNG_1X1, 64, 0.0)
    assert cached is False
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    assert engine.state == "idle"
    assert engine.generate_cached(PNG_1X1, 64, 0.0) == (first, True)
    assert calls == []
    assert engine.loaded is False


def test_cache_miss_while_unloaded_reloads_and_keeps_the_cache(monkeypatch):
    loaded = []

    def fake_load(precision):
        assert precision == "q8"
        model = FakeModel()
        loaded.append(model)
        return model

    monkeypatch.setattr(server_module, "load_model", fake_load)
    engine = SvgEngine(idle_unload_secs=60)
    engine.attach(FakeModel())
    first, cached = engine.generate_cached(PNG_1X1, 64, 0.0)
    assert cached is False
    generation = engine._model_generation  # noqa: SLF001
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    second, cached = engine.generate_cached(PNG_1X1, 128, 0.0)
    assert cached is False
    assert second.startswith("<svg")
    assert loaded and loaded[0].calls == [(0.0, 128)]
    assert engine.loaded and engine.state == "loaded"
    assert engine._model._unlimited_svg_embedding_cache is True  # noqa: SLF001
    assert engine._model_generation == generation  # noqa: SLF001
    # The earlier cached result survived the unload/reload.
    assert engine.generate_cached(PNG_1X1, 64, 0.0) == (first, True)


def test_an_in_flight_render_blocks_unload():
    started = threading.Event()
    release = threading.Event()

    class BlockingModel(FakeModel):
        def generate(self, image, *, temperature: float, max_tokens: int) -> str:
            started.set()
            assert release.wait(2)
            return super().generate(image, temperature=temperature, max_tokens=max_tokens)

    engine = SvgEngine(idle_unload_secs=1)
    engine.attach(BlockingModel())
    result: dict[str, tuple[str, bool]] = {}
    worker = threading.Thread(
        target=lambda: result.setdefault("r", engine.generate_cached(PNG_1X1, 64, 0.0))
    )
    worker.start()
    try:
        assert started.wait(1)
        assert engine.maybe_unload_idle(now=engine._last_used + 100) is False
        assert engine.loaded
    finally:
        release.set()
        worker.join(2)
    assert result["r"][1] is False
    assert engine.maybe_unload_idle(now=engine._last_used + 100) is True
    assert engine.state == "idle"


def test_reload_failure_is_surfaced_and_retried(monkeypatch):
    fail = {"on": True}

    def fake_load(precision):
        if fail["on"]:
            raise RuntimeError("weights missing")
        return FakeModel()

    monkeypatch.setattr(server_module, "load_model", fake_load)
    engine = SvgEngine(idle_unload_secs=60)
    engine.attach(FakeModel())
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    with pytest.raises(RuntimeError, match="weights missing"):
        engine.generate_cached(PNG_1X1, 64, 0.0)
    assert engine.loaded is False
    assert engine.state == "error"
    assert engine.loading_error == "weights missing"
    fail["on"] = False
    svg, cached = engine.generate_cached(PNG_1X1, 64, 0.0)
    assert svg.startswith("<svg") and cached is False
    assert engine.state == "loaded"
    assert engine.loading_error is None


def test_reload_failure_over_http_is_500_with_loading_error(make_server, monkeypatch):
    def fake_load(precision):
        raise RuntimeError("weights missing")

    monkeypatch.setattr(server_module, "load_model", fake_load)
    engine = SvgEngine(idle_unload_secs=60)
    engine.attach(FakeModel())
    base = make_server(engine)
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    status, body = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 500
    assert body == {"error": "weights missing", "loading_error": "weights missing"}
    assert engine.loaded is False


def test_reload_gpu_busy_answers_503_and_stays_unloaded(make_server, monkeypatch, tmp_path):
    path = tmp_path / "gpu.lock"
    monkeypatch.setattr(server_module, "load_model", lambda precision: FakeModel())
    engine = SvgEngine(gpu_lock_file=str(path), gpu_lock_wait_secs=0, idle_unload_secs=60)
    engine.attach(FakeModel())
    base = make_server(engine)
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    holder = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        req = urllib.request.Request(
            base + "/api/svg?max_tokens=64&temperature=0",
            data=PNG_1X1,
            method="POST",
            headers={"Content-Type": "image/png"},
        )
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(req, timeout=5)
        err = excinfo.value
        assert err.code == 503
        assert err.headers.get("Retry-After") == "30"
        body = json.load(err)
        assert "gpu busy" in body["error"]
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    assert engine.loaded is False
    assert engine.state == "idle"
    assert engine.loading_error is None
    status, body = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 200 and body["cached"] is False
    assert engine.state == "loaded"


def test_http_cache_hit_works_while_idle_without_reload(make_server, monkeypatch):
    calls = []
    monkeypatch.setattr(server_module, "load_model", lambda precision: calls.append(precision))
    engine = SvgEngine(idle_unload_secs=60)
    engine.attach(FakeModel())
    base = make_server(engine)
    status, first = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 200 and first["cached"] is False
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    status, second = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 200 and second["cached"] is True
    assert second["svg"] == first["svg"]
    assert calls == []
    assert engine.loaded is False


def test_idle_unload_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("UNLIMITED_SVG_IDLE_UNLOAD_SECS", raising=False)
    engine = SvgEngine()
    assert engine.idle_unload_secs == 0
    engine.attach(FakeModel())
    assert engine.maybe_unload_idle(now=time.monotonic() + 10**9) is False
    assert engine.loaded is True


def test_idle_unload_seconds_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("UNLIMITED_SVG_IDLE_UNLOAD_SECS", "300")
    assert SvgEngine().idle_unload_secs == 300.0
    monkeypatch.setenv("UNLIMITED_SVG_IDLE_UNLOAD_SECS", "0")
    assert SvgEngine().idle_unload_secs == 0.0


def test_watchdog_is_injected_only_when_idle_unload_is_enabled():
    started = []
    disabled = SvgEngine(idle_unload_secs=0)
    httpd = serve(disabled, port=0, start_loader=lambda _fn: None, start_watchdog=started.append)
    httpd.server_close()
    assert started == []
    enabled = SvgEngine(idle_unload_secs=60)
    httpd = serve(enabled, port=0, start_loader=lambda _fn: None, start_watchdog=started.append)
    httpd.server_close()
    assert len(started) == 1


def test_watchdog_unloads_an_idle_model():
    engine = SvgEngine(idle_unload_secs=0.1)
    engine.attach(FakeModel())
    httpd = serve(engine, port=0, start_loader=lambda _fn: None)
    try:
        deadline = time.monotonic() + 3
        while engine.loaded and time.monotonic() < deadline:
            time.sleep(0.02)
        assert engine.loaded is False
        assert engine.state == "idle"
    finally:
        engine.stop_watchdog()
        httpd.server_close()


def test_health_state_transitions_through_idle_and_error(make_server, monkeypatch):
    fail = {"on": True}

    def fake_load(precision):
        if fail["on"]:
            raise RuntimeError("weights missing")
        return FakeModel()

    monkeypatch.setattr(server_module, "load_model", fake_load)
    engine = SvgEngine(idle_unload_secs=60)
    base = make_server(engine)
    assert get(base, "/health") == (200, health_body("loading", False))
    engine.attach(FakeModel())
    assert get(base, "/health") == (200, health_body("loaded", True))
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    assert get(base, "/health") == (200, health_body("idle", False, idle_unloads=1))
    status, body = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 500
    assert body == {"error": "weights missing", "loading_error": "weights missing"}
    assert get(base, "/health") == (
        200,
        health_body("error", False, idle_unloads=1, loading_error="weights missing"),
    )
    fail["on"] = False
    status, body = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 200 and body["cached"] is False
    assert get(base, "/health") == (200, health_body("loaded", True, idle_unloads=1, reloads=1))


def test_health_reports_loading_during_a_reload(make_server, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow_load(precision):
        started.set()
        assert release.wait(2)
        return FakeModel()

    monkeypatch.setattr(server_module, "load_model", slow_load)
    engine = SvgEngine(idle_unload_secs=60)
    engine.attach(FakeModel())
    base = make_server(engine)
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    result: dict[str, tuple[int, dict]] = {}
    worker = threading.Thread(
        target=lambda: result.setdefault(
            "r", post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
        )
    )
    worker.start()
    try:
        assert started.wait(1)
        assert get(base, "/health") == (
            200,
            health_body("loading", False, idle_unloads=1),
        )
    finally:
        release.set()
        worker.join(5)
    assert result["r"][0] == 200
    assert engine.state == "loaded"


def test_startup_load_takes_the_shared_gpu_lock(tmp_path, monkeypatch):
    path = tmp_path / "gpu.lock"
    called = []
    monkeypatch.setattr(
        server_module, "load_model", lambda precision: called.append(precision) or FakeModel()
    )
    holder = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    engine = SvgEngine(gpu_lock_file=str(path), gpu_lock_wait_secs=0)
    try:
        with pytest.raises(GpuBusyError):
            engine.load()
        assert called == []
        assert engine.loaded is False
        assert engine.state == "error"
        assert engine.loading_error is not None
        assert "gpu busy" in engine.loading_error
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)


def test_startup_load_waits_for_the_shared_gpu_lock(tmp_path, monkeypatch):
    path = tmp_path / "gpu.lock"
    monkeypatch.setattr(server_module, "load_model", lambda precision: FakeModel())
    holder = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    engine = SvgEngine(gpu_lock_file=str(path), gpu_lock_wait_secs=3)
    errors: list[BaseException] = []
    worker = threading.Thread(target=lambda: _record(errors, engine.load))
    worker.start()
    try:
        time.sleep(0.15)
        assert worker.is_alive(), "startup load must wait while the GPU lock is held"
        assert engine.loaded is False
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
        worker.join(3)
    assert errors == []
    assert engine.loaded is True
    assert engine.state == "loaded"


def _record(errors: list[BaseException], fn) -> None:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 — re-raised by the test's assertion
        errors.append(exc)


def test_concurrent_post_during_startup_waits_for_the_single_load(make_server, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def slow_load(precision):
        calls.append(precision)
        started.set()
        assert release.wait(3)
        return FakeModel()

    monkeypatch.setattr(server_module, "load_model", slow_load)
    engine = SvgEngine()
    base = make_server(engine)
    load_errors: list[BaseException] = []
    loader = threading.Thread(target=lambda: _record(load_errors, engine.load))
    loader.start()
    assert started.wait(1)
    results: dict[str, tuple[int, dict]] = {}
    posts = [
        threading.Thread(
            target=lambda name=name: results.setdefault(
                name, post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
            )
        )
        for name in ("first", "second")
    ]
    for thread in posts:
        thread.start()
    try:
        time.sleep(0.2)
        assert calls == ["q8"], "a POST during startup must wait, not start a second load"
    finally:
        release.set()
        loader.join(3)
        for thread in posts:
            thread.join(5)
    assert load_errors == []
    assert calls == ["q8"]
    assert sorted(name for name in results) == ["first", "second"]
    for status, body in results.values():
        assert status == 200, body
        assert body["svg"].startswith("<svg")
    assert engine.loaded is True


def test_concurrent_cache_miss_reload_is_single_flight(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def slow_load(precision):
        calls.append(precision)
        started.set()
        assert release.wait(3)
        return FakeModel()

    monkeypatch.setattr(server_module, "load_model", slow_load)
    engine = SvgEngine(idle_unload_secs=60)
    engine.attach(FakeModel())
    engine.generate_cached(PNG_1X1, 32, 0.0)
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    results: dict[str, tuple[str, bool]] = {}
    errors: list[BaseException] = []
    workers = [
        threading.Thread(
            target=lambda tokens=tokens: results.setdefault(
                f"tokens-{tokens}",
                _guarded(errors, engine.generate_cached, PNG_1X1, tokens, 0.0),
            )
        )
        for tokens in (64, 128)
    ]
    for thread in workers:
        thread.start()
    try:
        assert started.wait(1)
        time.sleep(0.2)
        assert calls == ["q8"], "only one reload may be in flight"
    finally:
        release.set()
        for thread in workers:
            thread.join(5)
    assert errors == []
    assert calls == ["q8"]
    assert results["tokens-64"][1] is False
    assert results["tokens-128"][1] is False
    assert engine.state == "loaded"
    assert engine.reloads == 1


def _guarded(errors, fn, *args):
    try:
        return fn(*args)
    except BaseException as exc:  # noqa: BLE001 — reported by the test
        errors.append(exc)
        raise


def test_cache_miss_reload_and_render_share_one_gpu_lock_acquisition(tmp_path, monkeypatch):
    path = tmp_path / "gpu.lock"
    acquisitions: list[str] = []
    original_acquire = server_module._acquire_gpu_lock
    held_during: list[str] = []

    def counting_acquire(lock_path, wait_secs):
        acquisitions.append(str(lock_path))
        return original_acquire(lock_path, wait_secs)

    def assert_locked(where: str) -> None:
        probe = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held_during.append(where)
        finally:
            os.close(probe)

    def fake_load(precision):
        assert_locked("load")
        return LockCheckingModel()

    class LockCheckingModel(FakeModel):
        def generate(self, image, *, temperature: float, max_tokens: int) -> str:
            assert_locked("render")
            return super().generate(image, temperature=temperature, max_tokens=max_tokens)

    monkeypatch.setattr(server_module, "_acquire_gpu_lock", counting_acquire)
    monkeypatch.setattr(server_module, "load_model", fake_load)
    engine = SvgEngine(gpu_lock_file=str(path), gpu_lock_wait_secs=1, idle_unload_secs=60)
    engine.attach(LockCheckingModel())
    engine.generate_cached(PNG_1X1, 32, 0.0)
    assert acquisitions == [str(path)], "the initial render takes one lock"
    acquisitions.clear()
    held_during.clear()
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    svg, cached = engine.generate_cached(PNG_1X1, 64, 0.0)
    assert svg.startswith("<svg") and cached is False
    assert acquisitions == [str(path)], "reload + render share ONE GPU lock acquisition"
    assert held_during == ["load", "render"], "the lock is held across both"
    assert engine.reloads == 1


def test_observability_logs_idle_unload_and_reload(monkeypatch, capsys):
    monkeypatch.setattr(server_module, "load_model", lambda precision: FakeModel())
    engine = SvgEngine(idle_unload_secs=60)
    engine.attach(FakeModel())
    assert engine.maybe_unload_idle(now=engine._last_used + 61) is True
    engine.generate_cached(PNG_1X1, 64, 0.0)
    out = capsys.readouterr().out
    assert "idle unload: dropped model" in out
    assert "reload start" in out
    assert "reload ok in " in out
    # Every line carries a UTC timestamp.
    stamp = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z unlimited-svg-engine: ")
    for line in out.splitlines():
        assert stamp.match(line), line


def test_initial_load_failure_is_surfaced_and_retried_over_http(make_server, monkeypatch):
    fail = {"on": True}

    def fake_load(precision):
        if fail["on"]:
            raise RuntimeError("weights missing")
        return FakeModel()

    monkeypatch.setattr(server_module, "load_model", fake_load)
    engine = SvgEngine()
    base = make_server(engine)
    with pytest.raises(RuntimeError, match="weights missing"):
        engine.load()
    assert engine.state == "error"
    assert engine.loading_error == "weights missing"
    assert get(base, "/health") == (
        200,
        health_body("error", False, loading_error="weights missing"),
    )
    fail["on"] = False
    status, body = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
    assert status == 200 and body["cached"] is False
    assert get(base, "/health") == (200, health_body("loaded", True))


def _start_test_server(engine: SvgEngine, monkeypatch, logs: list[str]) -> tuple:
    """Start a server on an ephemeral port, recording `_log` lines and
    socketserver's unhandled-error callback (which would print a traceback)."""
    original_log = server_module._log

    def recording_log(message: str) -> None:
        logs.append(message)
        original_log(message)

    monkeypatch.setattr(server_module, "_log", recording_log)
    httpd = serve(engine, port=0, start_loader=lambda _fn: None, start_watchdog=lambda _fn: None)
    unhandled: list[object] = []
    httpd.handle_error = lambda request, client_address: unhandled.append(  # type: ignore[method-assign]
        (request, client_address)
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, unhandled


def _raw_post(port: int, body: bytes, declared_length: int | None = None) -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", port), timeout=3)
    length = len(body) if declared_length is None else declared_length
    head = (
        "POST /api/svg?max_tokens=64&temperature=0 HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: image/png\r\n"
        f"Content-Length: {length}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    sock.sendall(head + body)
    return sock


def test_client_disconnect_during_render_writes_no_traceback_and_finishes_the_render(
    monkeypatch, capfd
):
    started = threading.Event()
    release = threading.Event()

    class BlockingModel(FakeModel):
        def generate(self, image, *, temperature: float, max_tokens: int) -> str:
            started.set()
            assert release.wait(3)
            return super().generate(image, temperature=temperature, max_tokens=max_tokens)

    logs: list[str] = []
    engine = SvgEngine()
    engine.attach(BlockingModel())
    httpd, unhandled = _start_test_server(engine, monkeypatch, logs)
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        sock = _raw_post(port, PNG_1X1)
        # Linger 0 makes close send RST, so the late response write fails.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        assert started.wait(2), "the render reached the model"
        sock.close()
        time.sleep(0.1)
        release.set()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any(
            "client disconnected while writing response" in line for line in logs
        ):
            time.sleep(0.01)
        assert any("client disconnected while writing response" in line for line in logs), logs

        # The render ran to completion: the same request is now a cache hit.
        status, body = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
        assert status == 200 and body["cached"] is True
        assert get(base, "/health")[0] == 200
        assert unhandled == []
        captured = capfd.readouterr()
        assert "Traceback" not in captured.err
        assert "Traceback" not in captured.out
        disconnect_logs = [
            line for line in logs if "client disconnected while writing response" in line
        ]
        assert len(disconnect_logs) == 1
        assert "\n" not in disconnect_logs[0]
    finally:
        release.set()
        httpd.shutdown()
        httpd.server_close()


def test_client_disconnect_while_reading_body_is_clean_and_next_request_works(monkeypatch, capfd):
    logs: list[str] = []
    engine = SvgEngine()
    model = FakeModel()
    engine.attach(model)
    httpd, unhandled = _start_test_server(engine, monkeypatch, logs)
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        sock = _raw_post(port, PNG_1X1, declared_length=len(PNG_1X1) + 64)
        sock.close()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any(
            "client disconnected while reading request body" in line for line in logs
        ):
            time.sleep(0.01)
        assert any("client disconnected while reading request body" in line for line in logs), logs
        assert model.calls == [], "a truncated image body must not be rendered"

        status, body = post(base, "/api/svg?max_tokens=64&temperature=0", PNG_1X1)
        assert status == 200 and body["cached"] is False
        assert get(base, "/health")[0] == 200
        assert unhandled == []
        captured = capfd.readouterr()
        assert "Traceback" not in captured.err
        assert "Traceback" not in captured.out
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_gpu_lock_wait_budget_reserves_render_time():
    engine = SvgEngine(
        gpu_lock_file="/tmp/test-gpu.lock",
        gpu_lock_wait_secs=600,
        request_timeout_secs=900,
    )
    assert engine.gpu_lock_wait_budget(5_000) == 600
    # 15 s overhead + 30000 / 50 tok/s = 615 s, leaving 900 - 615 - 10 = 275 s.
    assert engine.gpu_lock_wait_budget(30_000) == 275
    assert engine.gpu_lock_wait_budget(60_000) == 0


def test_generate_uses_the_budgeted_gpu_lock_wait(monkeypatch):
    seen = []

    def fake_acquire(path, wait_secs):
        seen.append((path, wait_secs))
        return None

    monkeypatch.setattr(server_module, "_acquire_gpu_lock", fake_acquire)
    engine = SvgEngine(
        gpu_lock_file="/tmp/test-gpu.lock",
        gpu_lock_wait_secs=600,
        request_timeout_secs=900,
    )
    engine.attach(FakeModel())
    svg, cached = engine.generate_cached(PNG_1X1, 30_000, 0.0)
    assert svg.startswith("<svg")
    assert cached is False
    assert seen == [("/tmp/test-gpu.lock", 275)]


def test_svg_engine_reads_request_timeout_environment(monkeypatch):
    monkeypatch.setenv("UNLIMITED_SVG_REQUEST_TIMEOUT_S", "600")
    engine = SvgEngine(gpu_lock_file="/tmp/test-gpu.lock", gpu_lock_wait_secs=600)
    assert engine.request_timeout_secs == 600.0
    assert engine.gpu_lock_wait_budget(30_000) == 0


def test_gpu_busy_retry_after_is_a_bounded_fixed_hint():
    assert GpuBusyError("/tmp/test-gpu.lock", 0).retry_after_secs == 30
    assert GpuBusyError("/tmp/test-gpu.lock", 275).retry_after_secs == 30


def test_gpu_lock_wait_budget_honours_a_per_request_timeout():
    engine = SvgEngine(
        gpu_lock_file="/tmp/test-gpu.lock",
        gpu_lock_wait_secs=600,
        request_timeout_secs=900,
    )
    # 15 s overhead + 30000 / 50 tok/s = 615 s, leaving 700 - 615 - 10 = 75 s.
    assert engine.gpu_lock_wait_budget(30_000, 700) == 75
    assert engine.request_fits_budget(30_000, 625) is True
    assert engine.request_fits_budget(30_000, 600) is False


def test_generate_uses_the_per_request_timeout_budget(monkeypatch):
    seen = []

    def fake_acquire(path, wait_secs):
        seen.append((path, wait_secs))
        return None

    monkeypatch.setattr(server_module, "_acquire_gpu_lock", fake_acquire)
    engine = SvgEngine(
        gpu_lock_file="/tmp/test-gpu.lock",
        gpu_lock_wait_secs=600,
        request_timeout_secs=900,
    )
    engine.attach(FakeModel())
    svg, cached = engine.generate_cached(PNG_1X1, 30_000, 0.0, request_timeout_secs=700)
    assert svg.startswith("<svg")
    assert cached is False
    assert seen == [("/tmp/test-gpu.lock", 75)]


def test_http_request_timeout_s_caps_the_gpu_lock_wait(make_server, monkeypatch):
    seen = []

    def fake_acquire(path, wait_secs):
        seen.append((path, wait_secs))
        return None

    monkeypatch.setattr(server_module, "_acquire_gpu_lock", fake_acquire)
    engine = SvgEngine(
        gpu_lock_file="/tmp/test-gpu.lock",
        gpu_lock_wait_secs=600,
        request_timeout_secs=900,
    )
    engine.attach(FakeModel())
    base = make_server(engine)
    status, body = post(base, "/api/svg?max_tokens=64&temperature=0&request_timeout_s=100", PNG_1X1)
    assert status == 200
    assert body["cached"] is False
    # 15 s overhead + 64 / 50 tok/s = 16.28 s, leaving 100 - 16.28 - 10 = 73 s.
    assert seen == [("/tmp/test-gpu.lock", 73)]


def test_max_tokens_above_the_limit_is_400(server):
    engine, base = server
    engine.attach(FakeModel())
    for value in ("30001", "0", "-1"):
        status, body = post(base, f"/api/svg?max_tokens={value}&temperature=0", PNG_1X1)
        assert status == 400
        assert "max_tokens" in body["error"]
    assert engine._model.calls == []  # noqa: SLF001 — no render started


def test_render_budget_that_exceeds_the_request_timeout_is_refused(make_server, monkeypatch):
    engine = SvgEngine(gpu_lock_file="/tmp/test-gpu.lock", gpu_lock_wait_secs=600)
    engine.attach(FakeModel())
    base = make_server(engine)

    acquisitions = []
    monkeypatch.setattr(
        server_module,
        "_acquire_gpu_lock",
        lambda path, wait_secs: acquisitions.append((path, wait_secs)) or None,
    )
    status, body = post(
        base, "/api/svg?max_tokens=30000&temperature=0&request_timeout_s=600", PNG_1X1
    )
    assert status == 400
    assert body["error"] == "render_budget_exceeded"
    assert engine._model.calls == []  # noqa: SLF001
    assert acquisitions == [], "no GPU lock or render is started"

    with pytest.raises(server_module.RenderBudgetExceededError):
        engine.generate_cached(PNG_1X1, 30_000, 0.0, request_timeout_secs=600)


def test_invalid_request_timeout_s_is_400(server):
    engine, base = server
    engine.attach(FakeModel())
    status, body = post(base, "/api/svg?max_tokens=64&request_timeout_s=abc", PNG_1X1)
    assert status == 400
    assert engine._model.calls == []  # noqa: SLF001


def test_startup_load_lock_wait_is_capped(tmp_path, monkeypatch):
    seen = []

    def fake_acquire(path, wait_secs):
        seen.append((path, wait_secs))
        return None

    monkeypatch.setattr(server_module, "_acquire_gpu_lock", fake_acquire)
    monkeypatch.setattr(server_module, "load_model", lambda precision: FakeModel())
    engine = SvgEngine(
        gpu_lock_file=str(tmp_path / "gpu.lock"),
        gpu_lock_wait_secs=600,
        ready_timeout_secs=900,
    )
    assert engine.startup_gpu_lock_wait_budget() == 120
    engine.load()
    assert seen == [(str(tmp_path / "gpu.lock"), 120)]
    assert engine.loaded is True

    # A shorter ready timeout leaves room for the load itself after the wait.
    assert (
        SvgEngine(
            gpu_lock_file=str(tmp_path / "gpu.lock"),
            gpu_lock_wait_secs=600,
            ready_timeout_secs=150,
        ).startup_gpu_lock_wait_budget()
        == 90
    )
    assert (
        SvgEngine(
            gpu_lock_file=str(tmp_path / "gpu.lock"),
            gpu_lock_wait_secs=600,
            ready_timeout_secs=60,
        ).startup_gpu_lock_wait_budget()
        == 0
    )


def test_ready_timeout_environment_is_read(monkeypatch):
    monkeypatch.setenv("UNLIMITED_SVG_READY_TIMEOUT_S", "300")
    engine = SvgEngine(gpu_lock_file="/tmp/test-gpu.lock", gpu_lock_wait_secs=600)
    assert engine.ready_timeout_secs == 300.0
    assert engine.startup_gpu_lock_wait_budget() == 120
