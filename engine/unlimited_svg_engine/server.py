"""The MLX engine behind the Rust front.

One process, one model, one request at a time. The front owns the public socket
and the queue; this server binds loopback only and does exactly two things:

    GET  /health   -> {"status": "ok", "loaded": bool, "state": str,
                       "idle_unloads": int, "reloads": int} (+ loading_error on error)
    POST /api/svg  -> body = raw image bytes; ?max_tokens=&temperature=
                      (&request_timeout_s= optional per-request budget)

The model is loaded EAGERLY at startup on a background thread. The previous
server built it on the first request, which made `loaded` false for hours after
a restart and made readiness meaningless; here a 200 with `loaded: true` means
the weights are resident. When `UNLIMITED_SVG_IDLE_UNLOAD_SECS` is non-zero the
weights are dropped after that many idle seconds and loaded again on demand
under the shared GPU lock; cached renders still work while unloaded. A cache
miss takes ONE GPU lock acquisition across reload + render, and the startup
load takes the same lock while serialized with requests.

A client disconnect during a render does not cancel it: `model.generate` is a
blocking Python/MLX call with no cancellation callback, so the render finishes
(and its result stays cached). The broken response write is logged as one line
and the connection is closed; the handler and server stay healthy.
"""

from __future__ import annotations

import contextlib
import fcntl
import gc
import hashlib
import io
import json
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

MAX_UPLOAD = 32 * 1024 * 1024
DEFAULT_MAX_TOKENS = 30_000
# The model's useful context is ~31.7k tokens; accepting more cannot produce a
# valid SVG and would let a lock-free render outrun the front's request timeout.
MAX_MAX_TOKENS = 30_000
DEFAULT_PORT = 19_213
# Bounded in-process caches. Generation is deterministic for temperature=0, so
# the same bytes + parameters must produce the same SVG; anything else is a
# miss. These are process-local (a restart forgets them) and cheap enough that
# the public response still carries only the original fields plus `cached`.
DEFAULT_CACHE_ENTRIES = 64
DEFAULT_CACHE_MAX_BYTES = 32 * 1024 * 1024
DEFAULT_EMBED_CACHE_ENTRIES = 8
DEFAULT_GPU_LOCK_WAIT_SECS = 300
DEFAULT_REQUEST_TIMEOUT_SECS = 900
DEFAULT_READY_TIMEOUT_SECS = 900
# A waiting render must leave the front's request timeout room for the reload
# and the render that follow the lock. The decode floor is deliberately below
# the measured worst case (~62 tok/s at 30k context) so a slow run still fits
# inside the request budget instead of being orphaned after the front gives up.
MIN_DECODE_TOKENS_PER_SECOND = 50.0
RENDER_OVERHEAD_SECS = 15.0
REQUEST_SAFETY_MARGIN_SECS = 10.0
# A busy shared GPU lock is a transient hold, not a prediction that the holder
# will release exactly when our wait budget ends. Tell callers to retry after a
# short bounded interval instead of echoing the (potentially 275 s) wait.
GPU_BUSY_RETRY_AFTER_SECS = 30
# Startup/initial-load lock wait is capped below the front's ready timeout so
# the supervisor does not kill and restart a loader still queued on the lock.
# Leave room for the weight load itself after acquiring the lock.
STARTUP_LOCK_WAIT_MAX_SECS = 120
STARTUP_LOAD_RESERVE_SECS = 60


class GpuBusyError(RuntimeError):
    """The shared cross-process GPU lock stayed held for the whole wait."""

    def __init__(self, path: str, waited_secs: int) -> None:
        super().__init__(f"gpu busy: another MLX service holds {path} (waited {waited_secs} s)")
        self.retry_after_secs = GPU_BUSY_RETRY_AFTER_SECS


class InvalidRequestError(ValueError):
    """The request parameters are outside the engine's contract."""


class RenderBudgetExceededError(RuntimeError):
    """The reserved render estimate does not fit the request timeout budget."""


def _utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _log(message: str) -> None:
    print(f"{_utc_timestamp()} unlimited-svg-engine: {message}", flush=True)


def _acquire_gpu_lock(path: str | None, wait_secs: int) -> int | None:
    """Take an exclusive advisory lock on `path`, or return None when disabled.

    Co-resident MLX services that name the same file serialize their GPU work
    instead of time-slicing one Metal GPU. Open/syscall failures fail open with
    a log line so a bad path cannot take rendering down.
    """
    if not path:
        return None
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    except OSError as exc:
        print(f"cannot open GPU lock {path}: {exc}; proceeding without it", flush=True)
        return None
    deadline = time.monotonic() + wait_secs
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise GpuBusyError(path, wait_secs) from None
            time.sleep(0.05)
        except OSError as exc:
            os.close(fd)
            print(f"cannot lock GPU lock {path}: {exc}; proceeding without it", flush=True)
            return None


def _release_gpu_lock(fd: int | None) -> None:
    if fd is None:
        return
    with contextlib.suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)
    with contextlib.suppress(OSError):
        os.close(fd)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _clear_mlx_cache() -> None:
    """Drop MLX's free-buffer cache after a load or render; best effort so the
    module still imports and tests run on a machine without MLX."""
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def _release_mlx_cache() -> None:
    """Best-effort Metal synchronization before dropping the model: sync
    queued work, then release MLX's cached buffers. A no-op without MLX."""
    try:
        import mlx.core as mx

        mx.synchronize()
        mx.clear_cache()
    except Exception:
        pass


def install_embedding_cache(model: Any, capacity: int) -> Any:
    """Remember the last `capacity` vision embeddings on the model.

    Upstream keeps exactly one (`cached_key`/`cached_embeds`); an LRU keeps
    repeated/interleaved images warm without changing the model itself. The
    embedding is small (~3 MB), so the default of 8 is tens of megabytes.
    """
    if capacity <= 0 or not callable(getattr(model, "_embed", None)):
        return model
    if getattr(model, "_unlimited_svg_embedding_cache", False):
        return model
    original = model._embed
    entries: OrderedDict[bytes, Any] = OrderedDict()
    lock = threading.Lock()

    def key_for(canvas: Any) -> bytes | None:
        try:
            raw = canvas.tobytes()
            meta = repr(getattr(canvas, "size", None)).encode("ascii", "replace")
            return hashlib.sha256(meta + b"\0" + raw).digest()
        except Exception:
            return None

    def cached_embed(canvas: Any) -> Any:
        key = key_for(canvas)
        if key is not None:
            with lock:
                if key in entries:
                    entries.move_to_end(key)
                    return entries[key]
        embeddings = original(canvas)
        if key is not None:
            with lock:
                entries[key] = embeddings
                entries.move_to_end(key)
                while len(entries) > capacity:
                    entries.popitem(last=False)
        return embeddings

    try:
        model._embed = cached_embed
        model._unlimited_svg_embedding_cache = True
    except Exception:
        return model
    return model


def load_model(precision: str = "q8") -> Any:
    """Import and build the model. Imported here, not at module scope, so the
    server (and its tests) can run on a machine with no MLX installed."""
    from unlimited_svg_mlx.model import UnlimitedSVG

    return UnlimitedSVG(precision=precision)


class SvgEngine:
    """Holds the model and the single lock the whole design rests on."""

    def __init__(
        self,
        precision: str | None = None,
        cache_entries: int | None = None,
        cache_max_bytes: int | None = None,
        embed_cache_entries: int | None = None,
        gpu_lock_file: str | None = None,
        gpu_lock_wait_secs: int | None = None,
        idle_unload_secs: float | None = None,
        request_timeout_secs: float | None = None,
        ready_timeout_secs: float | None = None,
    ) -> None:
        self._precision = precision or os.environ.get("UNLIMITED_SVG_PRECISION", "q8")
        self._model: Any | None = None
        self._model_generation = 0
        self._lock = threading.Lock()
        self._loading_error: str | None = None
        self._last_used = time.monotonic()
        self._loaded_once = False
        self._reloading = False
        self._idle_unloads = 0
        self._reloads = 0
        self._stop_watchdog = threading.Event()
        self._idle_unload_secs = (
            float(_env_int("UNLIMITED_SVG_IDLE_UNLOAD_SECS", 0))
            if idle_unload_secs is None
            else max(0.0, float(idle_unload_secs))
        )
        self._cache_entries = (
            _env_int("UNLIMITED_SVG_CACHE_ENTRIES", DEFAULT_CACHE_ENTRIES)
            if cache_entries is None
            else max(0, cache_entries)
        )
        self._cache_max_bytes = (
            _env_int("UNLIMITED_SVG_CACHE_MAX_BYTES", DEFAULT_CACHE_MAX_BYTES)
            if cache_max_bytes is None
            else max(0, cache_max_bytes)
        )
        self._embed_cache_entries = (
            _env_int("UNLIMITED_SVG_EMBED_CACHE_ENTRIES", DEFAULT_EMBED_CACHE_ENTRIES)
            if embed_cache_entries is None
            else max(0, embed_cache_entries)
        )
        self._cache: OrderedDict[tuple[str, int, float, str, int], str] = OrderedDict()
        self._cache_bytes = 0
        self._gpu_lock_file = (
            (os.environ.get("GPU_LOCK_FILE", "").strip() or None)
            if gpu_lock_file is None
            else (gpu_lock_file.strip() or None)
        )
        self._gpu_lock_wait_secs = (
            _env_int("GPU_LOCK_WAIT_SECS", DEFAULT_GPU_LOCK_WAIT_SECS)
            if gpu_lock_wait_secs is None
            else max(0, gpu_lock_wait_secs)
        )
        self._request_timeout_secs = (
            float(_env_int("UNLIMITED_SVG_REQUEST_TIMEOUT_S", DEFAULT_REQUEST_TIMEOUT_SECS))
            if request_timeout_secs is None
            else max(0.0, float(request_timeout_secs))
        )
        self._ready_timeout_secs = (
            float(_env_int("UNLIMITED_SVG_READY_TIMEOUT_S", DEFAULT_READY_TIMEOUT_SECS))
            if ready_timeout_secs is None
            else max(0.0, float(ready_timeout_secs))
        )

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def state(self) -> str:
        """`loaded`, `idle`, `loading` or `error`.

        `idle` means the model was resident once and is now unloaded and
        reloadable on demand; `loading` covers the first load and a reload.
        """
        if self._model is not None:
            return "loaded"
        if self._loading_error is not None:
            return "error"
        if self._reloading:
            return "loading"
        if self._loaded_once:
            return "idle"
        return "loading"

    @property
    def loading_error(self) -> str | None:
        return self._loading_error

    @property
    def idle_unload_secs(self) -> float:
        return self._idle_unload_secs

    @property
    def idle_unloads(self) -> int:
        return self._idle_unloads

    @property
    def reloads(self) -> int:
        return self._reloads

    @property
    def request_timeout_secs(self) -> float:
        return self._request_timeout_secs

    @property
    def ready_timeout_secs(self) -> float:
        return self._ready_timeout_secs

    def _effective_request_timeout(self, request_timeout_secs: float | None) -> float:
        if request_timeout_secs is None:
            return self._request_timeout_secs
        timeout = float(request_timeout_secs)
        if not math.isfinite(timeout) or timeout <= 0:
            raise InvalidRequestError("request_timeout_s must be a positive number")
        return timeout

    @staticmethod
    def render_estimate_secs(max_tokens: int) -> float:
        tokens = max(0, int(max_tokens))
        return RENDER_OVERHEAD_SECS + tokens / MIN_DECODE_TOKENS_PER_SECOND

    def request_fits_budget(
        self, max_tokens: int, request_timeout_secs: float | None = None
    ) -> bool:
        """Whether the reserved render estimate fits the request timeout."""
        budget = self._effective_request_timeout(request_timeout_secs)
        remaining = budget - self.render_estimate_secs(max_tokens) - REQUEST_SAFETY_MARGIN_SECS
        # Tiny tolerance for a float budget round-tripped through the front.
        return remaining >= -1e-6

    def gpu_lock_wait_budget(
        self, max_tokens: int, request_timeout_secs: float | None = None
    ) -> int:
        """The longest shared-GPU-lock wait this request can afford.

        Capped by `GPU_LOCK_WAIT_SECS` and by what remains of the effective
        request timeout (`request_timeout_s` from the front, else
        `UNLIMITED_SVG_REQUEST_TIMEOUT_S`) after reserving a conservative
        reload+render estimate. Without this a 600 s wait behind another MLX
        service plus a long render would outlive the request timeout, which
        would drop the caller while the engine kept rendering off the request.
        """
        budget = self._effective_request_timeout(request_timeout_secs)
        remaining = budget - self.render_estimate_secs(max_tokens) - REQUEST_SAFETY_MARGIN_SECS
        return max(0, min(self._gpu_lock_wait_secs, int(remaining)))

    def startup_gpu_lock_wait_budget(self) -> int:
        """Cap the initial/startup load's wait for the shared GPU lock.

        The front's supervisor restarts an initial loader that misses the ready
        deadline. Waiting the full `GPU_LOCK_WAIT_SECS` leaves no time for the
        weight load itself, so startup waits at most 120 s and never longer
        than the ready timeout minus a reserve for the load.
        """
        ready_for_wait = max(0.0, self._ready_timeout_secs - STARTUP_LOAD_RESERVE_SECS)
        return max(
            0,
            min(self._gpu_lock_wait_secs, STARTUP_LOCK_WAIT_MAX_SECS, int(ready_for_wait)),
        )

    def attach(self, model: Any) -> None:
        """Give the engine a ready model (a test double, or a preloaded one)."""
        with self._lock:
            self._model = install_embedding_cache(model, self._embed_cache_entries)
            self._model_generation += 1
            self._cache.clear()
            self._cache_bytes = 0
            self._loading_error = None
            self._loaded_once = True
            self._last_used = time.monotonic()

    def _load_locked(self, *, gpu_lock_held: bool) -> None:
        """Load the weights while the caller holds `_lock` and `_model` is None.

        Takes the shared GPU lock unless the caller already holds it (a
        cache-miss request holds ONE acquisition across reload + render). A
        failed weight load records `loading_error`; a busy GPU lock during an
        on-demand reload does not (the engine stays idle and retryable).
        """
        was_loaded_once = self._loaded_once
        kind = "reload" if was_loaded_once else "load"
        started = time.monotonic()
        _log(f"{kind} start")
        gpu_lock: int | None = None
        error: Exception | None = None
        try:
            if not gpu_lock_held:
                gpu_lock = _acquire_gpu_lock(
                    self._gpu_lock_file, self.startup_gpu_lock_wait_budget()
                )
            model = load_model(self._precision)
            self._model = install_embedding_cache(model, self._embed_cache_entries)
            self._loaded_once = True
            self._last_used = time.monotonic()
            _clear_mlx_cache()
            if was_loaded_once:
                self._reloads += 1
        except Exception as exc:
            error = exc
            if not (was_loaded_once and isinstance(exc, GpuBusyError)):
                self._loading_error = str(exc)
            raise
        finally:
            if not gpu_lock_held:
                _release_gpu_lock(gpu_lock)
            elapsed = time.monotonic() - started
            if error is None:
                _log(f"{kind} ok in {elapsed:.2f}s")
            else:
                _log(f"{kind} failed in {elapsed:.2f}s: {error}")

    def load(self) -> None:
        """Build the model at startup. Idempotent, thread-safe and serialized
        against requests: the whole load holds `_lock` and the shared GPU lock,
        so a POST arriving during startup waits for this load instead of
        starting a second one. Failures stay surfaced on `/health`."""
        started = time.monotonic()
        with self._lock:
            if self._model is not None:
                return
            self._reloading = True
            self._loading_error = None
            try:
                self._load_locked(gpu_lock_held=False)
                # A cold load starts a fresh generation, like attach().
                self._model_generation += 1
                self._cache.clear()
                self._cache_bytes = 0
            except Exception as exc:
                self._loading_error = str(exc)
                raise
            finally:
                self._reloading = False
        _log(f"startup load complete in {time.monotonic() - started:.2f}s")

    def maybe_unload_idle(self, now: float | None = None) -> bool:
        """Drop the model if it has been idle for `idle_unload_secs`.

        Non-blocking: a render or reload in flight holds `_lock` and this is a
        no-op. Caches and `_model_generation` are left intact; the embedding
        LRU closure cycle is broken by `gc.collect()`.
        """
        if self._idle_unload_secs <= 0 or self._model is None:
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._model is None:
                return False
            current = time.monotonic() if now is None else now
            idle_for = current - self._last_used
            # Monotonic timestamps are large floats; adding the threshold and
            # subtracting again can land a few ULPs under it. Treat the exact
            # boundary as elapsed.
            if idle_for + 1e-6 < self._idle_unload_secs:
                return False
            self._model = None
            self._idle_unloads += 1
            _log(
                f"idle unload: dropped model after {idle_for:.1f}s idle "
                f"(threshold {self._idle_unload_secs:.1f}s)"
            )
            gc.collect()
            _release_mlx_cache()
            return True
        finally:
            self._lock.release()

    def _watchdog_loop(self) -> None:
        interval = max(0.05, min(1.0, self._idle_unload_secs / 4.0))
        while not self._stop_watchdog.wait(interval):
            try:
                self.maybe_unload_idle()
            except Exception as exc:  # never let the watchdog thread die
                print(f"idle unload watchdog: {exc}", flush=True)

    def stop_watchdog(self) -> None:
        self._stop_watchdog.set()

    def _cache_get(self, key: tuple[str, int, float, str, int]) -> str | None:
        svg = self._cache.pop(key, None)
        if svg is None:
            return None
        self._cache[key] = svg
        return svg

    def _cache_put(self, key: tuple[str, int, float, str, int], svg: str) -> None:
        if self._cache_entries <= 0:
            return
        size = len(svg.encode("utf-8"))
        if size > self._cache_max_bytes:
            return
        previous = self._cache.pop(key, None)
        if previous is not None:
            self._cache_bytes -= len(previous.encode("utf-8"))
        self._cache[key] = svg
        self._cache_bytes += size
        while self._cache and (
            len(self._cache) > self._cache_entries or self._cache_bytes > self._cache_max_bytes
        ):
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= len(evicted.encode("utf-8"))

    def generate_cached(
        self,
        image_bytes: bytes,
        max_tokens: int,
        temperature: float,
        request_timeout_secs: float | None = None,
    ) -> tuple[str, bool]:
        from PIL import Image

        if not 1 <= int(max_tokens) <= MAX_MAX_TOKENS:
            raise InvalidRequestError(f"max_tokens must be between 1 and {MAX_MAX_TOKENS}")
        request_timeout = self._effective_request_timeout(request_timeout_secs)
        if not self.request_fits_budget(max_tokens, request_timeout):
            raise RenderBudgetExceededError(
                f"estimated render {self.render_estimate_secs(max_tokens):.1f}s "
                f"does not fit in the {request_timeout:.1f}s request timeout"
            )
        key = (
            hashlib.sha256(image_bytes).hexdigest(),
            int(max_tokens),
            float(temperature),
            self._precision,
            self._model_generation,
        )
        with self._lock:
            self._last_used = time.monotonic()
            cached = self._cache_get(key)
            if cached is not None:
                return cached, True
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
            # A cache miss is the wake-up: load the weights back on demand.
            # ONE GPU lock acquisition covers reload + render, so a sequence of
            # co-resident services cannot burn the request budget waiting twice.
            need_reload = self._model is None
            if need_reload:
                self._reloading = True
                self._loading_error = None
            gpu_lock: int | None = None
            lock_wait_secs = self.gpu_lock_wait_budget(max_tokens, request_timeout)
            try:
                gpu_lock = _acquire_gpu_lock(self._gpu_lock_file, lock_wait_secs)
                if need_reload:
                    self._load_locked(gpu_lock_held=True)
                svg = self._model.generate(image, temperature=temperature, max_tokens=max_tokens)
            finally:
                _release_gpu_lock(gpu_lock)
                if need_reload:
                    self._reloading = False
            self._last_used = time.monotonic()
            self._cache_put(key, svg)
            _clear_mlx_cache()
            return svg, False

    def generate(
        self,
        image_bytes: bytes,
        max_tokens: int,
        temperature: float,
        request_timeout_secs: float | None = None,
    ) -> str:
        svg, _ = self.generate_cached(image_bytes, max_tokens, temperature, request_timeout_secs)
        return svg


def make_handler(engine: SvgEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _client_disconnected(self, where: str, exc: BaseException | None = None) -> None:
            self.close_connection = True
            detail = f": {type(exc).__name__}" if exc is not None else ""
            _log(f"client disconnected while {where}{detail}")

        def handle(self) -> None:
            """Keep a peer disconnect from reaching socketserver.handle_error,
            which would print a traceback for a normal aborted client."""
            try:
                super().handle()
            except ConnectionError as exc:
                self._client_disconnected("handling request", exc)

        def _json(
            self,
            code: int,
            payload: dict[str, Any],
            headers: dict[str, str] | None = None,
        ) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError as exc:
                # The client went away (often during a long render); there is
                # nobody to tell, so close cleanly with one concise log line.
                self._client_disconnected("writing response", exc)

        def _read_body(self, size: int) -> bytes | None:
            try:
                data = self.rfile.read(size)
            except ConnectionError as exc:
                self._client_disconnected("reading request body", exc)
                return None
            if len(data) != size:
                self.close_connection = True
                _log(
                    "client disconnected while reading request body: "
                    f"got {len(data)} of {size} bytes"
                )
                return None
            return data

        def do_GET(self) -> None:  # noqa: N802 — stdlib naming
            if urlsplit(self.path).path == "/health":
                payload: dict[str, Any] = {
                    "status": "ok",
                    "loaded": engine.loaded,
                    "state": engine.state,
                    "idle_unloads": engine.idle_unloads,
                    "reloads": engine.reloads,
                }
                if engine.loading_error is not None:
                    payload["loading_error"] = engine.loading_error
                return self._json(200, payload)
            return self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 — stdlib naming
            url = urlsplit(self.path)
            if url.path != "/api/svg":
                return self._json(404, {"error": "not found"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_UPLOAD:
                return self._json(400, {"error": f"image body required (max {MAX_UPLOAD} bytes)"})
            data = self._read_body(size)
            if data is None:
                return
            query = parse_qs(url.query)
            try:
                try:
                    max_tokens = int(query.get("max_tokens", [str(DEFAULT_MAX_TOKENS)])[-1])
                    temperature = float(query.get("temperature", ["0"])[-1])
                    raw_timeout = query.get("request_timeout_s", [None])[-1]
                    request_timeout = None if raw_timeout is None else float(raw_timeout)
                except ValueError as exc:
                    return self._json(400, {"error": f"invalid query parameter: {exc}"})
                started = time.perf_counter()
                # Not cancellable on disconnect: model.generate is a blocking
                # Python/MLX call with no cancellation callback, and killing a
                # thread is unsafe. Let it finish so the result stays cached;
                # _json swallows the broken pipe if the peer already left.
                svg, cached = engine.generate_cached(data, max_tokens, temperature, request_timeout)
                elapsed = time.perf_counter() - started
                return self._json(
                    200,
                    {
                        "svg": svg,
                        "bytes": len(svg.encode("utf-8")),
                        "seconds": round(elapsed, 2),
                        "cached": cached,
                    },
                )
            except InvalidRequestError as exc:
                return self._json(400, {"error": str(exc)})
            except RenderBudgetExceededError as exc:
                return self._json(400, {"error": "render_budget_exceeded", "detail": str(exc)})
            except GpuBusyError as exc:
                return self._json(
                    503,
                    {"error": str(exc)},
                    headers={"Retry-After": str(exc.retry_after_secs)},
                )
            except Exception as exc:  # the message is the caller's only debug
                return self._json(500, {"error": str(exc), "loading_error": engine.loading_error})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return Handler


def serve(
    engine: SvgEngine,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    start_loader: Callable[[Callable[[], None]], None] | None = None,
    start_watchdog: Callable[[Callable[[], None]], None] | None = None,
) -> ThreadingHTTPServer:
    """Bind and return the server. Loading is started separately so tests can
    bind without paying for a model. The idle watchdog is started only when
    idle unloading is enabled; tests can inject a no-op starter."""
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    starter = start_loader or (lambda fn: threading.Thread(target=fn, daemon=True).start())
    starter(engine.load)
    if engine.idle_unload_secs > 0:
        watchdog_starter = start_watchdog or (
            lambda fn: threading.Thread(
                target=fn, daemon=True, name="unlimited-svg-idle-watchdog"
            ).start()
        )
        watchdog_starter(engine._watchdog_loop)  # noqa: SLF001 — same module
    return server


def main() -> None:
    import sys

    engine = SvgEngine()
    port = int(os.environ.get("UNLIMITED_SVG_ENGINE_PORT", DEFAULT_PORT))
    try:
        server = serve(engine, port=port)
    except OSError as exc:
        print(f"cannot bind 127.0.0.1:{port}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    print(f"unlimited-svg engine listening on 127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
