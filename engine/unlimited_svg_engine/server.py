"""The MLX engine behind the Rust front.

One process, one model, one request at a time. The front owns the public socket
and the queue; this server binds loopback only and does exactly three things:

    GET  /health   -> {"status": "ok", "loaded": bool}
    POST /api/svg  -> body = raw image bytes; ?max_tokens=&temperature=

The model is loaded EAGERLY at startup on a background thread. The previous
server built it on the first request, which made `loaded` false for hours after
a restart and made readiness meaningless; here a 200 with `loaded: true` means
the weights are resident.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

MAX_UPLOAD = 32 * 1024 * 1024
DEFAULT_MAX_TOKENS = 30_000
DEFAULT_PORT = 19_213


def load_model(precision: str = "q8") -> Any:
    """Import and build the model. Imported here, not at module scope, so the
    server (and its tests) can run on a machine with no MLX installed."""
    from unlimited_svg_mlx.model import UnlimitedSVG

    return UnlimitedSVG(precision=precision)


class SvgEngine:
    """Holds the model and the single lock the whole design rests on."""

    def __init__(self, precision: str | None = None) -> None:
        self._precision = precision or os.environ.get("UNLIMITED_SVG_PRECISION", "q8")
        self._model: Any | None = None
        self._lock = threading.Lock()
        self._loading_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def loading_error(self) -> str | None:
        return self._loading_error

    def attach(self, model: Any) -> None:
        """Give the engine a ready model (a test double, or a preloaded one)."""
        self._model = model

    def load(self) -> None:
        """Build the model. Idempotent and safe to run on a thread."""
        try:
            model = load_model(self._precision)
        except Exception as exc:  # surfaced on /health, never swallowed
            self._loading_error = str(exc)
            raise
        self._model = model

    def generate(self, image_bytes: bytes, max_tokens: int, temperature: float) -> str:
        from PIL import Image

        if self._model is None:
            raise RuntimeError("model not loaded")
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        with self._lock:
            return self._model.generate(image, temperature=temperature, max_tokens=max_tokens)


def make_handler(engine: SvgEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 — stdlib naming
            if urlsplit(self.path).path == "/health":
                return self._json(200, {"status": "ok", "loaded": engine.loaded})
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
            data = self.rfile.read(size)
            query = parse_qs(url.query)
            try:
                max_tokens = int(query.get("max_tokens", [str(DEFAULT_MAX_TOKENS)])[-1])
                temperature = float(query.get("temperature", ["0"])[-1])
                started = time.perf_counter()
                svg = engine.generate(data, max_tokens, temperature)
                elapsed = time.perf_counter() - started
                return self._json(
                    200,
                    {
                        "svg": svg,
                        "bytes": len(svg.encode("utf-8")),
                        "seconds": round(elapsed, 2),
                    },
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
) -> ThreadingHTTPServer:
    """Bind and return the server. Loading is started separately so tests can
    bind without paying for a model."""
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    starter = start_loader or (lambda fn: threading.Thread(target=fn, daemon=True).start())
    starter(engine.load)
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
