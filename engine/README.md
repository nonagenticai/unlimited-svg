# unlimited-svg-engine

The MLX side of the service: loads `anionex/Unlimited-SVG-MLX-Q8` once and
answers `POST /api/svg` (raw image bytes) on loopback. The Rust front in
`../rust` is the only public listener; see the repository README.

```bash
uv sync --extra mlx                # Apple Silicon only
UNLIMITED_SVG_ENGINE_PORT=19213 uv run python -m unlimited_svg_engine
```

`GET /health` reports `loaded: true` only after the weights are resident and
adds `state: loaded|idle|loading|error`, the `idle_unloads`/`reloads` counters,
and `loading_error` when a load failed; the model loads eagerly at startup on a
background thread (holding the shared GPU lock and serializing with requests).
With `UNLIMITED_SVG_IDLE_UNLOAD_SECS` set above zero the weights are dropped
after that many idle seconds and loaded again on demand from a cache miss (one
GPU flock acquisition covers reload + render); cache hits are answered while
unloaded without reloading. Idle unload and reload start/result/duration are
logged with UTC timestamps. A client disconnect during a render does not cancel
the blocking MLX call (it has no cancellation callback): the render finishes
and its result stays cached, the broken response write is logged as one line,
and the connection is closed without a traceback.

When the shared GPU lock is held by another MLX service, the wait is bounded
both by `GPU_LOCK_WAIT_SECS` and by the room left in
`UNLIMITED_SVG_REQUEST_TIMEOUT_S` after a conservative reload/render estimate
(15 s overhead plus `max_tokens / 50` seconds). A long render therefore answers
503 quickly instead of consuming the front's request timeout and leaving an
orphaned render holding the GPU; cache hits still bypass the lock entirely.
