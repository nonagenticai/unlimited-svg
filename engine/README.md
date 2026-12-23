# unlimited-svg-engine

The MLX side of the service: loads `anionex/Unlimited-SVG-MLX-Q8` once and
answers `POST /api/svg` (raw image bytes) on loopback. The Rust front in
`../rust` is the only public listener; see the repository README.

```bash
uv sync --extra mlx                # Apple Silicon only
UNLIMITED_SVG_ENGINE_PORT=19213 uv run python -m unlimited_svg_engine
```

`POST /api/svg` accepts `?max_tokens=` (default and maximum `30000`; values
outside `1..=30000` answer `400`), `?temperature=`, and an optional
`?request_timeout_s=` per-request budget. When `request_timeout_s` is supplied
the engine caps its shared-GPU-lock wait against that remaining budget; direct
callers/tests without it fall back to `UNLIMITED_SVG_REQUEST_TIMEOUT_S` (default
900 s). A request whose conservative render estimate (15 s overhead +
`max_tokens / 50` s decode floor + 10 s margin) does not fit that budget is
refused `400 render_budget_exceeded` before taking the GPU lock or starting a
render. A busy GPU lock answers `503` with a fixed, bounded `Retry-After: 30`
rather than echoing the wait duration.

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
both by `GPU_LOCK_WAIT_SECS` and by the room left in the effective request
timeout — the per-request `request_timeout_s` when the front supplies it, else
`UNLIMITED_SVG_REQUEST_TIMEOUT_S` — after a conservative reload/render estimate
(15 s overhead plus `max_tokens / 50` seconds plus a 10 s margin). A long render
therefore answers `503` with `Retry-After: 30` quickly instead of consuming the
caller's request timeout and leaving an orphaned render holding the GPU; cache
hits still bypass the lock entirely.

The startup/initial load takes the shared GPU lock too, but its wait is capped
at `min(GPU_LOCK_WAIT_SECS, 120, UNLIMITED_SVG_READY_TIMEOUT_S - 60)` seconds
(default ready timeout 900 s, so 120 s) so the front's supervisor does not kill
and restart a loader still queued on the lock while leaving room for the weight
load itself. `UNLIMITED_SVG_READY_TIMEOUT_S` is read for this cap and passed to
the engine child by the front.
