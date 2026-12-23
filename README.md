# unlimited-svg

An HTTP service that turns a raster image into an editable SVG, using
[Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) — a 3B-parameter
DeepSeek-VL2-family model that emits SVG tokens autoregressively — running on
Apple Silicon through [MLX](https://github.com/ml-explore/mlx).

Two processes, one socket:

```
client ──HTTP──> unlimited-svg-server (Rust, public port)
                       │  queue (one render at a time), readiness, timeouts
                       └──loopback──> engine (Python + MLX, weights resident/idle)
```

The Rust front owns the public interface and the engine's lifecycle; the engine
binds loopback only, so the model's socket is never exposed. This is the same
split the other MLX hosts in this estate use.

## API

| route | meaning |
|---|---|
| `GET /health` | `{"status":"ok","loaded":bool}` — always 200; `loaded` is the signal and is truthful while the model is idle/unloaded |
| `GET /health/ready` | 200 when the weights are resident **or** the engine is idle/reloading on demand (`loaded` false, `state` `idle`/`reloading`); 503 during the initial load (`loading`), a failed initial load (`error` with the engine's `loading_error`), or when the engine is unreachable |
| `GET /health/live` | 200 while the process runs |
| `POST /api/svg?max_tokens=30000&temperature=0` | body = image bytes (**raw** or `multipart/form-data` with a `file` part); `max_tokens` must be `1..=30000` (400 otherwise) |

A render answers:

```json
{"svg": "<svg …>", "bytes": 28714, "seconds": 85.1, "cached": false}
```

One render runs at a time. The front enforces one coherent end-to-end budget
from request arrival (`UNLIMITED_SVG_REQUEST_TIMEOUT_S`, default 900 s). A
second request queues, and the queue wait is bounded both by
`UNLIMITED_SVG_QUEUE_TIMEOUT_S` (default 300 s) and by what remains of the
end-to-end budget after reserving a conservative render estimate (15 s overhead
+ `max_tokens / 50` s decode floor + 10 s safety margin). An expired wait or a
closed queue answers `503` (`queue_timeout` / `queue_closed`) with a bounded
`Retry-After: 30`. The remaining budget after queue wait is sent to the engine
as `request_timeout_s`; the engine caps its shared-GPU-lock wait against it and
the front bounds its own engine request by the same remaining time, so queue
time + lock wait + estimated render fits the front timeout and no orphan render
starts behind a caller that has already timed out. `503` answers from the engine
preserve its `Retry-After` header through the front. A request whose reserved
render estimate already exceeds the request timeout answers `400`
`render_budget_exceeded` before any render starts; `max_tokens` above 30000
(or below 1) answers `400`. Identical image bytes with the same `max_tokens`,
`temperature` and model are answered from a bounded in-process cache
(`"cached": true`); the process also keeps a small LRU of vision embeddings for
interleaved images. A client disconnect does not cancel an in-flight render:
the engine's blocking MLX call has no cancellation hook, so the render finishes
and its result stays in the cache for the next request; the failed response
write is logged as one line and the connection is closed cleanly.

When `UNLIMITED_SVG_IDLE_UNLOAD_SECS` is non-zero the engine drops the weights
from memory after that many idle seconds (the result cache and embedding
generation stay intact). `/health` keeps answering 200 with `loaded: false` and
`state: "idle"`; a cache hit is still served without reloading, while a cache
miss reloads the same offline weights on demand under the shared GPU lock
(`GPU_LOCK_FILE`), taking ONE lock acquisition across reload and render. Reload
failures answer `500` with `loading_error`; a busy GPU lock answers `503` with
`Retry-After`. A request that triggers a cold reload is bounded by the same
`UNLIMITED_SVG_REQUEST_TIMEOUT_S` ceiling as the render, and a request that
outlives that ceiling answers `504` (`engine_timeout`), distinct from a `502`
(`engine_unreachable`). A failed initial load is reported as `state: "error"`
with `loading_error` on `/health/ready`; the supervisor restarts the child with
exponential backoff (reset after a healthy run).

## Configuration

| variable | default | meaning |
|---|---|---|
| `UNLIMITED_SVG_PORT` | `9213` | public listen port |
| `UNLIMITED_SVG_ENGINE_PORT` | `19213` | loopback port for the engine |
| `UNLIMITED_SVG_ENGINE_BIN` | `/usr/bin/python3` | interpreter that runs the engine |
| `UNLIMITED_SVG_ENGINE_SCRIPT` | `engine` | engine entry point passed to the interpreter |
| `UNLIMITED_SVG_ENGINE_SPAWN` | `1` | `0` supervises nothing (external engine) |
| `UNLIMITED_SVG_READY_TIMEOUT_S` | `900` | how long the initial load may take before the supervisor restarts the engine; passed to the engine child, whose startup GPU-lock wait is capped at `min(GPU_LOCK_WAIT_SECS, 120, ready_timeout - 60)` s |
| `UNLIMITED_SVG_REQUEST_TIMEOUT_S` | `900` | end-to-end ceiling from request arrival: queue wait + engine lock wait + reload + render; passed to the engine child and sent per request as the remaining `request_timeout_s` |
| `UNLIMITED_SVG_QUEUE_TIMEOUT_S` | `300` | how long a request may wait for the slot, further capped by what remains of the end-to-end budget after the render reserve |
| `UNLIMITED_SVG_MAX_UPLOAD_BYTES` | `33554432` | largest accepted image |
| `UNLIMITED_SVG_PRECISION` | `q8` | engine checkpoint precision (`q8`; matches the published weights) |
| `UNLIMITED_SVG_CACHE_ENTRIES` | `64` | in-process result-cache entries (`0` disables) |
| `UNLIMITED_SVG_CACHE_MAX_BYTES` | `33554432` | result-cache byte ceiling |
| `UNLIMITED_SVG_EMBED_CACHE_ENTRIES` | `8` | vision-embedding LRU entries (`0` disables) |
| `UNLIMITED_SVG_IDLE_UNLOAD_SECS` | `0` | drop the weights after this many idle seconds; `0`/unset keeps them resident (a daemon watchdog starts only when non-zero) |
| `GPU_LOCK_FILE` | unset | shared advisory lock path; when set, a render and an on-demand reload hold an exclusive `flock` on it for GPU work, serializing co-resident MLX services that name the same file (unset/empty disables) |
| `GPU_LOCK_WAIT_SECS` | `300` | bounded wait for the shared GPU lock before answering 503 with a fixed conservative `Retry-After: 30`; `0` tries once. Per request the engine caps this by the remaining request-timeout budget (`request_timeout_s` from the front, else `UNLIMITED_SVG_REQUEST_TIMEOUT_S`) after the reload/render estimate (50 tok/s floor, 15 s overhead, 10 s margin). Startup/initial-load waits are capped at `min(GPU_LOCK_WAIT_SECS, 120, ready_timeout - 60)` s |

## Build and run

```bash
cargo build --release --manifest-path rust/Cargo.toml
uv sync --extra mlx --project engine          # Apple Silicon only
UNLIMITED_SVG_ENGINE_BIN="$PWD/engine/.venv/bin/python" \
UNLIMITED_SVG_ENGINE_SCRIPT="$PWD/engine" \
  ./rust/target/release/unlimited-svg-server
```

The weights are `anionex/Unlimited-SVG-MLX-Q8` (~3.3 GiB, Q8 affine). Set
`HF_HUB_OFFLINE=1` once they are cached: a request must never reach the hub.

## Tests

```bash
cargo test --manifest-path rust/Cargo.toml   # the front, against a stub engine
uv sync --project engine --frozen --extra dev
uv run --project engine pytest -q            # the engine, against a model double
```

The engine's contract tests need no MLX, so they run on any platform.

## License

Apache-2.0. The model is MIT (`baidu/Unlimited-SVG`, weights by `anionex`).
