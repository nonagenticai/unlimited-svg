# Deploying the host bundle

The service runs as a native launchd unit on an Apple-Silicon host. There is no
container: MLX needs Metal and the local weights cache, which a container does
not have.

## Layout on the host

The release tarball has exactly this shape, so extraction is the upgrade:

```
<host>/unlimited_svg/
  unlimited-svg-server        # the front (owns the public port)
  engine/                     # the Python engine the front supervises
    __main__.py
    README.md
    pyproject.toml
    uv.lock
    unlimited_svg_engine/
  deploy/
    start.sh                  # exports the config and execs the binary
    README.md
  .venv/                      # created on the host, with MLX
```

```bash
mkdir -p ~/Movies/unlimited_svg
tar -xzf unlimited-svg-server-vX.Y.Z-aarch64-apple-darwin.tar.gz \
  --strip-components=1 -C ~/Movies/unlimited_svg
```

An existing `.venv/` is left untouched by this extraction.

## One-time provision

```bash
cd ~/Movies/unlimited_svg
uv venv --python 3.12 .venv
UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --project engine --frozen --extra mlx
```

With a venv that already carries the MLX stack, the source tree needs no
install at all: `UNLIMITED_SVG_ENGINE_SCRIPT=<app>/engine` makes `python engine`
import `unlimited_svg_engine` from beside `engine/__main__.py`.

Weights are fetched once by the engine's first load and then cached;
`start.sh` sets `HF_HUB_OFFLINE=1` so a later request never waits on the hub.

## launchd

A unit with `RunAtLoad` and `KeepAlive`, running `deploy/start.sh`, whose
environment carries the settings below (see the configuration table in the
top-level README).

**A freshly copied binary must be re-signed ad-hoc** — `codesign -f -s - <bin>` —
or launchd kills it with `OS_REASON_CODESIGNING` even though the same file runs
from an interactive shell. The host firewall must also permit the binary to
accept incoming connections; the engine binds loopback only and needs no entry.

`GET /health` is always 200 and carries `loaded` truthfully; **`GET
/health/ready` is the readiness signal** — 503 while the first load runs, when
the initial load failed (`error`), or when the engine is unreachable; 200 once
the weights are resident **or** the engine is idle/reloading on demand
(`{"status":"ready","loaded":false,"state":"idle"}`, with the engine's own
`/health` carrying `state: loaded|idle|loading|error`). A probe that reads only
the status code of `/health` is reading the wrong thing.

To reclaim memory between requests, set `UNLIMITED_SVG_IDLE_UNLOAD_SECS` (default
`0`, disabled) in the launchd unit's environment. A cache miss wakes the engine
and reloads inside the same end-to-end `UNLIMITED_SVG_REQUEST_TIMEOUT_S`
(default 900 s, measured from request arrival including queue wait) ceiling as
the render.

## Upgrades

Stop the unit, extract the new tarball over the app directory, re-sign the
binary, start it again. The weights and `.venv` do not move. A downgrade is the
previous tarball, by the same procedure.
