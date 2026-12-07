# Deploying the host bundle

The service runs as a native launchd unit on an Apple-Silicon host. There is no
container: MLX needs Metal and the local weights cache, which a container does
not have.

## Layout on the host

```
<host>/unlimited_svg/
  unlimited-svg-server        # from the release tarball
  engine/                     # from the release tarball (Python package)
  .venv/                      # created on the host, with MLX
  start.sh                    # exports the config and execs the binary
```

## One-time provision

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --extra mlx -e engine
```

Weights are fetched once by the engine's first load and then cached; the unit
sets `HF_HUB_OFFLINE=1` so a later request never waits on the hub.

## launchd

A unit with `RunAtLoad` and `KeepAlive`, running `start.sh`, with the engine
paths in its environment (see the configuration table in the top-level README).
`GET /health` must report `loaded: true` before the host is considered healthy:
the 200 alone only proves the front is up.

## Upgrades

Stop the unit, replace the binary and `engine/`, start it again. The weights do
not move. A downgrade is the previous tarball, by the same procedure.
