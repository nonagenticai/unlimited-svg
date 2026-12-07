# unlimited-svg-engine

The MLX side of the service: loads `anionex/Unlimited-SVG-MLX-Q8` once and
answers `POST /api/svg` (raw image bytes) on loopback. The Rust front in
`../rust` is the only public listener; see the repository README.

```bash
uv sync --extra mlx                # Apple Silicon only
UNLIMITED_SVG_ENGINE_PORT=19213 uv run python -m unlimited_svg_engine
```

`GET /health` reports `loaded: true` only after the weights are resident; the
model loads eagerly at startup on a background thread.
