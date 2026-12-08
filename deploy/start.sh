#!/bin/bash
# Start the front and the engine it supervises.
#
# The front owns the public port and spawns the engine on loopback; both are
# configuration, so every value is overridable from the environment. The
# `${VAR:-default}` form is load-bearing: a pre-swap check runs this same script
# on spare ports (UNLIMITED_SVG_PORT=9215, UNLIMITED_SVG_ENGINE_PORT=19214)
# before the live unit is touched.
set -euo pipefail

APP="$(cd "$(dirname "$0")/.." && pwd)"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export UNLIMITED_SVG_PORT="${UNLIMITED_SVG_PORT:-9213}"
export UNLIMITED_SVG_ENGINE_PORT="${UNLIMITED_SVG_ENGINE_PORT:-19213}"
export UNLIMITED_SVG_ENGINE_BIN="${UNLIMITED_SVG_ENGINE_BIN:-$APP/.venv/bin/python}"
export UNLIMITED_SVG_ENGINE_SCRIPT="${UNLIMITED_SVG_ENGINE_SCRIPT:-$APP/engine}"

exec "$APP/unlimited-svg-server"
