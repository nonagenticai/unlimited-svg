# Contract for work in this repository

**What it is.** The front (`rust/`) owns the public HTTP surface and the engine's
lifecycle; the engine (`engine/`) owns the weights and the Metal work. Neither
side may take over the other's job — that split is the whole design, and it is
inherited from the other MLX hosts here.

## Gates

- **Never a bare compiling `cargo` on a developer machine.** The compile and lint
  verdict comes from `.github/workflows/preflight.yml` on the pushed branch (a
  bounded read, one check). `cargo fmt --all -- --check` and
  `cargo metadata --locked` run in the git hook and are the only local cargo
  commands.
- `cargo test --workspace` and the engine's `pytest` are the PR's job in
  `.github/workflows/tests.yml`. Run the affected suite locally once before the
  push, never two suites at the same time on a shared box.
- One unit = one branch (`lane/<slug>`, `issue/<n>-<slug>`) = at most one PR.
  Push the branch before the work; the pushed branch is the claim.

## The API is a contract

`GET /health` returns `{"status":"ok","loaded":bool}` and **200 even before the
model loads** — the field is the signal. A plist or a probe that reads only the
status code is reading the wrong thing. `POST /api/svg` accepts raw bytes and
multipart; both are load-bearing (one is the historical shape, the other is what
an action engine with an upload slot can send).

## Public repository

This tree is public. No internal hostname, address or private repository path
may appear in it — `scripts/ci/no-private-refs.sh` enforces that on every PR,
and `.ci/private-refs.allow` is for reviewed exceptions only.
