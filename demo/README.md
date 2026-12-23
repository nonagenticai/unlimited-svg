# `unlimited-svg-demo` — async job API for the public demo

The public demo page uploads an image and polls for the SVG. Rendering is
expensive and the host serves **one render at a time**, so this binary owns the
queue: `POST` returns immediately, and the caller polls until the job is done.

```
browser ──POST──> unlimited-svg-demo ──(one worker, in order)──> host /api/svg
           202 {job_id, position, queue_depth}                 (one render at a time)
        ──GET──>  {status, position, svg, seconds, error}
```

## Contract

| route | answer |
|---|---|
| `POST /api/demo/svg` | body = image bytes (**raw** or `multipart/form-data` with a `file` part), max 10 MiB → **202** `{"job_id":"<uuid>","position":1,"queue_depth":1}` |
| `GET /api/demo/jobs/{id}` | `{"status":"queued"\|"rendering"\|"done"\|"failed","position":n\|null,"svg":string\|null,"seconds":number\|null,"error":string\|null}`; **404** for unknown, cancelled or expired ids |
| `DELETE /api/demo/jobs/{id}` | **200** cancelled while queued, **409** once rendering (or finished), **404** unknown |
| `GET /health` | `{"status":"ok","queued":n,"in_flight":bool,"enabled":bool}` — always 200; the fields are the signal |

`position` is 1-based and counts the job that is rendering as position 1, so a
submission made while another job renders reports position 2. `queue_depth` in
the 202 is the number of jobs waiting at that moment, this one included.

`429 {"error":"queue_full"}` when the waiting queue is full;
`429 {"error":"rate_limited"}` for a second open job from one IP, or the
`DEMO_JOBS_PER_IP_HOUR`-th submission in an hour.
`503 {"error":"disabled"}` on every demo route while `DEMO_ENABLED=0`.

## Scheduling and limits

- One worker task renders jobs sequentially; no concurrent renders, ever.
- Queue depth 4 waiting jobs; the renderer is extra.
- 3 jobs per client IP per sliding hour, 1 open (queued or rendering) job per
  IP. The IP is `X-Forwarded-For`'s first entry, falling back to the socket
  address — the demo is deployed behind the estate ingress, which sets the
  header; do not expose the socket directly.
- Results live 15 minutes after the job finishes, then the id answers 404.
- The job table is **in memory only**. A restart drops every queued job and
  every stored SVG; there is no database and no recovery.

## Configuration

| variable | default | meaning |
|---|---|---|
| `DEMO_PORT` | `9214` | public listen port |
| `DEMO_ENABLED` | `1` | `0` is the kill switch (every demo route 503) |
| `DEMO_QUEUE_DEPTH` | `4` | waiting jobs accepted before `queue_full` |
| `DEMO_JOBS_PER_IP_HOUR` | `3` | submissions per client IP per hour |
| `DEMO_RESULT_TTL_S` | `900` | how long a finished job is readable |
| `DEMO_HOST_URL` | `http://127.0.0.1:9213` | the one-render host |
| `DEMO_MAX_TOKENS` | `30000` | token budget forwarded as `?max_tokens=` (the host rejects values above `30000`) |
| `DEMO_REQUEST_TIMEOUT_S` | `900` | one host render's ceiling |
| `DEMO_MAX_UPLOAD_BYTES` | `10485760` | largest accepted image |

The worker calls `POST {DEMO_HOST_URL}/api/svg?max_tokens={DEMO_MAX_TOKENS}`
with the raw image and `Content-Type: application/octet-stream`, exactly once
per job. A non-2xx answer becomes `failed`, carrying the host's `error` text.

## Run and test

```bash
cargo run --manifest-path rust/Cargo.toml -p unlimited-svg-demo
cargo-guard.py test -p unlimited-svg-demo      # on this box; never a bare cargo
```
