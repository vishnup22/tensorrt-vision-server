# ADR 0002 — Latency Buffer Capped at 10,000 Samples

**Status:** Accepted  
**Date:** 2026-06-15  
**Component:** `server/main.cpp` — `Metrics::latencies_ms`

## Context

The C++ server accumulates per-request inference latencies in a `std::vector<double>` to serve `GET /metrics` (avg, P99). The vector is written under a `std::mutex` and fully copied on every `/metrics` read. With no size cap, the vector grows for the lifetime of the process.

At the measured throughput of ~347 FPS on a single client, the server accumulates:

- 10,000 samples in ~29 seconds (8 bytes each = 80 KB)
- 100,000 samples in ~5 minutes (800 KB)
- 1,000,000 samples in ~48 minutes (8 MB + O(N) copy on each `/metrics` call)

Under concurrent clients, growth is proportional to total request rate, not just one client. The lock around the copy causes every in-flight `/predict_raw` to block while `/metrics` copies the full vector. This is a latency spike that grows over time — a silent production bug.

## Decision

Cap the latency buffer at **`kMaxLatencySamples = 10,000`** samples. Once the cap is reached, new latency observations are silently dropped. The cap is enforced at push time:

```cpp
static constexpr size_t kMaxLatencySamples = 10000;

// in each request handler, inside latency_mutex lock:
if (metrics.latencies_ms.size() < kMaxLatencySamples) {
    metrics.latencies_ms.push_back(latency_ms);
}
```

10,000 samples is chosen because:

- **Statistical adequacy for P99:** 10,000 samples gives a tight confidence interval around the 99th percentile. The empirical P99 is the 9,900th-ranked value; with 10K samples the standard error on a percentile estimate is `sqrt(p(1-p)/n) ≈ 0.001` — i.e., ±0.1% rank width around P99.
- **Memory bound:** 10,000 × 8 bytes = 80 KB. The O(N) copy under the mutex stays under 10 µs on modern hardware.
- **Bounded lock hold time:** The `/metrics` snapshot copy is now `O(10,000)` regardless of server uptime.

## Alternatives Rejected

| Option | Outcome |
|--------|---------|
| Unbounded vector (original) | Silent OOM + growing mutex contention — rejected |
| Welford's online algorithm for mean | Eliminates mean-copy cost, but does not solve the P99 estimation problem without storing all values or using approximation |
| Reservoir sampling (random) | True streaming approximate percentiles; uniform random sample of N from an infinite stream. Production-correct but adds non-trivial complexity for a portfolio server |
| Circular ring buffer (overwrite oldest) | Slightly better than drop-on-full: the window always reflects the most recent 10K requests. Implementation is marginally more complex (`head` index + wrap-around); not chosen here to keep the diff minimal |

## What a Production Implementation Would Do

A production metrics store would use:

1. **Welford's online algorithm** for running mean and variance (O(1) memory, O(1) update, no lock needed beyond a single atomic CAS or 2-word swap).
2. **t-digest** or **HDR Histogram** for approximate streaming percentiles. t-digest achieves <1% relative error on P99 with ~10 KB of state and O(log N) updates.
3. **Prometheus client library** with `Summary` (quantile estimator) or `Histogram` (fixed-bucket count) — both handle unbounded request streams without growing memory.

## Consequences

- `GET /metrics` P99 is computed from the first 10,000 requests only. After the cap is reached, the value no longer updates. For a benchmark or demo this is acceptable; for a long-lived production process it is not.
- The cap should be documented in `GET /metrics` response or in a `window_size` field. Currently it is not — a future improvement.
- See [`docs/adr/0001-fp16-over-int8.md`](0001-fp16-over-int8.md) for the precision choice context.
