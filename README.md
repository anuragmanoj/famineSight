# famineSight

Deterministic, zero-dependency, advisory-only Rust engine for multi-source famine early warning signal fusion, anomaly detection, and IPC acute food insecurity phase forecasting.

> **Advisory-Only Notice:** `faminesight` performs read-only analytical computation only. It has no network dispatch, external API integration, or automated aid disbursement functionality. Setting `allow_automated_action` or `allow_network_dispatch` to `true` fails with `DomainError::PolicyViolation`.

## Architecture

- `src/domain.rs` — core types (`SignalSource`, `IpcPhase`, `AlertLevel`, `SignalObservation`, `FusedState`, `Forecast`, `DomainError`) and invariant validators (finite inputs, confidence `[0, 1]`, exact integer IPC phases `1..=5`, simplex `1.0 ± 1e-6`)
- `src/rng.rs` — deterministic `SplitMix64` PRNG with unbiased bounded integer sampling
- `src/fusion.rs` — robust `median / (1.4826 * MAD + epsilon)` z-score standardization and 1D Kalman state-space fusion (zero-MAD fallback, predict-only missing steps, `max_timeline_span` guard)
- `src/anomaly.rs` — deterministic Isolation Forest backed by a contiguous pooled `Vec<IsoNode>` arena (`u32` indices, fallible reservation guards, adjacent-float partition handling)
- `src/forecast.rs` — lagged feature builder and L2-regularized multinomial softmax with log-sum-exp stability and inverse-frequency class weights
- `src/policy.rs` — advisory-only policy guard, monotonic threshold checks, and severe IPC tail-risk escalation (`P4 + P5`)
- `src/engine.rs` — region-parallel `std::thread::scope` orchestration with deterministic `BTreeMap` merging
- `src/json.rs` — minimal strict RFC 8259 JSON codec (sorted keys, `UInt(u64)` precision preservation, surrogate-pair decoding, depth bound `64`, non-finite rejection)
- `src/main.rs` — stdin/stdout JSON CLI (`fuse`, `anomaly`, `forecast`, `bench`)
- `benchmarks/` — stdlib-only Python subprocess adapter (`adapter.py`) and parity/benchmark harness (`bench.py`)

## CLI Usage

Build the release binary:

```bash
cargo build --release
```

Run any subcommand with JSON on stdin:

```bash
# Fuse multi-source observations
echo '{"threads":0,"observations":[{"region":"REG-00","step":0,"source":"WfpFoodPrice","value":120,"confidence":0.9}]}' \
  | ./target/release/faminesight fuse

# Score anomalies
echo '{"points":[[0,0],[0.1,0.2],[8,-7]],"config":{"n_trees":64,"sample_size":32,"seed":42}}' \
  | ./target/release/faminesight anomaly

# End-to-end advisory pipeline (fuse + anomaly + forecast + policy)
echo '{"observations":[{"region":"REG-00","step":0,"source":"WfpFoodPrice","value":120,"confidence":0.9}]}' \
  | ./target/release/faminesight forecast
```

## Benchmark Summary

Measured on `macOS-27.2.1-arm64-arm-64bit` (Python `3.12.7`) with `50` regions × `365` steps × `7` sources = `127,750` observations (`n_trees=100`, `sample_size=256`, `epochs=20`, `lag_window=3`). Full report: `benchmarks/results/latest.json` and `benchmarks/results/summary.md`.

| Implementation | Wall-Clock (ms) | Throughput (obs/sec) | Speedup vs Python |
| --- | ---: | ---: | ---: |
| Pure-Python baseline | 1457.27 | 87,664 | 1.00x |
| Rust binary (subprocess e2e) | 221.69 | 576,244 | 6.57x |
| Rust engine (internal) | 30.55 | 4,181,709 | 47.70x |

Parity checks (`<= 1e-6`): fusion `0.000e+00`, anomaly `1.665e-16`, direct softmax `2.220e-16`, full-workload anomaly `1.110e-16`, full-workload forecast `2.165e-15`.

## Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release && python3 benchmarks/bench.py --verify
```
