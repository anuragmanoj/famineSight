# famineSight

Deterministic, zero-dependency, advisory-only Rust engine for multi-source famine early warning signal fusion, anomaly detection, and IPC acute food insecurity phase forecasting.

> **Advisory-Only Notice:** `faminesight` performs read-only analytical computation only. It has no network dispatch, external API integration, or automated disbursement functionality.

## Planned Architecture

- `src/domain.rs` — core types, IPC scale, error enum, and invariant validators
- `src/rng.rs` — deterministic SplitMix64 PRNG
- `src/fusion.rs` — robust median/MAD z-score and 1D Kalman state-space fusion
- `src/anomaly.rs` — deterministic Isolation Forest with pooled flat arena storage
- `src/forecast.rs` — lagged feature extraction and L2-regularized multinomial softmax
- `src/policy.rs` — advisory-only policy guard and alert threshold classification
- `src/engine.rs` — region-parallel `std::thread::scope` orchestration
- `src/json.rs` — minimal strict RFC 8259 JSON parser/serializer
- `src/main.rs` — stdin/stdout CLI (`fuse`, `anomaly`, `forecast`, `bench`)
- `benchmarks/` — pure-Python baseline, thin subprocess adapter, and parity verifier

## Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release && python3 benchmarks/bench.py --verify
```
