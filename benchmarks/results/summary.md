# famineSight Benchmark Summary

- **Dataset:** 50 regions x 365 steps x 7 sources = `127,750` observations
- **Config:** `n_trees=100`, `sample_size=256`, `epochs=20`, `lag_window=3`
- **Host:** `macOS-27.2.1-arm64-arm-64bit` / Python `3.12.7`

| Implementation | Wall-Clock (ms) | Throughput (obs/sec) | Speedup vs Python |
| --- | ---: | ---: | ---: |
| Pure-Python baseline | 1457.27 | 87,664 | 1.00x |
| Rust binary (subprocess e2e) | 221.69 | 576,244 | 6.57x |
| Rust engine (internal) | 30.55 | 4,181,709 | 47.70x |

## Parity Verification (`<= 1e-6`)

- Max fusion abs error: `0.000e+00`
- Max anomaly abs error: `1.665e-16`
- Max forecast abs error: `2.220e-16`
- Max full-workload forecast abs error: `2.165e-15`
- Max full-workload anomaly abs error: `1.110e-16`
