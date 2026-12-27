# Architectural Decision Records

## ADR-001: Zero-Dependency Rust 2021 Crate
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Build the entire analytical engine and CLI using Rust edition 2021 and the standard library only (`[dependencies]` empty).
- **Rationale:** Minimizes supply-chain exposure, keeps compilation fast, and makes audits self-contained.
- **Alternatives Considered:** Pulling `serde`, `ndarray`, or `rayon`; rejected to eliminate external dependency churn and build overhead.

## ADR-002: Strictly Advisory-Only Boundary
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** The engine performs read-only analysis over supplied observations with no network I/O, external API dispatch, or automated aid disbursement.
- **Rationale:** Humanitarian early warning outputs require human analyst review and institutional accountability.
- **Alternatives Considered:** Embedded webhook/dispatch connectors; rejected as unsafe for an analytical core.

## ADR-003: Deterministic Execution via SplitMix64 and Ordered Maps
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Use a seeded SplitMix64 PRNG and `BTreeMap` collections so repeated runs and different worker counts produce bit-identical results.
- **Rationale:** Reproducible humanitarian assessments must yield identical scores regardless of thread scheduling or hash randomization.
- **Alternatives Considered:** `HashMap` and OS-seeded RNG; rejected due to non-deterministic iteration order.

## ADR-004: Minimal Strict JSON Codec
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Implement a self-contained RFC 8259 JSON parser and serializer in `src/json.rs` with depth bounds and finite-number validation.
- **Rationale:** Enables zero-dependency stdin/stdout interoperability with Python and shell callers while rejecting malformed or hostile inputs.
- **Alternatives Considered:** `serde_json`; rejected to preserve the zero-dependency invariant.

## ADR-005: Robust MAD Z-Score and 1D Kalman Fusion
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Standardize each signal source per region with median and `1.4826 * MAD + epsilon`, then fuse observations sequentially via a 1D Kalman filter with confidence-scaled measurement noise.
- **Rationale:** Resistant to extreme conflict/price outliers and handles missing time steps cleanly via predict-only variance updates.
- **Alternatives Considered:** Sample mean/variance weighting; rejected due to outlier sensitivity.

## ADR-006: Deterministic Isolation Forest and L2 Softmax Forecaster
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Combine a seeded Isolation Forest (`psi = 256` default) with an L2-regularized multinomial logistic regression model trained with log-sum-exp stability and inverse-frequency class weights.
- **Rationale:** Interpretable, fast, numerically stable, and straightforward to verify for cross-language numerical parity.
- **Alternatives Considered:** Deep neural sequence models; rejected due to opacity, training cost, and zero-dependency constraints.

## ADR-007: Region-Parallel Execution with Scoped Threads
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Partition sorted regions across `std::thread::scope` workers and merge into a `BTreeMap` in deterministic order.
- **Rationale:** Utilizes multi-core CPUs with zero external crates and zero cross-thread state mutation.
- **Alternatives Considered:** `rayon` work-stealing pool; rejected to avoid external dependencies.

## ADR-008: Contiguous Pooled Arena Storage for Isolation Forest
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Store all tree nodes in a single `Vec<IsoNode>` indexed by `u32`, pre-validating tree counts against the `u32` address space and using `try_reserve_exact` / `try_reserve(1)`.
- **Rationale:** Eliminates per-node heap allocations, improves cache locality, and prevents allocation panics on hostile configs.
- **Alternatives Considered:** Recursive `Box<IsoNode>` pointers; replaced to remove heap fragmentation and simplify safety bounds.

## ADR-009: Exact Integer Preservation in Strict JSON Codec
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Add `JsonValue::UInt(u64)` so pure unsigned integer lexemes retain full 64-bit precision before any `f64` conversion, and enforce `depth >= MAX_JSON_DEPTH` on container entry.
- **Rationale:** Prevents silent rounding of integers above `2^53` (such as `9007199254740993`) and closes off-by-one nesting bypasses.
- **Alternatives Considered:** Storing all JSON numbers as `f64`; rejected because `f64` silently loses precision above `2^53`.

## ADR-010: Timeline Span Guard and Pure-Python Parity Harness
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Cap gap-filling predict-only Kalman iteration with `FusionConfig::max_timeline_span` (default `100_000`) and verify Rust vs pure-Python outputs using a shared `SplitMix64` implementation in `benchmarks/bench.py`.
- **Rationale:** Protects memory/CPU from sparse step bombs while verifying end-to-end numerical parity well below `1e-6`.
- **Alternatives Considered:** Unbounded step iteration; rejected as an OOM/DoS vector.
