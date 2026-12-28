# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Security & Safety Model

`famineSight` is a **strictly advisory-only** deterministic early-warning engine:

- **Zero network I/O:** The crate has zero external runtime dependencies and performs no outbound network calls. `AdvisoryPolicy` rejects any configuration attempting to enable automated action or network dispatch.
- **Bounded parsing & resource limits:**
  - `JsonValue::parse` and `JsonValue::to_json_string` enforce `MAX_JSON_DEPTH` (64) to prevent stack exhaustion on hostile inputs, and decode `\uXXXX` escapes byte-safely without UTF-8 boundary panics.
  - The CLI bounds stdin reads (`MAX_CLI_INPUT_BYTES = 64 MiB`) and parallel stages bound worker thread counts (`MAX_WORKER_THREADS = 256`).
  - Timeline gap expansion is bounded by `max_timeline_span` (default `100_000`) with checked arithmetic and fallible allocation (`try_reserve_exact`), and lagged feature windows are capped at `MAX_LAG_WINDOW` (4,096).
  - `avg_path_length` uses O(1) Euler-Mascheroni asymptotics for large `n` (`> 10_000`).
- **Numeric invariants:** Non-finite (`NaN`, `±Inf`) inputs and intermediate float overflows in MAD standardization, Kalman updates, lagged features, and softmax optimization return `DomainError` rather than propagating invalid values.

## Reporting a Vulnerability

Please report security issues privately by opening a GitHub Security Advisory on `anuragmanoj/famineSight` or contacting the repository maintainer directly. Include a minimal reproduction payload and expected vs. actual behavior. Do not disclose unpatched vulnerabilities in public issues.
