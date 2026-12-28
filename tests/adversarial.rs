use std::collections::BTreeMap;

use faminesight::{
    avg_path_length, build_lagged_features, fuse_region, fuse_regions_parallel, median_and_mad,
    resolve_threads, robust_z_scores, run_pipeline, AdvisoryPolicy, DomainError, EngineConfig,
    ForecastConfig, FusedState, FusionConfig, IpcPhase, IsolationForest, IsolationForestConfig,
    JsonValue, SignalObservation, SignalSource, SoftmaxForecaster, MAX_JSON_DEPTH, MAX_LAG_WINDOW,
    MAX_WORKER_THREADS,
};

fn obs(
    region: &str,
    step: u64,
    source: SignalSource,
    value: f64,
    confidence: f64,
) -> SignalObservation {
    SignalObservation {
        region: region.to_string(),
        step,
        source,
        value,
        confidence,
    }
}

#[test]
fn json_depth_utf8_escape_and_malformed_tokens_never_panic() {
    // Parse depth boundary: MAX_JSON_DEPTH + 1 rejected for both arrays and objects.
    let deep_arr = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH + 1),
        "]".repeat(MAX_JSON_DEPTH + 1)
    );
    assert!(matches!(
        JsonValue::parse(&deep_arr),
        Err(DomainError::JsonError(_))
    ));

    let deep_obj = format!(
        "{}1{}",
        r#"{"a":"#.repeat(MAX_JSON_DEPTH + 1),
        "}".repeat(MAX_JSON_DEPTH + 1)
    );
    assert!(matches!(
        JsonValue::parse(&deep_obj),
        Err(DomainError::JsonError(_))
    ));

    // Programmatic serialization depth guard prevents stack overflow.
    let mut nested = JsonValue::Null;
    for _ in 0..=MAX_JSON_DEPTH {
        nested = JsonValue::Array(vec![nested]);
    }
    assert!(matches!(
        nested.to_json_string(),
        Err(DomainError::JsonError(_))
    ));

    // Multi-byte UTF-8 inside \uXXXX escapes must return Err rather than panic on char boundary.
    let hostile_payloads = [
        "\"\\u00😀\"",
        "\"\\u0é\"",
        "\"\\u😀\"",
        "\"\\u00\"",
        "\"\\uD800\\u00😀\"",
        "\"\\uDC00\"",
        "\"raw\x01ctrl\"",
        "1e999999",
        "-1e400",
        &format!("\"{}\"", "a".repeat(65_536)),
    ];
    for (idx, payload) in hostile_payloads.iter().enumerate() {
        let res = JsonValue::parse(payload);
        if idx == hostile_payloads.len() - 1 {
            assert!(res.is_ok(), "large valid string should parse cleanly");
        } else {
            assert!(res.is_err(), "hostile payload[{idx}] must be rejected");
        }
    }
}

#[test]
fn nan_inf_and_extreme_values_rejected_across_numeric_modules() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            IsolationForest::fit(&[vec![bad, 1.0]], &IsolationForestConfig::default()),
            Err(DomainError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            median_and_mad(&[1.0, bad, 2.0]),
            Err(DomainError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            robust_z_scores(&[1.0, bad, 2.0], 1e-6),
            Err(DomainError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            SoftmaxForecaster::fit(
                &[vec![bad, 0.5]],
                &[IpcPhase::Phase2],
                &ForecastConfig::default()
            ),
            Err(DomainError::NonFiniteValue { .. })
        ));
        let bad_state = FusedState {
            region: "R1".to_string(),
            step: 0,
            stress_index: bad,
            variance: 0.5,
            observations_used: 1,
            missing_sources: 6,
        };
        assert!(matches!(
            build_lagged_features(&[bad_state], 1),
            Err(DomainError::NonFiniteValue { .. })
        ));
    }

    // Extreme finite values whose deviation or MAD denominator overflows f64 must fail cleanly.
    assert!(matches!(
        median_and_mad(&[-f64::MAX, f64::MAX, f64::MAX]),
        Err(DomainError::NonFiniteValue {
            field: "abs_deviation",
            ..
        })
    ));
    assert!(matches!(
        robust_z_scores(&[-1e308, -1e308, 1e308], 1e-6),
        Err(DomainError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        robust_z_scores(&[-1.5e308, -1.5e308, 1.5e308, 1.5e308], 1e-6),
        Err(DomainError::NonFiniteValue { .. })
    ));

    // Extreme finite obs_noise_base with small positive confidence must fail cleanly instead of skipping.
    let huge_obs_noise = FusionConfig {
        obs_noise_base: 1e308,
        ..FusionConfig::default()
    };
    let small_conf_obs = vec![obs("R1", 0, SignalSource::AcledConflict, 5.0, 1e-6)];
    assert!(matches!(
        fuse_region("R1", &small_conf_obs, &huge_obs_noise),
        Err(DomainError::NonFiniteValue {
            field: "obs_noise",
            ..
        })
    ));

    // Oversized lag_window must be rejected before allocation.
    let huge_lag = ForecastConfig {
        lag_window: MAX_LAG_WINDOW + 1,
        ..ForecastConfig::default()
    };
    assert!(matches!(
        huge_lag.validate(),
        Err(DomainError::InvalidParameter {
            name: "lag_window",
            ..
        })
    ));

    let extreme_obs = vec![
        obs("R1", 0, SignalSource::WfpFoodPrice, -1e308, 0.9),
        obs("R1", 1, SignalSource::WfpFoodPrice, -1e308, 0.9),
        obs("R1", 2, SignalSource::WfpFoodPrice, 1e308, 0.9),
    ];
    assert!(matches!(
        fuse_region("R1", &extreme_obs, &FusionConfig::default()),
        Err(DomainError::NonFiniteValue { .. })
    ));

    // Kalman variance overflow must be rejected instead of producing NaN gain.
    let huge_noise = FusionConfig {
        process_noise: 1e308,
        initial_variance: 1e308,
        ..FusionConfig::default()
    };
    let ok_obs = vec![obs("R1", 0, SignalSource::AcledConflict, 5.0, 0.8)];
    assert!(matches!(
        fuse_region("R1", &ok_obs, &huge_noise),
        Err(DomainError::NonFiniteValue { .. })
    ));

    // Extreme stress delta overflow in lagged features must be rejected cleanly.
    let extreme_states = vec![
        FusedState {
            region: "R1".to_string(),
            step: 0,
            stress_index: -1e308,
            variance: 0.5,
            observations_used: 1,
            missing_sources: 6,
        },
        FusedState {
            region: "R1".to_string(),
            step: 1,
            stress_index: 1e308,
            variance: 0.5,
            observations_used: 1,
            missing_sources: 6,
        },
    ];
    assert!(matches!(
        build_lagged_features(&extreme_states, 2),
        Err(DomainError::NonFiniteValue { .. })
    ));
}

#[test]
fn thread_determinism_timeline_span_caps_and_resource_bounds() {
    assert_eq!(resolve_threads(usize::MAX), MAX_WORKER_THREADS);
    assert!(resolve_threads(0) >= 1 && resolve_threads(0) <= MAX_WORKER_THREADS);

    // O(1) asymptotic path length for extreme n must finish immediately and stay finite.
    let huge_c = avg_path_length(usize::MAX);
    assert!(huge_c.is_finite() && huge_c > 0.0);

    // Multi-region determinism across threads = 1, 2, 8.
    let mut multi = Vec::new();
    for r in 0..8 {
        let region = format!("ZONE-{r:02}");
        for step in 0u64..15 {
            multi.push(obs(
                &region,
                step,
                SignalSource::WfpFoodPrice,
                100.0 + (step as f64) * 3.0 + (r as f64),
                0.85,
            ));
            multi.push(obs(
                &region,
                step,
                SignalSource::ChirpsRainfall,
                90.0 - (step as f64) * 2.0,
                0.75,
            ));
        }
    }
    let cfg = FusionConfig::default();
    let base: BTreeMap<_, _> = fuse_regions_parallel(&multi, &cfg, 1).unwrap();
    for threads in [2usize, 8] {
        let cur = fuse_regions_parallel(&multi, &cfg, threads).unwrap();
        assert_eq!(
            base.keys().collect::<Vec<_>>(),
            cur.keys().collect::<Vec<_>>()
        );
        for (k, a) in &base {
            let b = &cur[k];
            assert_eq!(a.len(), b.len());
            for (sa, sb) in a.iter().zip(b.iter()) {
                assert_eq!(sa.stress_index.to_bits(), sb.stress_index.to_bits());
                assert_eq!(sa.variance.to_bits(), sb.variance.to_bits());
            }
        }
    }

    // Default max_timeline_span (100_000) rejection and u64::MAX span overflow protection.
    let over_default = vec![
        obs("R1", 0, SignalSource::AcledConflict, 1.0, 0.9),
        obs("R1", 100_001, SignalSource::AcledConflict, 2.0, 0.9),
    ];
    assert!(matches!(
        fuse_region("R1", &over_default, &cfg),
        Err(DomainError::InvalidParameter {
            name: "max_timeline_span",
            ..
        })
    ));

    let max_span_cfg = FusionConfig {
        max_timeline_span: u64::MAX,
        ..FusionConfig::default()
    };
    let u64_span_obs = vec![
        obs("R1", 0, SignalSource::AcledConflict, 1.0, 0.9),
        obs("R1", u64::MAX, SignalSource::AcledConflict, 2.0, 0.9),
    ];
    assert!(matches!(
        fuse_region("R1", &u64_span_obs, &max_span_cfg),
        Err(DomainError::InvalidParameter {
            name: "max_timeline_span",
            ..
        })
    ));

    // Advisory policy invariant remains non-bypassable even with hostile NaN thresholds.
    let mut bad_policy = AdvisoryPolicy {
        watch_threshold: f64::NAN,
        ..AdvisoryPolicy::default()
    };
    assert!(bad_policy.enforce().is_err());
    bad_policy.watch_threshold = 0.45;
    bad_policy.allow_automated_action = true;
    let engine_cfg = EngineConfig {
        policy: bad_policy,
        ..EngineConfig::default()
    };
    assert!(matches!(
        run_pipeline(&multi[..4], &engine_cfg),
        Err(DomainError::PolicyViolation(_))
    ));
}
