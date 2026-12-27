use faminesight::{
    build_lagged_features, fuse_region, median_and_mad, run_pipeline, softmax_stable,
    validate_forecast, DomainError, EngineConfig, ForecastConfig, FusionConfig, IpcPhase,
    IsolationForest, IsolationForestConfig, JsonValue, SignalObservation, SignalSource,
    SoftmaxForecaster, MAX_JSON_DEPTH, SOURCE_COUNT,
};

fn make_obs(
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
fn empty_and_single_observation_series() {
    let cfg = EngineConfig::default();
    assert!(matches!(
        run_pipeline(&[], &cfg),
        Err(DomainError::EmptyInput(_))
    ));
    assert!(matches!(
        median_and_mad(&[]),
        Err(DomainError::EmptyInput(_))
    ));

    let single = vec![make_obs("SOLO", 0, SignalSource::WfpFoodPrice, 120.0, 0.9)];
    let out = run_pipeline(&single, &cfg).unwrap();
    assert!(out.advisory_only);
    assert_eq!(out.fused["SOLO"].len(), 1);
    assert_eq!(out.fused["SOLO"][0].missing_sources, SOURCE_COUNT - 1);
    assert!(validate_forecast(&out.forecasts["SOLO"]).is_ok());
}

#[test]
fn constant_mad_and_wide_missing_step_gaps() {
    let cfg = FusionConfig::default();
    let obs = vec![
        make_obs("R1", 0, SignalSource::WfpFoodPrice, 50.0, 0.8),
        make_obs("R1", 5, SignalSource::WfpFoodPrice, 50.0, 0.8),
    ];
    let states = fuse_region("R1", &obs, &cfg).unwrap();
    assert_eq!(states.len(), 6);
    for st in &states {
        assert_eq!(st.stress_index, 0.0);
        assert!(st.variance.is_finite() && st.variance >= 0.0);
    }
    assert!(states[4].variance > states[1].variance);
    assert_eq!(states[3].missing_sources, SOURCE_COUNT);
}

#[test]
fn zero_confidence_observation_keeps_state_finite() {
    let cfg = FusionConfig::default();
    let obs = vec![
        make_obs("R1", 0, SignalSource::AcledConflict, 1.0, 0.9),
        make_obs("R1", 1, SignalSource::AcledConflict, 100.0, 0.0),
    ];
    let states = fuse_region("R1", &obs, &cfg).unwrap();
    assert!(states[1].stress_index.is_finite());
    assert!((states[1].stress_index - states[0].stress_index).abs() < 1e-3);
}

#[test]
fn single_point_isolation_forest_and_missing_modalities() {
    let data = vec![vec![1.0, 2.0, 3.0]];
    let cfg = IsolationForestConfig {
        n_trees: 8,
        sample_size: 256,
        seed: 9,
    };
    let forest = IsolationForest::fit(&data, &cfg).unwrap();
    assert_eq!(forest.effective_sample_size(), 1);
    assert_eq!(forest.score(&[1.0, 2.0, 3.0]).unwrap(), 0.0);

    let obs = vec![
        make_obs("R1", 0, SignalSource::NdviVegetation, 0.6, 0.9),
        make_obs("R1", 1, SignalSource::NdviVegetation, 0.4, 0.9),
        make_obs("R1", 2, SignalSource::NdviVegetation, 0.2, 0.9),
    ];
    let fused = fuse_region("R1", &obs, &FusionConfig::default()).unwrap();
    // Lower NDVI indicates higher stress due to negative polarity.
    assert!(fused[2].stress_index > fused[0].stress_index);
    assert!(build_lagged_features(&fused, 4).is_err());
}

#[test]
fn softmax_handles_absent_classes_and_extreme_logits() {
    let x = vec![vec![-1.0], vec![1.0]];
    let y = vec![IpcPhase::Phase2, IpcPhase::Phase4];
    let cfg = ForecastConfig {
        epochs: 50,
        learning_rate: 0.2,
        l2_lambda: 0.05,
        use_class_weights: true,
        ..ForecastConfig::default()
    };
    let model = SoftmaxForecaster::fit(&x, &y, &cfg).unwrap();
    let probs = model.predict_proba(&[1.5]).unwrap();
    assert!(probs[3] > probs[1]);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() <= 1e-6);

    let extreme = softmax_stable(&[-1e6, -1e6, -1e6, -1e6, -1e6]).unwrap();
    for p in extreme {
        assert!((p - 0.2).abs() < 1e-12);
    }
}

#[test]
fn policy_and_json_security_guards() {
    let obs = vec![make_obs("R1", 0, SignalSource::AcledConflict, 3.0, 0.8)];
    let mut cfg = EngineConfig::default();
    cfg.policy.allow_network_dispatch = true;
    assert!(matches!(
        run_pipeline(&obs, &cfg),
        Err(DomainError::PolicyViolation(_))
    ));

    cfg.policy.allow_network_dispatch = false;
    cfg.policy.allow_automated_action = true;
    assert!(matches!(
        run_pipeline(&obs, &cfg),
        Err(DomainError::PolicyViolation(_))
    ));

    assert!(JsonValue::parse("1e400").is_err());
    assert!(JsonValue::parse(&format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH + 1),
        "]".repeat(MAX_JSON_DEPTH + 1)
    ))
    .is_err());
}
