use faminesight::{
    fuse_regions_parallel, run_pipeline, validate_forecast, EngineConfig, SignalObservation,
    SignalSource, SplitMix64,
};

fn build_fixture(regions: usize, steps: u64) -> Vec<SignalObservation> {
    let mut rng = SplitMix64::new(2026);
    let mut obs = Vec::new();
    for r in 0..regions {
        let region = format!("REGION-{r:02}");
        for step in 0..steps {
            for source in SignalSource::ALL {
                // Deterministically drop ~10% of observations to exercise missing-step updates.
                if rng.next_usize_bounded(10) == 0 && step > 0 {
                    continue;
                }
                let value = match source {
                    SignalSource::IpcPhase => (rng.next_usize_bounded(5) + 1) as f64,
                    SignalSource::ChirpsRainfall => 10.0 + rng.next_f64_unit() * 140.0,
                    SignalSource::NdviVegetation => 0.1 + rng.next_f64_unit() * 0.7,
                    _ => rng.next_f64_unit() * 100.0 + (r as f64) * 2.5,
                };
                let confidence = 0.2 + rng.next_f64_unit() * 0.8;
                obs.push(SignalObservation {
                    region: region.clone(),
                    step,
                    source,
                    value,
                    confidence,
                });
            }
        }
    }
    obs
}

#[test]
fn fusion_is_bit_identical_across_thread_counts() {
    let data = build_fixture(16, 60);
    let cfg = EngineConfig::default().fusion;
    let baseline = fuse_regions_parallel(&data, &cfg, 1).unwrap();
    let baseline_keys: Vec<&String> = baseline.keys().collect();

    for threads in [2usize, 4, 8] {
        let current = fuse_regions_parallel(&data, &cfg, threads).unwrap();
        let current_keys: Vec<&String> = current.keys().collect();
        assert_eq!(baseline_keys, current_keys);
        for key in &baseline_keys {
            let a = &baseline[*key];
            let b = &current[*key];
            assert_eq!(a.len(), b.len());
            for (sa, sb) in a.iter().zip(b.iter()) {
                assert_eq!(sa.step, sb.step);
                assert_eq!(sa.stress_index.to_bits(), sb.stress_index.to_bits());
                assert_eq!(sa.variance.to_bits(), sb.variance.to_bits());
                assert_eq!(sa.observations_used, sb.observations_used);
                assert_eq!(sa.missing_sources, sb.missing_sources);
            }
        }
    }
}

#[test]
fn pipeline_is_bit_identical_across_threads_and_repeats() {
    let data = build_fixture(12, 45);
    let base_cfg = EngineConfig {
        threads: 1,
        ..EngineConfig::default()
    };
    let ref_out = run_pipeline(&data, &base_cfg).unwrap();
    let ref_repeat = run_pipeline(&data, &base_cfg).unwrap();
    assert_eq!(ref_out, ref_repeat);

    for threads in [2usize, 4, 8] {
        let cfg = EngineConfig {
            threads,
            ..EngineConfig::default()
        };
        let out = run_pipeline(&data, &cfg).unwrap();
        assert!(out.advisory_only);
        assert_eq!(ref_out, out);
        assert_eq!(
            ref_out.fused.keys().collect::<Vec<_>>(),
            out.fused.keys().collect::<Vec<_>>()
        );
        for (region, ref_states) in &ref_out.fused {
            let states = &out.fused[region];
            assert_eq!(ref_states.len(), states.len());
            for (sa, sb) in ref_states.iter().zip(states.iter()) {
                assert_eq!(sa.step, sb.step);
                assert_eq!(sa.stress_index.to_bits(), sb.stress_index.to_bits());
                assert_eq!(sa.variance.to_bits(), sb.variance.to_bits());
                assert_eq!(sa.observations_used, sb.observations_used);
                assert_eq!(sa.missing_sources, sb.missing_sources);
            }
        }
        assert_eq!(
            ref_out.forecasts.keys().collect::<Vec<_>>(),
            out.forecasts.keys().collect::<Vec<_>>()
        );
        for (region, ref_fc) in &ref_out.forecasts {
            let fc = &out.forecasts[region];
            assert!(validate_forecast(fc).is_ok());
            assert_eq!(fc.alert_level, ref_fc.alert_level);
            assert_eq!(fc.anomaly_score.to_bits(), ref_fc.anomaly_score.to_bits());
            for k in 0..5 {
                assert_eq!(fc.ipc_probs[k].to_bits(), ref_fc.ipc_probs[k].to_bits());
            }
        }
    }
}
