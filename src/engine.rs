use std::collections::BTreeMap;

use crate::anomaly::{IsolationForest, IsolationForestConfig};
use crate::domain::{
    validate_forecast, validate_observations, DomainError, Forecast, FusedState, IpcPhase,
    RegionId, SignalObservation, SignalSource, TimeStep, SOURCE_COUNT,
};
use crate::forecast::{
    build_lagged_features, stress_to_ipc_phase, ForecastConfig, SoftmaxForecaster, MAX_LAG_WINDOW,
};
use crate::fusion::{fuse_region, FusionConfig};
use crate::policy::AdvisoryPolicy;

/// Aggregate configuration for end-to-end deterministic pipeline execution.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EngineConfig {
    /// Worker threads for region-parallel stages (`0` = auto-detect logical CPUs).
    pub threads: usize,
    pub fusion: FusionConfig,
    pub anomaly: IsolationForestConfig,
    pub forecast: ForecastConfig,
    pub policy: AdvisoryPolicy,
}

/// Complete advisory-only pipeline output keyed in deterministic sorted region order.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineOutput {
    pub fused: BTreeMap<RegionId, Vec<FusedState>>,
    pub anomaly_scores: BTreeMap<RegionId, f64>,
    pub forecasts: BTreeMap<RegionId, Forecast>,
    pub advisory_only: bool,
}

/// Upper bound on worker threads spawned by parallel stages.
pub const MAX_WORKER_THREADS: usize = 256;

pub fn resolve_threads(requested: usize) -> usize {
    let raw = if requested == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        requested
    };
    raw.clamp(1, MAX_WORKER_THREADS)
}

type RegionFusionBatch = Vec<(RegionId, Result<Vec<FusedState>, DomainError>)>;

/// Run robust MAD-Kalman fusion across regions in parallel using scoped threads.
///
/// Output ordering and numeric values are deterministic across worker counts.
pub fn fuse_regions_parallel(
    observations: &[SignalObservation],
    config: &FusionConfig,
    threads: usize,
) -> Result<BTreeMap<RegionId, Vec<FusedState>>, DomainError> {
    config.validate()?;
    validate_observations(observations)?;

    let mut grouped: BTreeMap<RegionId, Vec<SignalObservation>> = BTreeMap::new();
    for obs in observations {
        grouped
            .entry(obs.region.clone())
            .or_default()
            .push(obs.clone());
    }

    let entries: Vec<(RegionId, Vec<SignalObservation>)> = grouped.into_iter().collect();
    let workers = resolve_threads(threads).min(entries.len().max(1));

    if workers <= 1 || entries.len() <= 1 {
        let mut out = BTreeMap::new();
        for (region, region_obs) in entries {
            let states = fuse_region(&region, &region_obs, config)?;
            out.insert(region, states);
        }
        return Ok(out);
    }

    let chunk_size = entries.len().div_ceil(workers);
    let chunk_results: Vec<RegionFusionBatch> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in entries.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                chunk
                    .iter()
                    .map(|(region, region_obs)| {
                        (region.clone(), fuse_region(region, region_obs, config))
                    })
                    .collect::<Vec<_>>()
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => vec![(
                    String::new(),
                    Err(DomainError::IoError("worker thread panicked".to_string())),
                )],
            })
            .collect()
    });

    let mut out = BTreeMap::new();
    for batch in chunk_results {
        for (region, res) in batch {
            out.insert(region, res?);
        }
    }
    Ok(out)
}

fn build_padded_latest_feature(
    states: &[FusedState],
    lag_window: usize,
) -> Result<Vec<f64>, DomainError> {
    if states.is_empty() {
        return Err(DomainError::EmptyInput("fused states"));
    }
    if lag_window == 0 || lag_window > MAX_LAG_WINDOW {
        return Err(DomainError::InvalidParameter {
            name: "lag_window",
            reason: "must be in 1..=MAX_LAG_WINDOW",
        });
    }
    let width = lag_window
        .checked_add(3)
        .ok_or(DomainError::InvalidParameter {
            name: "lag_window",
            reason: "lag_window overflows feature width",
        })?;
    let pad = states[0].stress_index;
    let mut row = Vec::new();
    row.try_reserve_exact(width)
        .map_err(|_| DomainError::InvalidParameter {
            name: "lag_window",
            reason: "lag_window exceeds allocatable memory",
        })?;
    let missing = lag_window.saturating_sub(states.len());
    for _ in 0..missing {
        row.push(pad);
    }
    let start = states.len().saturating_sub(lag_window);
    for st in &states[start..] {
        row.push(st.stress_index);
    }
    let current = &states[states.len() - 1];
    let delta = if states.len() >= 2 {
        current.stress_index - states[states.len() - 2].stress_index
    } else {
        0.0
    };
    if !delta.is_finite() {
        return Err(DomainError::NonFiniteValue {
            field: "delta_stress",
            value: delta,
        });
    }
    row.push(current.variance);
    row.push(delta);
    row.push((current.missing_sources as f64) / (SOURCE_COUNT as f64));
    Ok(row)
}

fn score_regions_parallel(
    forest: &IsolationForest,
    queries: &[(RegionId, Vec<f64>)],
    threads: usize,
) -> Result<BTreeMap<RegionId, f64>, DomainError> {
    let workers = resolve_threads(threads).min(queries.len().max(1));
    if workers <= 1 || queries.len() <= 1 {
        let mut out = BTreeMap::new();
        for (region, row) in queries {
            out.insert(region.clone(), forest.score(row)?);
        }
        return Ok(out);
    }

    let chunk_size = queries.len().div_ceil(workers);
    let batches: Vec<Vec<(RegionId, Result<f64, DomainError>)>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in queries.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                chunk
                    .iter()
                    .map(|(region, row)| (region.clone(), forest.score(row)))
                    .collect::<Vec<_>>()
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => vec![(
                    String::new(),
                    Err(DomainError::IoError("worker thread panicked".to_string())),
                )],
            })
            .collect()
    });

    let mut out = BTreeMap::new();
    for batch in batches {
        for (region, res) in batch {
            out.insert(region, res?);
        }
    }
    Ok(out)
}

/// Execute the full advisory-only pipeline: fusion, anomaly scoring, IPC forecasting, and policy classification.
pub fn run_pipeline(
    observations: &[SignalObservation],
    config: &EngineConfig,
) -> Result<PipelineOutput, DomainError> {
    config.policy.enforce()?;
    config.fusion.validate()?;
    config.anomaly.validate()?;
    config.forecast.validate()?;

    let fused = fuse_regions_parallel(observations, &config.fusion, config.threads)?;

    // Capture any explicit observed IPC phases keyed deterministically by (region, step).
    let mut explicit_labels: BTreeMap<(RegionId, TimeStep), IpcPhase> = BTreeMap::new();
    for obs in observations {
        if obs.source == SignalSource::IpcPhase {
            let phase = IpcPhase::try_from_u8(obs.value as u8)?;
            explicit_labels.insert((obs.region.clone(), obs.step), phase);
        }
    }

    let mut train_x: Vec<Vec<f64>> = Vec::new();
    let mut train_y: Vec<IpcPhase> = Vec::new();
    let mut query_rows: Vec<(RegionId, Vec<f64>)> = Vec::with_capacity(fused.len());

    for (region, states) in &fused {
        if states.len() >= config.forecast.lag_window {
            let rows = build_lagged_features(states, config.forecast.lag_window)?;
            let offset = config.forecast.lag_window - 1;
            for (i, row) in rows.into_iter().enumerate() {
                let st = &states[offset + i];
                let label = explicit_labels
                    .get(&(region.clone(), st.step))
                    .copied()
                    .unwrap_or_else(|| stress_to_ipc_phase(st.stress_index));
                if i + 1 == states.len() - offset {
                    query_rows.push((region.clone(), row.clone()));
                }
                train_x.push(row);
                train_y.push(label);
            }
        } else {
            let row = build_padded_latest_feature(states, config.forecast.lag_window)?;
            let st = &states[states.len() - 1];
            let label = explicit_labels
                .get(&(region.clone(), st.step))
                .copied()
                .unwrap_or_else(|| stress_to_ipc_phase(st.stress_index));
            query_rows.push((region.clone(), row.clone()));
            train_x.push(row);
            train_y.push(label);
        }
    }

    let forest = IsolationForest::fit(&train_x, &config.anomaly)?;
    let anomaly_scores = score_regions_parallel(&forest, &query_rows, config.threads)?;
    let forecaster = SoftmaxForecaster::fit(&train_x, &train_y, &config.forecast)?;

    let mut forecasts = BTreeMap::new();
    for (region, row) in &query_rows {
        let ipc_probs = forecaster.predict_proba(row)?;
        let anomaly_score = *anomaly_scores.get(region).unwrap_or(&0.0);
        let alert_level = config.policy.classify_alert(&ipc_probs, anomaly_score)?;
        let forecast = Forecast {
            region: region.clone(),
            horizon_steps: config.forecast.horizon_steps,
            ipc_probs,
            anomaly_score,
            alert_level,
        };
        validate_forecast(&forecast)?;
        forecasts.insert(region.clone(), forecast);
    }

    Ok(PipelineOutput {
        fused,
        anomaly_scores,
        forecasts,
        advisory_only: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_obs() -> Vec<SignalObservation> {
        let mut out = Vec::new();
        for r in 0..4 {
            let region = format!("REG-{r:02}");
            for step in 0u64..12 {
                let s = (step as f64) + (r as f64) * 0.7;
                out.push(SignalObservation {
                    region: region.clone(),
                    step,
                    source: SignalSource::WfpFoodPrice,
                    value: 100.0 + s * 4.0,
                    confidence: 0.85,
                });
                out.push(SignalObservation {
                    region: region.clone(),
                    step,
                    source: SignalSource::ChirpsRainfall,
                    value: (80.0 - s * 2.0).max(5.0),
                    confidence: 0.75,
                });
            }
        }
        out
    }

    #[test]
    fn parallel_fusion_matches_sequential_exactly() {
        let data = synthetic_obs();
        let cfg = FusionConfig::default();
        let seq = fuse_regions_parallel(&data, &cfg, 1).unwrap();
        let par = fuse_regions_parallel(&data, &cfg, 4).unwrap();
        assert_eq!(seq.len(), par.len());
        for (region, s_states) in &seq {
            let p_states = &par[region];
            assert_eq!(s_states.len(), p_states.len());
            for (a, b) in s_states.iter().zip(p_states.iter()) {
                assert_eq!(a.stress_index.to_bits(), b.stress_index.to_bits());
                assert_eq!(a.variance.to_bits(), b.variance.to_bits());
            }
        }
    }

    #[test]
    fn pipeline_enforces_policy_and_outputs_valid_forecasts() {
        let data = synthetic_obs();
        let mut cfg = EngineConfig {
            threads: 2,
            ..EngineConfig::default()
        };
        let out = run_pipeline(&data, &cfg).unwrap();
        assert!(out.advisory_only);
        assert_eq!(out.forecasts.len(), 4);
        for fc in out.forecasts.values() {
            assert!(validate_forecast(fc).is_ok());
        }

        cfg.policy.allow_automated_action = true;
        assert!(matches!(
            run_pipeline(&data, &cfg),
            Err(DomainError::PolicyViolation(_))
        ));
    }
}
