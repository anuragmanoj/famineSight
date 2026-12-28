use std::collections::BTreeMap;

use crate::domain::{
    validate_observations, validate_region, DomainError, FusedState, RegionId, SignalObservation,
    SignalSource, TimeStep, SOURCE_COUNT,
};

pub const MAD_SCALE: f64 = 1.4826;
pub const DEFAULT_MAX_TIMELINE_SPAN: u64 = 100_000;

/// Parameters controlling robust standardization and 1D Kalman fusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusionConfig {
    pub process_noise: f64,
    pub obs_noise_base: f64,
    pub initial_variance: f64,
    pub epsilon: f64,
    pub max_timeline_span: u64,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self {
            process_noise: 0.05,
            obs_noise_base: 0.5,
            initial_variance: 1.0,
            epsilon: 1e-6,
            max_timeline_span: DEFAULT_MAX_TIMELINE_SPAN,
        }
    }
}

impl FusionConfig {
    pub fn validate(&self) -> Result<(), DomainError> {
        if !self.process_noise.is_finite() || self.process_noise < 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "process_noise",
                reason: "must be finite and >= 0.0",
            });
        }
        if !self.obs_noise_base.is_finite() || self.obs_noise_base <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "obs_noise_base",
                reason: "must be finite and > 0.0",
            });
        }
        if !self.initial_variance.is_finite() || self.initial_variance <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "initial_variance",
                reason: "must be finite and > 0.0",
            });
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "epsilon",
                reason: "must be finite and > 0.0",
            });
        }
        if self.max_timeline_span == 0 {
            return Err(DomainError::InvalidParameter {
                name: "max_timeline_span",
                reason: "must be > 0",
            });
        }
        Ok(())
    }
}

fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    let mid = n / 2;
    if n % 2 == 1 {
        sorted[mid]
    } else {
        let a = sorted[mid - 1];
        let b = sorted[mid];
        if (a < 0.0) != (b < 0.0) {
            a * 0.5 + b * 0.5
        } else {
            a + 0.5 * (b - a)
        }
    }
}

/// Compute exact median and median absolute deviation (MAD) for finite values.
pub fn median_and_mad(values: &[f64]) -> Result<(f64, f64), DomainError> {
    if values.is_empty() {
        return Err(DomainError::EmptyInput("median_and_mad"));
    }
    for &v in values {
        if !v.is_finite() {
            return Err(DomainError::NonFiniteValue {
                field: "value",
                value: v,
            });
        }
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let med = median_sorted(&sorted);

    let mut abs_devs = Vec::with_capacity(sorted.len());
    for &x in &sorted {
        let dev = (x - med).abs();
        if !dev.is_finite() {
            return Err(DomainError::NonFiniteValue {
                field: "abs_deviation",
                value: dev,
            });
        }
        abs_devs.push(dev);
    }
    abs_devs.sort_by(f64::total_cmp);
    let mad = median_sorted(&abs_devs);
    if !med.is_finite() {
        return Err(DomainError::NonFiniteValue {
            field: "median",
            value: med,
        });
    }
    if !mad.is_finite() {
        return Err(DomainError::NonFiniteValue {
            field: "mad",
            value: mad,
        });
    }
    Ok((med, mad))
}

/// Compute robust z-scores `(x - median) / (1.4826 * MAD + epsilon)`.
///
/// Constant series (`MAD == 0`) fall back cleanly to `epsilon` in the denominator.
pub fn robust_z_scores(values: &[f64], epsilon: f64) -> Result<Vec<f64>, DomainError> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(DomainError::InvalidParameter {
            name: "epsilon",
            reason: "must be finite and > 0.0",
        });
    }
    let (med, mad) = median_and_mad(values)?;
    let denom = MAD_SCALE * mad + epsilon;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(DomainError::NonFiniteValue {
            field: "mad_denominator",
            value: denom,
        });
    }
    let mut out = Vec::with_capacity(values.len());
    for &x in values {
        let z = (x - med) / denom;
        if !z.is_finite() {
            return Err(DomainError::NonFiniteValue {
                field: "z_score",
                value: z,
            });
        }
        out.push(z);
    }
    Ok(out)
}

/// Fuse all observations belonging to a single region into a dense time series of latent states.
///
/// Missing steps between the first and last observed step execute predict-only Kalman updates,
/// letting state variance grow with `process_noise`.
pub fn fuse_region(
    region: &str,
    observations: &[SignalObservation],
    config: &FusionConfig,
) -> Result<Vec<FusedState>, DomainError> {
    validate_region(region)?;
    config.validate()?;
    validate_observations(observations)?;

    let mut by_source: [Vec<(TimeStep, f64, f64)>; SOURCE_COUNT] =
        std::array::from_fn(|_| Vec::new());
    for obs in observations {
        if obs.region != region {
            return Err(DomainError::InvalidParameter {
                name: "region",
                reason: "observation region does not match requested region",
            });
        }
        by_source[obs.source.index()].push((obs.step, obs.value, obs.confidence));
    }

    let mut by_step: BTreeMap<TimeStep, Vec<(SignalSource, f64, f64)>> = BTreeMap::new();
    for source in SignalSource::ALL {
        let bucket = &by_source[source.index()];
        if bucket.is_empty() {
            continue;
        }
        let raw_vals: Vec<f64> = bucket.iter().map(|&(_, v, _)| v).collect();
        let (med, mad) = median_and_mad(&raw_vals)?;
        let denom = MAD_SCALE * mad + config.epsilon;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(DomainError::NonFiniteValue {
                field: "mad_denominator",
                value: denom,
            });
        }
        let polarity = source.stress_polarity();

        for &(step, value, confidence) in bucket {
            let z = polarity * ((value - med) / denom);
            if !z.is_finite() {
                return Err(DomainError::NonFiniteValue {
                    field: "z_score",
                    value: z,
                });
            }
            by_step
                .entry(step)
                .or_default()
                .push((source, z, confidence));
        }
    }

    let (&min_step, _) = by_step
        .first_key_value()
        .ok_or(DomainError::EmptyInput("observations"))?;
    let (&max_step, _) = by_step
        .last_key_value()
        .ok_or(DomainError::EmptyInput("observations"))?;
    let span = max_step
        .checked_sub(min_step)
        .ok_or(DomainError::InvalidParameter {
            name: "step",
            reason: "invalid time-step span",
        })?;
    if span > config.max_timeline_span {
        return Err(DomainError::InvalidParameter {
            name: "max_timeline_span",
            reason: "time-step gap exceeds configured maximum span",
        });
    }

    let total_steps = span
        .checked_add(1)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(DomainError::InvalidParameter {
            name: "max_timeline_span",
            reason: "timeline length overflows platform capacity",
        })?;
    let mut state = 0.0_f64;
    let mut variance = config.initial_variance;
    let mut fused = Vec::new();
    fused
        .try_reserve_exact(total_steps)
        .map_err(|_| DomainError::InvalidParameter {
            name: "max_timeline_span",
            reason: "timeline length exceeds allocatable memory",
        })?;

    for step in min_step..=max_step {
        let mut s_pred = state;
        let mut p_pred = variance + config.process_noise;
        if !p_pred.is_finite() {
            return Err(DomainError::NonFiniteValue {
                field: "variance",
                value: p_pred,
            });
        }
        let mut observations_used = 0usize;
        let mut seen = [false; SOURCE_COUNT];

        if let Some(entries) = by_step.get(&step) {
            for &(source, z, confidence) in entries {
                let r = config.obs_noise_base / confidence.max(config.epsilon);
                if !r.is_finite() {
                    return Err(DomainError::NonFiniteValue {
                        field: "obs_noise",
                        value: r,
                    });
                }
                let denom = p_pred + r;
                if !denom.is_finite() || denom <= 0.0 {
                    return Err(DomainError::NonFiniteValue {
                        field: "kalman_denominator",
                        value: denom,
                    });
                }
                observations_used += 1;
                seen[source.index()] = true;
                let gain = p_pred / denom;
                s_pred += gain * (z - s_pred);
                p_pred = ((1.0 - gain) * p_pred).max(0.0);
                if !s_pred.is_finite() || !p_pred.is_finite() {
                    return Err(DomainError::NonFiniteValue {
                        field: "stress_index",
                        value: s_pred,
                    });
                }
            }
        }

        let present_count = seen.iter().filter(|&&flag| flag).count();
        state = s_pred;
        variance = p_pred;
        fused.push(FusedState {
            region: region.to_string(),
            step,
            stress_index: state,
            variance,
            observations_used,
            missing_sources: SOURCE_COUNT - present_count,
        });
    }

    Ok(fused)
}

/// Group observations by sorted `RegionId` and run fusion sequentially for each region.
pub fn fuse_all(
    observations: &[SignalObservation],
    config: &FusionConfig,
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

    let mut out = BTreeMap::new();
    for (region, region_obs) in grouped {
        let states = fuse_region(&region, &region_obs, config)?;
        out.insert(region, states);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(
        region: &str,
        step: TimeStep,
        source: SignalSource,
        value: f64,
        conf: f64,
    ) -> SignalObservation {
        SignalObservation {
            region: region.to_string(),
            step,
            source,
            value,
            confidence: conf,
        }
    }

    #[test]
    fn robust_z_zero_mad_falls_back_to_epsilon() {
        let z = robust_z_scores(&[5.0, 5.0, 5.0, 5.0], 1e-6).unwrap();
        assert_eq!(z, vec![0.0; 4]);
    }

    #[test]
    fn median_opposite_extreme_signs_does_not_overflow() {
        assert_eq!(median_sorted(&[-1e308, 1e308]), 0.0);
    }

    #[test]
    fn missing_step_executes_predict_only_update() {
        let cfg = FusionConfig::default();
        let data = vec![
            obs("R1", 0, SignalSource::WfpFoodPrice, 100.0, 0.9),
            obs("R1", 2, SignalSource::WfpFoodPrice, 120.0, 0.9),
        ];
        let fused = fuse_region("R1", &data, &cfg).unwrap();
        assert_eq!(fused.len(), 3);
        assert_eq!(fused[1].step, 1);
        assert_eq!(fused[1].observations_used, 0);
        assert_eq!(fused[1].missing_sources, SOURCE_COUNT);
        assert!((fused[1].stress_index - fused[0].stress_index).abs() < 1e-12);
        assert!((fused[1].variance - (fused[0].variance + cfg.process_noise)).abs() < 1e-12);
    }

    #[test]
    fn higher_confidence_moves_state_further() {
        let cfg = FusionConfig::default();
        let low = vec![
            obs("R1", 0, SignalSource::AcledConflict, 0.0, 0.9),
            obs("R1", 1, SignalSource::AcledConflict, 10.0, 0.1),
            obs("R1", 2, SignalSource::AcledConflict, 0.0, 0.9),
        ];
        let high = vec![
            obs("R1", 0, SignalSource::AcledConflict, 0.0, 0.9),
            obs("R1", 1, SignalSource::AcledConflict, 10.0, 1.0),
            obs("R1", 2, SignalSource::AcledConflict, 0.0, 0.9),
        ];
        let s_low = fuse_region("R1", &low, &cfg).unwrap()[1].stress_index;
        let s_high = fuse_region("R1", &high, &cfg).unwrap()[1].stress_index;
        assert!(s_high > s_low);
    }

    #[test]
    fn rejects_excessive_timeline_gap() {
        let cfg = FusionConfig {
            max_timeline_span: 10,
            ..FusionConfig::default()
        };
        let data = vec![
            obs("R1", 0, SignalSource::AcledConflict, 1.0, 0.8),
            obs("R1", 11, SignalSource::AcledConflict, 2.0, 0.8),
        ];
        assert!(matches!(
            fuse_region("R1", &data, &cfg),
            Err(DomainError::InvalidParameter {
                name: "max_timeline_span",
                ..
            })
        ));
    }
}
