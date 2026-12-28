use crate::domain::{validate_simplex, DomainError, FusedState, IpcPhase, SOURCE_COUNT};

const NUM_CLASSES: usize = 5;

/// Maximum allowed lagged feature window to bound memory and feature-matrix width.
pub const MAX_LAG_WINDOW: usize = 4_096;

/// Hyperparameters for lagged feature construction and L2 multinomial softmax training.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForecastConfig {
    pub lag_window: usize,
    pub horizon_steps: u32,
    pub l2_lambda: f64,
    pub learning_rate: f64,
    pub epochs: usize,
    pub use_class_weights: bool,
}

impl Default for ForecastConfig {
    fn default() -> Self {
        Self {
            lag_window: 3,
            horizon_steps: 1,
            l2_lambda: 0.1,
            learning_rate: 0.1,
            epochs: 200,
            use_class_weights: true,
        }
    }
}

impl ForecastConfig {
    pub fn validate(&self) -> Result<(), DomainError> {
        if self.lag_window == 0 {
            return Err(DomainError::InvalidParameter {
                name: "lag_window",
                reason: "must be > 0",
            });
        }
        if self.lag_window > MAX_LAG_WINDOW {
            return Err(DomainError::InvalidParameter {
                name: "lag_window",
                reason: "exceeds MAX_LAG_WINDOW",
            });
        }
        if self.horizon_steps == 0 {
            return Err(DomainError::InvalidHorizon(self.horizon_steps));
        }
        if !self.l2_lambda.is_finite() || self.l2_lambda < 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "l2_lambda",
                reason: "must be finite and >= 0.0",
            });
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "learning_rate",
                reason: "must be finite and > 0.0",
            });
        }
        if self.epochs == 0 {
            return Err(DomainError::InvalidParameter {
                name: "epochs",
                reason: "must be > 0",
            });
        }
        Ok(())
    }
}

/// Build lagged fused-state feature vectors:
/// `[stress_{t-lag+1}, ..., stress_t, variance_t, delta_stress_t, missing_ratio_t]`.
pub fn build_lagged_features(
    states: &[FusedState],
    lag_window: usize,
) -> Result<Vec<Vec<f64>>, DomainError> {
    if lag_window == 0 {
        return Err(DomainError::InvalidParameter {
            name: "lag_window",
            reason: "must be > 0",
        });
    }
    if lag_window > MAX_LAG_WINDOW {
        return Err(DomainError::InvalidParameter {
            name: "lag_window",
            reason: "exceeds MAX_LAG_WINDOW",
        });
    }
    if states.len() < lag_window {
        return Err(DomainError::InvalidParameter {
            name: "lag_window",
            reason: "state series shorter than lag_window",
        });
    }
    for st in states {
        if !st.stress_index.is_finite() {
            return Err(DomainError::NonFiniteValue {
                field: "stress_index",
                value: st.stress_index,
            });
        }
        if !st.variance.is_finite() || st.variance < 0.0 {
            return Err(DomainError::NonFiniteValue {
                field: "variance",
                value: st.variance,
            });
        }
    }

    let mut features = Vec::with_capacity(states.len() - lag_window + 1);
    for end in (lag_window - 1)..states.len() {
        let start = end + 1 - lag_window;
        let mut row = Vec::with_capacity(lag_window + 3);
        for st in &states[start..=end] {
            row.push(st.stress_index);
        }
        let current = &states[end];
        let delta = if lag_window >= 2 {
            current.stress_index - states[end - 1].stress_index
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
        features.push(row);
    }
    Ok(features)
}

/// Numerically stable 5-class softmax using the max-shift log-sum-exp identity.
pub fn softmax_stable(logits: &[f64; NUM_CLASSES]) -> Result<[f64; NUM_CLASSES], DomainError> {
    let mut max_logit = f64::NEG_INFINITY;
    for &l in logits {
        if !l.is_finite() {
            return Err(DomainError::NonFiniteValue {
                field: "logit",
                value: l,
            });
        }
        if l > max_logit {
            max_logit = l;
        }
    }
    let mut exps = [0.0_f64; NUM_CLASSES];
    let mut sum = 0.0_f64;
    for k in 0..NUM_CLASSES {
        let e = (logits[k] - max_logit).exp();
        exps[k] = e;
        sum += e;
    }
    let probs = [
        exps[0] / sum,
        exps[1] / sum,
        exps[2] / sum,
        exps[3] / sum,
        exps[4] / sum,
    ];
    validate_simplex(&probs)?;
    Ok(probs)
}

/// Heuristic fallback mapping latent stress z-scores to IPC phases when explicit labels are absent.
pub fn stress_to_ipc_phase(stress: f64) -> IpcPhase {
    if stress < -0.5 {
        IpcPhase::Phase1
    } else if stress < 0.5 {
        IpcPhase::Phase2
    } else if stress < 1.5 {
        IpcPhase::Phase3
    } else if stress < 2.5 {
        IpcPhase::Phase4
    } else {
        IpcPhase::Phase5
    }
}

/// L2-regularized multinomial logistic regression classifier for IPC phases `1..=5`.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftmaxForecaster {
    n_features: usize,
    weights: Vec<f64>,
    bias: [f64; NUM_CLASSES],
}

impl SoftmaxForecaster {
    pub fn fit(
        x: &[Vec<f64>],
        y: &[IpcPhase],
        config: &ForecastConfig,
    ) -> Result<Self, DomainError> {
        config.validate()?;
        if x.is_empty() || y.is_empty() {
            return Err(DomainError::EmptyInput("forecast training data"));
        }
        if x.len() != y.len() {
            return Err(DomainError::InvalidParameter {
                name: "labels",
                reason: "feature row count and label count must match",
            });
        }
        let n_features = x[0].len();
        if n_features == 0 {
            return Err(DomainError::InvalidParameter {
                name: "n_features",
                reason: "feature vectors must not be empty",
            });
        }
        for row in x {
            if row.len() != n_features {
                return Err(DomainError::InvalidParameter {
                    name: "n_features",
                    reason: "all feature vectors must share the same length",
                });
            }
            for &val in row {
                if !val.is_finite() {
                    return Err(DomainError::NonFiniteValue {
                        field: "feature",
                        value: val,
                    });
                }
            }
        }

        let mut counts = [0usize; NUM_CLASSES];
        for phase in y {
            counts[phase.index()] += 1;
        }
        let active_classes = counts.iter().filter(|&&c| c > 0).count();
        let n_samples = x.len() as f64;
        let class_weights: [f64; NUM_CLASSES] = std::array::from_fn(|k| {
            if !config.use_class_weights {
                1.0
            } else if counts[k] > 0 {
                n_samples / ((active_classes as f64) * (counts[k] as f64))
            } else {
                0.0
            }
        });
        let total_weight: f64 = y.iter().map(|p| class_weights[p.index()]).sum();
        let inv_weight = 1.0 / total_weight.max(1.0);

        let weight_len =
            NUM_CLASSES
                .checked_mul(n_features)
                .ok_or(DomainError::InvalidParameter {
                    name: "n_features",
                    reason: "weight matrix size overflow",
                })?;
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(weight_len)
            .map_err(|_| DomainError::InvalidParameter {
                name: "n_features",
                reason: "weight matrix exceeds allocatable memory",
            })?;
        weights.resize(weight_len, 0.0_f64);
        let mut bias = [0.0_f64; NUM_CLASSES];
        let mut grad_w = Vec::new();
        grad_w
            .try_reserve_exact(weight_len)
            .map_err(|_| DomainError::InvalidParameter {
                name: "n_features",
                reason: "gradient buffer exceeds allocatable memory",
            })?;
        grad_w.resize(weight_len, 0.0_f64);

        for _ in 0..config.epochs {
            grad_w.fill(0.0);
            let mut grad_b = [0.0_f64; NUM_CLASSES];

            for (row, &label) in x.iter().zip(y.iter()) {
                let mut logits = bias;
                for (k, logit) in logits.iter_mut().enumerate() {
                    let offset = k * n_features;
                    for (j, &xj) in row.iter().enumerate() {
                        *logit += weights[offset + j] * xj;
                    }
                }
                let probs = softmax_stable(&logits)?;
                let target = label.index();
                let sw = class_weights[target];
                for k in 0..NUM_CLASSES {
                    let err = (probs[k] - if k == target { 1.0 } else { 0.0 }) * sw;
                    grad_b[k] += err;
                    let offset = k * n_features;
                    for (j, &xj) in row.iter().enumerate() {
                        grad_w[offset + j] += err * xj;
                    }
                }
            }

            for k in 0..NUM_CLASSES {
                bias[k] -= config.learning_rate * (grad_b[k] * inv_weight);
                if !bias[k].is_finite() {
                    return Err(DomainError::InvalidParameter {
                        name: "learning_rate",
                        reason: "softmax optimization diverged",
                    });
                }
                let offset = k * n_features;
                for j in 0..n_features {
                    let g =
                        grad_w[offset + j] * inv_weight + config.l2_lambda * weights[offset + j];
                    weights[offset + j] -= config.learning_rate * g;
                    if !weights[offset + j].is_finite() {
                        return Err(DomainError::InvalidParameter {
                            name: "learning_rate",
                            reason: "softmax optimization diverged",
                        });
                    }
                }
            }
        }

        Ok(Self {
            n_features,
            weights,
            bias,
        })
    }

    pub fn n_features(&self) -> usize {
        self.n_features
    }

    pub fn predict_proba(&self, features: &[f64]) -> Result<[f64; NUM_CLASSES], DomainError> {
        if features.len() != self.n_features {
            return Err(DomainError::InvalidParameter {
                name: "features",
                reason: "feature vector length does not match fitted model",
            });
        }
        for &v in features {
            if !v.is_finite() {
                return Err(DomainError::NonFiniteValue {
                    field: "feature",
                    value: v,
                });
            }
        }
        let mut logits = self.bias;
        for (k, logit) in logits.iter_mut().enumerate() {
            let offset = k * self.n_features;
            for (j, &xj) in features.iter().enumerate() {
                *logit += self.weights[offset + j] * xj;
            }
        }
        softmax_stable(&logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_handles_large_logits() {
        let p = softmax_stable(&[1000.0, 1001.0, 1000.0, 999.0, 998.0]).unwrap();
        assert!(validate_simplex(&p).is_ok());
        assert!(p[1] > p[0]);
        assert!(p[0] > p[3]);
    }

    #[test]
    fn forecaster_separates_synthetic_classes() {
        let x = vec![
            vec![-2.0, 0.1],
            vec![-1.8, 0.2],
            vec![0.0, 0.2],
            vec![0.1, 0.3],
            vec![2.0, 0.4],
            vec![2.2, 0.5],
        ];
        let y = vec![
            IpcPhase::Phase1,
            IpcPhase::Phase1,
            IpcPhase::Phase3,
            IpcPhase::Phase3,
            IpcPhase::Phase5,
            IpcPhase::Phase5,
        ];
        let cfg = ForecastConfig {
            l2_lambda: 0.01,
            learning_rate: 0.5,
            epochs: 200,
            ..ForecastConfig::default()
        };
        let model = SoftmaxForecaster::fit(&x, &y, &cfg).unwrap();
        let low = model.predict_proba(&[-2.1, 0.1]).unwrap();
        let high = model.predict_proba(&[2.3, 0.5]).unwrap();
        assert!(low[0] > 0.7, "low={low:?}");
        assert!(high[4] > 0.7, "high={high:?}");
    }

    #[test]
    fn lagged_features_layout() {
        let states: Vec<FusedState> = (0..4)
            .map(|i| FusedState {
                region: "R1".to_string(),
                step: i,
                stress_index: i as f64,
                variance: 0.5,
                observations_used: 3,
                missing_sources: 4,
            })
            .collect();
        let feats = build_lagged_features(&states, 3).unwrap();
        assert_eq!(feats.len(), 2);
        assert_eq!(feats[0].len(), 6);
        assert_eq!(feats[0][..3], [0.0, 1.0, 2.0]);
        assert!((feats[0][4] - 1.0).abs() < 1e-12);
    }
}
