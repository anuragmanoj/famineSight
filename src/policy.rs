use crate::domain::{validate_simplex, AlertLevel, DomainError};

/// Strictly advisory-only policy guard and configurable alert tier thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdvisoryPolicy {
    pub watch_threshold: f64,
    pub warning_threshold: f64,
    pub emergency_threshold: f64,
    pub catastrophe_threshold: f64,
    pub severe_ipc_prob_threshold: f64,
    pub allow_automated_action: bool,
    pub allow_network_dispatch: bool,
}

impl Default for AdvisoryPolicy {
    fn default() -> Self {
        Self {
            watch_threshold: 0.45,
            warning_threshold: 0.62,
            emergency_threshold: 0.78,
            catastrophe_threshold: 0.90,
            severe_ipc_prob_threshold: 0.35,
            allow_automated_action: false,
            allow_network_dispatch: false,
        }
    }
}

/// Output of evaluating a forecast against the advisory policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyDecision {
    pub advisory_only: bool,
    pub automated_action_blocked: bool,
    pub network_dispatch_blocked: bool,
    pub alert_level: AlertLevel,
    pub risk_score: f64,
    pub severe_ipc_mass: f64,
}

impl AdvisoryPolicy {
    /// Enforce non-negotiable advisory-only invariants and threshold monotonicity.
    pub fn enforce(&self) -> Result<(), DomainError> {
        if self.allow_automated_action {
            return Err(DomainError::PolicyViolation(
                "automated action or aid disbursement is prohibited",
            ));
        }
        if self.allow_network_dispatch {
            return Err(DomainError::PolicyViolation(
                "network dispatch is prohibited in advisory-only engine",
            ));
        }

        let thresholds = [
            ("watch_threshold", self.watch_threshold),
            ("warning_threshold", self.warning_threshold),
            ("emergency_threshold", self.emergency_threshold),
            ("catastrophe_threshold", self.catastrophe_threshold),
            ("severe_ipc_prob_threshold", self.severe_ipc_prob_threshold),
        ];
        for (name, val) in thresholds {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(DomainError::InvalidParameter {
                    name,
                    reason: "threshold must be finite and in [0.0, 1.0]",
                });
            }
        }
        if !(self.watch_threshold < self.warning_threshold
            && self.warning_threshold < self.emergency_threshold
            && self.emergency_threshold < self.catastrophe_threshold)
        {
            return Err(DomainError::InvalidParameter {
                name: "thresholds",
                reason: "alert thresholds must be strictly increasing",
            });
        }
        Ok(())
    }

    /// Evaluate an IPC probability vector and anomaly score under the advisory policy.
    pub fn evaluate(
        &self,
        ipc_probs: &[f64; 5],
        anomaly_score: f64,
    ) -> Result<PolicyDecision, DomainError> {
        self.enforce()?;
        validate_simplex(ipc_probs)?;
        if !anomaly_score.is_finite() || !(0.0..=1.0).contains(&anomaly_score) {
            return Err(DomainError::InvalidAnomalyScore(anomaly_score));
        }

        let expected_phase: f64 = ipc_probs
            .iter()
            .enumerate()
            .map(|(k, &p)| ((k + 1) as f64) * p)
            .sum();
        let norm_ipc = ((expected_phase - 1.0) / 4.0).clamp(0.0, 1.0);
        let severe_ipc_mass = (ipc_probs[3] + ipc_probs[4]).clamp(0.0, 1.0);
        let risk_score = (0.6 * norm_ipc + 0.4 * anomaly_score).clamp(0.0, 1.0);

        let mut alert_level = if risk_score >= self.catastrophe_threshold {
            AlertLevel::Catastrophe
        } else if risk_score >= self.emergency_threshold {
            AlertLevel::Emergency
        } else if risk_score >= self.warning_threshold {
            AlertLevel::Warning
        } else if risk_score >= self.watch_threshold {
            AlertLevel::Watch
        } else {
            AlertLevel::Normal
        };

        if severe_ipc_mass >= self.severe_ipc_prob_threshold && alert_level < AlertLevel::Warning {
            alert_level = AlertLevel::Warning;
        }

        Ok(PolicyDecision {
            advisory_only: true,
            automated_action_blocked: true,
            network_dispatch_blocked: true,
            alert_level,
            risk_score,
            severe_ipc_mass,
        })
    }

    pub fn classify_alert(
        &self,
        ipc_probs: &[f64; 5],
        anomaly_score: f64,
    ) -> Result<AlertLevel, DomainError> {
        Ok(self.evaluate(ipc_probs, anomaly_score)?.alert_level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_automated_action_and_network_dispatch() {
        let auto_policy = AdvisoryPolicy {
            allow_automated_action: true,
            ..AdvisoryPolicy::default()
        };
        assert!(matches!(
            auto_policy.enforce(),
            Err(DomainError::PolicyViolation(_))
        ));

        let net_policy = AdvisoryPolicy {
            allow_network_dispatch: true,
            ..AdvisoryPolicy::default()
        };
        assert!(matches!(
            net_policy.enforce(),
            Err(DomainError::PolicyViolation(_))
        ));
    }

    #[test]
    fn rejects_non_monotonic_thresholds() {
        let bad = AdvisoryPolicy {
            watch_threshold: 0.7,
            warning_threshold: 0.6,
            ..AdvisoryPolicy::default()
        };
        assert!(matches!(
            bad.enforce(),
            Err(DomainError::InvalidParameter {
                name: "thresholds",
                ..
            })
        ));
    }

    #[test]
    fn classifies_and_escalates_on_severe_ipc_mass() {
        let policy = AdvisoryPolicy::default();
        let low = policy.evaluate(&[0.9, 0.1, 0.0, 0.0, 0.0], 0.1).unwrap();
        assert_eq!(low.alert_level, AlertLevel::Normal);
        assert!(low.advisory_only);

        let tail = policy.evaluate(&[0.5, 0.1, 0.0, 0.25, 0.15], 0.1).unwrap();
        assert_eq!(tail.alert_level, AlertLevel::Warning);

        let high = policy.evaluate(&[0.0, 0.0, 0.0, 0.1, 0.9], 0.95).unwrap();
        assert_eq!(high.alert_level, AlertLevel::Catastrophe);
    }
}
