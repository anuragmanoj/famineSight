use std::fmt;

pub type RegionId = String;
pub type TimeStep = u64;

pub const SIMPLEX_TOL: f64 = 1e-6;
pub const SOURCE_COUNT: usize = 7;

/// Supported humanitarian and environmental early-warning signal sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SignalSource {
    AcledConflict,
    WfpFoodPrice,
    ChirpsRainfall,
    NdviVegetation,
    UnhcrDisplacement,
    IpcPhase,
    FsnauMortality,
}

impl SignalSource {
    pub const ALL: [SignalSource; SOURCE_COUNT] = [
        SignalSource::AcledConflict,
        SignalSource::WfpFoodPrice,
        SignalSource::ChirpsRainfall,
        SignalSource::NdviVegetation,
        SignalSource::UnhcrDisplacement,
        SignalSource::IpcPhase,
        SignalSource::FsnauMortality,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            SignalSource::AcledConflict => "AcledConflict",
            SignalSource::WfpFoodPrice => "WfpFoodPrice",
            SignalSource::ChirpsRainfall => "ChirpsRainfall",
            SignalSource::NdviVegetation => "NdviVegetation",
            SignalSource::UnhcrDisplacement => "UnhcrDisplacement",
            SignalSource::IpcPhase => "IpcPhase",
            SignalSource::FsnauMortality => "FsnauMortality",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            SignalSource::AcledConflict => 0,
            SignalSource::WfpFoodPrice => 1,
            SignalSource::ChirpsRainfall => 2,
            SignalSource::NdviVegetation => 3,
            SignalSource::UnhcrDisplacement => 4,
            SignalSource::IpcPhase => 5,
            SignalSource::FsnauMortality => 6,
        }
    }

    /// Direction of food-stress impact: `+1.0` means higher values increase stress,
    /// while `-1.0` means lower values (e.g., drought, vegetation drop) increase stress.
    pub const fn stress_polarity(self) -> f64 {
        match self {
            SignalSource::ChirpsRainfall | SignalSource::NdviVegetation => -1.0,
            SignalSource::AcledConflict
            | SignalSource::WfpFoodPrice
            | SignalSource::UnhcrDisplacement
            | SignalSource::IpcPhase
            | SignalSource::FsnauMortality => 1.0,
        }
    }

    pub fn parse(raw: &str) -> Result<Self, DomainError> {
        match raw {
            "AcledConflict" | "acled_conflict" => Ok(SignalSource::AcledConflict),
            "WfpFoodPrice" | "wfp_food_price" => Ok(SignalSource::WfpFoodPrice),
            "ChirpsRainfall" | "chirps_rainfall" => Ok(SignalSource::ChirpsRainfall),
            "NdviVegetation" | "ndvi_vegetation" => Ok(SignalSource::NdviVegetation),
            "UnhcrDisplacement" | "unhcr_displacement" => Ok(SignalSource::UnhcrDisplacement),
            "IpcPhase" | "ipc_phase" => Ok(SignalSource::IpcPhase),
            "FsnauMortality" | "fsnau_mortality" => Ok(SignalSource::FsnauMortality),
            other => Err(DomainError::InvalidSignalSource(other.to_string())),
        }
    }
}

/// IPC Acute Food Insecurity phase classification (1 = Minimal through 5 = Famine).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum IpcPhase {
    Phase1 = 1,
    Phase2 = 2,
    Phase3 = 3,
    Phase4 = 4,
    Phase5 = 5,
}

impl IpcPhase {
    pub const ALL: [IpcPhase; 5] = [
        IpcPhase::Phase1,
        IpcPhase::Phase2,
        IpcPhase::Phase3,
        IpcPhase::Phase4,
        IpcPhase::Phase5,
    ];

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn index(self) -> usize {
        (self as u8 - 1) as usize
    }

    pub fn try_from_u8(value: u8) -> Result<Self, DomainError> {
        match value {
            1 => Ok(IpcPhase::Phase1),
            2 => Ok(IpcPhase::Phase2),
            3 => Ok(IpcPhase::Phase3),
            4 => Ok(IpcPhase::Phase4),
            5 => Ok(IpcPhase::Phase5),
            other => Err(DomainError::InvalidIpcPhase(other)),
        }
    }
}

/// Advisory alert tier derived from forecasted IPC distribution and anomaly score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AlertLevel {
    Normal,
    Watch,
    Warning,
    Emergency,
    Catastrophe,
}

impl AlertLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            AlertLevel::Normal => "Normal",
            AlertLevel::Watch => "Watch",
            AlertLevel::Warning => "Warning",
            AlertLevel::Emergency => "Emergency",
            AlertLevel::Catastrophe => "Catastrophe",
        }
    }
}

/// Single signal measurement for a region at a discrete time step.
#[derive(Debug, Clone, PartialEq)]
pub struct SignalObservation {
    pub region: RegionId,
    pub step: TimeStep,
    pub source: SignalSource,
    pub value: f64,
    pub confidence: f64,
}

/// Latent food-stress state estimated for one region and step.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedState {
    pub region: RegionId,
    pub step: TimeStep,
    pub stress_index: f64,
    pub variance: f64,
    pub observations_used: usize,
    pub missing_sources: usize,
}

/// Advisory-only multi-class IPC phase forecast for one region.
#[derive(Debug, Clone, PartialEq)]
pub struct Forecast {
    pub region: RegionId,
    pub horizon_steps: u32,
    pub ipc_probs: [f64; 5],
    pub anomaly_score: f64,
    pub alert_level: AlertLevel,
}

/// Error type covering validation, invariant, policy, codec, and I/O failures.
#[derive(Debug, Clone, PartialEq)]
pub enum DomainError {
    EmptyInput(&'static str),
    EmptyRegion,
    NonFiniteValue {
        field: &'static str,
        value: f64,
    },
    ConfidenceOutOfRange(f64),
    InvalidIpcPhase(u8),
    InvalidIpcPhaseValue(f64),
    InvalidSignalSource(String),
    InvalidProbabilityEntry {
        index: usize,
        value: f64,
    },
    ProbabilitySimplexViolation {
        sum: f64,
    },
    InvalidHorizon(u32),
    InvalidAnomalyScore(f64),
    InvalidParameter {
        name: &'static str,
        reason: &'static str,
    },
    PolicyViolation(&'static str),
    JsonError(String),
    IoError(String),
}

impl fmt::Display for DomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DomainError::EmptyInput(ctx) => write!(f, "empty input: {ctx}"),
            DomainError::EmptyRegion => write!(f, "region identifier must not be empty"),
            DomainError::NonFiniteValue { field, value } => {
                write!(f, "non-finite value for {field}: {value}")
            }
            DomainError::ConfidenceOutOfRange(v) => {
                write!(f, "confidence {v} outside allowed range [0.0, 1.0]")
            }
            DomainError::InvalidIpcPhase(p) => {
                write!(f, "invalid IPC phase {p}; expected integer in 1..=5")
            }
            DomainError::InvalidIpcPhaseValue(v) => {
                write!(
                    f,
                    "invalid IPC phase value {v}; expected exact integer in 1.0..=5.0"
                )
            }
            DomainError::InvalidSignalSource(s) => write!(f, "unknown signal source: {s}"),
            DomainError::InvalidProbabilityEntry { index, value } => {
                write!(
                    f,
                    "probability entry [{index}] must be finite and in [0.0, 1.0], got {value}"
                )
            }
            DomainError::ProbabilitySimplexViolation { sum } => {
                write!(
                    f,
                    "IPC probability sum {sum} violates simplex tolerance {SIMPLEX_TOL}"
                )
            }
            DomainError::InvalidHorizon(h) => {
                write!(f, "forecast horizon must be > 0, got {h}")
            }
            DomainError::InvalidAnomalyScore(s) => {
                write!(f, "anomaly score {s} must be finite and in [0.0, 1.0]")
            }
            DomainError::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            DomainError::PolicyViolation(msg) => write!(f, "advisory policy violation: {msg}"),
            DomainError::JsonError(msg) => write!(f, "json error: {msg}"),
            DomainError::IoError(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for DomainError {}

/// Validate a non-empty region identifier.
pub fn validate_region(region: &str) -> Result<(), DomainError> {
    if region.trim().is_empty() {
        return Err(DomainError::EmptyRegion);
    }
    Ok(())
}

/// Validate a single observation's region, finite value, and bounded confidence.
pub fn validate_observation(obs: &SignalObservation) -> Result<(), DomainError> {
    validate_region(&obs.region)?;
    if !obs.value.is_finite() {
        return Err(DomainError::NonFiniteValue {
            field: "value",
            value: obs.value,
        });
    }
    if !obs.confidence.is_finite() || !(0.0..=1.0).contains(&obs.confidence) {
        return Err(DomainError::ConfidenceOutOfRange(obs.confidence));
    }
    if obs.source == SignalSource::IpcPhase
        && (obs.value.fract() != 0.0 || !(1.0..=5.0).contains(&obs.value))
    {
        return Err(DomainError::InvalidIpcPhaseValue(obs.value));
    }
    Ok(())
}

/// Validate a non-empty slice of observations.
pub fn validate_observations(observations: &[SignalObservation]) -> Result<(), DomainError> {
    if observations.is_empty() {
        return Err(DomainError::EmptyInput("observations"));
    }
    for obs in observations {
        validate_observation(obs)?;
    }
    Ok(())
}

/// Verify that a 5-class probability vector lies on the simplex within `SIMPLEX_TOL`.
pub fn validate_simplex(probs: &[f64; 5]) -> Result<(), DomainError> {
    let mut sum = 0.0;
    for (index, &value) in probs.iter().enumerate() {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(DomainError::InvalidProbabilityEntry { index, value });
        }
        sum += value;
    }
    if (sum - 1.0).abs() > SIMPLEX_TOL {
        return Err(DomainError::ProbabilitySimplexViolation { sum });
    }
    Ok(())
}

/// Normalize non-negative finite weights onto the 5-class probability simplex.
pub fn normalize_simplex(raw: [f64; 5]) -> Result<[f64; 5], DomainError> {
    let mut max_val = 0.0_f64;
    for (index, &value) in raw.iter().enumerate() {
        if !value.is_finite() || value < 0.0 {
            return Err(DomainError::InvalidProbabilityEntry { index, value });
        }
        if value > max_val {
            max_val = value;
        }
    }
    if max_val <= 0.0 {
        return Err(DomainError::ProbabilitySimplexViolation { sum: 0.0 });
    }
    let scaled = [
        raw[0] / max_val,
        raw[1] / max_val,
        raw[2] / max_val,
        raw[3] / max_val,
        raw[4] / max_val,
    ];
    let sum: f64 = scaled.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return Err(DomainError::ProbabilitySimplexViolation { sum });
    }
    let out = [
        scaled[0] / sum,
        scaled[1] / sum,
        scaled[2] / sum,
        scaled[3] / sum,
        scaled[4] / sum,
    ];
    validate_simplex(&out)?;
    Ok(out)
}

/// Validate an output forecast against region, horizon, simplex, and anomaly invariants.
pub fn validate_forecast(forecast: &Forecast) -> Result<(), DomainError> {
    validate_region(&forecast.region)?;
    if forecast.horizon_steps == 0 {
        return Err(DomainError::InvalidHorizon(forecast.horizon_steps));
    }
    validate_simplex(&forecast.ipc_probs)?;
    if !forecast.anomaly_score.is_finite() || !(0.0..=1.0).contains(&forecast.anomaly_score) {
        return Err(DomainError::InvalidAnomalyScore(forecast.anomaly_score));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_obs() -> SignalObservation {
        SignalObservation {
            region: "REG-01".to_string(),
            step: 10,
            source: SignalSource::WfpFoodPrice,
            value: 142.5,
            confidence: 0.85,
        }
    }

    #[test]
    fn signal_source_roundtrip_and_polarity() {
        for (idx, src) in SignalSource::ALL.iter().enumerate() {
            assert_eq!(src.index(), idx);
            assert_eq!(SignalSource::parse(src.as_str()).unwrap(), *src);
        }
        assert_eq!(
            SignalSource::parse("chirps_rainfall").unwrap(),
            SignalSource::ChirpsRainfall
        );
        assert_eq!(SignalSource::ChirpsRainfall.stress_polarity(), -1.0);
        assert_eq!(SignalSource::NdviVegetation.stress_polarity(), -1.0);
        assert_eq!(SignalSource::AcledConflict.stress_polarity(), 1.0);
        assert!(matches!(
            SignalSource::parse("unknown_source"),
            Err(DomainError::InvalidSignalSource(_))
        ));
    }

    #[test]
    fn ipc_phase_bounds() {
        for v in 1u8..=5u8 {
            let phase = IpcPhase::try_from_u8(v).unwrap();
            assert_eq!(phase.as_u8(), v);
            assert_eq!(phase.index(), (v - 1) as usize);
        }
        assert_eq!(
            IpcPhase::try_from_u8(0),
            Err(DomainError::InvalidIpcPhase(0))
        );
        assert_eq!(
            IpcPhase::try_from_u8(6),
            Err(DomainError::InvalidIpcPhase(6))
        );
    }

    #[test]
    fn observation_validation_rejects_bad_inputs() {
        assert!(validate_observation(&sample_obs()).is_ok());

        let mut empty_reg = sample_obs();
        empty_reg.region = "   ".to_string();
        assert_eq!(
            validate_observation(&empty_reg),
            Err(DomainError::EmptyRegion)
        );

        let mut nan_val = sample_obs();
        nan_val.value = f64::NAN;
        assert!(matches!(
            validate_observation(&nan_val),
            Err(DomainError::NonFiniteValue { field: "value", .. })
        ));

        let mut inf_val = sample_obs();
        inf_val.value = f64::INFINITY;
        assert!(matches!(
            validate_observation(&inf_val),
            Err(DomainError::NonFiniteValue { field: "value", .. })
        ));

        let mut bad_conf = sample_obs();
        bad_conf.confidence = 1.01;
        assert_eq!(
            validate_observation(&bad_conf),
            Err(DomainError::ConfidenceOutOfRange(1.01))
        );

        bad_conf.confidence = -0.01;
        assert_eq!(
            validate_observation(&bad_conf),
            Err(DomainError::ConfidenceOutOfRange(-0.01))
        );

        let mut bad_ipc = sample_obs();
        bad_ipc.source = SignalSource::IpcPhase;
        bad_ipc.value = 2.4;
        assert_eq!(
            validate_observation(&bad_ipc),
            Err(DomainError::InvalidIpcPhaseValue(2.4))
        );
        bad_ipc.value = 2.0 + 1e-10;
        assert!(matches!(
            validate_observation(&bad_ipc),
            Err(DomainError::InvalidIpcPhaseValue(_))
        ));

        assert_eq!(
            validate_observations(&[]),
            Err(DomainError::EmptyInput("observations"))
        );
    }

    #[test]
    fn simplex_and_forecast_validation() {
        let ok = [0.1, 0.2, 0.4, 0.2, 0.1];
        assert!(validate_simplex(&ok).is_ok());

        let norm = normalize_simplex([1.0, 2.0, 3.0, 2.0, 2.0]).unwrap();
        assert!(validate_simplex(&norm).is_ok());
        assert!((norm[2] - 0.3).abs() < 1e-12);

        let mut bad_sum = ok;
        bad_sum[0] += 1e-4;
        assert!(matches!(
            validate_simplex(&bad_sum),
            Err(DomainError::ProbabilitySimplexViolation { .. })
        ));

        let mut over_one = [1.0000005, 0.0, 0.0, 0.0, 0.0];
        assert!(matches!(
            validate_simplex(&over_one),
            Err(DomainError::InvalidProbabilityEntry { index: 0, .. })
        ));
        over_one[0] = 1.0;
        assert!(validate_simplex(&over_one).is_ok());

        let max_norm = normalize_simplex([f64::MAX; 5]).unwrap();
        for p in max_norm {
            assert!((p - 0.2).abs() < 1e-12);
        }

        let mut neg = ok;
        neg[1] = -0.01;
        neg[2] += 0.01;
        assert!(matches!(
            validate_simplex(&neg),
            Err(DomainError::InvalidProbabilityEntry { index: 1, .. })
        ));

        let forecast = Forecast {
            region: "REG-01".to_string(),
            horizon_steps: 2,
            ipc_probs: ok,
            anomaly_score: 0.6,
            alert_level: AlertLevel::Watch,
        };
        assert!(validate_forecast(&forecast).is_ok());

        let mut bad_horizon = forecast.clone();
        bad_horizon.horizon_steps = 0;
        assert_eq!(
            validate_forecast(&bad_horizon),
            Err(DomainError::InvalidHorizon(0))
        );

        let mut bad_anom = forecast;
        bad_anom.anomaly_score = 1.5;
        assert_eq!(
            validate_forecast(&bad_anom),
            Err(DomainError::InvalidAnomalyScore(1.5))
        );
    }
}
