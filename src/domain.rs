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
    NonFiniteValue { field: &'static str, value: f64 },
    ConfidenceOutOfRange(f64),
    InvalidIpcPhase(u8),
    InvalidSignalSource(String),
    InvalidProbabilityEntry { index: usize, value: f64 },
    ProbabilitySimplexViolation { sum: f64 },
    InvalidHorizon(u32),
    InvalidAnomalyScore(f64),
    InvalidParameter { name: &'static str, reason: &'static str },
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
            DomainError::InvalidSignalSource(s) => write!(f, "unknown signal source: {s}"),
            DomainError::InvalidProbabilityEntry { index, value } => {
                write!(f, "probability entry [{index}] must be finite and >= 0.0, got {value}")
            }
            DomainError::ProbabilitySimplexViolation { sum } => {
                write!(f, "IPC probability sum {sum} violates simplex tolerance {SIMPLEX_TOL}")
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
