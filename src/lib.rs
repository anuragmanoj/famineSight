pub mod anomaly;
pub mod domain;
pub mod fusion;
pub mod rng;

pub use anomaly::{avg_path_length, IsolationForest, IsolationForestConfig};
pub use domain::{
    normalize_simplex, validate_forecast, validate_observation, validate_observations,
    validate_region, validate_simplex, AlertLevel, DomainError, Forecast, FusedState, IpcPhase,
    RegionId, SignalObservation, SignalSource, TimeStep, SIMPLEX_TOL, SOURCE_COUNT,
};
pub use fusion::{fuse_all, fuse_region, median_and_mad, robust_z_scores, FusionConfig, MAD_SCALE};
pub use rng::SplitMix64;
