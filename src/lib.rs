pub mod anomaly;
pub mod domain;
pub mod engine;
pub mod forecast;
pub mod fusion;
pub mod json;
pub mod policy;
pub mod rng;

pub use anomaly::{avg_path_length, IsolationForest, IsolationForestConfig};
pub use domain::{
    normalize_simplex, validate_forecast, validate_observation, validate_observations,
    validate_region, validate_simplex, AlertLevel, DomainError, Forecast, FusedState, IpcPhase,
    RegionId, SignalObservation, SignalSource, TimeStep, SIMPLEX_TOL, SOURCE_COUNT,
};
pub use engine::{
    fuse_regions_parallel, resolve_threads, run_pipeline, EngineConfig, PipelineOutput,
    MAX_WORKER_THREADS,
};
pub use forecast::{
    build_lagged_features, softmax_stable, stress_to_ipc_phase, ForecastConfig, SoftmaxForecaster,
    MAX_LAG_WINDOW,
};
pub use fusion::{fuse_all, fuse_region, median_and_mad, robust_z_scores, FusionConfig, MAD_SCALE};
pub use json::{JsonValue, MAX_JSON_DEPTH};
pub use policy::{AdvisoryPolicy, PolicyDecision};
pub use rng::SplitMix64;
