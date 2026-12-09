//! Collision Lab: nucleo independente de simulacao 2D.

pub mod benchmark;
pub mod collision;
pub mod core;
pub mod metrics;
pub mod scenarios;

pub use benchmark::{
    BenchmarkCaseResult, BenchmarkConfig, BenchmarkError, BenchmarkQuality, BenchmarkReport,
    TimingSummary, run_benchmark,
};
pub use collision::{
    BruteForceDetector, CollisionDetector, CollisionPair, CollisionSolver, DetectionError,
    HardBodySolver, ImpulseSolver, JacobiPositionalCorrectionSolver, PbdSolver,
    PositionalCorrectionSolver, RelaxedPbdSolver, SolverConfigError, SolverError, SolverStats,
    SpatialHashDetector, SpatialHashStats,
};
pub use core::{
    Agent, AgentError, GenerationError, Timestep, TimestepError, UniformWorldConfig, World,
    WorldBounds, WorldStepError,
};
pub use metrics::{
    MetricsError, QualityMetrics, evaluate_quality, evaluate_quality_transition,
    evaluate_quality_with_tolerance,
};
pub use scenarios::{ScenarioConfig, ScenarioError, ScenarioKind};
