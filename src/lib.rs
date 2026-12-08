//! Collision Lab: nucleo independente de simulacao 2D.

pub mod collision;
pub mod core;
pub mod metrics;
pub mod scenarios;

pub use collision::{
    BruteForceDetector, CollisionDetector, CollisionPair, CollisionSolver, DetectionError,
    PbdSolver, PositionalCorrectionSolver, SolverConfigError, SolverError, SolverStats,
    SpatialHashDetector,
};
pub use core::{
    Agent, AgentError, GenerationError, Timestep, TimestepError, UniformWorldConfig, World,
    WorldBounds,
};
pub use metrics::{
    evaluate_quality, evaluate_quality_with_tolerance, MetricsError, QualityMetrics,
};
pub use scenarios::{ScenarioConfig, ScenarioError, ScenarioKind};
