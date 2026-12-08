//! Collision Lab: nucleo independente de simulacao 2D.

pub mod core;
pub mod collision;

pub use core::{
    Agent, AgentError, GenerationError, Timestep, TimestepError, UniformWorldConfig, World,
    WorldBounds,
};
pub use collision::{
    BruteForceDetector, CollisionDetector, CollisionPair, DetectionError, SpatialHashDetector,
    CollisionSolver, PbdSolver, PositionalCorrectionSolver, SolverConfigError, SolverError,
    SolverStats,
};
