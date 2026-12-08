mod brute_force;
mod detector;
mod pair;
mod spatial_hash;
mod solver;

pub use brute_force::BruteForceDetector;
pub use detector::{CollisionDetector, DetectionError};
pub use pair::CollisionPair;
pub use spatial_hash::SpatialHashDetector;
pub use solver::{
    CollisionSolver, PbdSolver, PositionalCorrectionSolver, SolverConfigError, SolverError,
    SolverStats,
};
