use std::fmt;

use crate::core::World;

use super::CollisionPair;

/// Falhas de configuracao ou de conversao de coordenadas da estrutura espacial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectionError {
    InvalidCellSize,
    CellCoordinateOutOfRange,
    CellRangeOverflow,
}

impl fmt::Display for DetectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCellSize => {
                write!(f, "spatial-hash cell size must be finite and positive")
            }
            Self::CellCoordinateOutOfRange => {
                write!(f, "agent bounds exceed supported spatial-hash coordinates")
            }
            Self::CellRangeOverflow => write!(f, "spatial-hash cell range overflow"),
        }
    }
}

impl std::error::Error for DetectionError {}

/// Interface comum: retorna somente pares com penetração estritamente positiva.
/// Tangencia exata nao e considerada colisao.
pub trait CollisionDetector {
    fn detect(&self, world: &World) -> Result<Vec<CollisionPair>, DetectionError>;
}

pub(crate) fn overlaps(world: &World, a: usize, b: usize) -> bool {
    let agents = world.agents();
    let lhs = &agents[a];
    let rhs = &agents[b];
    let dx = f64::from(lhs.position.x) - f64::from(rhs.position.x);
    let dy = f64::from(lhs.position.y) - f64::from(rhs.position.y);
    let radii = f64::from(lhs.radius) + f64::from(rhs.radius);
    dx * dx + dy * dy < radii * radii
}
