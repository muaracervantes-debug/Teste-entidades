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
    let dx = lhs.position.x - rhs.position.x;
    let dy = lhs.position.y - rhs.position.y;
    let radii = lhs.radius + rhs.radius;
    dx * dx + dy * dy < radii * radii
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Agent;
    use glam::Vec2;

    fn world_with_pair(a: Vec2, radius_a: f32, b: Vec2, radius_b: f32) -> World {
        World::new(vec![
            Agent::new(a, radius_a, 1.0),
            Agent::new(b, radius_b, 1.0),
        ])
    }

    #[test]
    fn overlap_uses_f32_arithmetic_and_excludes_exact_tangency() {
        let tangent = world_with_pair(Vec2::new(0.0, 0.0), 1.0, Vec2::new(2.0, 0.0), 1.0);
        assert!(!overlaps(&tangent, 0, 1));

        let penetrating = world_with_pair(Vec2::new(0.0, 0.0), 1.0, Vec2::new(1.999, 0.0), 1.0);
        assert!(overlaps(&penetrating, 0, 1));

        let separated = world_with_pair(Vec2::new(0.0, 0.0), 1.0, Vec2::new(2.001, 0.0), 1.0);
        assert!(!overlaps(&separated, 0, 1));
    }

    #[test]
    fn overlap_handles_varied_scales_and_negative_coordinates() {
        let cases = [
            (
                Vec2::new(-1000.0, -1000.0),
                2.0,
                Vec2::new(-1001.0, -1000.0),
                0.5,
                true,
            ),
            (Vec2::new(0.0, 0.0), 0.0, Vec2::new(0.0, 0.0), 0.0, false),
            (
                Vec2::new(1.0e-4, -1.0e-4),
                1.0e-4,
                Vec2::new(2.0e-4, -1.0e-4),
                1.0e-4,
                true,
            ),
            (
                Vec2::new(1.0e6, 1.0e6),
                4.0,
                Vec2::new(1.0e6 + 7.0, 1.0e6),
                4.0,
                true,
            ),
        ];

        for (a, ra, b, rb, expected) in cases {
            let world = world_with_pair(a, ra, b, rb);
            assert_eq!(
                overlaps(&world, 0, 1),
                expected,
                "case: {a:?}, {ra}, {b:?}, {rb}"
            );
        }
    }
}
