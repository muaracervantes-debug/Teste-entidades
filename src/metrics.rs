use std::fmt;

use crate::collision::{CollisionDetector, CollisionPair, DetectionError};
use crate::core::World;

/// Medidas de qualidade calculadas fora da janela cronometrada do solver.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QualityMetrics {
    pub collision_pairs: usize,
    pub unresolved_pairs: usize,
    pub mean_penetration: f64,
    pub max_penetration: f64,
}

/// Falhas ao avaliar a qualidade do estado.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricsError {
    Detection(DetectionError),
    InvalidPairIndex,
    NonFiniteGeometry,
}

impl fmt::Display for MetricsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Detection(error) => write!(f, "quality evaluation detection failed: {error}"),
            Self::InvalidPairIndex => write!(f, "detector returned an out-of-range pair index"),
            Self::NonFiniteGeometry => write!(f, "world contains non-finite collision geometry"),
        }
    }
}

impl std::error::Error for MetricsError {}

impl From<DetectionError> for MetricsError {
    fn from(value: DetectionError) -> Self {
        Self::Detection(value)
    }
}

/// Avalia contatos remanescentes com um detector independente do solver.
/// Para benchmarks grandes, use SpatialHashDetector; valide-o contra brute force
/// em populacoes pequenas. O tempo desta funcao nao deve entrar no tempo do solver.
pub fn evaluate_quality(
    world: &World,
    detector: &dyn CollisionDetector,
) -> Result<QualityMetrics, MetricsError> {
    for agent in world.agents() {
        if !agent.position.is_finite() || !agent.radius.is_finite() || agent.radius < 0.0 {
            return Err(MetricsError::NonFiniteGeometry);
        }
    }
    let pairs = detector.detect(world)?;
    let mut total = 0.0_f64;
    let mut maximum = 0.0_f64;
    for pair in &pairs {
        let penetration = pair_penetration(world, *pair)?;
        total += penetration;
        maximum = maximum.max(penetration);
    }
    let count = pairs.len();
    Ok(QualityMetrics {
        collision_pairs: count,
        unresolved_pairs: count,
        mean_penetration: if count == 0 {
            0.0
        } else {
            total / count as f64
        },
        max_penetration: maximum,
    })
}

fn pair_penetration(world: &World, pair: CollisionPair) -> Result<f64, MetricsError> {
    let agents = world.agents();
    let (Some(a), Some(b)) = (agents.get(pair.a), agents.get(pair.b)) else {
        return Err(MetricsError::InvalidPairIndex);
    };
    let dx = f64::from(a.position.x) - f64::from(b.position.x);
    let dy = f64::from(a.position.y) - f64::from(b.position.y);
    let distance = (dx * dx + dy * dy).sqrt();
    let penetration = f64::from(a.radius) + f64::from(b.radius) - distance;
    if !penetration.is_finite() {
        return Err(MetricsError::NonFiniteGeometry);
    }
    Ok(penetration.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::{BruteForceDetector, SpatialHashDetector};
    use crate::core::Agent;
    use glam::Vec2;

    #[test]
    fn reports_pair_count_and_penetration_statistics() {
        let world = World::new(vec![
            Agent::new(Vec2::ZERO, 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(20.0, 0.0), 1.0, 1.0),
        ]);
        let metrics = evaluate_quality(&world, &BruteForceDetector).unwrap();
        assert_eq!(metrics.collision_pairs, 1);
        assert_eq!(metrics.unresolved_pairs, 1);
        assert!((metrics.mean_penetration - 2.0).abs() < 1e-9);
        assert!((metrics.max_penetration - 2.0).abs() < 1e-9);
    }

    #[test]
    fn empty_world_has_zero_metrics() {
        let metrics = evaluate_quality(&World::default(), &BruteForceDetector).unwrap();
        assert_eq!(metrics, QualityMetrics::default());
    }

    #[test]
    fn spatial_hash_quality_matches_brute_force() {
        let world = World::new(vec![
            Agent::new(Vec2::ZERO, 2.0, 1.0),
            Agent::new(Vec2::new(1.0, 0.0), 2.0, 1.0),
        ]);
        let exact = evaluate_quality(&world, &BruteForceDetector).unwrap();
        let hashed = evaluate_quality(&world, &SpatialHashDetector::new(3.0).unwrap()).unwrap();
        assert_eq!(hashed, exact);
    }
}
