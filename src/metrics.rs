use std::fmt;

use crate::collision::{CollisionDetector, CollisionPair, DetectionError};
use crate::core::World;

/// Medidas de qualidade calculadas fora da janela cronometrada do solver.
///
/// `collision_pairs` conta os pares no estado avaliado por esta funcao.
/// Para comparar antes/depois, use `evaluate_quality_transition`.
/// `unresolved_pairs` conta pares cuja penetracao excede a tolerancia.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QualityMetrics {
    /// Pares sobrepostos no estado inicial (na comparacao de transicao).
    pub collision_pairs: usize,
    /// Pares sobrepostos no estado final avaliado.
    pub remaining_overlaps: usize,
    /// Pares presentes inicialmente que deixaram de se sobrepor.
    pub resolved_initial_pairs: usize,
    /// Pares presentes inicialmente que continuam sobrepostos.
    pub persistent_initial_pairs: usize,
    /// Pares que nao existiam inicialmente e surgiram durante a resolucao.
    pub newly_created_pairs: usize,
    /// Quantidade de agentes distintos que participam de ao menos uma sobreposicao.
    pub overlapping_agents: usize,
    pub unresolved_pairs: usize,
    pub mean_penetration: f64,
    pub max_penetration: f64,
}

/// Falhas ao avaliar a qualidade do estado.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricsError {
    Detection(DetectionError),
    InvalidPairIndex,
    InvalidTolerance,
    NonFiniteGeometry,
}

impl fmt::Display for MetricsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Detection(error) => write!(f, "quality evaluation detection failed: {error}"),
            Self::InvalidPairIndex => write!(f, "detector returned an invalid pair index"),
            Self::InvalidTolerance => {
                write!(f, "penetration tolerance must be finite and non-negative")
            }
            Self::NonFiniteGeometry => write!(
                f,
                "world contains non-finite collision geometry or metric overflow"
            ),
        }
    }
}

impl std::error::Error for MetricsError {}

impl From<DetectionError> for MetricsError {
    fn from(value: DetectionError) -> Self {
        Self::Detection(value)
    }
}

/// Avalia qualidade usando tolerancia zero: qualquer penetracao positiva e pendente.
///
/// Para benchmarks grandes, use SpatialHashDetector; valide-o contra brute force
/// em populacoes pequenas. O tempo desta funcao nao deve entrar no tempo do solver.
pub fn evaluate_quality(
    world: &World,
    detector: &dyn CollisionDetector,
) -> Result<QualityMetrics, MetricsError> {
    evaluate_quality_with_tolerance(world, detector, 0.0)
}

/// Compara o estado inicial com o estado final de uma resolucao.
///
/// `collision_pairs` representa a carga inicial de contatos; `remaining_overlaps`
/// e `unresolved_pairs` descrevem exclusivamente o estado final.
pub fn evaluate_quality_transition(
    initial_world: &World,
    final_world: &World,
    detector: &dyn CollisionDetector,
    tolerance: f64,
) -> Result<QualityMetrics, MetricsError> {
    let initial_pairs = detector.detect(initial_world)?;
    let final_pairs = detector.detect(final_world)?;
    let initial_set: std::collections::HashSet<_> = initial_pairs.iter().copied().collect();
    let final_set: std::collections::HashSet<_> = final_pairs.iter().copied().collect();

    let mut final_metrics = evaluate_quality_with_tolerance(final_world, detector, tolerance)?;
    final_metrics.collision_pairs = initial_set.len();
    final_metrics.persistent_initial_pairs = initial_set.intersection(&final_set).count();
    final_metrics.resolved_initial_pairs = initial_set.difference(&final_set).count();
    final_metrics.newly_created_pairs = final_set.difference(&initial_set).count();
    Ok(final_metrics)
}

/// Avalia contatos remanescentes. Um par e considerado nao resolvido quando sua
/// penetracao e estritamente maior que `tolerance`.
pub fn evaluate_quality_with_tolerance(
    world: &World,
    detector: &dyn CollisionDetector,
    tolerance: f64,
) -> Result<QualityMetrics, MetricsError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(MetricsError::InvalidTolerance);
    }
    for agent in world.agents() {
        if !agent.position.is_finite() || !agent.radius.is_finite() || agent.radius < 0.0 {
            return Err(MetricsError::NonFiniteGeometry);
        }
    }

    let pairs = detector.detect(world)?;
    let mut total = 0.0_f64;
    let mut maximum = 0.0_f64;
    let mut unresolved = 0;
    let mut overlapping_agents = std::collections::HashSet::new();

    for pair in &pairs {
        let penetration = pair_penetration(world, *pair)?;
        if penetration > 0.0 {
            overlapping_agents.insert(pair.a);
            overlapping_agents.insert(pair.b);
        }
        total += penetration;
        if !total.is_finite() {
            return Err(MetricsError::NonFiniteGeometry);
        }
        maximum = maximum.max(penetration);
        if penetration > tolerance {
            unresolved += 1;
        }
    }

    let count = pairs.len();
    Ok(QualityMetrics {
        collision_pairs: count,
        remaining_overlaps: count,
        resolved_initial_pairs: 0,
        persistent_initial_pairs: 0,
        newly_created_pairs: 0,
        overlapping_agents: overlapping_agents.len(),
        unresolved_pairs: unresolved,
        mean_penetration: if count == 0 {
            0.0
        } else {
            total / count as f64
        },
        max_penetration: maximum,
    })
}

fn pair_penetration(world: &World, pair: CollisionPair) -> Result<f64, MetricsError> {
    if pair.a >= pair.b {
        return Err(MetricsError::InvalidPairIndex);
    }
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
        assert_eq!(metrics.remaining_overlaps, 1);
        assert_eq!(metrics.overlapping_agents, 2);
        assert_eq!(metrics.unresolved_pairs, 1);
        assert!((metrics.mean_penetration - 2.0).abs() < 1e-9);
        assert!((metrics.max_penetration - 2.0).abs() < 1e-9);
    }

    #[test]
    fn transition_metrics_distinguish_initial_and_remaining_overlaps() {
        let initial = World::new(vec![
            Agent::new(Vec2::ZERO, 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(20.0, 0.0), 1.0, 1.0),
        ]);
        let mut final_world = initial.snapshot();
        final_world.agents_mut()[1].position.x = 4.0;
        let metrics =
            evaluate_quality_transition(&initial, &final_world, &BruteForceDetector, 0.001)
                .unwrap();
        assert_eq!(metrics.collision_pairs, 1);
        assert_eq!(metrics.remaining_overlaps, 0);
        assert_eq!(metrics.resolved_initial_pairs, 1);
        assert_eq!(metrics.persistent_initial_pairs, 0);
        assert_eq!(metrics.newly_created_pairs, 0);
        assert_eq!(metrics.unresolved_pairs, 0);
    }

    #[test]
    fn transition_metrics_separate_resolved_persistent_and_new_pairs() {
        let initial = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(3.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(20.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(23.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(40.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(60.0, 0.0), 2.0, 1.0),
        ]);
        let final_world = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(5.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(20.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(23.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(30.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(32.0, 0.0), 2.0, 1.0),
        ]);
        let metrics =
            evaluate_quality_transition(&initial, &final_world, &BruteForceDetector, 0.001)
                .unwrap();

        assert_eq!(metrics.collision_pairs, 2);
        assert_eq!(metrics.remaining_overlaps, 2);
        assert_eq!(metrics.resolved_initial_pairs, 1);
        assert_eq!(metrics.persistent_initial_pairs, 1);
        assert_eq!(metrics.newly_created_pairs, 1);
        assert_eq!(
            metrics.resolved_initial_pairs + metrics.persistent_initial_pairs,
            metrics.collision_pairs
        );
        assert_eq!(
            metrics.persistent_initial_pairs + metrics.newly_created_pairs,
            metrics.remaining_overlaps
        );
    }

    #[test]
    fn unresolved_pairs_respect_penetration_tolerance() {
        let world = World::new(vec![
            Agent::new(Vec2::ZERO, 1.0, 1.0),
            Agent::new(Vec2::new(1.5, 0.0), 1.0, 1.0),
            Agent::new(Vec2::new(3.4, 0.0), 1.0, 1.0),
        ]);
        let metrics = evaluate_quality_with_tolerance(&world, &BruteForceDetector, 0.2).unwrap();
        assert_eq!(metrics.collision_pairs, 2);
        assert_eq!(metrics.remaining_overlaps, 2);
        assert_eq!(metrics.overlapping_agents, 3);
        assert_eq!(metrics.unresolved_pairs, 1);
        assert!((metrics.mean_penetration - 0.3).abs() < 1e-6);
        assert!((metrics.max_penetration - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rejects_invalid_tolerance() {
        assert_eq!(
            evaluate_quality_with_tolerance(&World::default(), &BruteForceDetector, f64::NAN),
            Err(MetricsError::InvalidTolerance)
        );
        assert_eq!(
            evaluate_quality_with_tolerance(&World::default(), &BruteForceDetector, -0.1),
            Err(MetricsError::InvalidTolerance)
        );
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
