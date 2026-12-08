use std::fmt;

use crate::core::World;

use super::{CollisionDetector, CollisionPair, DetectionError};

/// Estatisticas locais do solver; nao incluem o custo de avaliar qualidade.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SolverStats {
    pub iterations_executed: usize,
    pub contacts_processed: usize,
    pub corrections_applied: usize,
}

/// Erro de configuracao de um solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverConfigError {
    ZeroIterations,
}

impl fmt::Display for SolverConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroIterations => write!(f, "PBD iteration count must be greater than zero"),
        }
    }
}

impl std::error::Error for SolverConfigError {}

/// Falha durante a deteccao ou durante uma correcao numericamente invalida.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverError {
    Detection(DetectionError),
    NonFiniteCorrection,
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Detection(error) => write!(f, "collision detection failed: {error}"),
            Self::NonFiniteCorrection => {
                write!(f, "collision correction produced a non-finite position")
            }
        }
    }
}

impl std::error::Error for SolverError {}

impl From<DetectionError> for SolverError {
    fn from(value: DetectionError) -> Self {
        Self::Detection(value)
    }
}

/// Solver posicional independente da implementacao concreta do detector.
pub trait CollisionSolver {
    fn solve(
        &self,
        world: &mut World,
        detector: &dyn CollisionDetector,
    ) -> Result<SolverStats, SolverError>;
}

/// Aplica a correcao posicional uma vez sobre a lista de contatos detectada no inicio.
/// Os pares sao processados em ordem deterministica; a penetracao e recalculada
/// antes de cada correcao para refletir as alteracoes feitas por contatos anteriores.
#[derive(Debug, Default, Clone, Copy)]
pub struct PositionalCorrectionSolver;

impl CollisionSolver for PositionalCorrectionSolver {
    fn solve(
        &self,
        world: &mut World,
        detector: &dyn CollisionDetector,
    ) -> Result<SolverStats, SolverError> {
        let contacts = detector.detect(world)?;
        let mut stats = SolverStats {
            iterations_executed: 1,
            ..SolverStats::default()
        };
        stats.contacts_processed = contacts.len();
        for pair in contacts {
            if correct_pair(world, pair)? {
                stats.corrections_applied += 1;
            }
        }
        Ok(stats)
    }
}

/// Position Based Dynamics com quantidade configuravel de iteracoes.
/// A deteccao e refeita a cada iteracao para incluir contatos criados ou removidos
/// pelas correcoes anteriores.
#[derive(Debug, Clone, Copy)]
pub struct PbdSolver {
    iterations: usize,
}

impl PbdSolver {
    pub fn new(iterations: usize) -> Result<Self, SolverConfigError> {
        if iterations == 0 {
            return Err(SolverConfigError::ZeroIterations);
        }
        Ok(Self { iterations })
    }

    pub fn iterations(&self) -> usize {
        self.iterations
    }
}

impl CollisionSolver for PbdSolver {
    fn solve(
        &self,
        world: &mut World,
        detector: &dyn CollisionDetector,
    ) -> Result<SolverStats, SolverError> {
        let mut stats = SolverStats::default();
        for _ in 0..self.iterations {
            let contacts = detector.detect(world)?;
            stats.iterations_executed += 1;
            stats.contacts_processed += contacts.len();
            let no_contacts = contacts.is_empty();
            let mut corrections = 0;
            for pair in contacts {
                if correct_pair(world, pair)? {
                    corrections += 1;
                }
            }
            stats.corrections_applied += corrections;
            if no_contacts {
                break;
            }
        }
        Ok(stats)
    }
}

/// Resolve um par com distribuicao ponderada pela massa inversa.
/// Retorna false quando ambos os agentes sao estaticos ou nao ha penetracao.
fn correct_pair(world: &mut World, pair: CollisionPair) -> Result<bool, SolverError> {
    let agents = world.agents_mut();
    let (left, right) = agents.split_at_mut(pair.b);
    let a = &mut left[pair.a];
    let b = &mut right[0];

    let inverse_a = f64::from(a.inverse_mass);
    let inverse_b = f64::from(b.inverse_mass);
    let total_inverse_mass = inverse_a + inverse_b;
    if total_inverse_mass <= 0.0 {
        return Ok(false);
    }

    let dx = f64::from(b.position.x) - f64::from(a.position.x);
    let dy = f64::from(b.position.y) - f64::from(a.position.y);
    let distance_squared = dx * dx + dy * dy;
    let radius_sum = f64::from(a.radius) + f64::from(b.radius);
    if distance_squared >= radius_sum * radius_sum {
        return Ok(false);
    }

    let distance = distance_squared.sqrt();
    let (normal_x, normal_y) = if distance > 0.0 {
        (dx / distance, dy / distance)
    } else {
        // Direcao fixa e reproduzivel para centros coincidentes.
        (1.0, 0.0)
    };
    let penetration = radius_sum - distance;
    let magnitude = penetration / total_inverse_mass;
    let correction_x = normal_x * magnitude;
    let correction_y = normal_y * magnitude;

    let next_a = glam::Vec2::new(
        (f64::from(a.position.x) - correction_x * inverse_a) as f32,
        (f64::from(a.position.y) - correction_y * inverse_a) as f32,
    );
    let next_b = glam::Vec2::new(
        (f64::from(b.position.x) + correction_x * inverse_b) as f32,
        (f64::from(b.position.y) + correction_y * inverse_b) as f32,
    );
    if !next_a.is_finite() || !next_b.is_finite() {
        return Err(SolverError::NonFiniteCorrection);
    }

    a.position = next_a;
    b.position = next_b;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use glam::Vec2;

    use crate::collision::BruteForceDetector;
    use crate::core::{Agent, World};

    use super::*;

    fn pair_world() -> World {
        World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
        ])
    }

    #[test]
    fn positional_solver_separates_overlapping_pair() {
        let mut world = pair_world();
        let stats = PositionalCorrectionSolver
            .solve(&mut world, &BruteForceDetector)
            .unwrap();

        assert_eq!(stats.contacts_processed, 1);
        assert_eq!(stats.corrections_applied, 1);
        assert!((world.agents()[1].position.x - world.agents()[0].position.x - 4.0).abs() < 1e-5);
    }

    #[test]
    fn pbd_re_detects_contacts_and_reduces_penetration_over_iterations() {
        let mut world = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(4.0, 0.0), 2.0, 1.0),
        ]);
        let solver = PbdSolver::new(4).unwrap();
        let stats = solver.solve(&mut world, &BruteForceDetector).unwrap();

        assert_eq!(stats.iterations_executed, 4);
        assert_eq!(stats.contacts_processed, 5);
        assert_eq!(stats.corrections_applied, 5);

        let remaining_contacts = BruteForceDetector.detect(&world).unwrap();
        assert_eq!(remaining_contacts.len(), 1);
        let a = &world.agents()[remaining_contacts[0].a];
        let b = &world.agents()[remaining_contacts[0].b];
        let distance = a.position.distance(b.position);
        let penetration = a.radius + b.radius - distance;
        assert!(
            penetration < 2.0,
            "PBD should reduce the initial penetration: {penetration}"
        );
    }

    #[test]
    fn static_agent_does_not_move_and_dynamic_agent_takes_full_correction() {
        let mut world = World::new(vec![
            Agent::new(Vec2::ZERO, 2.0, 0.0),
            Agent::new(Vec2::new(1.0, 0.0), 2.0, 1.0),
        ]);
        PositionalCorrectionSolver
            .solve(&mut world, &BruteForceDetector)
            .unwrap();
        assert_eq!(world.agents()[0].position, Vec2::ZERO);
        assert!((world.agents()[1].position.x - 4.0).abs() < 1e-5);
    }

    #[test]
    fn coincident_centers_are_separated_deterministically() {
        let mut world = World::new(vec![
            Agent::new(Vec2::ZERO, 1.0, 1.0),
            Agent::new(Vec2::ZERO, 1.0, 1.0),
        ]);
        PositionalCorrectionSolver
            .solve(&mut world, &BruteForceDetector)
            .unwrap();
        assert_eq!(world.agents()[0].position, Vec2::new(-1.0, 0.0));
        assert_eq!(world.agents()[1].position, Vec2::new(1.0, 0.0));
    }

    #[test]
    fn pbd_rejects_zero_iterations() {
        assert_eq!(
            PbdSolver::new(0).unwrap_err(),
            SolverConfigError::ZeroIterations
        );
    }
}
