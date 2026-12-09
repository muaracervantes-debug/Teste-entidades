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
    InvalidRelaxation,
    InvalidRestitution,
    InvalidFriction,
}

impl fmt::Display for SolverConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroIterations => write!(f, "PBD iteration count must be greater than zero"),
            Self::InvalidRelaxation => write!(f, "relaxation must be finite and in (0, 1]"),
            Self::InvalidRestitution => {
                write!(f, "restitution must be finite and between zero and one")
            }
            Self::InvalidFriction => write!(f, "friction must be finite and non-negative"),
        }
    }
}

impl std::error::Error for SolverConfigError {}

/// Falha durante a deteccao ou durante uma correcao numericamente invalida.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverError {
    Detection(DetectionError),
    NonFiniteCorrection,
    NonFiniteImpulse,
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Detection(error) => write!(f, "collision detection failed: {error}"),
            Self::NonFiniteCorrection => {
                write!(f, "collision correction produced a non-finite position")
            }
            Self::NonFiniteImpulse => {
                write!(f, "collision impulse produced a non-finite velocity")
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

/// Jacobi-style positional correction. Each iteration computes every contact
/// correction from one shared position snapshot, then applies accumulated
/// displacements simultaneously.
#[derive(Debug, Clone, Copy)]
pub struct JacobiPositionalCorrectionSolver {
    iterations: usize,
}

impl JacobiPositionalCorrectionSolver {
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

impl CollisionSolver for JacobiPositionalCorrectionSolver {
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
            if contacts.is_empty() {
                break;
            }
            let snapshot: Vec<_> = world
                .agents()
                .iter()
                .map(|a| (a.position, a.radius, f64::from(a.inverse_mass)))
                .collect();
            let mut accumulated = vec![[0.0_f64; 2]; snapshot.len()];
            let mut fallback = vec![[0.0_f64; 2]; snapshot.len()];
            let mut fallback_magnitude = vec![0.0_f64; snapshot.len()];
            let mut corrections = 0;
            for pair in contacts {
                let (pa, ra, ia) = snapshot[pair.a];
                let (pb, rb, ib) = snapshot[pair.b];
                let inv_sum = ia + ib;
                if inv_sum <= 0.0 {
                    continue;
                }
                let dx = f64::from(pb.x) - f64::from(pa.x);
                let dy = f64::from(pb.y) - f64::from(pa.y);
                let radius_sum = f64::from(ra) + f64::from(rb);
                let d2 = dx * dx + dy * dy;
                if d2 >= radius_sum * radius_sum {
                    continue;
                }
                let distance = d2.sqrt();
                let (nx, ny) = if distance > 0.0 {
                    (dx / distance, dy / distance)
                } else {
                    (1.0, 0.0)
                };
                let magnitude = (radius_sum - distance) / inv_sum;
                let cx = nx * magnitude;
                let cy = ny * magnitude;
                corrections += 1;
                let correction_a = [-cx * ia, -cy * ia];
                let correction_b = [cx * ib, cy * ib];
                accumulated[pair.a][0] += correction_a[0];
                accumulated[pair.a][1] += correction_a[1];
                accumulated[pair.b][0] += correction_b[0];
                accumulated[pair.b][1] += correction_b[1];
                select_largest_correction(
                    &mut fallback[pair.a],
                    &mut fallback_magnitude[pair.a],
                    correction_a,
                );
                select_largest_correction(
                    &mut fallback[pair.b],
                    &mut fallback_magnitude[pair.b],
                    correction_b,
                );
            }
            for (index, (agent, mut delta)) in
                world.agents_mut().iter_mut().zip(accumulated).enumerate()
            {
                // Em redes simetricas, correcoes opostas podem cancelar exatamente.
                // Nesse caso, aplica-se a maior correcao individual, com desempate
                // lexicografico, para quebrar o equilibrio sem depender da ordem do detector.
                if delta[0] == 0.0 && delta[1] == 0.0 {
                    delta = fallback[index];
                }
                if delta[0] == 0.0 && delta[1] == 0.0 {
                    continue;
                }
                let next = glam::Vec2::new(
                    (f64::from(agent.position.x) + delta[0]) as f32,
                    (f64::from(agent.position.y) + delta[1]) as f32,
                );
                if !next.is_finite() {
                    return Err(SolverError::NonFiniteCorrection);
                }
                agent.position = next;
            }
            stats.corrections_applied += corrections;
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

/// HardBody: resolve contatos em varias passagens, atualizando a deteccao a cada
/// iteracao para incluir pares criados pelas correcoes anteriores.
#[derive(Debug, Clone, Copy)]
pub struct HardBodySolver {
    iterations: usize,
}

impl HardBodySolver {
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

impl CollisionSolver for HardBodySolver {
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
            if contacts.is_empty() {
                break;
            }
            let mut corrections = 0;
            for pair in contacts {
                if correct_pair(world, pair)? {
                    corrections += 1;
                }
            }
            stats.corrections_applied += corrections;
            if corrections == 0 {
                break;
            }
        }
        Ok(stats)
    }
}

/// Position Based Dynamics com relaxamento configuravel.
/// O fator em (0, 1] limita cada deslocamento para favorecer convergencia suave.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxedPbdSolver {
    iterations: usize,
    relaxation: f32,
}

impl RelaxedPbdSolver {
    pub fn new(iterations: usize, relaxation: f32) -> Result<Self, SolverConfigError> {
        if iterations == 0 {
            return Err(SolverConfigError::ZeroIterations);
        }
        if !relaxation.is_finite() || !(0.0..=1.0).contains(&relaxation) || relaxation == 0.0 {
            return Err(SolverConfigError::InvalidRelaxation);
        }
        Ok(Self {
            iterations,
            relaxation,
        })
    }

    pub fn iterations(&self) -> usize {
        self.iterations
    }
    pub fn relaxation(&self) -> f32 {
        self.relaxation
    }
}

impl CollisionSolver for RelaxedPbdSolver {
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
            for pair in contacts {
                if correct_pair_with_relaxation(world, pair, f64::from(self.relaxation))? {
                    stats.corrections_applied += 1;
                }
            }
            if no_contacts {
                break;
            }
        }
        Ok(stats)
    }
}

/// Mantem a maior correcao individual por agente para desempatar cancelamentos
/// simetricos. Empates sao resolvidos por ordem lexicografica (x, y).
fn select_largest_correction(current: &mut [f64; 2], magnitude: &mut f64, candidate: [f64; 2]) {
    let candidate_magnitude = candidate[0] * candidate[0] + candidate[1] * candidate[1];
    let lexicographically_greater = candidate[0]
        .total_cmp(&current[0])
        .then_with(|| candidate[1].total_cmp(&current[1]))
        .is_gt();
    if candidate_magnitude > *magnitude
        || (candidate_magnitude == *magnitude && lexicographically_greater)
    {
        *current = candidate;
        *magnitude = candidate_magnitude;
    }
}

/// Resolve um par com distribuicao ponderada pela massa inversa.
/// Retorna false quando ambos os agentes sao estaticos ou nao ha penetracao.
fn correct_pair(world: &mut World, pair: CollisionPair) -> Result<bool, SolverError> {
    correct_pair_with_relaxation(world, pair, 1.0)
}

fn correct_pair_with_relaxation(
    world: &mut World,
    pair: CollisionPair,
    relaxation: f64,
) -> Result<bool, SolverError> {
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
    let magnitude = penetration * relaxation / total_inverse_mass;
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

/// Solver de velocidade baseado em impulsos normais e atrito de Coulomb.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpulseSolver {
    restitution: f32,
    friction: f32,
}

impl ImpulseSolver {
    /// Restituicao entre zero e um; atrito finito e nao negativo.
    pub fn new(restitution: f32, friction: f32) -> Result<Self, SolverConfigError> {
        if !restitution.is_finite() || !(0.0..=1.0).contains(&restitution) {
            return Err(SolverConfigError::InvalidRestitution);
        }
        if !friction.is_finite() || friction < 0.0 {
            return Err(SolverConfigError::InvalidFriction);
        }
        Ok(Self {
            restitution,
            friction,
        })
    }

    pub fn restitution(&self) -> f32 {
        self.restitution
    }
    pub fn friction(&self) -> f32 {
        self.friction
    }
}

impl CollisionSolver for ImpulseSolver {
    fn solve(
        &self,
        world: &mut World,
        detector: &dyn CollisionDetector,
    ) -> Result<SolverStats, SolverError> {
        let contacts = detector.detect(world)?;
        let mut stats = SolverStats {
            iterations_executed: 1,
            contacts_processed: contacts.len(),
            ..SolverStats::default()
        };
        for pair in contacts {
            if apply_contact_impulse(world, pair, self.restitution, self.friction)? {
                stats.corrections_applied += 1;
            }
        }
        Ok(stats)
    }
}

fn apply_contact_impulse(
    world: &mut World,
    pair: CollisionPair,
    restitution: f32,
    friction: f32,
) -> Result<bool, SolverError> {
    let agents = world.agents_mut();
    let (left, right) = agents.split_at_mut(pair.b);
    let a = &mut left[pair.a];
    let b = &mut right[0];
    let inv_a = f64::from(a.inverse_mass);
    let inv_b = f64::from(b.inverse_mass);
    let inv_sum = inv_a + inv_b;
    if inv_sum <= 0.0 {
        return Ok(false);
    }

    let dx = f64::from(b.position.x) - f64::from(a.position.x);
    let dy = f64::from(b.position.y) - f64::from(a.position.y);
    let distance = (dx * dx + dy * dy).sqrt();
    let (nx, ny) = if distance > 0.0 {
        (dx / distance, dy / distance)
    } else {
        (1.0, 0.0)
    };

    let avx = if inv_a == 0.0 {
        0.0
    } else {
        f64::from(a.velocity.x)
    };
    let avy = if inv_a == 0.0 {
        0.0
    } else {
        f64::from(a.velocity.y)
    };
    let bvx = if inv_b == 0.0 {
        0.0
    } else {
        f64::from(b.velocity.x)
    };
    let bvy = if inv_b == 0.0 {
        0.0
    } else {
        f64::from(b.velocity.y)
    };
    let rvx = bvx - avx;
    let rvy = bvy - avy;
    let normal_speed = rvx * nx + rvy * ny;
    if normal_speed >= 0.0 {
        return Ok(false);
    }

    let normal_impulse = -(1.0 + f64::from(restitution)) * normal_speed / inv_sum;
    let tangent_x = rvx - normal_speed * nx;
    let tangent_y = rvy - normal_speed * ny;
    let tangent_length = (tangent_x * tangent_x + tangent_y * tangent_y).sqrt();
    let (tx, ty, tangent_impulse) = if tangent_length > 1.0e-12 {
        let tx = tangent_x / tangent_length;
        let ty = tangent_y / tangent_length;
        let unconstrained = -(rvx * tx + rvy * ty) / inv_sum;
        let limit = f64::from(friction) * normal_impulse;
        (tx, ty, unconstrained.clamp(-limit, limit))
    } else {
        (0.0, 0.0, 0.0)
    };

    let impulse_x = normal_impulse * nx + tangent_impulse * tx;
    let impulse_y = normal_impulse * ny + tangent_impulse * ty;
    let next_a = glam::Vec2::new(
        (avx - impulse_x * inv_a) as f32,
        (avy - impulse_y * inv_a) as f32,
    );
    let next_b = glam::Vec2::new(
        (bvx + impulse_x * inv_b) as f32,
        (bvy + impulse_y * inv_b) as f32,
    );
    if !next_a.is_finite() || !next_b.is_finite() {
        return Err(SolverError::NonFiniteImpulse);
    }
    if inv_a > 0.0 {
        a.velocity = next_a;
    }
    if inv_b > 0.0 {
        b.velocity = next_b;
    }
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

    struct CountingDetector {
        calls: std::cell::Cell<usize>,
    }

    impl CountingDetector {
        fn new() -> Self {
            Self {
                calls: std::cell::Cell::new(0),
            }
        }
    }

    impl CollisionDetector for CountingDetector {
        fn detect(&self, world: &World) -> Result<Vec<CollisionPair>, DetectionError> {
            self.calls.set(self.calls.get() + 1);
            BruteForceDetector.detect(world)
        }
    }

    #[test]
    fn jacobi_breaks_symmetric_cancellation_for_interior_agent() {
        let mut agents = Vec::new();
        for row in 0..3 {
            for column in 0..3 {
                agents.push(Agent::new(
                    Vec2::new(column as f32 * 7.5, row as f32 * 7.5),
                    5.0,
                    1.0,
                ));
            }
        }
        let mut world = World::new(agents);
        let center_before = world.agents()[4].position;

        JacobiPositionalCorrectionSolver::new(1)
            .unwrap()
            .solve(&mut world, &BruteForceDetector)
            .unwrap();

        assert_ne!(
            world.agents()[4].position,
            center_before,
            "symmetric cancellation must not freeze an interior agent"
        );
    }

    #[test]
    fn relaxed_pbd_redetects_contacts_each_iteration() {
        let detector = CountingDetector::new();
        let mut world = World::new(vec![
            Agent::new(Vec2::ZERO, 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(4.0, 0.0), 2.0, 1.0),
        ]);
        let stats = RelaxedPbdSolver::new(4, 0.5)
            .unwrap()
            .solve(&mut world, &detector)
            .unwrap();
        assert_eq!(detector.calls.get(), stats.iterations_executed);
        assert_eq!(detector.calls.get(), 4);
    }

    #[test]
    fn relaxation_one_matches_pbd_exactly() {
        let mut pbd_world = World::new(vec![
            Agent::new(Vec2::ZERO, 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(4.0, 0.0), 2.0, 1.0),
        ]);
        let mut relaxed_world = pbd_world.snapshot();
        let pbd_stats = PbdSolver::new(4)
            .unwrap()
            .solve(&mut pbd_world, &BruteForceDetector)
            .unwrap();
        let relaxed_stats = RelaxedPbdSolver::new(4, 1.0)
            .unwrap()
            .solve(&mut relaxed_world, &BruteForceDetector)
            .unwrap();
        assert_eq!(relaxed_world, pbd_world);
        assert_eq!(relaxed_stats, pbd_stats);
    }

    #[test]
    fn greater_relaxation_reduces_more_penetration_in_isolated_pair() {
        let mut remaining_penetrations = Vec::new();
        for factor in [0.25, 0.5, 0.65, 1.0] {
            let mut world = pair_world();
            RelaxedPbdSolver::new(4, factor)
                .unwrap()
                .solve(&mut world, &BruteForceDetector)
                .unwrap();
            let distance = world.agents()[0]
                .position
                .distance(world.agents()[1].position);
            remaining_penetrations.push(4.0 - distance);
        }
        assert!(
            remaining_penetrations
                .windows(2)
                .all(|pair| pair[0] > pair[1])
        );
    }

    #[test]
    fn pbd_one_is_equivalent_to_positional_correction() {
        let initial = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(4.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(6.0, 0.0), 2.0, 1.0),
        ]);
        let mut positional_world = initial.snapshot();
        let mut pbd_world = initial.snapshot();

        let positional_stats = PositionalCorrectionSolver
            .solve(&mut positional_world, &BruteForceDetector)
            .unwrap();
        let pbd_stats = PbdSolver::new(1)
            .unwrap()
            .solve(&mut pbd_world, &BruteForceDetector)
            .unwrap();

        assert_eq!(pbd_world, positional_world);
        assert_eq!(pbd_stats, positional_stats);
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
    fn hard_body_stops_after_contacts_are_resolved() {
        let mut world = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
        ]);
        let stats = HardBodySolver::new(4)
            .unwrap()
            .solve(&mut world, &BruteForceDetector)
            .unwrap();

        assert_eq!(stats.iterations_executed, 2);
        assert_eq!(stats.contacts_processed, 1);
        assert_eq!(stats.corrections_applied, 1);
        assert!((world.agents()[1].position.x - world.agents()[0].position.x - 4.0).abs() < 1e-5);
    }

    #[test]
    fn hard_body_redetects_pairs_created_by_previous_corrections() {
        let detector = CountingDetector::new();
        let mut world = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(3.5, 0.0), 2.0, 1.0),
            // Initially tangent to agent 1; agent 0's correction creates a new overlap.
            Agent::new(Vec2::new(7.5, 0.0), 2.0, 1.0),
        ]);
        let third_agent_before = world.agents()[2].position;
        let stats = HardBodySolver::new(4)
            .unwrap()
            .solve(&mut world, &detector)
            .unwrap();

        assert!(detector.calls.get() >= 2);
        assert!(stats.contacts_processed >= 2);
        assert_ne!(
            world.agents()[2].position,
            third_agent_before,
            "HardBody must process the contact created by the previous correction"
        );
    }

    #[test]
    fn relaxed_pbd_reduces_penetration_with_partial_corrections() {
        let mut world = pair_world();
        let solver = RelaxedPbdSolver::new(4, 0.5).unwrap();
        let stats = solver.solve(&mut world, &BruteForceDetector).unwrap();
        assert_eq!(stats.iterations_executed, 4);
        assert!(world.agents()[0].position.x > -1.0);
        assert!(world.agents()[1].position.x < 3.0);
        let distance = world.agents()[0]
            .position
            .distance(world.agents()[1].position);
        assert!(distance > 2.0 && distance < 4.0);
    }

    #[test]
    fn relaxed_pbd_rejects_invalid_configuration() {
        assert_eq!(
            RelaxedPbdSolver::new(0, 0.5).unwrap_err(),
            SolverConfigError::ZeroIterations
        );
        for relaxation in [0.0, -0.1, 1.1, f32::NAN, f32::INFINITY] {
            assert_eq!(
                RelaxedPbdSolver::new(4, relaxation).unwrap_err(),
                SolverConfigError::InvalidRelaxation
            );
        }
    }

    #[test]
    fn relaxed_pbd_is_deterministic() {
        let solver = RelaxedPbdSolver::new(6, 0.65).unwrap();
        let mut first = pair_world();
        let mut second = pair_world();
        solver.solve(&mut first, &BruteForceDetector).unwrap();
        solver.solve(&mut second, &BruteForceDetector).unwrap();
        assert_eq!(first, second);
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
    fn impulse_solver_applies_elastic_normal_impulse() {
        let mut world = World::new(vec![
            Agent::new_with_velocity(Vec2::new(-0.5, 0.0), Vec2::X, 1.0, 1.0),
            Agent::new_with_velocity(Vec2::new(0.5, 0.0), -Vec2::X, 1.0, 1.0),
        ]);
        let stats = ImpulseSolver::new(1.0, 0.0)
            .unwrap()
            .solve(&mut world, &BruteForceDetector)
            .unwrap();
        assert_eq!(stats.contacts_processed, 1);
        assert_eq!(stats.corrections_applied, 1);
        assert!((world.agents()[0].velocity.x + 1.0).abs() < 1e-5);
        assert!((world.agents()[1].velocity.x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn impulse_solver_leaves_separating_contacts_unchanged() {
        let mut world = World::new(vec![
            Agent::new_with_velocity(Vec2::new(-0.5, 0.0), -Vec2::X, 1.0, 1.0),
            Agent::new_with_velocity(Vec2::new(0.5, 0.0), Vec2::X, 1.0, 1.0),
        ]);
        let before = world.clone();
        ImpulseSolver::new(0.5, 0.3)
            .unwrap()
            .solve(&mut world, &BruteForceDetector)
            .unwrap();
        assert_eq!(world, before);
    }

    #[test]
    fn impulse_solver_keeps_static_agent_velocity_unchanged() {
        let mut world = World::new(vec![
            Agent::new_with_velocity(Vec2::ZERO, Vec2::new(8.0, 0.0), 1.0, 0.0),
            Agent::new_with_velocity(Vec2::new(1.0, 0.0), -Vec2::X, 1.0, 1.0),
        ]);
        ImpulseSolver::new(1.0, 0.0)
            .unwrap()
            .solve(&mut world, &BruteForceDetector)
            .unwrap();
        assert_eq!(world.agents()[0].velocity, Vec2::new(8.0, 0.0));
        assert!(world.agents()[1].velocity.x > 0.0);
    }

    #[test]
    fn impulse_solver_rejects_invalid_material_parameters() {
        assert_eq!(
            ImpulseSolver::new(f32::NAN, 0.0).unwrap_err(),
            SolverConfigError::InvalidRestitution
        );
        assert_eq!(
            ImpulseSolver::new(0.5, -1.0).unwrap_err(),
            SolverConfigError::InvalidFriction
        );
    }

    #[test]
    fn pbd_rejects_zero_iterations() {
        assert_eq!(
            PbdSolver::new(0).unwrap_err(),
            SolverConfigError::ZeroIterations
        );
    }
    #[test]
    fn jacobi_solver_corrects_an_isolated_pair() {
        let mut world = pair_world();
        let stats = JacobiPositionalCorrectionSolver::new(1)
            .unwrap()
            .solve(&mut world, &BruteForceDetector)
            .unwrap();
        assert_eq!(stats.iterations_executed, 1);
        assert_eq!(stats.contacts_processed, 1);
        assert_eq!(stats.corrections_applied, 1);
        assert!((world.agents()[1].position.x - world.agents()[0].position.x - 4.0).abs() < 1e-5);
    }

    #[test]
    fn jacobi_solver_is_independent_of_contact_order() {
        struct ReversedDetector;
        impl CollisionDetector for ReversedDetector {
            fn detect(&self, world: &World) -> Result<Vec<CollisionPair>, DetectionError> {
                let mut pairs = BruteForceDetector.detect(world)?;
                pairs.reverse();
                Ok(pairs)
            }
        }
        let initial = World::new(vec![
            Agent::new(Vec2::new(0.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(4.0, 0.0), 2.0, 1.0),
            Agent::new(Vec2::new(6.0, 0.0), 2.0, 1.0),
        ]);
        let mut a = initial.snapshot();
        let mut b = initial.snapshot();
        JacobiPositionalCorrectionSolver::new(2)
            .unwrap()
            .solve(&mut a, &BruteForceDetector)
            .unwrap();
        JacobiPositionalCorrectionSolver::new(2)
            .unwrap()
            .solve(&mut b, &ReversedDetector)
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn jacobi_solver_respects_static_agents_and_validates_iterations() {
        assert_eq!(
            JacobiPositionalCorrectionSolver::new(0).unwrap_err(),
            SolverConfigError::ZeroIterations
        );
        let mut world = World::new(vec![
            Agent::new(Vec2::ZERO, 2.0, 0.0),
            Agent::new(Vec2::new(2.0, 0.0), 2.0, 1.0),
        ]);
        JacobiPositionalCorrectionSolver::new(1)
            .unwrap()
            .solve(&mut world, &BruteForceDetector)
            .unwrap();
        assert_eq!(world.agents()[0].position, Vec2::ZERO);
        assert!((world.agents()[1].position.x - 4.0).abs() < 1e-5);
    }
}
