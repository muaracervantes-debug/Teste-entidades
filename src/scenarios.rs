use glam::Vec2;
use std::fmt;

use crate::core::{GenerationError, UniformWorldConfig, World, WorldBounds};

/// Distribuicoes estaticas usadas para comparar detectores e solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioKind {
    /// Agentes organizados em uma grade compacta com sobreposicoes iniciais.
    InitialOverlap,
    /// Populacao distribuida aleatoriamente em uma regiao central menor.
    HighDensity,
    /// Populacao distribuida uniformemente por todo o mundo.
    UniformDistribution,
    /// Duas fileiras de agentes dinamicos que se deslocam uma contra a outra.
    HeadOnCollision,
}

/// Parametros comuns para gerar um cenario reproduzivel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScenarioConfig {
    pub agent_count: usize,
    pub bounds: WorldBounds,
    pub radius: f32,
    pub inverse_mass: f32,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioError {
    Generation(GenerationError),
    InvalidRadiusForOverlap,
    ScenarioDoesNotFit,
    DynamicScenarioDoesNotFit,
}

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Generation(error) => write!(f, "scenario generation failed: {error}"),
            Self::InvalidRadiusForOverlap => {
                write!(
                    f,
                    "initial-overlap scenario requires a positive finite radius"
                )
            }
            Self::ScenarioDoesNotFit => {
                write!(
                    f,
                    "initial-overlap cluster does not fit inside world bounds"
                )
            }
            Self::DynamicScenarioDoesNotFit => {
                write!(f, "head-on scenario does not fit inside world bounds")
            }
        }
    }
}

impl std::error::Error for ScenarioError {}

impl From<GenerationError> for ScenarioError {
    fn from(value: GenerationError) -> Self {
        Self::Generation(value)
    }
}

impl ScenarioKind {
    /// Gera o mundo inicial do cenario. A mesma configuracao e seed produzem
    /// o mesmo resultado, sem depender de estado global ou de renderizacao.
    pub fn generate(self, config: ScenarioConfig) -> Result<World, ScenarioError> {
        WorldBounds::new(config.bounds.min, config.bounds.max)?;
        match self {
            Self::UniformDistribution => Ok(World::uniform(UniformWorldConfig {
                agent_count: config.agent_count,
                bounds: config.bounds,
                radius: config.radius,
                inverse_mass: config.inverse_mass,
                seed: config.seed,
            })?),
            Self::HighDensity => {
                let center = (config.bounds.min + config.bounds.max) * 0.5;
                let quarter_extent = (config.bounds.max - config.bounds.min) * 0.25;
                let dense_bounds =
                    WorldBounds::new(center - quarter_extent, center + quarter_extent)?;

                Ok(World::uniform(UniformWorldConfig {
                    agent_count: config.agent_count,
                    bounds: dense_bounds,
                    radius: config.radius,
                    inverse_mass: config.inverse_mass,
                    seed: config.seed,
                })?)
            }
            Self::InitialOverlap => generate_initial_overlap(config),
            Self::HeadOnCollision => generate_head_on_collision(config),
        }
    }
}

fn generate_initial_overlap(config: ScenarioConfig) -> Result<World, ScenarioError> {
    if !config.radius.is_finite() || config.radius <= 0.0 {
        return Err(ScenarioError::InvalidRadiusForOverlap);
    }
    if !config.inverse_mass.is_finite() || config.inverse_mass < 0.0 {
        return Err(ScenarioError::Generation(
            GenerationError::InvalidInverseMass,
        ));
    }
    if config.agent_count == 0 {
        return Ok(World::default());
    }

    let columns = (config.agent_count as f64).sqrt().ceil() as usize;
    let rows = config.agent_count.div_ceil(columns);
    let spacing = f64::from(config.radius) * 1.5;
    let center_x = (f64::from(config.bounds.min.x) + f64::from(config.bounds.max.x)) * 0.5;
    let center_y = (f64::from(config.bounds.min.y) + f64::from(config.bounds.max.y)) * 0.5;
    let half_width = (columns.saturating_sub(1) as f64) * spacing * 0.5;
    let half_height = (rows.saturating_sub(1) as f64) * spacing * 0.5;
    let radius = f64::from(config.radius);

    if center_x - half_width - radius < f64::from(config.bounds.min.x)
        || center_x + half_width + radius > f64::from(config.bounds.max.x)
        || center_y - half_height - radius < f64::from(config.bounds.min.y)
        || center_y + half_height + radius > f64::from(config.bounds.max.y)
    {
        return Err(ScenarioError::ScenarioDoesNotFit);
    }

    let mut agents = Vec::with_capacity(config.agent_count);
    for index in 0..config.agent_count {
        let column = index % columns;
        let row = index / columns;
        let x = center_x - half_width + column as f64 * spacing;
        let y = center_y - half_height + row as f64 * spacing;
        agents.push(crate::core::Agent::new(
            Vec2::new(x as f32, y as f32),
            config.radius,
            config.inverse_mass,
        ));
    }

    Ok(World::new(agents))
}

fn generate_head_on_collision(config: ScenarioConfig) -> Result<World, ScenarioError> {
    if !config.radius.is_finite() || config.radius <= 0.0 {
        return Err(ScenarioError::InvalidRadiusForOverlap);
    }
    if !config.inverse_mass.is_finite() || config.inverse_mass <= 0.0 {
        return Err(ScenarioError::Generation(
            GenerationError::InvalidInverseMass,
        ));
    }
    if config.agent_count == 0 {
        return Ok(World::default());
    }

    let width = f64::from(config.bounds.max.x) - f64::from(config.bounds.min.x);
    let height = f64::from(config.bounds.max.y) - f64::from(config.bounds.min.y);
    let rows = config.agent_count.div_ceil(2);
    let spacing = f64::from(config.radius) * 2.5;
    let half_height = (rows.saturating_sub(1) as f64) * spacing * 0.5;
    let radius = f64::from(config.radius);
    if width < radius * 4.0 || half_height + radius > height * 0.5 {
        return Err(ScenarioError::DynamicScenarioDoesNotFit);
    }

    let min_x = f64::from(config.bounds.min.x);
    let min_y = f64::from(config.bounds.min.y);
    let center_y = (min_y + f64::from(config.bounds.max.y)) * 0.5;
    let left_x = min_x + width * 0.25;
    let right_x = min_x + width * 0.75;
    let speed = (width * 0.1) as f32;
    let mut agents = Vec::with_capacity(config.agent_count);

    for index in 0..config.agent_count {
        let row = index / 2;
        let y = center_y - half_height + row as f64 * spacing;
        let (x, velocity_x) = if index % 2 == 0 {
            (left_x, speed)
        } else {
            (right_x, -speed)
        };
        agents.push(crate::core::Agent::new_with_velocity(
            Vec2::new(x as f32, y as f32),
            Vec2::new(velocity_x, 0.0),
            config.radius,
            config.inverse_mass,
        ));
    }

    Ok(World::new(agents))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(agent_count: usize) -> ScenarioConfig {
        ScenarioConfig {
            agent_count,
            bounds: WorldBounds::new(Vec2::ZERO, Vec2::splat(100.0)).unwrap(),
            radius: 2.0,
            inverse_mass: 1.0,
            seed: 1234,
        }
    }

    #[test]
    fn initial_overlap_creates_overlapping_neighbors_and_is_reproducible() {
        let first = ScenarioKind::InitialOverlap.generate(config(16)).unwrap();
        let second = ScenarioKind::InitialOverlap.generate(config(16)).unwrap();

        assert_eq!(first, second);
        assert_eq!(first.len(), 16);
        assert!(
            first.agents()[0]
                .position
                .distance(first.agents()[1].position)
                < 4.0
        );
    }

    #[test]
    fn high_density_is_confined_to_the_central_region() {
        let world = ScenarioKind::HighDensity.generate(config(256)).unwrap();

        assert_eq!(world.len(), 256);
        for agent in world.agents() {
            assert!((25.0..=75.0).contains(&agent.position.x));
            assert!((25.0..=75.0).contains(&agent.position.y));
        }
    }

    #[test]
    fn uniform_distribution_uses_the_full_world_bounds() {
        let world = ScenarioKind::UniformDistribution
            .generate(config(512))
            .unwrap();

        assert_eq!(world.len(), 512);
        assert!(world.agents().iter().any(|a| a.position.x < 25.0));
        assert!(world.agents().iter().any(|a| a.position.x > 75.0));
    }

    #[test]
    fn initial_overlap_rejects_zero_radius_and_too_small_bounds() {
        let mut zero_radius = config(4);
        zero_radius.radius = 0.0;
        assert_eq!(
            ScenarioKind::InitialOverlap.generate(zero_radius),
            Err(ScenarioError::InvalidRadiusForOverlap)
        );

        let mut too_small = config(100);
        too_small.bounds = WorldBounds::new(Vec2::ZERO, Vec2::splat(5.0)).unwrap();
        assert_eq!(
            ScenarioKind::InitialOverlap.generate(too_small),
            Err(ScenarioError::ScenarioDoesNotFit)
        );
    }

    #[test]
    fn head_on_scenario_has_opposing_velocities_and_is_reproducible() {
        let first = ScenarioKind::HeadOnCollision.generate(config(8)).unwrap();
        let second = ScenarioKind::HeadOnCollision.generate(config(8)).unwrap();

        assert_eq!(first, second);
        assert_eq!(first.len(), 8);
        assert!(first.agents()[0].velocity.x > 0.0);
        assert!(first.agents()[1].velocity.x < 0.0);
        assert_eq!(first.agents()[0].velocity.y, 0.0);
    }

    #[test]
    fn head_on_scenario_rejects_world_that_is_too_small() {
        let mut too_small = config(100);
        too_small.bounds = WorldBounds::new(Vec2::ZERO, Vec2::splat(5.0)).unwrap();
        assert_eq!(
            ScenarioKind::HeadOnCollision.generate(too_small),
            Err(ScenarioError::DynamicScenarioDoesNotFit)
        );
    }

    #[test]
    fn empty_scenario_is_valid() {
        let world = ScenarioKind::InitialOverlap.generate(config(0)).unwrap();
        assert!(world.is_empty());
    }
}
