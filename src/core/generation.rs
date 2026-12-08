use glam::Vec2;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::fmt;

use super::{Agent, AgentError, World};

/// Retangulo do mundo. As coordenadas representam os limites externos.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldBounds {
    pub min: Vec2,
    pub max: Vec2,
}

impl WorldBounds {
    pub fn new(min: Vec2, max: Vec2) -> Result<Self, GenerationError> {
        if !min.is_finite() || !max.is_finite() {
            return Err(GenerationError::NonFiniteBounds);
        }
        if min.x >= max.x || min.y >= max.y {
            return Err(GenerationError::InvalidBounds);
        }
        Ok(Self { min, max })
    }
}

/// Parametros imutaveis usados para gerar uma populacao uniforme reproduzivel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformWorldConfig {
    pub agent_count: usize,
    pub bounds: WorldBounds,
    pub radius: f32,
    pub inverse_mass: f32,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationError {
    NonFiniteBounds,
    InvalidBounds,
    InvalidRadius,
    InvalidInverseMass,
    RadiusDoesNotFit,
    Agent(AgentError),
}

impl fmt::Display for GenerationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteBounds => write!(f, "world bounds must be finite"),
            Self::InvalidBounds => write!(f, "world bounds must have positive area"),
            Self::InvalidRadius => write!(f, "radius must be finite and non-negative"),
            Self::InvalidInverseMass => {
                write!(f, "inverse mass must be finite and non-negative")
            }
            Self::RadiusDoesNotFit => write!(f, "agent diameter does not fit inside bounds"),
            Self::Agent(error) => write!(f, "invalid generated agent: {error}"),
        }
    }
}

impl std::error::Error for GenerationError {}

impl From<AgentError> for GenerationError {
    fn from(value: AgentError) -> Self {
        Self::Agent(value)
    }
}

impl World {
    /// Gera agentes com posicoes uniformes e seed explicita.
    ///
    /// Os centros ficam dentro dos limites, com margem igual ao raio para que
    /// os circulos nao ultrapassem o retangulo. Sobreposicoes entre agentes
    /// sao permitidas intencionalmente: cenarios de colisao podem precisar delas.
    pub fn uniform(config: UniformWorldConfig) -> Result<Self, GenerationError> {
        if !config.radius.is_finite() || config.radius < 0.0 {
            return Err(GenerationError::InvalidRadius);
        }
        if !config.inverse_mass.is_finite() || config.inverse_mass < 0.0 {
            return Err(GenerationError::InvalidInverseMass);
        }

        let min = config.bounds.min + Vec2::splat(config.radius);
        let max = config.bounds.max - Vec2::splat(config.radius);
        if min.x > max.x || min.y > max.y {
            return Err(GenerationError::RadiusDoesNotFit);
        }

        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
        let mut agents = Vec::with_capacity(config.agent_count);

        for _ in 0..config.agent_count {
            let position = Vec2::new(
                rng.random_range(min.x..=max.x),
                rng.random_range(min.y..=max.y),
            );
            agents.push(Agent::try_new(
                position,
                config.radius,
                config.inverse_mass,
            )?);
        }

        Ok(World::new(agents))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(seed: u64) -> UniformWorldConfig {
        UniformWorldConfig {
            agent_count: 128,
            bounds: WorldBounds::new(Vec2::ZERO, Vec2::splat(100.0)).unwrap(),
            radius: 2.0,
            inverse_mass: 1.0,
            seed,
        }
    }

    #[test]
    fn same_seed_produces_identical_worlds() {
        let first = World::uniform(config(42)).unwrap();
        let second = World::uniform(config(42)).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn different_seeds_change_positions() {
        let first = World::uniform(config(42)).unwrap();
        let second = World::uniform(config(43)).unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn generated_agents_stay_inside_bounds() {
        let bounds = WorldBounds::new(Vec2::ZERO, Vec2::splat(100.0)).unwrap();
        let world = World::uniform(UniformWorldConfig {
            agent_count: 1_000,
            bounds,
            radius: 3.0,
            inverse_mass: 1.0,
            seed: 7,
        })
        .unwrap();

        for agent in world.agents() {
            assert!(agent.position.x >= 3.0 && agent.position.x <= 97.0);
            assert!(agent.position.y >= 3.0 && agent.position.y <= 97.0);
        }
    }

    #[test]
    fn rejects_world_that_is_too_small_for_agent() {
        let bounds = WorldBounds::new(Vec2::ZERO, Vec2::splat(2.0)).unwrap();
        let result = World::uniform(UniformWorldConfig {
            agent_count: 1,
            bounds,
            radius: 2.0,
            inverse_mass: 1.0,
            seed: 1,
        });
        assert_eq!(result, Err(GenerationError::RadiusDoesNotFit));
    }
}
