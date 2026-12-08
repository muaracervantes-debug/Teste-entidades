use super::{Agent, Timestep};
use std::fmt;

/// Estado base do mundo. Mantem os agentes em ordem estavel por indice.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct World {
    agents: Vec<Agent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldStepError {
    NonFiniteState { agent_index: usize },
}

impl fmt::Display for WorldStepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteState { agent_index } => {
                write!(
                    f,
                    "integration produced or encountered non-finite state for agent {agent_index}"
                )
            }
        }
    }
}

impl std::error::Error for WorldStepError {}

impl World {
    pub fn new(agents: Vec<Agent>) -> Self {
        Self { agents }
    }

    pub fn agents(&self) -> &[Agent] {
        &self.agents
    }

    pub fn agents_mut(&mut self) -> &mut [Agent] {
        &mut self.agents
    }

    pub fn into_agents(self) -> Vec<Agent> {
        self.agents
    }

    pub fn len(&self) -> usize {
        self.agents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.agents.is_empty()
    }

    /// Avanca o mundo usando integracao explicita: p(t + dt) = p(t) + v(t) * dt.
    ///
    /// Agentes estaticos nao sao movidos. A operacao e atomica: se qualquer estado
    /// ou resultado for nao finito, nenhum agente sera atualizado.
    /// Retorna a quantidade de agentes dinamicos integrados.
    pub fn integrate(&mut self, timestep: Timestep) -> Result<usize, WorldStepError> {
        let dt = timestep.delta_seconds();
        let mut positions = Vec::with_capacity(self.agents.len());
        let mut integrated = 0;

        for (agent_index, agent) in self.agents.iter().enumerate() {
            if !agent.position.is_finite() || !agent.velocity.is_finite() {
                return Err(WorldStepError::NonFiniteState { agent_index });
            }

            let next_position = if agent.is_static() {
                agent.position
            } else {
                integrated += 1;
                agent.position + agent.velocity * dt
            };

            if !next_position.is_finite() {
                return Err(WorldStepError::NonFiniteState { agent_index });
            }
            positions.push(next_position);
        }

        for (agent, position) in self.agents.iter_mut().zip(positions) {
            agent.position = position;
        }

        Ok(integrated)
    }

    /// Cria uma copia identica do estado para execucoes experimentais isoladas.
    pub fn snapshot(&self) -> Self {
        self.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;

    #[test]
    fn snapshot_is_an_independent_identical_copy() {
        let mut original = World::new(vec![Agent::new(Vec2::ZERO, 1.0, 1.0)]);
        let snapshot = original.snapshot();

        original.agents_mut()[0].position.x = 10.0;

        assert_eq!(snapshot.agents()[0].position, Vec2::ZERO);
        assert_eq!(original.agents()[0].position.x, 10.0);
    }

    #[test]
    fn integrates_dynamic_agents_and_preserves_static_agents() {
        let mut world = World::new(vec![
            Agent::new_with_velocity(Vec2::new(1.0, 2.0), Vec2::new(3.0, -2.0), 1.0, 1.0),
            Agent::new_with_velocity(Vec2::new(5.0, 6.0), Vec2::new(9.0, 9.0), 1.0, 0.0),
        ]);

        assert_eq!(world.integrate(Timestep::new(0.5).unwrap()), Ok(1));
        assert_eq!(world.agents()[0].position, Vec2::new(2.5, 1.0));
        assert_eq!(world.agents()[1].position, Vec2::new(5.0, 6.0));
    }

    #[test]
    fn integration_is_atomic_when_result_overflows() {
        let mut world = World::new(vec![
            Agent::new_with_velocity(Vec2::ZERO, Vec2::X, 1.0, 1.0),
            Agent::new_with_velocity(Vec2::splat(f32::MAX), Vec2::splat(f32::MAX), 1.0, 1.0),
        ]);
        let before = world.clone();

        assert_eq!(
            world.integrate(Timestep::new(2.0).unwrap()),
            Err(WorldStepError::NonFiniteState { agent_index: 1 })
        );
        assert_eq!(world, before);
    }

    #[test]
    fn empty_world_integrates_without_changes() {
        let mut world = World::default();
        assert_eq!(world.integrate(Timestep::default()), Ok(0));
        assert!(world.is_empty());
    }
}
