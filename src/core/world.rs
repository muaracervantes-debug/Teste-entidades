use super::Agent;

/// Estado base do mundo. Mantem os agentes em ordem estavel por indice.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct World {
    agents: Vec<Agent>,
}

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
}
