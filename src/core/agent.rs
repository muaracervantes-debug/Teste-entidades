use glam::Vec2;

/// Agente circular utilizado pelo laboratorio.
///
/// `inverse_mass == 0.0` representa um agente estatico.
#[derive(Debug, Clone, PartialEq)]
pub struct Agent {
    pub position: Vec2,
    pub radius: f32,
    pub inverse_mass: f32,
}

impl Agent {
    pub fn new(position: Vec2, radius: f32, inverse_mass: f32) -> Self {
        Self {
            position,
            radius: radius.max(0.0),
            inverse_mass: inverse_mass.max(0.0),
        }
    }

    pub fn is_static(&self) -> bool {
        self.inverse_mass == 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_agent_with_expected_properties() {
        let agent = Agent::new(Vec2::new(2.0, 3.0), 4.0, 0.5);
        assert_eq!(agent.position, Vec2::new(2.0, 3.0));
        assert_eq!(agent.radius, 4.0);
        assert_eq!(agent.inverse_mass, 0.5);
        assert!(!agent.is_static());
    }

    #[test]
    fn zero_inverse_mass_means_static_agent() {
        let agent = Agent::new(Vec2::ZERO, 1.0, 0.0);
        assert!(agent.is_static());
    }
}
