use glam::Vec2;
use std::fmt;

/// Agente circular utilizado pelo laboratorio.
///
/// `inverse_mass == 0.0` representa um agente estatico.
#[derive(Debug, Clone, PartialEq)]
pub struct Agent {
    pub position: Vec2,
    pub radius: f32,
    pub inverse_mass: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentError {
    NonFinitePosition,
    InvalidRadius,
    InvalidInverseMass,
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinitePosition => write!(f, "agent position must be finite"),
            Self::InvalidRadius => write!(f, "agent radius must be finite and non-negative"),
            Self::InvalidInverseMass => {
                write!(f, "inverse mass must be finite and non-negative")
            }
        }
    }
}

impl std::error::Error for AgentError {}

impl Agent {
    /// Construtor validado. Rejeita NaN, infinito e valores negativos.
    pub fn try_new(
        position: Vec2,
        radius: f32,
        inverse_mass: f32,
    ) -> Result<Self, AgentError> {
        if !position.is_finite() {
            return Err(AgentError::NonFinitePosition);
        }
        if !radius.is_finite() || radius < 0.0 {
            return Err(AgentError::InvalidRadius);
        }
        if !inverse_mass.is_finite() || inverse_mass < 0.0 {
            return Err(AgentError::InvalidInverseMass);
        }

        Ok(Self {
            position,
            radius,
            inverse_mass,
        })
    }

    /// Construtor conveniente para constantes conhecidas em tempo de compilacao.
    /// Para dados externos, prefira `try_new`.
    pub fn new(position: Vec2, radius: f32, inverse_mass: f32) -> Self {
        Self::try_new(position, radius, inverse_mass)
            .expect("invalid agent properties passed to Agent::new")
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

    #[test]
    fn rejects_invalid_agent_data() {
        assert_eq!(
            Agent::try_new(Vec2::ZERO, -1.0, 1.0),
            Err(AgentError::InvalidRadius)
        );
        assert_eq!(
            Agent::try_new(Vec2::ZERO, 1.0, f32::NAN),
            Err(AgentError::InvalidInverseMass)
        );
        assert_eq!(
            Agent::try_new(Vec2::new(f32::INFINITY, 0.0), 1.0, 1.0),
            Err(AgentError::NonFinitePosition)
        );
    }
}
