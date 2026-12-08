use std::fmt;

/// Intervalo de simulacao fixo, expresso em segundos.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timestep {
    delta_seconds: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestepError {
    NonFinite,
    NotPositive,
}

impl fmt::Display for TimestepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => write!(f, "timestep must be finite"),
            Self::NotPositive => write!(f, "timestep must be greater than zero"),
        }
    }
}

impl std::error::Error for TimestepError {}

impl Timestep {
    pub fn new(delta_seconds: f32) -> Result<Self, TimestepError> {
        if !delta_seconds.is_finite() {
            return Err(TimestepError::NonFinite);
        }
        if delta_seconds <= 0.0 {
            return Err(TimestepError::NotPositive);
        }
        Ok(Self { delta_seconds })
    }

    pub fn delta_seconds(self) -> f32 {
        self.delta_seconds
    }

    pub fn frequency_hz(self) -> f32 {
        1.0 / self.delta_seconds
    }
}

impl Default for Timestep {
    fn default() -> Self {
        Self {
            delta_seconds: 1.0 / 60.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_timestep_is_sixty_hertz() {
        let timestep = Timestep::default();
        assert!((timestep.frequency_hz() - 60.0).abs() < 0.001);
    }

    #[test]
    fn rejects_zero_and_non_finite_values() {
        assert_eq!(Timestep::new(0.0), Err(TimestepError::NotPositive));
        assert_eq!(Timestep::new(f32::INFINITY), Err(TimestepError::NonFinite));
    }
}
