//! Collision Lab: nucleo independente de simulacao 2D.

pub mod core;

pub use core::{
    Agent, AgentError, GenerationError, Timestep, TimestepError, UniformWorldConfig, World,
    WorldBounds,
};
