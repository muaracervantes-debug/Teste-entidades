use collision_lab::{Timestep, UniformWorldConfig, World, WorldBounds};
use glam::Vec2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bounds = WorldBounds::new(Vec2::ZERO, Vec2::splat(1_000.0))?;
    let config = UniformWorldConfig {
        agent_count: 1_000,
        bounds,
        radius: 5.0,
        inverse_mass: 1.0,
        seed: 12_345,
    };

    let initial_world = World::uniform(config)?;
    let benchmark_snapshot = initial_world.snapshot();
    let timestep = Timestep::default();

    println!("Collision Lab | headless");
    println!("Agentes: {}", initial_world.len());
    println!("Seed: {}", config.seed);
    println!(
        "Timestep: {:.6} s ({:.1} Hz)",
        timestep.delta_seconds(),
        timestep.frequency_hz()
    );
    println!("Snapshot identico: {}", initial_world == benchmark_snapshot);

    Ok(())
}
