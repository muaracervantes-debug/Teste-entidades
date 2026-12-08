use std::fs;
use std::path::PathBuf;

use collision_lab::{
    BenchmarkConfig, Timestep, UniformWorldConfig, World, WorldBounds, run_benchmark,
};
use glam::Vec2;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() == Some("--benchmark") {
        let output = args
            .next()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("benchmark-results.json"));
        let config = BenchmarkConfig::default();
        println!(
            "Executando benchmark: populacoes {:?}, {} repeticoes",
            config.populations, config.repetitions
        );
        let report = run_benchmark(&config)?;
        let json = serde_json::to_string_pretty(&report)?;
        fs::write(&output, json)?;
        println!("Relatorio JSON salvo em: {}", output.display());
        println!("Casos registrados: {}", report.results.len());
        return Ok(());
    }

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
