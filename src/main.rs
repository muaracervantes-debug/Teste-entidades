use std::fs;
use std::path::PathBuf;

use collision_lab::{
    BenchmarkConfig, BenchmarkReport, ScenarioKind, Timestep, UniformWorldConfig, World,
    WorldBounds, run_benchmark,
};
use glam::Vec2;

fn run_spatial_hash_study(output: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let populations = [1_000usize, 10_000, 50_000, 100_000];
    let cell_sizes = [
        5.0f32, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
    ];
    let scenarios = [
        ScenarioKind::InitialOverlap,
        ScenarioKind::HighDensity,
        ScenarioKind::UniformDistribution,
    ];
    let mut results = Vec::new();

    for scenario in scenarios {
        for &agent_count in &populations {
            let extent = (agent_count as f32).sqrt() * 20.0 + 100.0;
            let bounds = WorldBounds::new(Vec2::ZERO, Vec2::splat(extent))?;
            let world = scenario.generate(collision_lab::ScenarioConfig {
                agent_count,
                bounds,
                radius: 5.0,
                inverse_mass: 1.0,
                seed: 12_345,
            })?;
            for &cell_size in &cell_sizes {
                let detector = collision_lab::SpatialHashDetector::new(cell_size)?;
                for _ in 0..1 {
                    std::hint::black_box(detector.detect_with_stats(&world)?);
                }
                let mut samples_ms = Vec::with_capacity(5);
                let mut stats = None;
                for _ in 0..5 {
                    let start = std::time::Instant::now();
                    let (pairs, measured) = detector.detect_with_stats(&world)?;
                    samples_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
                    std::hint::black_box(pairs);
                    stats = Some(measured);
                }
                samples_ms.sort_by(f64::total_cmp);
                let mean_ms = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;
                let measured = stats.expect("five measurements were collected");
                results.push(serde_json::json!({
                    "scenario": format!("{scenario:?}"),
                    "agent_count": agent_count,
                    "cell_size": cell_size,
                    "warmup_runs": 1,
                    "repetitions": 5,
                    "timing_ms": {
                        "samples": samples_ms,
                        "mean": mean_ms,
                        "min": samples_ms[0],
                        "max": samples_ms[samples_ms.len()-1],
                        "p50": samples_ms[2],
                        "p95": samples_ms[4],
                    },
                    "spatial_hash": {
                        "occupied_cells": measured.occupied_cells,
                        "total_insertions": measured.total_insertions,
                        "candidate_pairs": measured.candidate_pairs,
                        "confirmed_collisions": measured.confirmed_collisions,
                        "max_cell_occupancy": measured.max_cell_occupancy,
                    }
                }));
            }
        }
    }
    let case_count = results.len();
    let report = serde_json::json!({
        "format_version": 1,
        "methodology": "SpatialHash broadphase diagnostic; deterministic worlds; one warmup and five timed repetitions; quality solver excluded.",
        "case_count": case_count,
        "results": results
    });
    fs::write(&output, serde_json::to_string_pretty(&report)?)?;
    println!("Estudo SpatialHash salvo em: {}", output.display());
    println!("Casos registrados: {}", case_count);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let command = args.next();
    if command.as_deref() == Some("--spatial-hash-study") {
        let output = args
            .next()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("spatial-hash-study.json"));
        run_spatial_hash_study(output)?;
        return Ok(());
    }

    if command.as_deref() == Some("--benchmark") {
        let output = args
            .next()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("benchmark-results.json"));
        let base_config = BenchmarkConfig::default();
        let scenarios = [
            ScenarioKind::InitialOverlap,
            ScenarioKind::HighDensity,
            ScenarioKind::UniformDistribution,
        ];
        println!(
            "Executando benchmark: populacoes {:?}, {} repeticoes, {} cenarios",
            base_config.populations,
            base_config.repetitions,
            scenarios.len()
        );

        // Preserve the report metadata produced by the current benchmark implementation.
        // Hard-coding the format version here can silently downgrade newer results.
        let mut report: Option<BenchmarkReport> = None;
        for scenario in scenarios {
            println!("Cenario: {scenario:?}");
            let config = BenchmarkConfig {
                scenario,
                ..base_config.clone()
            };
            let scenario_report = run_benchmark(&config)?;
            if let Some(report) = &mut report {
                report.results.extend(scenario_report.results);
            } else {
                report = Some(scenario_report);
            }
        }

        let report = report.expect("the benchmark scenario list must not be empty");
        let json = serde_json::to_string_pretty(&report)?;
        fs::write(&output, json)?;
        println!("Relatorio JSON salvo em: {}", output.display());
        println!("Versao do formato: {}", report.format_version);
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
