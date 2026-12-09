use std::fmt;
use std::time::Instant;

use serde::Serialize;

use crate::collision::{
    CollisionDetector, CollisionSolver, HardBodySolver, JacobiPositionalCorrectionSolver,
    PbdSolver, PositionalCorrectionSolver, RelaxedPbdSolver, SolverError, SpatialHashDetector,
};
use crate::core::{Agent, WorldBounds};
use crate::metrics::{MetricsError, evaluate_quality_transition};
use crate::scenarios::{ScenarioConfig, ScenarioError, ScenarioKind};
use glam::Vec2;

#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkConfig {
    pub populations: Vec<usize>,
    pub scenario: ScenarioKind,
    pub seed: u64,
    pub warmup_runs: usize,
    pub repetitions: usize,
    pub cell_size: f32,
    pub penetration_tolerance: f64,
    pub pbd_iterations: usize,
    pub relaxation: f32,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            populations: vec![1_000, 10_000, 50_000, 100_000],
            scenario: ScenarioKind::UniformDistribution,
            seed: 12_345,
            warmup_runs: 1,
            repetitions: 5,
            cell_size: 10.0,
            penetration_tolerance: 0.001,
            pbd_iterations: 4,
            relaxation: 0.65,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkError {
    InvalidConfiguration,
    Scenario(ScenarioError),
    Detection(crate::collision::DetectionError),
    Solver(SolverError),
    Metrics(MetricsError),
}

impl fmt::Display for BenchmarkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration => write!(f, "invalid benchmark configuration"),
            Self::Scenario(error) => write!(f, "scenario generation failed: {error}"),
            Self::Detection(error) => write!(f, "benchmark detection failed: {error}"),
            Self::Solver(error) => write!(f, "benchmark solver failed: {error}"),
            Self::Metrics(error) => write!(f, "benchmark quality evaluation failed: {error}"),
        }
    }
}

impl std::error::Error for BenchmarkError {}

impl From<ScenarioError> for BenchmarkError {
    fn from(value: ScenarioError) -> Self {
        Self::Scenario(value)
    }
}
impl From<crate::collision::DetectionError> for BenchmarkError {
    fn from(value: crate::collision::DetectionError) -> Self {
        Self::Detection(value)
    }
}
impl From<SolverError> for BenchmarkError {
    fn from(value: SolverError) -> Self {
        Self::Solver(value)
    }
}
impl From<MetricsError> for BenchmarkError {
    fn from(value: MetricsError) -> Self {
        Self::Metrics(value)
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct TimingSummary {
    pub samples_ms: Vec<f64>,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BenchmarkQuality {
    pub collision_pairs: usize,
    pub remaining_overlaps: usize,
    pub resolved_initial_pairs: usize,
    pub persistent_initial_pairs: usize,
    pub newly_created_pairs: usize,
    pub overlapping_agents: usize,
    pub unresolved_pairs: usize,
    pub mean_penetration: f64,
    pub max_penetration: f64,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BenchmarkCaseResult {
    pub scenario: String,
    pub agent_count: usize,
    pub detector: String,
    pub solver: String,
    /// Numero de iteracoes configuradas; None para o controle sem solver.
    pub solver_iterations: Option<usize>,
    /// Fator de relaxamento; presente somente para RelaxedPBD.
    pub relaxation_factor: Option<f32>,
    pub warmup_runs: usize,
    pub repetitions: usize,
    /// Estimativa do armazenamento contiguo dos agentes; nao representa RSS do processo.
    pub estimated_agent_storage_bytes: usize,
    /// RSS atual do processo no instante da coleta, em bytes.
    pub process_memory_current_bytes: Option<u64>,
    /// Pico de RSS do processo desde seu inicio, em bytes.
    pub process_memory_peak_bytes: Option<u64>,
    pub detection: TimingSummary,
    /// Tempo do solver inclui as deteccoes internas que ele executar.
    pub resolution: TimingSummary,
    /// Tempo de parede do solver, incluindo deteccoes internas; nao soma a deteccao isolada.
    pub total_collision_processing: TimingSummary,
    /// Equivalente de processamento: 1000 / total_ms. Nao e FPS de renderizacao.
    pub processing_rate_fps_equivalent: f64,
    pub quality: BenchmarkQuality,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BenchmarkReport {
    pub format_version: u32,
    pub methodology: String,
    pub results: Vec<BenchmarkCaseResult>,
}

struct NoCollisionSolver;

impl CollisionSolver for NoCollisionSolver {
    fn solve(
        &self,
        _world: &mut crate::core::World,
        _detector: &dyn CollisionDetector,
    ) -> Result<crate::collision::SolverStats, SolverError> {
        Ok(crate::collision::SolverStats::default())
    }
}

pub fn run_benchmark(config: &BenchmarkConfig) -> Result<BenchmarkReport, BenchmarkError> {
    if config.populations.is_empty()
        || config.repetitions == 0
        || !config.cell_size.is_finite()
        || config.cell_size <= 0.0
        || !config.penetration_tolerance.is_finite()
        || config.penetration_tolerance < 0.0
        || !config.relaxation.is_finite()
        || !(0.0..=1.0).contains(&config.relaxation)
        || config.relaxation == 0.0
    {
        return Err(BenchmarkError::InvalidConfiguration);
    }

    let detector = SpatialHashDetector::new(config.cell_size)?;
    let no_collision = NoCollisionSolver;
    let positional = PositionalCorrectionSolver;
    let jacobi = JacobiPositionalCorrectionSolver::new(4)
        .map_err(|_| BenchmarkError::InvalidConfiguration)?;
    let pbd_1 = PbdSolver::new(1).map_err(|_| BenchmarkError::InvalidConfiguration)?;
    let pbd_2 = PbdSolver::new(2).map_err(|_| BenchmarkError::InvalidConfiguration)?;
    let pbd_4 = PbdSolver::new(4).map_err(|_| BenchmarkError::InvalidConfiguration)?;
    let hard_body_4 = HardBodySolver::new(4).map_err(|_| BenchmarkError::InvalidConfiguration)?;
    let hard_body_8 = HardBodySolver::new(8).map_err(|_| BenchmarkError::InvalidConfiguration)?;
    let relaxed_pbd = RelaxedPbdSolver::new(config.pbd_iterations, config.relaxation)
        .map_err(|_| BenchmarkError::InvalidConfiguration)?;
    let solvers: [(&str, &dyn CollisionSolver); 9] = [
        ("NoCollision", &no_collision),
        ("PositionalCorrection", &positional),
        ("JacobiPositionalCorrection_4", &jacobi),
        ("PBD_1", &pbd_1),
        ("PBD_2", &pbd_2),
        ("PBD_4", &pbd_4),
        ("HardBody_4", &hard_body_4),
        ("HardBody_8", &hard_body_8),
        ("RelaxedPBD", &relaxed_pbd),
    ];
    let mut results = Vec::new();

    for &agent_count in &config.populations {
        let extent = (agent_count.max(1) as f32).sqrt() * 20.0 + 100.0;
        let bounds = WorldBounds::new(Vec2::ZERO, Vec2::splat(extent))
            .map_err(|_| BenchmarkError::InvalidConfiguration)?;
        let scenario_config = ScenarioConfig {
            agent_count,
            bounds,
            radius: 5.0,
            inverse_mass: 1.0,
            seed: config.seed,
        };
        let initial = config.scenario.generate(scenario_config)?;
        for (solver_name, solver) in solvers {
            let mut detection_samples = Vec::with_capacity(config.repetitions);
            if solver_name == "NoCollision" {
                detection_samples.resize(config.repetitions, 0.0);
            } else {
                for _ in 0..config.warmup_runs {
                    std::hint::black_box(detector.detect(&initial)?);
                }
                for _ in 0..config.repetitions {
                    let start = Instant::now();
                    let pairs = detector.detect(&initial)?;
                    let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
                    std::hint::black_box(pairs);
                    detection_samples.push(elapsed);
                }
            }

            for _ in 0..config.warmup_runs {
                let mut warmup_world = initial.snapshot();
                std::hint::black_box(solver.solve(&mut warmup_world, &detector)?);
            }

            let mut resolution_samples = Vec::with_capacity(config.repetitions);
            let mut total_samples = Vec::with_capacity(config.repetitions);
            let mut final_world = initial.snapshot();
            for repetition in 0..config.repetitions {
                let mut working_world = initial.snapshot();
                let start = Instant::now();
                let stats = solver.solve(&mut working_world, &detector)?;
                let elapsed = start.elapsed().as_secs_f64() * 1_000.0;
                std::hint::black_box(stats);
                resolution_samples.push(elapsed);
                // O solver ja inclui suas deteccoes internas; nao somar uma deteccao
                // isolada aqui, pois isso duplicaria parte do trabalho medido.
                total_samples.push(elapsed);
                final_world = working_world;
            }

            let detection_summary = summarize(detection_samples);
            // A avaliacao de qualidade e deliberadamente executada fora das janelas cronometradas.
            let quality = evaluate_quality_transition(
                &initial,
                &final_world,
                &detector,
                config.penetration_tolerance,
            )?;
            let resolution = summarize(resolution_samples);
            let total = summarize(total_samples);
            let rate = if total.mean_ms > 0.0 {
                1_000.0 / total.mean_ms
            } else {
                0.0
            };

            let process_memory = process_memory_usage();

            results.push(BenchmarkCaseResult {
                scenario: scenario_name(config.scenario).to_owned(),
                agent_count,
                detector: "SpatialHash".to_owned(),
                solver: solver_name.to_owned(),
                solver_iterations: solver_iterations(solver_name, config),
                relaxation_factor: (solver_name == "RelaxedPBD").then_some(config.relaxation),
                warmup_runs: config.warmup_runs,
                repetitions: config.repetitions,
                estimated_agent_storage_bytes: agent_count
                    .saturating_mul(std::mem::size_of::<Agent>()),
                process_memory_current_bytes: process_memory.map(|usage| usage.current_bytes),
                process_memory_peak_bytes: process_memory.map(|usage| usage.peak_bytes),
                detection: detection_summary.clone(),
                resolution,
                total_collision_processing: total,
                processing_rate_fps_equivalent: rate,
                quality: BenchmarkQuality {
                    collision_pairs: quality.collision_pairs,
                    remaining_overlaps: quality.remaining_overlaps,
                    resolved_initial_pairs: quality.resolved_initial_pairs,
                    persistent_initial_pairs: quality.persistent_initial_pairs,
                    newly_created_pairs: quality.newly_created_pairs,
                    overlapping_agents: quality.overlapping_agents,
                    unresolved_pairs: quality.unresolved_pairs,
                    mean_penetration: quality.mean_penetration,
                    max_penetration: quality.max_penetration,
                },
            });
        }
    }

    Ok(BenchmarkReport {
        format_version: 6,
        methodology: "Single-threaded; deterministic initial state; every case starts from an identical snapshot. NoCollision is the control: it executes no detector and no solver work, so detection time is zero and resolution time is the no-op call overhead. PBD variants (1, 2, 4) re-detect contacts every iteration. HardBody variants (4, 8) re-detect contacts on every iteration to include pairs created by earlier corrections. PositionalCorrection performs one sequential pass. JacobiPositionalCorrection_4 performs four snapshot-based simultaneous correction iterations; when an agent's accumulated displacement cancels to zero, a deterministic largest-contact fallback breaks the symmetric deadlock. RelaxedPBD remains configurable. Detection is an isolated diagnostic measurement; resolution and total_collision_processing both report the solver wall time, which includes all internal detections. The isolated detection sample is not added again to the solver time. collision_pairs counts initial overlaps; resolved_initial_pairs counts initial pairs absent from the final state; persistent_initial_pairs counts initial pairs still overlapping; newly_created_pairs counts final pairs absent initially. remaining_overlaps is the sum of persistent_initial_pairs and newly_created_pairs; unresolved_pairs applies the configured penetration tolerance to all final overlaps. Percentiles use nearest-rank ceil((n-1)*p). Quality evaluation is outside timed regions. ImpulseSolver is excluded because this positional benchmark does not model timestep/integration. Processing-rate equivalent is not rendered FPS. Memory includes estimated agent storage plus process RSS current and peak snapshots where supported.".to_owned(),
        results,
    })
}

#[derive(Debug, Clone, Copy)]
struct ProcessMemoryUsage {
    current_bytes: u64,
    peak_bytes: u64,
}

/// Le memoria residente real del proceso (RSS) y su pico cuando el SO lo soporta.
/// En plataformas sin una implementacion disponible, el JSON registra null.
#[cfg(target_os = "linux")]
fn process_memory_usage() -> Option<ProcessMemoryUsage> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let parse_kib = |key: &str| -> Option<u64> {
        status.lines().find_map(|line| {
            let value = line.strip_prefix(key)?.split_whitespace().next()?;
            value.parse::<u64>().ok()?.checked_mul(1024)
        })
    };
    Some(ProcessMemoryUsage {
        current_bytes: parse_kib("VmRSS:")?,
        peak_bytes: parse_kib("VmHWM:")?,
    })
}

#[cfg(windows)]
fn process_memory_usage() -> Option<ProcessMemoryUsage> {
    use std::ffi::c_void;
    #[repr(C)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
    }
    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCountersEx,
            size: u32,
        ) -> i32;
    }
    let mut counters = ProcessMemoryCountersEx {
        cb: std::mem::size_of::<ProcessMemoryCountersEx>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
        private_usage: 0,
    };
    let counters_size = counters.cb;
    // SAFETY: handle is the current process and counters points to a correctly sized struct.
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters_size) };
    (ok != 0).then_some(ProcessMemoryUsage {
        current_bytes: counters.working_set_size as u64,
        peak_bytes: counters.peak_working_set_size as u64,
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
fn process_memory_usage() -> Option<ProcessMemoryUsage> {
    None
}

fn solver_iterations(solver: &str, config: &BenchmarkConfig) -> Option<usize> {
    match solver {
        "NoCollision" => None,
        "PositionalCorrection" => Some(1),
        "JacobiPositionalCorrection_4" => Some(4),
        "PBD_1" => Some(1),
        "PBD_2" => Some(2),
        "PBD_4" => Some(4),
        "HardBody_4" => Some(4),
        "HardBody_8" => Some(8),
        "RelaxedPBD" => Some(config.pbd_iterations),
        _ => None,
    }
}

fn scenario_name(scenario: ScenarioKind) -> &'static str {
    match scenario {
        ScenarioKind::InitialOverlap => "InitialOverlap",
        ScenarioKind::HighDensity => "HighDensity",
        ScenarioKind::UniformDistribution => "UniformDistribution",
        ScenarioKind::HeadOnCollision => "HeadOnCollision",
    }
}

fn summarize(mut samples: Vec<f64>) -> TimingSummary {
    samples.sort_by(f64::total_cmp);
    let mean_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    let percentile = |p: f64| {
        let index = ((samples.len() - 1) as f64 * p).ceil() as usize;
        samples[index]
    };
    TimingSummary {
        p50_ms: percentile(0.50),
        p95_ms: percentile(0.95),
        p99_ms: percentile(0.99),
        min_ms: samples[0],
        max_ms: samples[samples.len() - 1],
        samples_ms: samples,
        mean_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_is_reproducible_in_structure_and_reports_quality() {
        let config = BenchmarkConfig {
            populations: vec![32],
            repetitions: 2,
            warmup_runs: 0,
            ..BenchmarkConfig::default()
        };
        let report = run_benchmark(&config).unwrap();
        assert_eq!(report.format_version, 6);
        assert_eq!(report.results.len(), 9);
        let names: Vec<_> = report
            .results
            .iter()
            .map(|result| result.solver.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "NoCollision",
                "PositionalCorrection",
                "JacobiPositionalCorrection_4",
                "PBD_1",
                "PBD_2",
                "PBD_4",
                "HardBody_4",
                "HardBody_8",
                "RelaxedPBD",
            ]
        );
        assert!(
            report.results[0]
                .detection
                .samples_ms
                .iter()
                .all(|sample| *sample == 0.0)
        );
        for result in report.results {
            assert_eq!(result.agent_count, 32);
            match result.solver.as_str() {
                "NoCollision" => {
                    assert_eq!(result.solver_iterations, None);
                    assert_eq!(result.relaxation_factor, None);
                }
                "PositionalCorrection" => {
                    assert_eq!(result.solver_iterations, Some(1));
                    assert_eq!(result.relaxation_factor, None);
                }
                "JacobiPositionalCorrection_4" => {
                    assert_eq!(result.solver_iterations, Some(4));
                    assert_eq!(result.relaxation_factor, None);
                }
                "PBD_1" => assert_eq!(result.solver_iterations, Some(1)),
                "PBD_2" => assert_eq!(result.solver_iterations, Some(2)),
                "PBD_4" => assert_eq!(result.solver_iterations, Some(4)),
                "HardBody_4" => assert_eq!(result.solver_iterations, Some(4)),
                "HardBody_8" => assert_eq!(result.solver_iterations, Some(8)),
                "RelaxedPBD" => {
                    assert_eq!(result.solver_iterations, Some(4));
                    assert_eq!(result.relaxation_factor, Some(0.65));
                }
                _ => panic!("unexpected solver: {}", result.solver),
            }
            assert_eq!(result.detection.samples_ms.len(), 2);
            assert_eq!(result.resolution.samples_ms.len(), 2);
            assert!(result.processing_rate_fps_equivalent >= 0.0);
            assert_eq!(
                result.quality.persistent_initial_pairs + result.quality.resolved_initial_pairs,
                result.quality.collision_pairs
            );
            assert_eq!(
                result.quality.persistent_initial_pairs + result.quality.newly_created_pairs,
                result.quality.remaining_overlaps
            );
            assert!(result.estimated_agent_storage_bytes >= 32 * std::mem::size_of::<Agent>());
        }
    }

    #[test]
    fn timing_summary_uses_documented_ordered_sample_index() {
        let summary = summarize(vec![5.0, 1.0, 4.0, 2.0, 3.0]);
        assert_eq!(summary.samples_ms, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(summary.mean_ms, 3.0);
        assert_eq!(summary.p50_ms, 3.0);
        assert_eq!(summary.p95_ms, 5.0);
        assert_eq!(summary.p99_ms, 5.0);
    }

    #[test]
    fn rejects_invalid_relaxation_configuration() {
        for relaxation in [0.0, -0.1, 1.1, f32::NAN, f32::INFINITY] {
            let config = BenchmarkConfig {
                relaxation,
                ..BenchmarkConfig::default()
            };
            assert_eq!(
                run_benchmark(&config).unwrap_err(),
                BenchmarkError::InvalidConfiguration
            );
        }
    }

    #[test]
    fn rejects_invalid_benchmark_configuration() {
        let config = BenchmarkConfig {
            repetitions: 0,
            ..BenchmarkConfig::default()
        };
        assert_eq!(
            run_benchmark(&config).unwrap_err(),
            BenchmarkError::InvalidConfiguration
        );
    }
}
