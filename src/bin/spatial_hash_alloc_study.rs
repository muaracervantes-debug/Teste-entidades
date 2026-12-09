use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use collision_lab::{ScenarioConfig, ScenarioKind, SpatialHashDetector, WorldBounds};
use glam::Vec2;
use serde::Serialize;

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static REALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static DEALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static BYTES_ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static BYTES_FREED: AtomicUsize = AtomicUsize::new(0);
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static BASELINE_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

fn update_peak(value: usize) {
    let mut peak = PEAK_LIVE_BYTES.load(Ordering::Relaxed);
    while value > peak {
        match PEAK_LIVE_BYTES.compare_exchange_weak(
            peak,
            value,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(observed) => peak = observed,
        }
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            BYTES_ALLOCATED.fetch_add(layout.size(), Ordering::Relaxed);
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            update_peak(live);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            BYTES_ALLOCATED.fetch_add(layout.size(), Ordering::Relaxed);
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            update_peak(live);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        DEALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        BYTES_FREED.fetch_add(layout.size(), Ordering::Relaxed);
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            REALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            if new_size >= layout.size() {
                let delta = new_size - layout.size();
                BYTES_ALLOCATED.fetch_add(delta, Ordering::Relaxed);
                let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
                update_peak(live);
            } else {
                let delta = layout.size() - new_size;
                BYTES_FREED.fetch_add(delta, Ordering::Relaxed);
                LIVE_BYTES.fetch_sub(delta, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[derive(Debug, Clone, Copy, Serialize)]
struct AllocationSnapshot {
    allocations: usize,
    reallocations: usize,
    deallocations: usize,
    bytes_allocated: usize,
    bytes_freed: usize,
    peak_live_bytes_delta: usize,
}

fn reset_counters() {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    REALLOCATIONS.store(0, Ordering::Relaxed);
    DEALLOCATIONS.store(0, Ordering::Relaxed);
    BYTES_ALLOCATED.store(0, Ordering::Relaxed);
    BYTES_FREED.store(0, Ordering::Relaxed);
    let live = LIVE_BYTES.load(Ordering::Relaxed);
    BASELINE_LIVE_BYTES.store(live, Ordering::Relaxed);
    PEAK_LIVE_BYTES.store(live, Ordering::Relaxed);
}

fn snapshot() -> AllocationSnapshot {
    let baseline = BASELINE_LIVE_BYTES.load(Ordering::Relaxed);
    let peak = PEAK_LIVE_BYTES.load(Ordering::Relaxed);
    AllocationSnapshot {
        allocations: ALLOCATIONS.load(Ordering::Relaxed),
        reallocations: REALLOCATIONS.load(Ordering::Relaxed),
        deallocations: DEALLOCATIONS.load(Ordering::Relaxed),
        bytes_allocated: BYTES_ALLOCATED.load(Ordering::Relaxed),
        bytes_freed: BYTES_FREED.load(Ordering::Relaxed),
        peak_live_bytes_delta: peak.saturating_sub(baseline),
    }
}

#[derive(Serialize)]
struct CaseResult {
    scenario: String,
    agent_count: usize,
    cell_size: f32,
    warmup_runs: usize,
    repetitions: usize,
    measurements: Vec<AllocationSnapshot>,
    averages: AllocationSnapshot,
    spatial_hash: SpatialHashCounts,
}

#[derive(Serialize)]
struct SpatialHashCounts {
    occupied_cells: usize,
    total_insertions: usize,
    candidate_pairs: usize,
    confirmed_collisions: usize,
    max_cell_occupancy: usize,
}

fn average(measurements: &[AllocationSnapshot]) -> AllocationSnapshot {
    let n = measurements.len();
    let sum = |f: fn(&AllocationSnapshot) -> usize| {
        measurements.iter().map(f).sum::<usize>() / n
    };
    AllocationSnapshot {
        allocations: sum(|m| m.allocations),
        reallocations: sum(|m| m.reallocations),
        deallocations: sum(|m| m.deallocations),
        bytes_allocated: sum(|m| m.bytes_allocated),
        bytes_freed: sum(|m| m.bytes_freed),
        peak_live_bytes_delta: sum(|m| m.peak_live_bytes_delta),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("spatial-hash-allocations.json"));
    let populations = [1_000usize, 10_000, 50_000, 100_000];
    let scenarios = [
        ScenarioKind::InitialOverlap,
        ScenarioKind::HighDensity,
        ScenarioKind::UniformDistribution,
    ];
    let cell_size = 50.0f32;
    let repetitions = 5usize;
    let mut results = Vec::with_capacity(scenarios.len() * populations.len());

    for scenario in scenarios {
        for &agent_count in &populations {
            let extent = (agent_count as f32).sqrt() * 20.0 + 100.0;
            let bounds = WorldBounds::new(Vec2::ZERO, Vec2::splat(extent))?;
            let world = scenario.generate(ScenarioConfig {
                agent_count,
                bounds,
                radius: 5.0,
                inverse_mass: 1.0,
                seed: 12_345,
            })?;
            let detector = SpatialHashDetector::new(cell_size)?;

            for _ in 0..1 {
                std::hint::black_box(detector.detect_with_stats(&world)?);
            }

            let mut measurements = Vec::with_capacity(repetitions);
            let mut final_counts = None;
            for _ in 0..repetitions {
                reset_counters();
                let (pairs, stats) = detector.detect_with_stats(&world)?;
                std::hint::black_box(&pairs);
                final_counts = Some(SpatialHashCounts {
                    occupied_cells: stats.occupied_cells,
                    total_insertions: stats.total_insertions,
                    candidate_pairs: stats.candidate_pairs,
                    confirmed_collisions: stats.confirmed_collisions,
                    max_cell_occupancy: stats.max_cell_occupancy,
                });
                drop(pairs);
                measurements.push(snapshot());
            }

            results.push(CaseResult {
                scenario: format!("{scenario:?}"),
                agent_count,
                cell_size,
                warmup_runs: 1,
                repetitions,
                averages: average(&measurements),
                measurements,
                spatial_hash: final_counts.expect("five measurements were collected"),
            });
            println!("Concluido: {scenario:?} com {agent_count} entidades");
        }
    }

    let case_count = results.len();
    let report = serde_json::json!({
        "format_version": 1,
        "methodology": "Global allocator instrumentation isolated in this diagnostic binary; one warmup and five measured detections per case; world generation and JSON serialization excluded; cell_size fixed at 50; solver excluded.",
        "measurement_notes": {
            "allocations": "successful allocator alloc/alloc_zeroed calls during detection",
            "reallocations": "successful allocator realloc calls during detection",
            "deallocations": "dealloc calls during detection and release of returned collision pairs",
            "bytes_allocated": "requested bytes from alloc/alloc_zeroed plus positive realloc size deltas",
            "bytes_freed": "released bytes from dealloc plus negative realloc size deltas",
            "peak_live_bytes_delta": "peak additional live allocated bytes over the baseline at the start of each detection"
        },
        "case_count": results.len(),
        "results": results
    });
    fs::write(&output, serde_json::to_string_pretty(&report)?)?;
    println!("Estudo de alocacoes salvo em: {}", output.display());
    println!("Casos registrados: {case_count}");
    Ok(())
}
