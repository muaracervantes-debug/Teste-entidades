use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use collision_lab::{
    CollisionDetector, CollisionPair, ScenarioConfig, ScenarioKind, World, WorldBounds,
};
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

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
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
    AllocationSnapshot {
        allocations: ALLOCATIONS.load(Ordering::Relaxed),
        reallocations: REALLOCATIONS.load(Ordering::Relaxed),
        deallocations: DEALLOCATIONS.load(Ordering::Relaxed),
        bytes_allocated: BYTES_ALLOCATED.load(Ordering::Relaxed),
        bytes_freed: BYTES_FREED.load(Ordering::Relaxed),
        peak_live_bytes_delta: PEAK_LIVE_BYTES
            .load(Ordering::Relaxed)
            .saturating_sub(baseline),
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
struct Timing {
    samples_ms: [f64; 15],
    mean_ms: f64,
    median_ms: f64,
    p90_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

#[derive(Debug, Clone, Copy, Serialize)]
struct SpatialCounts {
    occupied_cells: usize,
    total_insertions: usize,
    candidate_pairs: usize,
    confirmed_collisions: usize,
    max_cell_occupancy: usize,
}

#[derive(Serialize)]
struct CaseResult {
    scenario: String,
    agent_count: usize,
    cell_size: f32,
    strategy: String,
    warmup_runs: usize,
    repetitions: usize,
    timing: Timing,
    allocations: AllocationSnapshot,
    spatial_hash: SpatialCounts,
    matches_reference: bool,
}

#[derive(Clone, Copy)]
struct Bounds {
    min_x: i64,
    max_x: i64,
    min_y: i64,
    max_y: i64,
}

#[derive(Clone, Copy)]
enum Strategy {
    Hash2N,
    HashNQuarter,
    HashNEighth,
    HashNSixteenth,
    HashNThirtySecond,
    PrecountBuckets,
    ContiguousEntries,
}

impl Strategy {
    const ALL: [Self; 3] = [
        Self::HashNQuarter,
        Self::HashNSixteenth,
        Self::HashNThirtySecond,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Hash2N => "HashMap_2x_entities_current",
            Self::HashNQuarter => "HashMap_entities_over_4",
            Self::HashNEighth => "HashMap_entities_over_8",
            Self::HashNSixteenth => "HashMap_entities_over_16",
            Self::HashNThirtySecond => "HashMap_entities_over_32",
            Self::PrecountBuckets => "HashMap_precounted_bucket_capacity",
            Self::ContiguousEntries => "Contiguous_sorted_cell_entries",
        }
    }
}

fn cell_coord(value: f64, size: f64) -> i64 {
    (value / size).floor() as i64
}

fn calculate_bounds(world: &World, cell_size: f64) -> (Vec<Bounds>, usize) {
    let mut bounds = Vec::with_capacity(world.len());
    let mut insertions = 0usize;
    for agent in world.agents() {
        let x = f64::from(agent.position.x);
        let y = f64::from(agent.position.y);
        let r = f64::from(agent.radius);
        let b = Bounds {
            min_x: cell_coord(x - r, cell_size),
            max_x: cell_coord(x + r, cell_size),
            min_y: cell_coord(y - r, cell_size),
            max_y: cell_coord(y + r, cell_size),
        };
        insertions += ((b.max_x - b.min_x + 1) * (b.max_y - b.min_y + 1)) as usize;
        bounds.push(b);
    }
    (bounds, insertions)
}

fn for_each_cell(bounds: Bounds, mut f: impl FnMut((i64, i64))) {
    for x in bounds.min_x..=bounds.max_x {
        for y in bounds.min_y..=bounds.max_y {
            f((x, y));
        }
    }
}

fn overlaps(world: &World, a: usize, b: usize) -> bool {
    let lhs = &world.agents()[a];
    let rhs = &world.agents()[b];
    let dx = f64::from(lhs.position.x) - f64::from(rhs.position.x);
    let dy = f64::from(lhs.position.y) - f64::from(rhs.position.y);
    let radii = f64::from(lhs.radius) + f64::from(rhs.radius);
    dx * dx + dy * dy < radii * radii
}

fn append_group_pairs(
    world: &World,
    bounds: &[Bounds],
    cell: (i64, i64),
    indices: &[usize],
    pairs: &mut Vec<CollisionPair>,
    candidate_pairs: &mut usize,
) {
    for i in 0..indices.len() {
        for j in (i + 1)..indices.len() {
            let a = indices[i];
            let b = indices[j];
            let ba = bounds[a];
            let bb = bounds[b];
            if cell != (ba.min_x.max(bb.min_x), ba.min_y.max(bb.min_y)) {
                continue;
            }
            *candidate_pairs += 1;
            if overlaps(world, a, b) {
                pairs.push(CollisionPair { a, b });
            }
        }
    }
}

fn detect(
    world: &World,
    cell_size: f32,
    strategy: Strategy,
) -> (Vec<CollisionPair>, SpatialCounts) {
    let size = f64::from(cell_size);
    let (bounds, total_insertions) = calculate_bounds(world, size);
    let mut pairs = Vec::new();
    let mut candidate_pairs = 0usize;
    let mut occupied_cells = 0usize;
    let mut max_cell_occupancy = 0usize;

    match strategy {
        Strategy::Hash2N
        | Strategy::HashNQuarter
        | Strategy::HashNEighth
        | Strategy::HashNSixteenth
        | Strategy::HashNThirtySecond => {
            let capacity = match strategy {
                Strategy::Hash2N => world.len().saturating_mul(2),
                Strategy::HashNQuarter => world.len() / 4,
                Strategy::HashNEighth => world.len() / 8,
                Strategy::HashNSixteenth => world.len() / 16,
                Strategy::HashNThirtySecond => world.len() / 32,
                _ => unreachable!(),
            };
            let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(capacity);
            for (index, &b) in bounds.iter().enumerate() {
                for_each_cell(b, |cell| cells.entry(cell).or_default().push(index));
            }
            occupied_cells = cells.len();
            for (&cell, indices) in &cells {
                max_cell_occupancy = max_cell_occupancy.max(indices.len());
                append_group_pairs(
                    world,
                    &bounds,
                    cell,
                    indices,
                    &mut pairs,
                    &mut candidate_pairs,
                );
            }
        }
        Strategy::PrecountBuckets => {
            let mut counts: HashMap<(i64, i64), usize> =
                HashMap::with_capacity(world.len().saturating_mul(2));
            for &b in &bounds {
                for_each_cell(b, |cell| *counts.entry(cell).or_default() += 1);
            }
            occupied_cells = counts.len();
            let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(counts.len());
            for (cell, count) in counts {
                cells.insert(cell, Vec::with_capacity(count));
            }
            for (index, &b) in bounds.iter().enumerate() {
                for_each_cell(b, |cell| {
                    cells.get_mut(&cell).expect("counted cell").push(index)
                });
            }
            for (&cell, indices) in &cells {
                max_cell_occupancy = max_cell_occupancy.max(indices.len());
                append_group_pairs(
                    world,
                    &bounds,
                    cell,
                    indices,
                    &mut pairs,
                    &mut candidate_pairs,
                );
            }
        }
        Strategy::ContiguousEntries => {
            let mut entries: Vec<(i64, i64, usize)> = Vec::with_capacity(total_insertions);
            for (index, &b) in bounds.iter().enumerate() {
                for_each_cell(b, |(x, y)| entries.push((x, y, index)));
            }
            entries.sort_unstable();
            occupied_cells = entries
                .windows(2)
                .filter(|w| (w[0].0, w[0].1) != (w[1].0, w[1].1))
                .count()
                + usize::from(!entries.is_empty());
            let mut start = 0usize;
            while start < entries.len() {
                let cell = (entries[start].0, entries[start].1);
                let mut end = start + 1;
                while end < entries.len() && (entries[end].0, entries[end].1) == cell {
                    end += 1;
                }
                max_cell_occupancy = max_cell_occupancy.max(end - start);
                let group = &entries[start..end];
                for i in 0..group.len() {
                    for j in (i + 1)..group.len() {
                        let a = group[i].2;
                        let b = group[j].2;
                        let ba = bounds[a];
                        let bb = bounds[b];
                        if cell != (ba.min_x.max(bb.min_x), ba.min_y.max(bb.min_y)) {
                            continue;
                        }
                        candidate_pairs += 1;
                        if overlaps(world, a, b) {
                            pairs.push(CollisionPair { a, b });
                        }
                    }
                }
                start = end;
            }
        }
    }

    pairs.sort_unstable();
    let counts = SpatialCounts {
        occupied_cells,
        total_insertions,
        candidate_pairs,
        confirmed_collisions: pairs.len(),
        max_cell_occupancy,
    };
    (pairs, counts)
}

fn timing(samples: [f64; 15]) -> Timing {
    let mut sorted = samples;
    sorted.sort_by(f64::total_cmp);
    Timing {
        mean_ms: samples.iter().sum::<f64>() / samples.len() as f64,
        median_ms: sorted[7],
        p90_ms: sorted[13],
        min_ms: sorted[0],
        max_ms: sorted[14],
        samples_ms: samples,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("spatial-hash-storage-study.json"));
    let populations = [1_000usize, 10_000, 50_000, 100_000, 200_000];
    let scenarios = [
        ScenarioKind::InitialOverlap,
        ScenarioKind::HighDensity,
        ScenarioKind::UniformDistribution,
    ];
    let cell_size = 50.0f32;
    let mut results = Vec::with_capacity(scenarios.len() * populations.len() * Strategy::ALL.len());

    for (scenario_index, scenario) in scenarios.into_iter().enumerate() {
        for (population_index, &agent_count) in populations.iter().enumerate() {
            let extent = (agent_count as f32).sqrt() * 20.0 + 100.0;
            let world = scenario.generate(ScenarioConfig {
                agent_count,
                bounds: WorldBounds::new(Vec2::ZERO, Vec2::splat(extent))?,
                radius: 5.0,
                inverse_mass: 1.0,
                seed: 12_345,
            })?;
            let reference = collision_lab::SpatialHashDetector::new(cell_size)?.detect(&world)?;

            let mut strategies = Strategy::ALL;
            strategies.rotate_left((scenario_index + population_index) % Strategy::ALL.len());
            for strategy in strategies {
                let _ = detect(&world, cell_size, strategy);
                let mut samples = [0.0f64; 15];
                let mut last_snapshot = AllocationSnapshot {
                    allocations: 0,
                    reallocations: 0,
                    deallocations: 0,
                    bytes_allocated: 0,
                    bytes_freed: 0,
                    peak_live_bytes_delta: 0,
                };
                let mut last_counts = None;
                let mut matches_reference = true;

                for sample in &mut samples {
                    reset_counters();
                    let start = Instant::now();
                    let (pairs, counts) = detect(&world, cell_size, strategy);
                    *sample = start.elapsed().as_secs_f64() * 1_000.0;
                    matches_reference &= pairs == reference;
                    last_counts = Some(counts);
                    std::hint::black_box(pairs.len());
                    drop(pairs);
                    last_snapshot = snapshot();
                }

                results.push(CaseResult {
                    scenario: format!("{scenario:?}"),
                    agent_count,
                    cell_size,
                    strategy: strategy.name().to_owned(),
                    warmup_runs: 1,
                    repetitions: 15,
                    timing: timing(samples),
                    allocations: last_snapshot,
                    spatial_hash: last_counts.expect("fifteen samples were run"),
                    matches_reference,
                });
                println!(
                    "Concluido: {scenario:?}, {agent_count}, {}",
                    strategy.name()
                );
            }
        }
    }

    let case_count = results.len();
    let report = serde_json::json!({
        "format_version": 2,
        "methodology": "Final SpatialHash storage comparison; deterministic worlds; fixed cell_size 50; populations 1k, 10k, 50k, 100k and 200k; one warmup and fifteen timed repetitions; only HashMap capacities entities/4, entities/16 and entities/32; strategy order rotated deterministically between cases; no solver; world generation and reference detection excluded from measurements. Allocation counters are sampled on the final repetition.",
        "strategies": [
            "HashMap capacity entities/4 with per-cell Vec growth",
            "HashMap capacity entities/16 with per-cell Vec growth",
            "HashMap capacity entities/32 with per-cell Vec growth"
        ],
        "case_count": case_count,
        "results": results
    });
    fs::write(&output, serde_json::to_string_pretty(&report)?)?;
    println!("Estudo salvo em: {}", output.display());
    println!("Casos registrados: {case_count}");
    Ok(())
}
