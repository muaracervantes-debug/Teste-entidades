use collision_lab::{BenchmarkConfig, ScenarioKind, run_benchmark};

#[test]
fn benchmark_records_custom_relaxed_pbd_configuration() {
    let config = BenchmarkConfig {
        populations: vec![32],
        repetitions: 1,
        warmup_runs: 0,
        pbd_iterations: 7,
        relaxation: 0.42,
        ..BenchmarkConfig::default()
    };

    let report = run_benchmark(&config).unwrap();
    let relaxed = report
        .results
        .iter()
        .find(|result| result.solver == "RelaxedPBD")
        .unwrap();

    assert_eq!(relaxed.solver_iterations, Some(7));
    assert_eq!(relaxed.relaxation_factor, Some(0.42));
}

#[test]
fn benchmark_supports_all_three_static_comparison_scenarios() {
    let scenarios = [
        ScenarioKind::InitialOverlap,
        ScenarioKind::HighDensity,
        ScenarioKind::UniformDistribution,
    ];

    for scenario in scenarios {
        let config = BenchmarkConfig {
            populations: vec![32],
            scenario,
            repetitions: 1,
            warmup_runs: 0,
            ..BenchmarkConfig::default()
        };
        let report = run_benchmark(&config).unwrap();

        assert_eq!(report.results.len(), 9);
        assert!(
            report
                .results
                .iter()
                .all(|result| { result.scenario == format!("{scenario:?}") })
        );
    }
}
