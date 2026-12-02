//! End-to-end tests of the task format and harness, with two small families
//! defined here: list sum and list reverse. Their reference programs are
//! written in core syntax without the prelude.

use dc_core::{sexpr, Arena, Scheme, TermId};
use dc_eval::{apply, memory, Outcome, Value};
use dc_tasks::growth::{
    median_steps, GrowthError, GrowthFit, LogLogSlope, SizeOutcome, Sweep, DEFAULT_SIZES,
};
use dc_tasks::harness::{
    check_examples, check_gate, check_generated, check_input_sizes, measure, run_sweep,
    validate_family, CheckFailure, FamilyDefect, FuelPlan, HarnessConfig, Measurement, RunFailure,
    SizeRun, SweepError, DEFAULT_MAX_FUEL, DEFAULT_MAX_MEMORY,
};
use dc_tasks::rng::TaskRng;
use dc_tasks::task::{generate_input, Example, Gate, Inputs, TaskFamily};

// ---------------------------------------------------------------------------
// Families

fn random_ints(n: u64, rng: &mut TaskRng) -> Value {
    let xs: Vec<i64> = (0..n).map(|_| rng.int_in(-1000, 1000)).collect();
    Value::int_list(&xs)
}

fn ints_of(v: &Value) -> Vec<i64> {
    match v {
        Value::List(l) => l
            .iter()
            .map(|x| x.as_int().expect("an Int element"))
            .collect(),
        other => panic!("expected a list, got {other}"),
    }
}

struct ListSum;

impl TaskFamily for ListSum {
    fn name(&self) -> &str {
        "list-sum"
    }
    fn signature(&self) -> Scheme {
        "List Int -> Int".parse().unwrap()
    }
    fn description(&self) -> &str {
        "Return the sum of a list of integers."
    }
    fn examples(&self) -> Vec<Example> {
        vec![
            Example::new(vec![Value::int_list(&[])], Value::Int(0)),
            Example::new(vec![Value::int_list(&[1, 2, 3])], Value::Int(6)),
            Example::new(vec![Value::int_list(&[-4, 10])], Value::Int(6)),
        ]
    }
    fn generate(&self, n: u64, rng: &mut TaskRng) -> Inputs {
        vec![random_ints(n, rng)]
    }
    fn oracle(&self, inputs: &[Value]) -> Value {
        Value::Int(ints_of(&inputs[0]).iter().sum())
    }
}

struct ListReverse;

impl TaskFamily for ListReverse {
    fn name(&self) -> &str {
        "list-reverse"
    }
    fn signature(&self) -> Scheme {
        "List a -> List a".parse().unwrap()
    }
    fn description(&self) -> &str {
        "Reverse a list."
    }
    fn examples(&self) -> Vec<Example> {
        vec![
            Example::new(vec![Value::int_list(&[])], Value::int_list(&[])),
            Example::new(vec![Value::int_list(&[5])], Value::int_list(&[5])),
            Example::new(
                vec![Value::int_list(&[1, 2, 3])],
                Value::int_list(&[3, 2, 1]),
            ),
        ]
    }
    fn generate(&self, n: u64, rng: &mut TaskRng) -> Inputs {
        vec![random_ints(n, rng)]
    }
    fn oracle(&self, inputs: &[Value]) -> Value {
        match &inputs[0] {
            Value::List(l) => {
                let mut xs: Vec<Value> = l.iter().cloned().collect();
                xs.reverse();
                Value::list(xs)
            }
            other => panic!("expected a list, got {other}"),
        }
    }
}

/// The sum of the negative elements. A reference that adds only negative
/// elements takes more steps on inputs with more of them, so its step counts
/// differ between seeds at the same size.
struct ListNegSum;

impl TaskFamily for ListNegSum {
    fn name(&self) -> &str {
        "list-neg-sum"
    }
    fn signature(&self) -> Scheme {
        "List Int -> Int".parse().unwrap()
    }
    fn description(&self) -> &str {
        "Return the sum of the negative integers in a list."
    }
    fn examples(&self) -> Vec<Example> {
        vec![
            Example::new(vec![Value::int_list(&[])], Value::Int(0)),
            Example::new(vec![Value::int_list(&[1, -2, 3, -4])], Value::Int(-6)),
        ]
    }
    fn generate(&self, n: u64, rng: &mut TaskRng) -> Inputs {
        vec![random_ints(n, rng)]
    }
    fn oracle(&self, inputs: &[Value]) -> Value {
        Value::Int(ints_of(&inputs[0]).iter().filter(|&&x| x < 0).sum())
    }
}

// ---------------------------------------------------------------------------
// Programs

/// `foldl (\acc x -> if x < 0 then acc + x else acc) 0`.
const NEG_SUM: &str = "(lam (foldl (lam (lam (if (lt $0 0) (add $1 $0) $1))) 0 $0))";

/// `foldl (\acc x -> acc + x) 0`.
const SUM: &str = "(lam (foldl (lam (lam (add $1 $0))) 0 $0))";
/// Counts instead of summing: right on `[]`, wrong on `[1, 2, 3]`.
const SUM_COUNTS: &str = "(lam (foldl (lam (lam (add $1 1))) 0 $0))";
/// Sums lists of at most 10 elements and returns 0 for longer ones, so it
/// passes every example and fails every generated input.
const SUM_SHORT_ONLY: &str =
    "(lam (if (lt 10 (length $0)) 0 (foldl (lam (lam (add $1 $0))) 0 $0)))";
/// `foldl (\acc x -> x :: acc) []`: linear.
const REV: &str = "(lam (foldl (lam (lam (cons $0 $1))) nil $0))";
/// `foldr (\x acc -> acc ++ [x]) []` with `++` as a `foldr`: quadratic.
const REV_QUADRATIC: &str = "(lam (foldr (lam (lam (foldr cons (cons $1 nil) $0))) nil $0))";
/// The identity: right on `[]` and `[5]`, wrong on `[1, 2, 3]`.
const REV_IDENTITY: &str = "(lam $0)";
/// Reverses, but only lists of `Int`: too specific for `List a -> List a`.
const REV_INT_ONLY: &str = "(lam (foldl (lam (lam (cons (add $0 0) $1))) nil $0))";

fn parse(arena: &mut Arena, src: &str) -> TermId {
    sexpr::parse(arena, src).unwrap()
}

/// A config whose example and global caps keep a runaway test small.
fn config() -> HarnessConfig {
    HarnessConfig {
        max_fuel: 50_000_000,
        ..HarnessConfig::default()
    }
}

// ---------------------------------------------------------------------------
// The format

#[test]
fn default_config_follows_the_spec() {
    let c = HarnessConfig::default();
    assert_eq!((c.seeds, c.fuel_multiplier), (5, 10));
    assert_eq!(ListSum.sizes(), DEFAULT_SIZES.to_vec());
}

/// Runaway candidates of type `List Int -> Int`, one for each way a run was
/// found to fill memory (bead dreamcounter-a3db93), with the bytes each holds
/// per step when nothing stops it.
const RUNAWAYS: [(&str, u64); 3] = [
    // array_tabulate: about 32 bytes per step.
    (
        "(lam (array_size (array_tabulate 1000000000000 (lam $0))))",
        32,
    ),
    // unfold: about 16 bytes per step.
    (
        "(lam (length (unfold (lam (some (pair $0 (add $0 1)))) 0)))",
        16,
    ),
    // A loop that keeps every array_set version of an 8192-element array:
    // about 300 bytes per step.
    (
        "(lam (array_size (fst (loop 1000000000 (pair (array_tabulate 8192 (lam 0)) nil) \
         (lam (lam (pair (array_set (fst $0) (mod $1 8192) $1) (cons (fst $0) (snd $0)))))))))",
        300,
    ),
];

/// How far above `max_memory` one run's heap can get: `dc-eval`'s
/// `tests/memory.rs` asserts the same bound on each kind of runaway program.
const MEMORY_SLACK: u64 = 64 << 10;

#[test]
fn default_limits_bound_one_runaway_run() {
    // One run's heap, beyond its inputs, is at most `max_memory` plus what
    // one step allocates unchecked: the evaluator checks the limit before
    // each step and before each buffer a step grows with its data. Fuel alone does not bound it:
    // at the default fuel cap the array_set runaway would hold about 15 GB.
    let c = HarnessConfig::default();
    assert_eq!(DEFAULT_MAX_MEMORY, 512 << 20);
    assert_eq!(c.max_memory, DEFAULT_MAX_MEMORY);
    assert_eq!(c.max_fuel, DEFAULT_MAX_FUEL);
    assert!(c.example_fuel <= c.max_fuel);
    let (_, worst) = RUNAWAYS[2];
    assert!(c.max_fuel * worst > 5 * c.max_memory);

    // The same bound at a limit small enough for a test: each runaway
    // candidate, given fuel to hold many times the limit, stops at the
    // limit through the harness, and its measured peak is within the slack.
    let limit: u64 = 12 << 20;
    let small = HarnessConfig {
        max_memory: limit,
        ..HarnessConfig::default()
    };
    for (src, per_step) in RUNAWAYS {
        let mut arena = Arena::new();
        let p = parse(&mut arena, src);
        let example_fuel = 8 * limit / per_step;
        let c = HarnessConfig {
            example_fuel,
            ..small
        };
        let base = memory::live_bytes();
        memory::reset_peak();
        let got = check_examples(&ListSum, &arena, p, &c);
        let peak = u64::try_from(memory::peak_bytes() - base).unwrap_or(0);
        assert!(
            matches!(
                got,
                Err(CheckFailure::Example {
                    failure: RunFailure::MemoryLimit { limit: l },
                    ..
                }) if l == limit
            ),
            "{src}: {got:?}"
        );
        assert!(
            peak <= limit + MEMORY_SLACK,
            "{src}: peak {peak} B, limit {limit} B"
        );
    }
}

#[test]
fn a_run_over_the_memory_limit_in_a_sweep_counts_as_a_timeout() {
    // Sums lists shorter than 512 and runs away on longer ones.
    let src = "(lam (if (lt (length $0) 512) (foldl (lam (lam (add $1 $0))) 0 $0) \
               (array_size (array_tabulate 1000000000000 (lam $0)))))";
    let mut arena = Arena::new();
    let p = parse(&mut arena, src);
    let c = HarnessConfig {
        max_memory: 12 << 20,
        ..config()
    };
    let plan = FuelPlan::uniform(&ListSum, c.max_fuel, &c);
    let passed = check_examples(&ListSum, &arena, p, &c).unwrap();
    let report = run_sweep(&ListSum, &arena, &passed, &plan, &c).unwrap();
    let last = report.records.last().unwrap();
    assert!(
        matches!(
            last.run,
            SizeRun::Failed {
                failure: RunFailure::MemoryLimit { limit },
                ..
            } if limit == 12 << 20
        ),
        "{last:?}"
    );
    assert_eq!(
        report.sweep.observations().last().unwrap().outcome,
        SizeOutcome::TimedOut
    );
    assert!(matches!(report.records[0].run, SizeRun::Completed { .. }));
    assert_eq!(report.first_incorrect(), None);
}

#[test]
fn default_gate_cap_is_one_chosen_for_the_chain_gate() {
    // A run on a gate input has its own cap, `max_gate_fuel`, chosen for the
    // chain family's gate (decision D28). At 16 bytes per step it lets a
    // runaway `unfold` take about 8 GB, and other programs take more per
    // step (see `DEFAULT_MAX_GATE_FUEL`). This test only pins the value, so
    // that a change to it is deliberate; it does not bound memory.
    let c = HarnessConfig::default();
    assert_eq!(c.max_gate_fuel, 500_000_000);
    assert!(c.max_fuel <= c.max_gate_fuel);
}

#[test]
fn generator_is_deterministic_in_size_and_seed() {
    for n in [16, 1024] {
        for seed in 0..5 {
            let a = generate_input(&ListSum, n, seed);
            let b = generate_input(&ListSum, n, seed);
            assert_eq!(a, b, "n = {n}, seed = {seed}");
            let xs = ints_of(&a[0]);
            assert_eq!(xs.len() as u64, n);
            assert!(xs.iter().all(|x| (-1000..=1000).contains(x)));
        }
        assert_ne!(
            generate_input(&ListSum, n, 0),
            generate_input(&ListSum, n, 1)
        );
    }
}

// ---------------------------------------------------------------------------
// Correctness checks

#[test]
fn oracle_agrees_with_the_reference_programs() {
    let mut arena = Arena::new();
    let sum = parse(&mut arena, SUM);
    let rev = parse(&mut arena, REV);
    let rev2 = parse(&mut arena, REV_QUADRATIC);
    let c = config();
    check_generated(&ListSum, &arena, sum, &DEFAULT_SIZES, &c).unwrap();
    check_generated(&ListReverse, &arena, rev, &DEFAULT_SIZES, &c).unwrap();
    check_generated(&ListReverse, &arena, rev2, &[16, 64, 256], &c).unwrap();
}

#[test]
fn oracle_check_rejects_a_program_that_only_fits_the_examples() {
    let mut arena = Arena::new();
    let p = parse(&mut arena, SUM_SHORT_ONLY);
    let c = config();
    assert!(check_examples(&ListSum, &arena, p, &c).is_ok());
    match check_generated(&ListSum, &arena, p, &[16, 32], &c) {
        Err(CheckFailure::Generated {
            n: 16,
            seed: 0,
            failure: RunFailure::WrongOutput { actual, .. },
        }) => assert_eq!(*actual, Value::Int(0)),
        other => panic!("expected a wrong output at n = 16, seed 0; got {other:?}"),
    }
}

#[test]
fn examples_gate_rejects_wrong_and_ill_typed_programs() {
    let mut arena = Arena::new();
    let c = config();
    let counts = parse(&mut arena, SUM_COUNTS);
    match check_examples(&ListSum, &arena, counts, &c) {
        Err(CheckFailure::Example {
            index: 1,
            failure: RunFailure::WrongOutput { expected, actual },
        }) => assert_eq!((*expected, *actual), (Value::Int(6), Value::Int(3))),
        other => panic!("expected example 1 to fail; got {other:?}"),
    }
    let identity = parse(&mut arena, REV_IDENTITY);
    assert!(matches!(
        check_examples(&ListReverse, &arena, identity, &c),
        Err(CheckFailure::Example { index: 2, .. })
    ));
    // Right on every example, but its type is `List Int -> List Int`.
    let int_only = parse(&mut arena, REV_INT_ONLY);
    assert!(matches!(
        check_examples(&ListReverse, &arena, int_only, &c),
        Err(CheckFailure::Type(_))
    ));
    let sum = parse(&mut arena, SUM);
    assert!(matches!(
        check_examples(&ListReverse, &arena, sum, &c),
        Err(CheckFailure::Type(_))
    ));
    let rev = parse(&mut arena, REV);
    let passed = check_examples(&ListReverse, &arena, rev, &c).unwrap();
    assert_eq!(passed.program(), rev);
}

#[test]
fn example_fuel_bounds_a_runaway_candidate() {
    // `unfold` that never stops: `unfold (\s -> some (s, s)) 0`, ignoring the input.
    let mut arena = Arena::new();
    let p = parse(
        &mut arena,
        "(lam (foldl (lam (lam $1)) 0 (unfold (lam (some (pair $0 $0))) 0)))",
    );
    let c = HarnessConfig {
        example_fuel: 10_000,
        ..config()
    };
    match check_examples(&ListSum, &arena, p, &c) {
        Err(CheckFailure::Example {
            index: 0,
            failure: RunFailure::Timeout { fuel: 10_000 },
        }) => {}
        other => panic!("expected a timeout on example 0; got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Fuel plans and sweeps

fn alpha(fit: &GrowthFit) -> f64 {
    fit.alpha().expect("an exponent")
}

#[test]
fn reference_fuel_is_ten_times_the_reference_steps() {
    let mut arena = Arena::new();
    let rev = parse(&mut arena, REV);
    let plan = FuelPlan::from_reference(&ListReverse, &arena, rev, &config()).unwrap();
    let sizes: Vec<u64> = plan.sizes().iter().map(|s| s.n).collect();
    assert_eq!(sizes, DEFAULT_SIZES.to_vec());
    for s in plan.sizes() {
        let r = s.reference_steps.expect("the reference finishes");
        assert!(r > s.n, "reference steps {r} at n = {}", s.n);
        assert_eq!(s.fuel, 10 * r);
    }
}

#[test]
fn linear_program_has_slope_near_one() {
    let mut arena = Arena::new();
    let rev = parse(&mut arena, REV);
    let c = config();
    let plan = FuelPlan::from_reference(&ListReverse, &arena, rev, &c).unwrap();
    let passed = check_examples(&ListReverse, &arena, rev, &c).unwrap();
    let report = run_sweep(&ListReverse, &arena, &passed, &plan, &c).unwrap();
    assert_eq!(report.records.len(), DEFAULT_SIZES.len());
    for r in &report.records {
        match &r.run {
            SizeRun::Completed { steps } => assert_eq!(steps.len(), 5),
            other => panic!("n = {}: {other:?}", r.n),
        }
    }
    let fit = LogLogSlope::default().fit(&report.sweep).unwrap();
    assert!((fit.alpha - 1.0).abs() < 0.05, "alpha = {}", fit.alpha);
}

#[test]
fn quadratic_program_has_slope_near_two() {
    let mut arena = Arena::new();
    let rev2 = parse(&mut arena, REV_QUADRATIC);
    let c = config();
    let plan = FuelPlan::uniform(&ListReverse, c.max_fuel, &c);
    let passed = check_examples(&ListReverse, &arena, rev2, &c).unwrap();
    let report = run_sweep(&ListReverse, &arena, &passed, &plan, &c).unwrap();
    let fit = LogLogSlope::default().fit(&report.sweep).unwrap();
    assert!((fit.alpha - 2.0).abs() < 0.08, "alpha = {}", fit.alpha);
}

#[test]
fn quadratic_program_times_out_under_a_linear_reference_and_is_recorded() {
    let mut arena = Arena::new();
    let rev = parse(&mut arena, REV);
    let rev2 = parse(&mut arena, REV_QUADRATIC);
    let c = config();
    let plan = FuelPlan::from_reference(&ListReverse, &arena, rev, &c).unwrap();
    let passed = check_examples(&ListReverse, &arena, rev2, &c).unwrap();
    let report = run_sweep(&ListReverse, &arena, &passed, &plan, &c).unwrap();
    // Every size is recorded, small ones completed and the largest timed out.
    assert_eq!(report.records.len(), DEFAULT_SIZES.len());
    assert!(matches!(report.records[0].run, SizeRun::Completed { .. }));
    let last = report.records.last().unwrap();
    assert!(
        matches!(
            last.run,
            SizeRun::Failed {
                failure: RunFailure::Timeout { .. },
                ..
            }
        ),
        "{last:?}"
    );
    assert_eq!(
        report.sweep.observations().last().unwrap().outcome,
        SizeOutcome::TimedOut
    );
    assert!(matches!(
        LogLogSlope::default().fit(&report.sweep),
        Err(GrowthError::IncompleteWindow { .. })
    ));
}

#[test]
fn too_small_global_cap_records_timeouts_per_size() {
    let mut arena = Arena::new();
    let sum = parse(&mut arena, SUM);
    let c = HarnessConfig {
        max_fuel: 1000,
        ..config()
    };
    let plan = FuelPlan::from_reference(&ListSum, &arena, sum, &c).unwrap();
    assert!(plan.sizes().iter().all(|s| s.fuel <= 1000));
    let passed = check_examples(&ListSum, &arena, sum, &c).unwrap();
    let report = run_sweep(&ListSum, &arena, &passed, &plan, &c).unwrap();
    let mut completed = 0;
    let mut timed_out = 0;
    for (r, s) in report.records.iter().zip(plan.sizes()) {
        assert_eq!(r.fuel, s.fuel);
        match &r.run {
            SizeRun::Completed { steps } => {
                completed += 1;
                assert!(steps.iter().all(|&x| x <= 1000));
            }
            SizeRun::Failed {
                failure: RunFailure::Timeout { fuel },
                ..
            } => {
                timed_out += 1;
                assert_eq!(*fuel, 1000);
                // The reference itself could not finish under the cap.
                assert_eq!(s.reference_steps, None);
            }
            other => panic!("n = {}: {other:?}", r.n),
        }
    }
    assert!(completed > 0 && timed_out > 0, "{completed} / {timed_out}");
}

#[test]
fn wrong_outputs_in_the_sweep_are_recorded_as_errors() {
    let mut arena = Arena::new();
    let sum = parse(&mut arena, SUM);
    let short = parse(&mut arena, SUM_SHORT_ONLY);
    let c = config();
    let plan = FuelPlan::from_reference(&ListSum, &arena, sum, &c).unwrap();
    let passed = check_examples(&ListSum, &arena, short, &c).unwrap();
    let report = run_sweep(&ListSum, &arena, &passed, &plan, &c).unwrap();
    assert_eq!(report.records.len(), DEFAULT_SIZES.len());
    assert_eq!(report.sweep.observations().len(), DEFAULT_SIZES.len());
    for (r, o) in report.records.iter().zip(report.sweep.observations()) {
        assert!(
            matches!(
                r.run,
                SizeRun::Failed {
                    seed: 0,
                    failure: RunFailure::WrongOutput { .. }
                }
            ),
            "{r:?}"
        );
        assert_eq!(o.outcome, SizeOutcome::Errored);
    }
}

#[test]
fn sweep_is_deterministic() {
    let mut arena = Arena::new();
    let rev = parse(&mut arena, REV);
    let c = config();
    let plan = FuelPlan::from_reference(&ListReverse, &arena, rev, &c).unwrap();
    let passed = check_examples(&ListReverse, &arena, rev, &c).unwrap();
    let a = run_sweep(&ListReverse, &arena, &passed, &plan, &c).unwrap();
    let b = run_sweep(&ListReverse, &arena, &passed, &plan, &c).unwrap();
    assert_eq!(a.records.len(), DEFAULT_SIZES.len());
    assert_eq!(a, b);
    assert!(plan.sizes().iter().all(|s| s.reference_steps.is_some()));
    let plan_again = FuelPlan::from_reference(&ListReverse, &arena, rev, &c).unwrap();
    assert_eq!(plan, plan_again);
}

#[test]
fn a_broken_reference_is_rejected() {
    let mut arena = Arena::new();
    let short = parse(&mut arena, SUM_SHORT_ONLY);
    assert!(matches!(
        FuelPlan::from_reference(&ListSum, &arena, short, &config()),
        Err(CheckFailure::Generated { n: 16, .. })
    ));
}

#[test]
fn measure_runs_the_whole_pipeline_and_gates_on_examples() {
    let mut arena = Arena::new();
    let sum = parse(&mut arena, SUM);
    let counts = parse(&mut arena, SUM_COUNTS);
    let c = config();
    let plan = FuelPlan::from_reference(&ListSum, &arena, sum, &c).unwrap();
    let est = LogLogSlope::default();
    match measure(&ListSum, &arena, sum, &plan, &est, &c).unwrap() {
        Measurement::Measured { report, fit } => {
            assert_eq!(report.records.len(), DEFAULT_SIZES.len());
            let a = alpha(&fit.unwrap());
            assert!((a - 1.0).abs() < 0.05, "alpha = {a}");
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        measure(&ListSum, &arena, counts, &plan, &est, &c).unwrap(),
        Measurement::Rejected(CheckFailure::Example { index: 1, .. })
    ));
}

/// Sums correctly, except that it returns 0 for lists of 4 to 99 elements:
/// right on every example, wrong at n = 16, 32 and 64, which lie below the
/// default fit window, and right at every size inside it.
const SUM_WRONG_BELOW_WINDOW: &str = "(lam (if (lt 3 (length $0)) \
     (if (lt (length $0) 100) 0 (foldl (lam (lam (add $1 $0))) 0 $0)) \
     (foldl (lam (lam (add $1 $0))) 0 $0)))";

#[test]
fn measure_rejects_wrong_outputs_even_below_the_fit_window() {
    let mut arena = Arena::new();
    let sum = parse(&mut arena, SUM);
    let wrong = parse(&mut arena, SUM_WRONG_BELOW_WINDOW);
    let c = config();
    let plan = FuelPlan::from_reference(&ListSum, &arena, sum, &c).unwrap();
    let est = LogLogSlope::default();
    match measure(&ListSum, &arena, wrong, &plan, &est, &c).unwrap() {
        Measurement::Incorrect {
            report,
            n: 16,
            seed: 0,
            failure: RunFailure::WrongOutput { actual, .. },
        } => {
            assert_eq!(*actual, Value::Int(0));
            // The whole sweep is still recorded.
            assert_eq!(report.records.len(), DEFAULT_SIZES.len());
            let errored: Vec<u64> = report
                .sweep
                .observations()
                .iter()
                .filter(|o| o.outcome == SizeOutcome::Errored)
                .map(|o| o.n)
                .collect();
            assert_eq!(errored, vec![16, 32, 64]);
        }
        other => panic!("expected Incorrect at n = 16, seed 0; got {other:?}"),
    }
}

#[test]
fn measure_still_fits_when_only_timeouts_occur() {
    // A timeout is recorded, not a failure (spec §9): the quadratic reverse
    // under a linear reference times out at large sizes and is Measured, with
    // the estimator refusing over its incomplete window.
    let mut arena = Arena::new();
    let rev = parse(&mut arena, REV);
    let rev2 = parse(&mut arena, REV_QUADRATIC);
    let c = config();
    let plan = FuelPlan::from_reference(&ListReverse, &arena, rev, &c).unwrap();
    let est = LogLogSlope::default();
    match measure(&ListReverse, &arena, rev2, &plan, &est, &c).unwrap() {
        Measurement::Measured { fit, .. } => {
            assert!(matches!(fit, Err(GrowthError::IncompleteWindow { .. })))
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn sweep_refuses_a_token_or_plan_from_another_family_or_seed_count() {
    let mut arena = Arena::new();
    let sum = parse(&mut arena, SUM);
    let neg = parse(&mut arena, NEG_SUM);
    let c = config();
    let sum_plan = FuelPlan::from_reference(&ListSum, &arena, sum, &c).unwrap();
    let neg_plan = FuelPlan::from_reference(&ListNegSum, &arena, neg, &c).unwrap();
    let sum_passed = check_examples(&ListSum, &arena, sum, &c).unwrap();
    let neg_passed = check_examples(&ListNegSum, &arena, neg, &c).unwrap();
    let wrong_family = SweepError::WrongFamily {
        expected: "list-neg-sum".to_string(),
        found: "list-sum".to_string(),
    };
    // Examples passed for list-sum, swept as list-neg-sum.
    assert_eq!(
        run_sweep(&ListNegSum, &arena, &sum_passed, &neg_plan, &c),
        Err(wrong_family.clone())
    );
    // A plan made for list-sum, used for list-neg-sum.
    assert_eq!(
        run_sweep(&ListNegSum, &arena, &neg_passed, &sum_plan, &c),
        Err(wrong_family.clone())
    );
    let est = LogLogSlope::default();
    assert_eq!(
        measure(&ListNegSum, &arena, neg, &sum_plan, &est, &c),
        Err(wrong_family)
    );
    // A plan made with 5 seeds, swept with 3.
    let three = HarnessConfig { seeds: 3, ..c };
    assert_eq!(
        run_sweep(&ListNegSum, &arena, &neg_passed, &neg_plan, &three),
        Err(SweepError::SeedsMismatch { plan: 5, config: 3 })
    );
    assert!(run_sweep(&ListNegSum, &arena, &neg_passed, &neg_plan, &c).is_ok());
}

/// The exact steps of `program` on each seed's input at size `n`, run
/// directly on the evaluator rather than through the harness.
fn direct_steps<F: TaskFamily>(family: &F, arena: &Arena, program: TermId, n: u64) -> Vec<u64> {
    (0..5)
        .map(|seed| {
            let inputs = generate_input(family, n, seed);
            match apply(arena, program, &inputs, u64::MAX) {
                Outcome::Value(v, steps) => {
                    assert_eq!(v, family.oracle(&inputs));
                    steps
                }
                other => panic!("n = {n}, seed = {seed}: {other:?}"),
            }
        })
        .collect()
}

#[test]
fn sweep_runs_every_seed_and_fuel_covers_the_slowest_reference_run() {
    let mut arena = Arena::new();
    let neg = parse(&mut arena, NEG_SUM);
    let c = config();
    let plan = FuelPlan::from_reference(&ListNegSum, &arena, neg, &c).unwrap();
    let passed = check_examples(&ListNegSum, &arena, neg, &c).unwrap();
    let report = run_sweep(&ListNegSum, &arena, &passed, &plan, &c).unwrap();
    // The steps below are compared seed by seed, so the sweep may say so.
    assert!(report.sweep.is_in_seed_order());
    let mut medians = Vec::new();
    for ((r, o), s) in report
        .records
        .iter()
        .zip(report.sweep.observations())
        .zip(plan.sizes())
    {
        let expected = direct_steps(&ListNegSum, &arena, neg, r.n);
        let min = *expected.iter().min().unwrap();
        let max = *expected.iter().max().unwrap();
        // The family must make the seeds differ, or this test proves nothing.
        assert!(min < max, "n = {}: steps {expected:?} do not vary", r.n);
        assert_eq!(
            r.run,
            SizeRun::Completed {
                steps: expected.clone()
            }
        );
        assert_eq!(
            o.outcome,
            SizeOutcome::Completed {
                steps: expected.clone()
            }
        );
        assert_eq!(s.reference_steps, Some(max), "n = {}", r.n);
        assert_eq!(s.fuel, 10 * max, "n = {}", r.n);
        medians.push((r.n, median_steps(&expected).unwrap()));
    }
    assert_eq!(report.sweep.medians(), medians);
    let from_medians = Sweep::from_fn(&DEFAULT_SIZES, |n| {
        medians.iter().find(|&&(m, _)| m == n).unwrap().1
    })
    .unwrap();
    let est = LogLogSlope::default();
    assert_eq!(
        est.fit(&report.sweep).unwrap(),
        est.fit(&from_medians).unwrap()
    );
}

// ---------------------------------------------------------------------------
// Family validation

/// The length of a family's single list input.
fn list_len(inputs: &[Value]) -> u64 {
    match inputs {
        [Value::List(l)] => l.len(),
        other => panic!("expected one list input, got {other:?}"),
    }
}

#[test]
fn the_families_here_are_valid() {
    let c = config();
    let families: [&dyn TaskFamily; 3] = [&ListSum, &ListReverse, &ListNegSum];
    for f in families {
        assert_eq!(validate_family(f, &c), Ok(()), "{}", f.name());
        assert_eq!(
            check_input_sizes(f, c.seeds, list_len),
            Ok(()),
            "{}",
            f.name()
        );
    }
}

/// [`ListSum`] with one part of its definition replaced, to check that each
/// defect is caught.
#[derive(Default)]
struct BrokenSum {
    sizes: Option<Vec<u64>>,
    examples: Option<Vec<Example>>,
    /// Generate one element fewer than asked.
    short: bool,
    /// Generate from a counter shared between calls instead of the rng.
    impure: bool,
    counter: std::cell::Cell<i64>,
    /// Generate from seed 0 whatever the seed asked for.
    seedless: bool,
    /// Make the oracle panic on a list of length 3.
    panicky_oracle: bool,
}

impl TaskFamily for BrokenSum {
    fn name(&self) -> &str {
        "broken-sum"
    }
    fn signature(&self) -> Scheme {
        ListSum.signature()
    }
    fn description(&self) -> &str {
        ListSum.description()
    }
    fn examples(&self) -> Vec<Example> {
        self.examples.clone().unwrap_or_else(|| ListSum.examples())
    }
    fn generate(&self, n: u64, rng: &mut TaskRng) -> Inputs {
        if self.impure {
            let k = self.counter.get() + 1;
            self.counter.set(k);
            return vec![Value::int_list(&vec![k; n as usize])];
        }
        if self.seedless {
            return ListSum.generate(n, &mut TaskRng::new(n, 0));
        }
        let m = if self.short { n.saturating_sub(1) } else { n };
        ListSum.generate(m, rng)
    }
    fn oracle(&self, inputs: &[Value]) -> Value {
        if self.panicky_oracle && ints_of(&inputs[0]).len() == 3 {
            panic!("oracle cannot sum three");
        }
        ListSum.oracle(inputs)
    }
    fn sizes(&self) -> Vec<u64> {
        self.sizes.clone().unwrap_or_else(|| ListSum.sizes())
    }
}

#[test]
fn validation_rejects_bad_sizes() {
    let c = config();
    for sizes in [
        vec![16, 64, 32, 128, 256],
        vec![0, 16, 32, 64, 128],
        vec![16, 32, 32, 64, 128],
    ] {
        let f = BrokenSum {
            sizes: Some(sizes.clone()),
            ..BrokenSum::default()
        };
        assert_eq!(
            validate_family(&f, &c),
            Err(FamilyDefect::BadSizes { sizes })
        );
    }
}

#[test]
fn validation_rejects_a_sweep_too_short_to_fit() {
    // Four sizes: the upper half is two, and estimator B needs three.
    let f = BrokenSum {
        sizes: Some(vec![16, 32, 64, 128]),
        ..BrokenSum::default()
    };
    assert_eq!(
        validate_family(&f, &config()),
        Err(FamilyDefect::WindowTooSmall {
            points: 2,
            needed: 3
        })
    );
    // Five sizes: the upper half is three.
    let f = BrokenSum {
        sizes: Some(vec![16, 32, 64, 128, 256]),
        ..BrokenSum::default()
    };
    assert_eq!(validate_family(&f, &config()), Ok(()));
}

#[test]
fn validation_rejects_missing_or_wrong_examples() {
    let c = config();
    let none = BrokenSum {
        examples: Some(vec![]),
        ..BrokenSum::default()
    };
    assert_eq!(validate_family(&none, &c), Err(FamilyDefect::NoExamples));
    let wrong = BrokenSum {
        examples: Some(vec![
            Example::new(vec![Value::int_list(&[1, 2])], Value::Int(3)),
            Example::new(vec![Value::int_list(&[1, 2, 3])], Value::Int(7)),
        ]),
        ..BrokenSum::default()
    };
    assert_eq!(
        validate_family(&wrong, &c),
        Err(FamilyDefect::ExampleDisagrees {
            index: 1,
            stated: Box::new(Value::Int(7)),
            oracle: Box::new(Value::Int(6)),
        })
    );
}

#[test]
fn validation_rejects_a_generator_that_does_not_repeat() {
    let f = BrokenSum {
        impure: true,
        ..BrokenSum::default()
    };
    assert_eq!(
        validate_family(&f, &config()),
        Err(FamilyDefect::NotDeterministic { n: 16, seed: 0 })
    );
}

#[test]
fn validation_reports_an_oracle_that_panics_on_an_example() {
    let f = BrokenSum {
        panicky_oracle: true,
        ..BrokenSum::default()
    };
    // ListSum's example 1 is [1, 2, 3].
    assert_eq!(
        validate_family(&f, &config()),
        Err(FamilyDefect::OraclePanicked {
            index: 1,
            message: "oracle cannot sum three".to_string(),
        })
    );
}

#[test]
fn validation_rejects_a_generator_that_ignores_its_seed() {
    let f = BrokenSum {
        seedless: true,
        ..BrokenSum::default()
    };
    assert_eq!(
        validate_family(&f, &config()),
        Err(FamilyDefect::IgnoresSeed { seeds: (0, 1) })
    );
}

#[test]
fn input_size_check_rejects_inputs_of_the_wrong_size() {
    let f = BrokenSum {
        short: true,
        ..BrokenSum::default()
    };
    // The definition is otherwise valid; only the measured size is wrong.
    assert_eq!(validate_family(&f, &config()), Ok(()));
    assert_eq!(
        check_input_sizes(&f, 5, list_len),
        Err(FamilyDefect::WrongInputSize {
            n: 16,
            seed: 0,
            actual: 15
        })
    );
}

#[test]
fn a_fuel_plan_refuses_a_defective_family() {
    let mut arena = Arena::new();
    let sum = parse(&mut arena, SUM);
    let f = BrokenSum {
        examples: Some(vec![]),
        ..BrokenSum::default()
    };
    assert_eq!(
        FuelPlan::from_reference(&f, &arena, sum, &config()),
        Err(CheckFailure::Family(FamilyDefect::NoExamples))
    );
}

// ---------------------------------------------------------------------------
// Gates (decision D25)

/// The size of [`GatedReverse`]'s gate.
const GATE_LEN: i64 = 1000;

/// [`ListReverse`] with a gate: a list of [`GATE_LEN`] elements and a fuel
/// of 20 steps per element, which the linear reverse (about 2 steps per
/// element) finishes and the quadratic one (about `n² / 2`) does not.
struct GatedReverse {
    /// What the gate states as the output: the right one, or a wrong one.
    right_output: bool,
}

impl TaskFamily for GatedReverse {
    fn name(&self) -> &str {
        "list-reverse-gated"
    }
    fn signature(&self) -> Scheme {
        ListReverse.signature()
    }
    fn description(&self) -> &str {
        ListReverse.description()
    }
    fn examples(&self) -> Vec<Example> {
        ListReverse.examples()
    }
    fn gate(&self) -> Option<Gate> {
        // A short input that every program here answers, then the long one.
        let inputs = [10, GATE_LEN]
            .into_iter()
            .map(|len| {
                let xs: Vec<i64> = (0..len).collect();
                let out: Vec<i64> = if self.right_output {
                    xs.iter().rev().copied().collect()
                } else {
                    xs.clone()
                };
                Example::new(vec![Value::int_list(&xs)], Value::int_list(&out))
            })
            .collect();
        Some(Gate {
            inputs,
            fuel: 20 * GATE_LEN as u64,
        })
    }
    fn generate(&self, n: u64, rng: &mut TaskRng) -> Inputs {
        ListReverse.generate(n, rng)
    }
    fn oracle(&self, inputs: &[Value]) -> Value {
        ListReverse.oracle(inputs)
    }
}

#[test]
fn the_gate_turns_away_a_program_that_passes_every_example() {
    let mut arena = Arena::new();
    let c = config();
    let gated = GatedReverse { right_output: true };
    let rev = parse(&mut arena, REV);
    let passed = check_examples(&gated, &arena, rev, &c).unwrap();
    let steps = check_gate(&gated, &arena, &passed, &c).unwrap();
    assert!(
        matches!(steps, Some(s) if s < 20 * GATE_LEN as u64),
        "{steps:?}"
    );
    // The quadratic reverse passes every example, and fails the gate only
    // because it runs out of the gate's fuel.
    let rev2 = parse(&mut arena, REV_QUADRATIC);
    let passed = check_examples(&gated, &arena, rev2, &c).unwrap();
    assert_eq!(
        check_gate(&gated, &arena, &passed, &c),
        Err(CheckFailure::Gate {
            index: 1,
            failure: RunFailure::Timeout {
                fuel: 20 * GATE_LEN as u64
            }
        })
    );
    // A program wrong on the gate alone fails it with a wrong output.
    let wrong_on_large = parse(
        &mut arena,
        "(lam (if (lt 100 (length $0)) $0 (foldl (lam (lam (cons $0 $1))) nil $0)))",
    );
    let passed = check_examples(&gated, &arena, wrong_on_large, &c).unwrap();
    assert!(matches!(
        check_gate(&gated, &arena, &passed, &c),
        Err(CheckFailure::Gate {
            index: 1,
            failure: RunFailure::WrongOutput { .. }
        })
    ));
    // A family with no gate has nothing to fail.
    let passed = check_examples(&ListReverse, &arena, rev2, &c).unwrap();
    assert_eq!(check_gate(&ListReverse, &arena, &passed, &c), Ok(None));
}

#[test]
fn the_gate_fuel_is_capped_by_the_gate_cap() {
    let mut arena = Arena::new();
    let c = HarnessConfig {
        max_gate_fuel: 500,
        ..config()
    };
    let gated = GatedReverse { right_output: true };
    let rev = parse(&mut arena, REV);
    let passed = check_examples(&gated, &arena, rev, &c).unwrap();
    assert_eq!(
        check_gate(&gated, &arena, &passed, &c),
        Err(CheckFailure::Gate {
            index: 1,
            failure: RunFailure::Timeout { fuel: 500 }
        })
    );
}

#[test]
fn the_gate_fuel_can_exceed_the_global_cap_up_to_the_gate_cap() {
    // The linear reverse needs about 2 steps per element, so about 2,000 on
    // the gate's long input: more than the global cap here, less than the
    // gate cap.
    let mut arena = Arena::new();
    let c = HarnessConfig {
        max_fuel: 500,
        example_fuel: 500,
        max_gate_fuel: 20 * GATE_LEN as u64,
        ..config()
    };
    let gated = GatedReverse { right_output: true };
    let rev = parse(&mut arena, REV);
    let passed = check_examples(&gated, &arena, rev, &c).unwrap();
    assert!(
        matches!(check_gate(&gated, &arena, &passed, &c), Ok(Some(s)) if s > 500),
        "{:?}",
        check_gate(&gated, &arena, &passed, &c)
    );
}

#[test]
fn a_fuel_plan_comes_from_a_reference_that_fails_the_gate() {
    // The naive reference sets the plan; the gate is there to turn it away.
    let mut arena = Arena::new();
    let c = config();
    let rev2 = parse(&mut arena, REV_QUADRATIC);
    let gated = GatedReverse { right_output: true };
    let plan = FuelPlan::from_reference(&gated, &arena, rev2, &c).unwrap();
    let plain = FuelPlan::from_reference(&ListReverse, &arena, rev2, &c).unwrap();
    assert_eq!(plan.sizes(), plain.sizes());
    // It still has to pass the examples.
    let identity = parse(&mut arena, REV_IDENTITY);
    assert!(matches!(
        FuelPlan::from_reference(&gated, &arena, identity, &c),
        Err(CheckFailure::Example { index: 2, .. })
    ));
}

#[test]
fn a_gate_that_disagrees_with_the_oracle_is_a_defect() {
    let c = config();
    assert_eq!(
        validate_family(&GatedReverse { right_output: true }, &c),
        Ok(())
    );
    match validate_family(
        &GatedReverse {
            right_output: false,
        },
        &c,
    ) {
        Err(FamilyDefect::ExampleDisagrees { index, .. }) => {
            assert_eq!(index, ListReverse.examples().len());
        }
        other => panic!("expected the gate to disagree; got {other:?}"),
    }
}

#[test]
fn fuel_plan_with_floor_raises_small_sizes_without_exceeding_top_size() {
    let mut arena = Arena::new();
    let rev = parse(&mut arena, REV);
    let plan = FuelPlan::from_reference(&ListReverse, &arena, rev, &config()).unwrap();
    let orig: Vec<u64> = plan.sizes().iter().map(|s| s.fuel).collect();
    let top = *orig.last().unwrap();
    assert!(orig[0] < top);

    // Zero floor is a no-op.
    assert_eq!(plan.clone().with_floor(0), plan);

    // Mid-range floor raises only sizes below it and keeps reference_steps.
    let mid = (orig[0] + top) / 2;
    let floored = plan.clone().with_floor(mid);
    for (s, o) in floored.sizes().iter().zip(plan.sizes()) {
        assert_eq!(s.n, o.n);
        assert_eq!(s.reference_steps, o.reference_steps);
        assert_eq!(s.fuel, o.fuel.max(mid));
    }
    assert!(floored.sizes().windows(2).all(|w| w[0].fuel <= w[1].fuel));

    // A floor above the top size caps at the top size.
    let capped = plan.with_floor(top.saturating_mul(10));
    assert!(capped.sizes().iter().all(|s| s.fuel == top));
}
