use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::*;
use crate::state::{
    CostClass, CostVerdict, FailureKind, FrontierMember, LibraryEntry, ProgramCost, SizeCost,
    SizeFailure,
};
use crate::verify::{shipped_prelude, Verifier};

/// The fingerprint of the prelude the pilot run (bead dreamcounter-b1a2a8)
/// was made with. Its programs name prelude functions by position, so they
/// mean the same only under this prelude.
const PILOT_PRELUDE: u64 = 1_500_720_720_873_173_848;

fn entry(arity: u32, term: &str) -> LibraryEntry {
    LibraryEntry {
        arity,
        term: term.to_owned(),
        name: None,
        doc: None,
    }
}

/// The pilot run's library after iteration 1: entries 0 to 2 joined when
/// iteration 0 ended, 3 to 5 when iteration 1 did.
fn pilot_library() -> Vec<LibraryEntry> {
    vec![
        entry(2, "(lam (lam (mod (add $0 $1) 1000003)))"),
        entry(
            2,
            "(lam (lam (lam (let $0 (let (fst $0) (let (snd $1) (pair (add $1 (length \
             (lib_4294901765 $4 $0))) (cons $5 $0))))))))",
        ),
        entry(1, "(lam (add (length $0) 2))"),
        entry(
            1,
            "(lam (lam (lib_4294901767 (foldl (lam (lam (bfix (lib_2 $2) $3 (pair $1 $0)))) \
             nil $0))))",
        ),
        entry(1, "(lam (add $0 1))"),
        entry(2, "(lam (lam (lam (fst (foldr $1 (pair $2 nil) $0)))))"),
    ]
}

/// Frontier programs of the pilot run, as its journal holds them, with the
/// class estimator C should name.
const PILOT: [(&str, &str, CostClass); 6] = [
    // Iteration 0's frontiers.
    (
        "sorted-order/inversions",
        "(lam (fst (foldr (lam (lib_1 $0 (lam (lt $0 $1)))) (pair 0 nil) $0)))",
        CostClass::Quadratic,
    ),
    (
        "sorted-order/pair-sums",
        "(lam (lam (fst (foldr (lam (lib_1 $0 (lam (le (add $1 $0) $2)))) (pair 0 nil) $1))))",
        CostClass::Quadratic,
    ),
    (
        "collapse/cancel",
        "(lam (lib_4294901767 (foldl (lam (lam (list_case $1 (lam (cons $1 nil)) (lam (lam \
         (if (int_eq (add $1 $2) 0) $0 (cons $2 $3))))))) nil $0)))",
        CostClass::Linear,
    ),
    (
        "collapse/merge",
        "(let (lam (lam (bfix (lib_2 $1) (lam (lam (let $0 (let (fst $0) (let (snd $1) \
         (list_case $1 (lam (cons $1 nil)) (lam (lam (if (int_eq $1 $2) ($6 (pair $0 (add $2 \
         1))) (cons $2 $3)))))))))) (pair $1 $0)))) (lam (lib_4294901767 (foldl $1 nil $0))))",
        CostClass::Linear,
    ),
    // Iteration 1's, written with the abstractions Stitch found then.
    (
        "sorted-order/inversions",
        "(lib_5 0 (lam (lib_1 $0 (lam (lt $0 $1)))))",
        CostClass::Quadratic,
    ),
    (
        "collapse/absorb",
        "(lib_3 (lam (lam (let $0 (let (fst $0) (let (snd $1) (list_case $1 (lam (cons $1 \
         nil)) (lam (lam (if (le 2 (sub $1 $2)) ($6 (pair $0 (mod (add $1 $2) 10))) (cons $2 \
         $3)))))))))))",
        CostClass::Linear,
    ),
];

fn never() -> Limits<'static> {
    Limits {
        deadline: Instant::now() + Duration::from_secs(3600),
        cancel: None,
    }
}

fn verdict(cost: &ProgramCost) -> &CostVerdict {
    match cost {
        ProgramCost::Measured { verdict, .. } => verdict,
        other => panic!("not measured: {other:?}"),
    }
}

#[test]
fn the_pilot_runs_frontier_programs_get_the_expected_classes() {
    assert_eq!(
        shipped_prelude(),
        PILOT_PRELUDE,
        "the prelude changed, so the pilot's programs name other functions"
    );
    let v = Verifier::new(&pilot_library(), dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
    for (task, program, expected) in PILOT {
        let cost = measure_program(&v, task, program, &mut || false, "");
        assert_eq!(
            verdict(&cost),
            &CostVerdict::Class(expected),
            "{task}: {program}\n{cost:?}"
        );
        let ProgramCost::Measured { sizes, .. } = &cost else {
            unreachable!()
        };
        let plan = fuel_plan(task).unwrap();
        assert_eq!(sizes.len(), plan.sizes().len());
        for (size, planned) in sizes.iter().zip(plan.sizes()) {
            assert_eq!((size.n, size.fuel), (planned.n, planned.fuel));
            assert_eq!(
                size.steps.len() as u64,
                plan.seeds(),
                "{task} at {}",
                size.n
            );
            assert!(size.failed.is_none());
            let mut sorted = size.steps.clone();
            sorted.sort_unstable();
            // The lower median, as dc_tasks::growth::median_steps takes it.
            assert_eq!(size.median, Some(sorted[(sorted.len() - 1) / 2]));
        }
    }
}

#[test]
fn a_program_that_is_wrong_on_the_sweep_is_incorrect_not_measured() {
    // A wrong program that fails its examples is refused, so this one is
    // right below 64 elements, where the examples are, and wrong from 64.
    let v = Verifier::new(&[], dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
    let good = PILOT[2].1;
    let wrong = format!("(lam (if (lt (length $0) 64) ({good} $0) nil))");
    let cost = measure_program(&v, "collapse/cancel", &wrong, &mut || false, "");
    let ProgramCost::Incorrect { sizes, n, seed } = &cost else {
        panic!("{cost:?}");
    };
    assert_eq!((*n, *seed), (64, 0), "{sizes:?}");
    assert!(sizes[0].median.is_some());
}

/// The verifier's memory limit reaches the sweep. From 512 elements this
/// program also makes an array of 50,000 elements, about 1.6 MB: under the
/// default limit every size is measured, and under a limit of 1 MiB the
/// sizes from 512 stop at the memory limit.
#[test]
fn the_memory_limit_reaches_the_sweep() {
    let good = PILOT[2].1;
    let program = format!(
        "(lam (if (lt (length $0) 512) ({good} $0) \
         (if (lt 0 (array_size (array_tabulate 50000 (lam $0)))) ({good} $0) nil)))"
    );
    let roomy = Verifier::new(&[], dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
    let cost = measure_program(&roomy, "collapse/cancel", &program, &mut || false, "");
    let ProgramCost::Measured { sizes, .. } = &cost else {
        panic!("{cost:?}");
    };
    assert!(sizes.iter().all(|s| s.median.is_some()), "{sizes:?}");

    let tight = Verifier::new(&[], 1 << 20).unwrap();
    let cost = measure_program(&tight, "collapse/cancel", &program, &mut || false, "");
    let ProgramCost::Measured { sizes, .. } = &cost else {
        panic!("{cost:?}");
    };
    for size in sizes {
        if size.n < 512 {
            assert!(size.median.is_some(), "{size:?}");
        } else {
            assert_eq!(
                size.failed,
                Some(SizeFailure {
                    seed: 0,
                    kind: FailureKind::MemoryLimit
                }),
                "{size:?}"
            );
        }
    }
}

#[test]
fn a_program_that_fails_its_examples_or_does_not_expand_is_refused() {
    let v = Verifier::new(&[], dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
    for program in ["(lam $0)", "(lam (lib_7 $0))", "(lam"] {
        let cost = measure_program(&v, "collapse/cancel", program, &mut || false, "");
        assert!(
            matches!(cost, ProgramCost::Refused { .. }),
            "{program}: {cost:?}"
        );
    }
    let cost = measure_program(&v, "no/such", PILOT[2].1, &mut || false, "");
    assert!(matches!(cost, ProgramCost::Refused { .. }), "{cost:?}");
}

fn kept(task: &str, programs: &[&str]) -> BTreeMap<String, Vec<String>> {
    BTreeMap::from([(
        task.to_owned(),
        programs.iter().map(|p| (*p).to_owned()).collect(),
    )])
}

#[test]
fn measuring_stops_at_the_deadline_and_on_cancel_and_keeps_every_program() {
    let programs = [
        PILOT[2].1,
        "(lam (lib_4294901767 (lib_4294901767 (lib_4294901767 $0))))",
    ];
    let past = Limits {
        deadline: Instant::now(),
        cancel: None,
    };
    let out = measure_frontiers(
        &[],
        &kept("collapse/cancel", &programs),
        &BTreeMap::new(),
        dc_tasks::harness::DEFAULT_MAX_MEMORY,
        past,
    );
    let members = &out["collapse/cancel"];
    assert_eq!(
        members
            .iter()
            .map(|m| m.program.as_str())
            .collect::<Vec<_>>(),
        programs
    );
    for m in members {
        assert_eq!(
            m.cost,
            Some(ProgramCost::NotMeasured {
                reason: OUT_OF_TIME.to_owned()
            })
        );
    }
    let cancel = AtomicBool::new(true);
    let cancelled = Limits {
        deadline: Instant::now() + Duration::from_secs(3600),
        cancel: Some(&cancel),
    };
    let out = measure_frontiers(
        &[],
        &kept("collapse/cancel", &programs),
        &BTreeMap::new(),
        dc_tasks::harness::DEFAULT_MAX_MEMORY,
        cancelled,
    );
    assert!(out["collapse/cancel"].iter().all(|m| m.cost
        == Some(ProgramCost::NotMeasured {
            reason: CANCELLED.to_owned()
        })));
}

#[test]
fn a_deadline_inside_a_sweep_stops_it() {
    let v = Verifier::new(&[], dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
    let mut runs = 0;
    let cost = measure_program(
        &v,
        "collapse/cancel",
        PILOT[2].1,
        &mut || {
            runs += 1;
            runs > 7
        },
        "stopped",
    );
    assert_eq!(
        cost,
        ProgramCost::NotMeasured {
            reason: "stopped".to_owned()
        }
    );
    // Asked before the examples, then before each of the sweep's runs: the
    // examples and six runs, and none after it says stop.
    assert_eq!(runs, 8);

    // Asked before the examples first: stopped there, nothing runs. This
    // program fails its examples, so it would be refused had they run.
    let mut asked = 0;
    let cost = measure_program(
        &v,
        "collapse/cancel",
        "(lam $0)",
        &mut || {
            asked += 1;
            true
        },
        "stopped",
    );
    assert_eq!(
        cost,
        ProgramCost::NotMeasured {
            reason: "stopped".to_owned()
        }
    );
    assert_eq!(asked, 1);
}

#[test]
fn a_task_with_no_fuel_plan_refuses_its_programs_without_measuring_them() {
    let before = started();
    let tried = plans_tried();
    let out = measure_frontiers(
        &[],
        &kept("no/such", &[PILOT[2].1, PILOT[3].1]),
        &BTreeMap::new(),
        dc_tasks::harness::DEFAULT_MAX_MEMORY,
        never(),
    );
    for m in &out["no/such"] {
        assert!(
            matches!(&m.cost, Some(ProgramCost::Refused { reason }) if reason.contains("no development task")),
            "{m:?}"
        );
    }
    assert_eq!(started(), before);
    assert_eq!(
        plans_tried(),
        tried + 1,
        "the plan was tried once in the call"
    );

    // After the deadline, no plan is tried: the programs are not measured.
    let tried = plans_tried();
    let past = Limits {
        deadline: Instant::now(),
        cancel: None,
    };
    let out = measure_frontiers(
        &[],
        &kept("no/such", &[PILOT[2].1]),
        &BTreeMap::new(),
        dc_tasks::harness::DEFAULT_MAX_MEMORY,
        past,
    );
    assert_eq!(
        out["no/such"][0].cost,
        Some(ProgramCost::NotMeasured {
            reason: OUT_OF_TIME.to_owned()
        })
    );
    assert_eq!(plans_tried(), tried);
}

#[test]
fn a_member_kept_from_the_previous_frontier_keeps_only_a_cost_that_measuring_gives_again() {
    let task = "collapse/cancel";
    // Costs no measuring gives, so that keeping them is seen: no sizes.
    let marked = ProgramCost::Incorrect {
        sizes: Vec::new(),
        n: 0,
        seed: 99,
    };
    let measured = ProgramCost::Measured {
        sizes: Vec::new(),
        verdict: CostVerdict::Class(CostClass::Cubic),
    };
    // Reversing twice: it fails cancel's examples, so only its kept cost
    // can make it measured.
    let twice = "(lam (lib_4294901767 (lib_4294901767 $0)))";
    let previous = BTreeMap::from([(
        task.to_owned(),
        vec![
            FrontierMember {
                program: PILOT[2].1.to_owned(),
                cost: Some(marked.clone()),
            },
            FrontierMember {
                program: "(lam (lib_4294901767 (lib_4294901767 (lib_4294901767 $0))))".to_owned(),
                cost: Some(ProgramCost::NotMeasured {
                    reason: OUT_OF_TIME.to_owned(),
                }),
            },
            FrontierMember {
                program: twice.to_owned(),
                cost: Some(measured.clone()),
            },
            FrontierMember {
                program: "(lam (lib_4294901767 $0))".to_owned(),
                cost: Some(ProgramCost::Refused {
                    reason: "a failure that need not recur".to_owned(),
                }),
            },
        ],
    )]);
    let programs = [
        PILOT[2].1,
        twice,
        "(lam (lib_4294901767 (lib_4294901767 (lib_4294901767 $0))))",
        "(lam (lib_4294901767 $0))",
    ];
    let out = measure_frontiers(
        &[],
        &kept(task, &programs),
        &previous,
        dc_tasks::harness::DEFAULT_MAX_MEMORY,
        never(),
    );
    let members = &out[task];
    assert_eq!(members[0].cost, Some(marked));
    assert_eq!(members[1].cost, Some(measured));
    // Measured again: they were not measured, or were refused, before.
    // Reversing is not cancel's collapse, so they fail the examples.
    for m in &members[2..] {
        assert!(
            matches!(&m.cost, Some(ProgramCost::Refused { reason }) if reason.contains("checks")),
            "{m:?}"
        );
    }
}

fn measured(sizes: Vec<SizeCost>, verdict: CostVerdict) -> ProgramCost {
    ProgramCost::Measured { sizes, verdict }
}

fn size(n: u64, failed: Option<FailureKind>) -> SizeCost {
    SizeCost {
        n,
        fuel: 1000,
        steps: if failed.is_some() {
            Vec::new()
        } else {
            vec![10, 11, 12]
        },
        median: if failed.is_some() { None } else { Some(11) },
        failed: failed.map(|kind| SizeFailure { seed: 0, kind }),
    }
}

#[test]
fn a_stored_cost_gives_the_growth_the_objective_scores() {
    use dc_driver::objective::{Growth, Refusal};
    use dc_tasks::growth::GrowthClass;

    let done = || vec![size(16, None), size(32, None)];
    let best = CostClass::Linear;
    let cases = [
        (
            measured(done(), CostVerdict::Class(CostClass::Cubic)),
            Growth::Fitted(GrowthClass::Cubic),
        ),
        (
            measured(done(), CostVerdict::TooNoisy { best }),
            Growth::Refused(Refusal::TooNoisy),
        ),
        (
            measured(done(), CostVerdict::NoFit { best }),
            Growth::Refused(Refusal::NoFit),
        ),
        (
            measured(done(), CostVerdict::NoiseUnknown { best }),
            Growth::Refused(Refusal::NoiseUnknown),
        ),
        (
            measured(
                vec![size(16, None), size(32, Some(FailureKind::Timeout))],
                CostVerdict::NotFitted {
                    reason: "fit window has incomplete sizes".to_owned(),
                },
            ),
            Growth::TimedOut,
        ),
        // A run over the memory limit ran out of a resource, as a timeout did.
        (
            measured(
                vec![size(16, None), size(32, Some(FailureKind::MemoryLimit))],
                CostVerdict::NotFitted {
                    reason: "fit window has incomplete sizes".to_owned(),
                },
            ),
            Growth::TimedOut,
        ),
        (
            measured(
                done(),
                CostVerdict::NotFitted {
                    reason: "median step count at n = 16 is 0".to_owned(),
                },
            ),
            Growth::Refused(Refusal::NotFitted),
        ),
        // A named class is trusted. Under the default window every size is
        // in it, so measuring cannot store this; a narrower window could.
        (
            measured(
                vec![size(16, Some(FailureKind::Timeout)), size(32, None)],
                CostVerdict::Class(CostClass::Linear),
            ),
            Growth::Fitted(GrowthClass::Linear),
        ),
        (
            ProgramCost::Incorrect {
                sizes: done(),
                n: 16,
                seed: 0,
            },
            Growth::Incorrect,
        ),
        (
            ProgramCost::Refused {
                reason: "no plan".to_owned(),
            },
            Growth::NotMeasured,
        ),
        (
            ProgramCost::NotMeasured {
                reason: OUT_OF_TIME.to_owned(),
            },
            Growth::NotMeasured,
        ),
    ];
    for (cost, expected) in &cases {
        assert_eq!(growth(Some(cost)), *expected, "{cost:?}");
    }
    assert_eq!(growth(None), Growth::NotMeasured);

    // Every class maps to the class of the same name.
    let classes = [
        (CostClass::Constant, GrowthClass::Constant),
        (CostClass::Log, GrowthClass::Log),
        (CostClass::Linear, GrowthClass::Linear),
        (CostClass::NLogN, GrowthClass::NLogN),
        (CostClass::NLog2N, GrowthClass::NLog2N),
        (CostClass::Quadratic, GrowthClass::Quadratic),
        (CostClass::Cubic, GrowthClass::Cubic),
        (CostClass::Exponential, GrowthClass::Exponential),
    ];
    for (stored, class) in classes {
        assert_eq!(
            growth(Some(&measured(done(), CostVerdict::Class(stored)))),
            Growth::Fitted(class)
        );
    }
}

#[test]
fn a_correct_program_slower_than_its_fuel_is_timed_out_for_the_objective() {
    use dc_driver::objective::{member_costs, Growth, Member, TIMEOUT_COST};
    use dc_tasks::growth::GrowthClass;

    let v = Verifier::new(&pilot_library(), dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
    // The linear collapse/cancel program, after a cubic computation whose
    // result it drops: the quadratic inversions count of the list, once for
    // each element. The fuel is ten times the reference's steps, so the
    // large sizes run out of it.
    let good = PILOT[2].1;
    let inversions = "(fst (foldr (lam (lib_1 $0 (lam (lt $0 $1)))) (pair 0 nil) $2))";
    let slow = format!("(lam (let (foldl (lam (lam (add $1 {inversions}))) 0 $0) ({good} $1)))");
    let cost = measure_program(&v, "collapse/cancel", &slow, &mut || false, "");
    let ProgramCost::Measured { sizes, verdict } = &cost else {
        panic!("{cost:?}");
    };
    assert!(
        matches!(verdict, CostVerdict::NotFitted { .. }),
        "{verdict:?}"
    );
    assert!(
        sizes.iter().any(|s| s
            .failed
            .as_ref()
            .is_some_and(|f| f.kind == FailureKind::Timeout)),
        "{sizes:?}"
    );
    assert_eq!(growth(Some(&cost)), Growth::TimedOut);

    let fast = measure_program(&v, "collapse/cancel", good, &mut || false, "");
    assert_eq!(growth(Some(&fast)), Growth::Fitted(GrowthClass::Linear));
    let costs = member_costs(&[
        Member {
            dl: 1,
            growth: growth(Some(&cost)),
        },
        Member {
            dl: 1,
            growth: growth(Some(&fast)),
        },
    ]);
    assert_eq!(costs[0].map(|c| c.c), Some(TIMEOUT_COST));
    assert_eq!(costs[1].map(|c| c.c), Some(2));
}

#[test]
fn a_fixed_array_chains_program_gets_a_sub_quadratic_class_and_beats_naive() {
    use crate::state::Check;
    use dc_driver::objective::{member_costs, Member};
    use dc_tasks::families::chains;

    // A real proposer-style fixed-16384-array CDQ program for chains/count
    // (bead dreamcounter-051cec): allocates a 32768-cell segment tree and a
    // 16384-cell bucket array up front, then runs CDQ with fixed loop 15.
    let fast_src = r#"
let md = 1000003
let nn = 16384
let upd t p v = fst (loop 15 (t, p + nn) (fun _ (t, q) -> if q >= 1 then (array_set t q ((array_get t q + v) mod md), q / 2) else (t, q)))
let qry t y = (fst (loop 15 (0, y + nn) (fun _ (s, r) -> if r mod 2 = 1 then (s + array_get t (r - 1), r / 2) else (s, r / 2)))) mod md
let solve xs ys =
  let n = length xs in
  if n = 0 then 0 else
  let ya = array_of_list ys in
  let z = array_tabulate (2 * nn) (fun _ -> 0) in
  let b0 = array_tabulate nn (fun _ -> []) in
  let bk = foldl (fun b (x, i) -> array_set b x (i :: array_get b x)) b0 (zip xs (range 0 n)) in
  let s0 = concat (array_to_list bk) in
  let node = bfix 40 (fun self (l, r, s, dp) ->
    if r - l = 1 then array_set dp l ((array_get dp l + 1) mod md) else
    let m = (l + r) / 2 in
    let sl = filter (fun i -> i < m) s in
    let sr = filter (fun i -> not (i < m)) s in
    let dp1 = self (l, m, sl, dp) in
    let (_, dp2) = foldl (fun (t, d) i -> if i < m then (upd t (array_get ya i) (array_get dp1 i), d) else (t, array_set d i ((array_get d i + qry t (array_get ya i)) mod md))) (z, dp1) s in
    self (m, r, sr, dp2)) in
  let res = node (0, n, s0, array_tabulate n (fun _ -> 0)) in
  (sum (array_to_list res)) mod md
"#;
    let naive_src = format!("{}\nlet solve xs ys = chains_naive xs ys\n", chains::SOURCE);

    let mut v = Verifier::new(&[], dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
    let family = task("chains/count").expect("chains/count exists");
    let Check::Passed {
        program: fast_prog, ..
    } = v.check_with_gate(&*family, fast_src, true)
    else {
        panic!("fast chains/count program did not pass examples");
    };
    let Check::Passed {
        program: naive_prog,
        ..
    } = v.check_with_gate(&*family, &naive_src, true)
    else {
        panic!("naive chains/count program did not pass examples");
    };

    let fast_cost = measure_program(&v, "chains/count", &fast_prog, &mut || false, "");
    let naive_cost = measure_program(&v, "chains/count", &naive_prog, &mut || false, "");

    assert_eq!(
        verdict(&fast_cost),
        &CostVerdict::Class(CostClass::NLogN),
        "fast chains/count cost: {fast_cost:?}"
    );
    assert_eq!(
        verdict(&naive_cost),
        &CostVerdict::Class(CostClass::Quadratic),
        "naive chains/count cost: {naive_cost:?}"
    );
    let costs = member_costs(&[
        Member {
            dl: 100,
            growth: growth(Some(&fast_cost)),
        },
        Member {
            dl: 100,
            growth: growth(Some(&naive_cost)),
        },
    ]);
    let fast_c = costs[0].expect("fast is correct").c;
    let naive_c = costs[1].expect("naive is correct").c;
    assert!(
        fast_c < naive_c,
        "fast chains program ({fast_c}) must beat naive ({naive_c})"
    );
    // Gated families raise small-size fuel to DEFAULT_EXAMPLE_FUEL (capped by
    // the largest size's fuel); ungated families stay at 10 × reference.
    let chain_plan = fuel_plan("chains/count").unwrap();
    assert_eq!(
        chain_plan.sizes()[0].fuel,
        dc_tasks::harness::DEFAULT_EXAMPLE_FUEL
    );
    assert!(chain_plan
        .sizes()
        .windows(2)
        .all(|w| w[0].fuel <= w[1].fuel));
    let sorted_plan = fuel_plan("sorted-order/inversions").unwrap();
    assert_eq!(
        sorted_plan.sizes()[0].fuel,
        10 * sorted_plan.sizes()[0].reference_steps.unwrap()
    );
}

#[test]
fn fixed_array_dominance_segtree_beats_quadratic_via_gate_fallback() {
    use crate::state::Check;
    use dc_driver::objective::{member_costs, Member};
    use dc_tasks::families::dominance;

    // A genuine O(n log n) coordinate-compressed iterative segment tree for
    // dominance/pairs-2d (from seed-6100) whose fixed 16384-leaf setup hits
    // D41's three-term limit in estimator C and therefore relies on the D46
    // check_gate fallback.
    let fast_src = r#"
let merge a b = unfold (fun st -> let (p, q) = st in match p with [] -> (match q with [] -> None | y :: yt -> Some (y, ([], yt))) | x :: xt -> (match q with [] -> Some (x, (xt, [])) | y :: yt -> if fst y < fst x then Some (y, (p, yt)) else Some (x, (xt, q)))) (a, b)
let pass l = unfold (fun s -> match s with [] -> None | a :: t -> (match t with [] -> Some (a, []) | b :: t2 -> Some (merge a b, t2))) l
let sort xs = let r = loop 15 (map (fun x -> [x]) xs) (fun i z -> pass z) in (match r with [] -> [] | h :: _ -> h)
let nn = 16384
let insert t r = let (p, a) = loop 15 (nn + r, t) (fun i st -> let (p, a) = st in if p >= 1 then (p / 2, array_set a p (array_get a p + 1)) else (p, a)) in a
let query t rk = let (l, r, s) = loop 16 (nn, nn + rk, 0) (fun i st -> let (l, r, s) = st in if l < r then (l / 2, r / 2, (if r mod 2 = 1 then s + array_get t (r - 1) else s)) else (l, r, s)) in s
let solve xs ys =
  let s1 = sort (zip ys xs) in
  let (pv, rk, acc) = foldl (fun st e -> let (pv, rk, acc) = st in let y = fst e in let x = snd e in let rk2 = if y == pv then rk else rk + 1 in (y, rk2, (x, rk2) :: acc)) (2000000000, 0, []) s1 in
  let s2 = sort acc in
  let t0 = array_tabulate (2 * nn) (fun i -> 0) in
  let (t, pend, px, tot) = foldl (fun st e -> let (t, pend, px, tot) = st in let x = fst e in let r = snd e in
    let (t2, pend2) = if x == px then (t, pend) else (foldl (fun a q -> insert a q) t pend, []) in
    (t2, r :: pend2, x, tot + query t2 r)) (t0, [], 2000000000, 0) s2 in
  tot
"#;
    let naive_src = format!(
        "{}\nlet solve xs ys = pairs_2d_naive xs ys\n",
        dominance::SOURCE
    );

    let mut v = Verifier::new(&[], dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
    let family = task("dominance/pairs-2d").expect("dominance/pairs-2d exists");
    let Check::Passed {
        program: fast_prog, ..
    } = v.check_with_gate(&*family, fast_src, true)
    else {
        panic!("fast dominance/pairs-2d program did not pass examples");
    };
    let Check::Passed {
        program: naive_prog,
        ..
    } = v.check_with_gate(&*family, &naive_src, true)
    else {
        panic!("naive dominance/pairs-2d program did not pass examples");
    };

    let fast_cost = measure_program(&v, "dominance/pairs-2d", &fast_prog, &mut || false, "");
    let naive_cost = measure_program(&v, "dominance/pairs-2d", &naive_prog, &mut || false, "");

    assert_eq!(
        verdict(&naive_cost),
        &CostVerdict::Class(CostClass::Quadratic),
        "naive dominance/pairs-2d cost: {naive_cost:?}"
    );
    let costs = member_costs(&[
        Member {
            dl: 100,
            growth: growth(Some(&fast_cost)),
        },
        Member {
            dl: 100,
            growth: growth(Some(&naive_cost)),
        },
    ]);
    let fast_c = costs[0].expect("fast is correct").c;
    let naive_c = costs[1].expect("naive is correct").c;
    assert!(
        matches!(verdict(&fast_cost), CostVerdict::GateFast { .. }),
        "expected GateFast verdict, got {:?}",
        verdict(&fast_cost)
    );
    assert_eq!(fast_c, dc_driver::objective::GATE_FAST_COST);
    assert!(
        fast_c < naive_c,
        "gate-passing dominance segtree ({fast_c}, verdict {:?}) must beat naive ({naive_c})",
        verdict(&fast_cost)
    );
    assert_eq!(
        growth(Some(&fast_cost)),
        dc_driver::objective::Growth::GateFast
    );
}

#[test]
fn gate_fast_verdict_roundtrips_json_and_maps_to_growth_gate_fast() {
    let v = CostVerdict::GateFast {
        best: CostClass::Linear,
    };
    let s = serde_json::to_string(&v).unwrap();
    assert_eq!(s, r#"{"gate_fast":{"best":"n"}}"#);
    assert_eq!(serde_json::from_str::<CostVerdict>(&s).unwrap(), v);
    let pc = ProgramCost::Measured {
        sizes: Vec::new(),
        verdict: v,
    };
    assert_eq!(growth(Some(&pc)), dc_driver::objective::Growth::GateFast);
}
