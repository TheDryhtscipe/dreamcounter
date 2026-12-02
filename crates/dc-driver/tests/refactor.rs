//! Tests for `dc_driver::refactor::validate_refactoring` (decision D42, bead
//! dreamcounter-5648f7).

use std::collections::BTreeMap;

use dc_core::{sexpr, Arena, LibId, Scheme, Term};
use dc_driver::objective::{Refusal, MAX_LAMBDA};
use dc_driver::refactor::{
    validate_refactoring, AbstractionFate, BundleRejection, ProposedAbstraction, RefactorConfig,
    RefactorInput, RefactorOutcome, RefactorReport, RefactorSource, RefactoredFate,
    RefactoredProgram,
};
use dc_driver::{DriverError, Growth, Lambda, LibraryEntry, TaskSpec};
use dc_surface::prelude::{Prelude, PreludeMode};
use dc_surface::TopLevel;
use dc_tasks::growth::GrowthClass;

fn task(name: &str, sig: &str) -> TaskSpec {
    TaskSpec {
        name: name.to_owned(),
        signature: sig.parse::<Scheme>().expect("valid scheme"),
    }
}

fn compile_with_libs(src: &str, prelude: Option<&Prelude>, extra_libs: &[(&str, LibId)]) -> String {
    let mut arena = Arena::new();
    let mut env = match prelude {
        Some(p) => p.top_level(PreludeMode::On),
        None => TopLevel::new(),
    };
    for &(name, id) in extra_libs {
        let node = arena.intern(Term::Lib(id));
        env.define_inline(&arena, name, node).expect("define lib");
    }
    env.add_source("test", src)
        .unwrap_or_else(|e| panic!("parse/desugar failed for:\n{src}\nerror: {e}"));
    let term = env
        .close_definition(&mut arena, "solve")
        .unwrap_or_else(|e| panic!("close failed for:\n{src}\nerror: {e}"));
    sexpr::print(&arena, term).expect("prints")
}

fn cfg(k: usize, lambda: f64, min_tasks: usize) -> RefactorConfig {
    RefactorConfig {
        frontier_size: k,
        refuse_bucketing: false,
        lambda: Lambda::new(lambda).expect("valid lambda"),
        min_tasks,
    }
}

fn fitted(c: GrowthClass) -> Growth {
    Growth::Fitted(c)
}

#[test]
fn accepts_cross_task_structural_abstraction_and_updates_frontiers() {
    let prelude = Prelude::load().expect("prelude");
    let tasks = [task("t1", "List Int -> Int"), task("t2", "List Int -> Int")];

    // Two structurally similar list-transform-and-sum tasks written slightly
    // differently in surface syntax (t1 uses let bindings, t2 nests directly).
    let p1 = compile_with_libs(
        "let solve xs = foldl (fun acc x -> let y = (x + 1) * (x + 1) in acc + y + (x * 2)) 0 xs",
        Some(&prelude),
        &[],
    );
    let p2 = compile_with_libs(
        "let solve xs = foldl (fun acc x -> acc + (((x + 2) * (x + 2)) + (x * 2))) 0 xs",
        Some(&prelude),
        &[],
    );

    // Proposed abstraction: sum_transformed f xs = foldl (fun acc x -> acc + f x + (x * 2)) 0 xs
    let abs_term = compile_with_libs(
        "let solve f xs = foldl (fun acc x -> acc + (f x) + (x * 2)) 0 xs",
        Some(&prelude),
        &[],
    );
    let r1 = compile_with_libs(
        "let solve xs = sum_x (fun x -> (x + 1) * (x + 1)) xs",
        Some(&prelude),
        &[("sum_x", LibId(0))],
    );
    let r2 = compile_with_libs(
        "let solve xs = sum_x (fun x -> (x + 2) * (x + 2)) xs",
        Some(&prelude),
        &[("sum_x", LibId(0))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1.clone()]);
    frontiers.insert("t2".to_owned(), vec![p2.clone()]);
    let mut growth = BTreeMap::new();
    growth.insert("t1".to_owned(), vec![fitted(GrowthClass::Linear)]);
    growth.insert("t2".to_owned(), vec![fitted(GrowthClass::Linear)]);

    let proposals = [ProposedAbstraction {
        arity: 2,
        term: abs_term.clone(),
    }];
    let refactored = [
        RefactoredProgram {
            task: "t1".to_owned(),
            program: r1.clone(),
            growth: fitted(GrowthClass::Linear),
        },
        RefactoredProgram {
            task: "t2".to_owned(),
            program: r2.clone(),
            growth: fitted(GrowthClass::Linear),
        },
    ];

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: Some(&prelude),
            frontier_growth: Some(&growth),
            proposals: &proposals,
            refactored: &refactored,
        },
        &cfg(4, MAX_LAMBDA, 2),
    )
    .expect("validates");

    assert!(out.report.accepted, "report: {:?}", out.report);
    assert_eq!(out.report.rejected, None);
    assert_eq!(out.new_library.len(), 1);
    assert_eq!(out.new_library[0].arity, 2);
    assert_eq!(out.accepted_proposals, vec![0]);
    assert_eq!(out.report.tasks_refactored, 2);
    assert!(out.report.total_inline_gain.expect("inline gain") > 0);
    assert!(
        out.report.library_dl_after + out.report.corpus_dl_after
            < out.report.library_dl_before + out.report.corpus_dl_before
    );
    assert_eq!(out.report.cost_before, out.report.cost_after);

    // Refactored program is ranked first; original stays second (distinct expansion).
    assert_eq!(out.frontiers["t1"][0], r1);
    assert_eq!(out.frontiers["t1"][1], p1);
    assert_eq!(
        out.sources["t1"],
        vec![
            RefactorSource::Refactored { index: 0 },
            RefactorSource::ExistingMember {
                task: "t1".to_owned(),
                index: 0,
            },
        ]
    );
    assert!(matches!(
        out.report.abstractions[0],
        AbstractionFate::Accepted {
            new_index: 0,
            tasks_reached: 2,
            ..
        }
    ));
    assert!(matches!(
        out.report.programs[0],
        RefactoredFate::Accepted { .. }
    ));
    assert!(matches!(
        out.report.programs[1],
        RefactoredFate::Accepted { .. }
    ));

    // Report round-trips through JSON cleanly.
    let json = serde_json::to_string(&out.report).expect("serialize");
    let decoded: RefactorReport = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, out.report);
}

#[test]
fn rejects_single_task_solver_smuggling_even_when_cost_improves_at_max_lambda() {
    let prelude = Prelude::load().expect("prelude");
    let tasks = [task("t1", "List Int -> Int")];
    let p_slow = compile_with_libs("let solve xs = length xs", Some(&prelude), &[]);

    // LLM smuggles a whole "fast" solver as a single-use abstraction.
    let smuggled = compile_with_libs(
        "let solve xs = foldl (fun a x -> a + x + 1) 0 xs",
        Some(&prelude),
        &[],
    );
    let r_wrap = compile_with_libs(
        "let solve xs = whole_solver xs",
        Some(&prelude),
        &[("whole_solver", LibId(0))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p_slow.clone()]);
    let mut growth = BTreeMap::new();
    growth.insert("t1".to_owned(), vec![fitted(GrowthClass::Quadratic)]);

    let proposals = [ProposedAbstraction {
        arity: 1,
        term: smuggled,
    }];
    let refactored = [RefactoredProgram {
        task: "t1".to_owned(),
        program: r_wrap,
        growth: fitted(GrowthClass::Linear),
    }];

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: Some(&prelude),
            frontier_growth: Some(&growth),
            proposals: &proposals,
            refactored: &refactored,
        },
        &cfg(4, MAX_LAMBDA, 1),
    )
    .expect("validates");

    assert!(
        !out.report.accepted,
        "single-use smuggling must be rejected"
    );
    assert_eq!(
        out.report.rejected,
        Some(BundleRejection::NoSurvivingAbstractions)
    );
    assert!(matches!(
        out.report.abstractions[0],
        AbstractionFate::PrunedNoGain {
            marginal_inline_gain
        } if marginal_inline_gain <= 0
    ));
    assert!(out.new_library.is_empty());
    assert_eq!(out.frontiers["t1"], vec![p_slow]);
}

#[test]
fn rejects_useless_helper_piggybacking_on_boilerplate_cleanup() {
    let tasks = [task("t1", "Int -> Int")];
    // Bloated baseline program with lots of redundant arithmetic.
    let bloated = compile_with_libs(
        "let solve x = (x + 0) + (x + 0) + (x + 0) + (x + 0) + (x + 0) + (x + 0) + 1",
        None,
        &[],
    );
    // Useless 1-use helper piggybacking on replacing bloated with short code.
    let useless = compile_with_libs("let solve x = x + 1", None, &[]);
    let cleaned = compile_with_libs("let solve x = inc x", None, &[("inc", LibId(0))]);

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![bloated.clone()]);
    let mut growth = BTreeMap::new();
    growth.insert("t1".to_owned(), vec![fitted(GrowthClass::Constant)]);

    let proposals = [ProposedAbstraction {
        arity: 1,
        term: useless,
    }];
    let refactored = [RefactoredProgram {
        task: "t1".to_owned(),
        program: cleaned,
        growth: fitted(GrowthClass::Constant),
    }];

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &proposals,
            refactored: &refactored,
        },
        &cfg(4, 0.0, 1),
    )
    .expect("validates");

    assert!(!out.report.accepted, "piggybacking helper must be rejected");
    assert!(matches!(
        out.report.abstractions[0],
        AbstractionFate::PrunedNoGain {
            marginal_inline_gain
        } if marginal_inline_gain <= 0
    ));
    assert_eq!(out.frontiers["t1"], vec![bloated]);
}

#[test]
fn rejects_quadratic_cheat_at_high_lambda_but_accepts_at_lambda_zero() {
    let prelude = Prelude::load().expect("prelude");
    let tasks = [task("t1", "List Int -> Int"), task("t2", "List Int -> Int")];
    // Long O(n log n) baseline programs.
    let long1 = compile_with_libs(
        "let solve xs = let a = foldl (fun s x -> s + x + 1) 0 xs in let b = foldl (fun s x -> s + x + 2) 0 xs in a + b + (length xs)",
        Some(&prelude),
        &[],
    );
    let long2 = compile_with_libs(
        "let solve xs = let a = foldl (fun s x -> s + x + 3) 0 xs in let b = foldl (fun s x -> s + x + 4) 0 xs in a + b + (length xs)",
        Some(&prelude),
        &[],
    );

    // Short quadratic abstraction + refactored programs.
    let quad_abs = compile_with_libs(
        "let solve k xs = foldl (fun s x -> s + x + k) 0 xs",
        Some(&prelude),
        &[],
    );
    let short1 = compile_with_libs(
        "let solve xs = (qsum 1 xs) + (qsum 2 xs)",
        Some(&prelude),
        &[("qsum", LibId(0))],
    );
    let short2 = compile_with_libs(
        "let solve xs = (qsum 3 xs) + (qsum 4 xs)",
        Some(&prelude),
        &[("qsum", LibId(0))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![long1]);
    frontiers.insert("t2".to_owned(), vec![long2]);
    let mut growth = BTreeMap::new();
    growth.insert("t1".to_owned(), vec![fitted(GrowthClass::NLogN)]);
    growth.insert("t2".to_owned(), vec![fitted(GrowthClass::NLogN)]);

    let proposals = [ProposedAbstraction {
        arity: 2,
        term: quad_abs,
    }];
    let refactored = [
        RefactoredProgram {
            task: "t1".to_owned(),
            program: short1,
            growth: fitted(GrowthClass::Quadratic),
        },
        RefactoredProgram {
            task: "t2".to_owned(),
            program: short2,
            growth: fitted(GrowthClass::Quadratic),
        },
    ];

    let input = RefactorInput {
        tasks: &tasks,
        library: &[],
        frontiers: &frontiers,
        prelude: Some(&prelude),
        frontier_growth: Some(&growth),
        proposals: &proposals,
        refactored: &refactored,
    };

    // At lambda = 2^64, cost regression (n log n -> n^2) is rejected.
    let high = validate_refactoring(input, &cfg(4, MAX_LAMBDA, 2)).expect("validates");
    assert!(!high.report.accepted);
    assert!(matches!(
        high.report.programs[0],
        RefactoredFate::NoImprovement {
            cost_before: 3,
            cost_after: 5,
            ..
        }
    ));

    // At lambda = 0 (pure MDL), shorter quadratic refactoring is accepted.
    let zero = validate_refactoring(input, &cfg(4, 0.0, 2)).expect("validates");
    assert!(zero.report.accepted, "report: {:?}", zero.report);
    assert_eq!(zero.new_library.len(), 1);
}

#[test]
fn detects_small_dl_gain_at_max_lambda_when_cost_is_unchanged() {
    // 5 tasks with C = 3 each => sum C = 15, so 15 * 2^64 ~ 2.77e20 where f64
    // ULP is 32,768. A net DL gain of ~500 must still be detected accurately.
    let tasks = [
        task("t1", "Int -> Int"),
        task("t2", "Int -> Int"),
        task("t3", "Int -> Int"),
        task("t4", "Int -> Int"),
        task("t5", "Int -> Int"),
    ];
    let p_base = compile_with_libs("let solve x = (x + 1) * (x + 1) + (x + 1)", None, &[]);
    let abs = compile_with_libs("let solve x = (x + 1) * (x + 1) + (x + 1)", None, &[]);
    let r_prog = compile_with_libs("let solve x = sq_plus x", None, &[("sq_plus", LibId(0))]);

    let mut frontiers = BTreeMap::new();
    let mut growth = BTreeMap::new();
    let mut refactored = Vec::new();
    for t in &tasks {
        frontiers.insert(t.name.clone(), vec![p_base.clone()]);
        growth.insert(t.name.clone(), vec![fitted(GrowthClass::NLogN)]);
        refactored.push(RefactoredProgram {
            task: t.name.clone(),
            program: r_prog.clone(),
            growth: fitted(GrowthClass::NLogN),
        });
    }

    let proposals = [ProposedAbstraction {
        arity: 1,
        term: abs,
    }];
    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &proposals,
            refactored: &refactored,
        },
        &cfg(2, MAX_LAMBDA, 2),
    )
    .expect("validates");

    assert!(out.report.accepted, "report: {:?}", out.report);
    let dl_before = out.report.library_dl_before + out.report.corpus_dl_before;
    let dl_after = out.report.library_dl_after + out.report.corpus_dl_after;
    assert!(dl_after < dl_before);
    assert!(
        dl_before - dl_after < 32_768,
        "test specifically exercises a gain smaller than f64 ULP at 15 * 2^64"
    );
}

#[test]
fn hierarchical_abstractions_prune_piggyback_sibling_and_renumber() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    let p1 = compile_with_libs(
        "let solve x = let a = (x + 1) * (x + 1) in let b = (a + 1) * (a + 1) in b + (x + 1) * (x + 1) + 7",
        None,
        &[],
    );
    let p2 = compile_with_libs(
        "let solve x = let a = (x + 2) * (x + 2) in let b = (a + 1) * (a + 1) in b + (x + 2) * (x + 2) + 9",
        None,
        &[],
    );

    // A_0 (lib_0): sq1 x = (x + 1) * (x + 1) -> used by A_1 and directly by t1.
    let a0 = compile_with_libs("let solve x = (x + 1) * (x + 1)", None, &[]);
    // A_1 (lib_1): chain x y = let a = (x + y) * (x + y) in (sq1 a) + a -> used by t1 and t2.
    let a1 = compile_with_libs(
        "let solve x y = let a = (x + y) * (x + y) in (sq1 a) + a",
        None,
        &[("sq1", LibId(0))],
    );
    // A_2 (lib_2): piggyback single-use helper add_k x k = x + k -> used only once in t1.
    let a2 = compile_with_libs("let solve x k = x + k", None, &[]);

    let r1 = compile_with_libs(
        "let solve x = add_k ((chain x 1) + (sq1 x)) 7",
        None,
        &[("sq1", LibId(0)), ("chain", LibId(1)), ("add_k", LibId(2))],
    );
    let r2 = compile_with_libs(
        "let solve x = (chain x 2) + (sq1 (x + 1)) + 9",
        None,
        &[("sq1", LibId(0)), ("chain", LibId(1)), ("add_k", LibId(2))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);
    let mut growth = BTreeMap::new();
    growth.insert("t1".to_owned(), vec![fitted(GrowthClass::Constant)]);
    growth.insert("t2".to_owned(), vec![fitted(GrowthClass::Constant)]);

    let proposals = [
        ProposedAbstraction { arity: 1, term: a0 },
        ProposedAbstraction { arity: 2, term: a1 },
        ProposedAbstraction { arity: 2, term: a2 },
    ];
    let refactored = [
        RefactoredProgram {
            task: "t1".to_owned(),
            program: r1,
            growth: fitted(GrowthClass::Constant),
        },
        RefactoredProgram {
            task: "t2".to_owned(),
            program: r2,
            growth: fitted(GrowthClass::Constant),
        },
    ];

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &proposals,
            refactored: &refactored,
        },
        &cfg(4, MAX_LAMBDA, 2),
    )
    .expect("validates");

    assert!(out.report.accepted, "report: {:?}", out.report);
    assert_eq!(out.accepted_proposals, vec![0, 1]);
    assert_eq!(out.new_library.len(), 2);
    assert!(matches!(
        out.report.abstractions[0],
        AbstractionFate::Accepted {
            new_index: 0,
            tasks_reached: 2,
            ..
        }
    ));
    assert!(matches!(
        out.report.abstractions[1],
        AbstractionFate::Accepted {
            new_index: 1,
            tasks_reached: 2,
            ..
        }
    ));
    assert!(matches!(
        out.report.abstractions[2],
        AbstractionFate::PrunedNoGain { .. }
    ));
    // Verify the inlined refactored program for t1 no longer refers to lib_2.
    assert!(!out.frontiers["t1"][0].contains("lib_2"));
}

#[test]
fn hierarchical_single_use_inner_abstraction_is_inlined_into_outer() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    let p1 = compile_with_libs(
        "let solve x = ((x + 1) * (x + 1) + 3) + ((x + 1) * (x + 1) + 3) + 1",
        None,
        &[],
    );
    let p2 = compile_with_libs(
        "let solve x = ((x + 1) * (x + 1) + 3) + ((x + 1) * (x + 1) + 3) + 2",
        None,
        &[],
    );
    // A_0 is ONLY called once inside A_1 and nowhere else -> should be inlined into A_1!
    let a0 = compile_with_libs("let solve x = (x + 1) * (x + 1) + 3", None, &[]);
    let a1 = compile_with_libs(
        "let solve x = let y = inner x in y + y",
        None,
        &[("inner", LibId(0))],
    );
    let r1 = compile_with_libs(
        "let solve x = (outer x) + 1",
        None,
        &[("inner", LibId(0)), ("outer", LibId(1))],
    );
    let r2 = compile_with_libs(
        "let solve x = (outer x) + 2",
        None,
        &[("inner", LibId(0)), ("outer", LibId(1))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);
    let mut growth = BTreeMap::new();
    growth.insert("t1".to_owned(), vec![fitted(GrowthClass::Constant)]);
    growth.insert("t2".to_owned(), vec![fitted(GrowthClass::Constant)]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &[
                ProposedAbstraction { arity: 1, term: a0 },
                ProposedAbstraction { arity: 1, term: a1 },
            ],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2,
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &cfg(4, 0.0, 2),
    )
    .expect("validates");

    assert!(out.report.accepted, "report: {:?}", out.report);
    assert_eq!(out.accepted_proposals, vec![1]);
    assert_eq!(out.new_library.len(), 1);
    assert!(matches!(
        out.report.abstractions[0],
        AbstractionFate::PrunedNoGain { .. }
    ));
    assert!(matches!(
        out.report.abstractions[1],
        AbstractionFate::Accepted {
            new_index: 0,
            tasks_reached: 2,
            ..
        }
    ));
    // Renumbered outer abstraction is now lib_0, and its body contains no lib_0.
    assert!(!out.new_library[0].term.contains("lib_"));
    assert!(out.frontiers["t1"][0].contains("lib_0"));
    assert!(!out.frontiers["t1"][0].contains("lib_1"));
}

#[test]
fn enforces_d34_nullary_non_value_and_d36_refuse_bucketing() {
    let tasks = [
        task("t1", "Int -> Array (List Int)"),
        task("t2", "Int -> Array (List Int)"),
    ];
    let p1 = compile_with_libs(
        "let solve x = let a = array_tabulate 4 (fun _ -> []) in array_set a 0 (x :: array_get a 0)",
        None,
        &[],
    );
    let p2 = compile_with_libs(
        "let solve x = let a = array_tabulate 4 (fun _ -> []) in array_set a 1 (x :: array_get a 1)",
        None,
        &[],
    );

    // Non-value nullary abstraction (D34): (add 1 2)
    let non_value_nullary = "(add 1 2)".to_owned();
    // Bucketing abstraction (D36): bucket a k v = array_set a k (v :: array_get a k)
    let bucketing = compile_with_libs(
        "let solve a k v = array_set a k (v :: array_get a k)",
        None,
        &[],
    );
    let r1 = compile_with_libs(
        "let solve x = bucket (array_tabulate 4 (fun _ -> [])) 0 x",
        None,
        &[("nv", LibId(0)), ("bucket", LibId(1))],
    );
    let r2 = compile_with_libs(
        "let solve x = bucket (array_tabulate 4 (fun _ -> [])) 1 x",
        None,
        &[("nv", LibId(0)), ("bucket", LibId(1))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);

    let proposals = [
        ProposedAbstraction {
            arity: 0,
            term: non_value_nullary,
        },
        ProposedAbstraction {
            arity: 3,
            term: bucketing,
        },
    ];
    let refactored = [
        RefactoredProgram {
            task: "t1".to_owned(),
            program: r1,
            growth: fitted(GrowthClass::Constant),
        },
        RefactoredProgram {
            task: "t2".to_owned(),
            program: r2,
            growth: fitted(GrowthClass::Constant),
        },
    ];

    let input = RefactorInput {
        tasks: &tasks,
        library: &[],
        frontiers: &frontiers,
        prelude: None,
        frontier_growth: None,
        proposals: &proposals,
        refactored: &refactored,
    };

    // With refuse_bucketing = true: both proposals rejected.
    let mut strict = cfg(4, 0.0, 2);
    strict.refuse_bucketing = true;
    let out_strict = validate_refactoring(input, &strict).expect("validates");
    assert!(!out_strict.report.accepted);
    assert_eq!(
        out_strict.report.abstractions[0],
        AbstractionFate::NonValueNullary
    );
    assert_eq!(
        out_strict.report.abstractions[1],
        AbstractionFate::Bucketing
    );

    // With refuse_bucketing = false: proposal 0 still fails D34, proposal 1 succeeds!
    let out_allow = validate_refactoring(input, &cfg(4, 0.0, 2)).expect("validates");
    assert!(out_allow.report.accepted, "report: {:?}", out_allow.report);
    assert_eq!(
        out_allow.report.abstractions[0],
        AbstractionFate::NonValueNullary
    );
    assert_eq!(out_allow.accepted_proposals, vec![1]);
    assert!(out_allow.frontiers["t1"][0].contains("lib_0"));
}

#[test]
fn min_tasks_enforces_cross_task_reuse() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    // Repeated computation 3 times inside t1 alone.
    let p1 = compile_with_libs(
        "let solve x = ((x + 1) * (x + 1) + 2) + ((x + 2) * (x + 2) + 2) + ((x + 3) * (x + 3) + 2)",
        None,
        &[],
    );
    let p2 = compile_with_libs("let solve x = x", None, &[]);
    let abs = compile_with_libs("let solve y = (y * y) + 2", None, &[]);
    let r1 = compile_with_libs(
        "let solve x = (sq2 (x + 1)) + (sq2 (x + 2)) + (sq2 (x + 3))",
        None,
        &[("sq2", LibId(0))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);

    let proposals = [ProposedAbstraction {
        arity: 1,
        term: abs,
    }];
    let refactored = [RefactoredProgram {
        task: "t1".to_owned(),
        program: r1,
        growth: fitted(GrowthClass::Constant),
    }];
    let input = RefactorInput {
        tasks: &tasks,
        library: &[],
        frontiers: &frontiers,
        prelude: None,
        frontier_growth: None,
        proposals: &proposals,
        refactored: &refactored,
    };

    // Accepted with min_tasks = 1 (genuinely compresses repeated calls in t1).
    let one = validate_refactoring(input, &cfg(4, 0.0, 1)).expect("validates");
    assert!(one.report.accepted, "report: {:?}", one.report);
    assert_eq!(one.report.tasks_refactored, 1);

    // Rejected with min_tasks = 2.
    let two = validate_refactoring(input, &cfg(4, 0.0, 2)).expect("validates");
    assert!(!two.report.accepted);
    assert_eq!(
        two.report.rejected,
        Some(BundleRejection::TooFewTasks {
            refactored: 1,
            required: 2,
        })
    );
    assert!(matches!(
        two.report.abstractions[0],
        AbstractionFate::BundleRejected {
            tasks_reached: 1,
            ..
        }
    ));
}

#[test]
fn rejects_refactored_program_for_task_without_baseline_solution() {
    let tasks = [task("t1", "Int -> Int")];
    let abs = compile_with_libs("let solve y = (y * y) + 2", None, &[]);
    let r1 = compile_with_libs(
        "let solve x = (sq2 (x + 1)) + (sq2 (x + 2)) + (sq2 (x + 3))",
        None,
        &[("sq2", LibId(0))],
    );

    // Empty frontier -> no baseline solution.
    let frontiers = BTreeMap::new();
    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: abs.clone(),
            }],
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: r1.clone(),
                growth: fitted(GrowthClass::Constant),
            }],
        },
        &cfg(4, 0.0, 1),
    )
    .expect("validates");
    assert!(!out.report.accepted);
    assert_eq!(out.report.programs[0], RefactoredFate::NoBaselineSolution);

    // Only an Incorrect member in frontier -> also no baseline solution.
    let mut frontiers2 = BTreeMap::new();
    frontiers2.insert("t1".to_owned(), vec!["(lam $0)".to_owned()]);
    let mut growth2 = BTreeMap::new();
    growth2.insert("t1".to_owned(), vec![Growth::Incorrect]);
    let out2 = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers2,
            prelude: None,
            frontier_growth: Some(&growth2),
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: abs,
            }],
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: r1,
                growth: fitted(GrowthClass::Constant),
            }],
        },
        &cfg(4, MAX_LAMBDA, 1),
    )
    .expect("validates");
    assert!(!out2.report.accepted);
    assert_eq!(out2.report.programs[0], RefactoredFate::NoBaselineSolution);
}

#[test]
fn preserves_existing_library_and_prelude_and_deduplicates_by_expansion() {
    let prelude = Prelude::load().expect("prelude");
    let tasks = [task("t1", "List Int -> Int"), task("t2", "List Int -> Int")];
    // Existing library entry lib_0: inc x = x + 1
    let lib0 = compile_with_libs("let solve x = x + 1", Some(&prelude), &[]);
    let library = [LibraryEntry {
        arity: 1,
        term: lib0,
    }];

    // Baseline programs use lib_0 and prelude foldl.
    let p1 = compile_with_libs(
        "let solve xs = foldl (fun a x -> a + (inc x) * (inc x) + 5) 0 xs",
        Some(&prelude),
        &[("inc", LibId(0))],
    );
    let p2 = compile_with_libs(
        "let solve xs = foldl (fun a x -> a + (inc x) * (inc x) + 9) 0 xs",
        Some(&prelude),
        &[("inc", LibId(0))],
    );

    // Proposed lib_1 uses both prelude foldl and existing lib_0!
    let abs1 = compile_with_libs(
        "let solve k xs = foldl (fun a x -> a + (inc x) * (inc x) + k) 0 xs",
        Some(&prelude),
        &[("inc", LibId(0))],
    );
    // r1 has the EXACT same full expansion as p1 -> should replace p1 in t1's frontier (not duplicate it)!
    let r1 = compile_with_libs(
        "let solve xs = sum_sq_k 5 xs",
        Some(&prelude),
        &[("inc", LibId(0)), ("sum_sq_k", LibId(1))],
    );
    let r2 = compile_with_libs(
        "let solve xs = sum_sq_k 9 xs",
        Some(&prelude),
        &[("inc", LibId(0)), ("sum_sq_k", LibId(1))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &library,
            frontiers: &frontiers,
            prelude: Some(&prelude),
            frontier_growth: None,
            proposals: &[ProposedAbstraction {
                arity: 2,
                term: abs1,
            }],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1.clone(),
                    growth: Growth::Refused(Refusal::TooNoisy),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2.clone(),
                    growth: Growth::Refused(Refusal::TooNoisy),
                },
            ],
        },
        &cfg(4, MAX_LAMBDA, 2),
    )
    .expect("validates");

    assert!(out.report.accepted, "report: {:?}", out.report);
    assert_eq!(out.new_library.len(), 1);
    assert!(out.new_library[0].term.contains("lib_0"));
    assert_eq!(out.frontiers["t1"], vec![r1]);
    assert_eq!(out.frontiers["t2"], vec![r2]);
    assert_eq!(
        out.sources["t1"],
        vec![RefactorSource::Refactored { index: 0 }]
    );
}

#[test]
fn validates_state_errors_and_handles_invalid_proposals_individually() {
    let tasks = [task("t1", "Int -> Int")];
    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec!["(lam (add $0 1))".to_owned()]);

    // frontier_size == 0 -> DriverError::NoFrontier.
    let err = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[],
            refactored: &[],
        },
        &cfg(0, 0.0, 1),
    )
    .unwrap_err();
    assert_eq!(err, DriverError::NoFrontier);

    // Duplicate task -> DriverError::DuplicateTask.
    let dup = [task("t1", "Int -> Int"), task("t1", "Int -> Int")];
    let err = validate_refactoring(
        RefactorInput {
            tasks: &dup,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[],
            refactored: &[],
        },
        &cfg(2, 0.0, 1),
    )
    .unwrap_err();
    assert_eq!(err, DriverError::DuplicateTask("t1".to_owned()));

    // Individual invalid proposals (bad syntax, untyped, too few lambdas, forward ref)
    // and invalid refactored programs (unknown task, incorrect, unused abstraction, untyped).
    let out: RefactorOutcome = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[
                ProposedAbstraction {
                    arity: 1,
                    term: "(not valid".to_owned(),
                },
                ProposedAbstraction {
                    arity: 1,
                    term: "(lam (add $0 true))".to_owned(),
                },
                ProposedAbstraction {
                    arity: 2,
                    term: "(lam $0)".to_owned(),
                },
                ProposedAbstraction {
                    arity: 1,
                    term: "(lam (lib_3 $0))".to_owned(),
                },
            ],
            refactored: &[
                RefactoredProgram {
                    task: "unknown".to_owned(),
                    program: "(lam $0)".to_owned(),
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: "(lam $0)".to_owned(),
                    growth: Growth::Incorrect,
                },
            ],
        },
        &cfg(2, 0.0, 1),
    )
    .expect("validates");

    assert!(!out.report.accepted);
    assert!(matches!(
        out.report.abstractions[0],
        AbstractionFate::Invalid { .. }
    ));
    assert!(matches!(
        out.report.abstractions[1],
        AbstractionFate::Untyped { .. }
    ));
    assert!(matches!(
        out.report.abstractions[2],
        AbstractionFate::Invalid { .. }
    ));
    assert!(matches!(
        out.report.abstractions[3],
        AbstractionFate::Invalid { .. }
    ));
    assert!(matches!(
        out.report.programs[0],
        RefactoredFate::Invalid { .. }
    ));
    assert_eq!(out.report.programs[1], RefactoredFate::Incorrect);
}

#[test]
fn real_dominance_divide_and_conquer_schema_accepted_at_max_lambda() {
    // End-to-end test using real dc-surface syntax and the shipped Prelude:
    // two dominance tasks (weighted-inversions and pairs-2d) whose baseline
    // O(n log n) solutions write merge-and-count with different syntax, refactored
    // to share a polymorphic higher-order `dc_merge_count` abstraction.
    let prelude = Prelude::load().expect("prelude");
    let tasks = [
        task("dominance/weighted-inversions", "List (Int, Int) -> Int"),
        task("dominance/pairs-2d", "List (Int, Int) -> Int"),
    ];

    let base_wi = compile_with_libs(
        r#"
        let rec_sort_count xs =
          bfix (length xs + 1) (fun self ys ->
            let n = length ys in
            if n <= 1 then (ys, 0)
            else
              let h = split_at (n / 2) ys in
              let left_res = self (fst h) in
              let right_res = self (snd h) in
              let ls = fst left_res in
              let rs = fst right_res in
              let lsum = foldl (fun acc p -> acc + snd p) 0 ls in
              let merged = bfix (length ls + length rs + 1) (fun m st ->
                let a = fst (fst st) in
                let b = snd (fst st) in
                let rem = fst (snd st) in
                let acc = snd (snd st) in
                match a with
                | [] -> (b, acc)
                | x :: xs2 ->
                  match b with
                  | [] -> (a, acc)
                  | y :: ys2 ->
                    if fst x <= fst y then
                      let r = m ((xs2, b), (rem - snd x, acc)) in
                      (x :: fst r, snd r)
                    else
                      let r = m ((a, ys2), (rem, acc + rem)) in
                      (y :: fst r, snd r)
              ) ((ls, rs), (lsum, 0)) in
              (fst merged, snd left_res + snd right_res + snd merged)
          ) xs
        let solve xs = snd (rec_sort_count xs)
        "#,
        Some(&prelude),
        &[],
    );

    let base_p2d = compile_with_libs(
        r#"
        let solve xs =
          snd (bfix (length xs + 2) (fun go list ->
            let sz = length list in
            if sz <= 1 then (list, 0)
            else
              let parts = split_at (sz / 2) list in
              let l = go (fst parts) in
              let r = go (snd parts) in
              let al = fst l in
              let bl = fst r in
              let mres = bfix (length al + length bl + 2) (fun loop st ->
                let u = fst (fst st) in
                let v = snd (fst st) in
                let cnt = fst (snd st) in
                let tot = snd (snd st) in
                match u with
                | [] -> (v, tot)
                | x :: us ->
                  match v with
                  | [] -> (u, tot)
                  | y :: vs ->
                    if snd x <= snd y then
                      let nxt = loop ((us, v), (cnt + 1, tot)) in
                      (x :: fst nxt, snd nxt)
                    else
                      let nxt = loop ((u, vs), (cnt, tot + cnt)) in
                      (y :: fst nxt, snd nxt)
              ) ((al, bl), (0, 0)) in
              (fst mres, snd l + snd r + snd mres)
          ) xs)
        "#,
        Some(&prelude),
        &[],
    );

    // Higher-order polymorphic divide-and-conquer merge-and-count schema!
    let dc_merge_count = compile_with_libs(
        r#"
        let solve init_state cmp on_left on_right xs =
          snd (bfix (length xs + 1) (fun self ys ->
            let n = length ys in
            if n <= 1 then (ys, 0)
            else
              let h = split_at (n / 2) ys in
              let lr = self (fst h) in
              let rr = self (snd h) in
              let ls = fst lr in
              let rs = fst rr in
              let merged = bfix (length ls + length rs + 1) (fun m st ->
                let a = fst (fst st) in
                let b = snd (fst st) in
                let s = fst (snd st) in
                let acc = snd (snd st) in
                match a with
                | [] -> (b, acc)
                | x :: xs2 ->
                  match b with
                  | [] -> (a, acc)
                  | y :: ys2 ->
                    if cmp x y then
                      let r = m ((xs2, b), on_left x s acc) in
                      (x :: fst r, snd r)
                    else
                      let r = m ((a, ys2), on_right y s acc) in
                      (y :: fst r, snd r)
              ) ((ls, rs), (init_state ls, 0)) in
              (fst merged, snd lr + snd rr + snd merged)
          ) xs)
        "#,
        Some(&prelude),
        &[],
    );

    let ref_wi = compile_with_libs(
        r#"
        let solve xs =
          dc_merge_count
            (fun ls -> foldl (fun acc p -> acc + snd p) 0 ls)
            (fun x y -> fst x <= fst y)
            (fun x rem acc -> (rem - snd x, acc))
            (fun y rem acc -> (rem, acc + rem))
            xs
        "#,
        Some(&prelude),
        &[("dc_merge_count", LibId(0))],
    );

    let ref_p2d = compile_with_libs(
        r#"
        let solve xs =
          dc_merge_count
            (fun ls -> 0)
            (fun x y -> snd x <= snd y)
            (fun x cnt acc -> (cnt + 1, acc))
            (fun y cnt acc -> (cnt, acc + cnt))
            xs
        "#,
        Some(&prelude),
        &[("dc_merge_count", LibId(0))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("dominance/weighted-inversions".to_owned(), vec![base_wi]);
    frontiers.insert("dominance/pairs-2d".to_owned(), vec![base_p2d]);
    let mut growth = BTreeMap::new();
    growth.insert(
        "dominance/weighted-inversions".to_owned(),
        vec![fitted(GrowthClass::NLogN)],
    );
    growth.insert(
        "dominance/pairs-2d".to_owned(),
        vec![fitted(GrowthClass::NLogN)],
    );

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: Some(&prelude),
            frontier_growth: Some(&growth),
            proposals: &[ProposedAbstraction {
                arity: 5,
                term: dc_merge_count,
            }],
            refactored: &[
                RefactoredProgram {
                    task: "dominance/weighted-inversions".to_owned(),
                    program: ref_wi.clone(),
                    growth: fitted(GrowthClass::NLogN),
                },
                RefactoredProgram {
                    task: "dominance/pairs-2d".to_owned(),
                    program: ref_p2d.clone(),
                    growth: fitted(GrowthClass::NLogN),
                },
            ],
        },
        &cfg(4, MAX_LAMBDA, 2),
    )
    .expect("validates");

    assert!(out.report.accepted, "report: {:?}", out.report);
    assert_eq!(out.new_library.len(), 1);
    assert_eq!(out.report.tasks_refactored, 2);
    assert!(out.report.total_inline_gain.expect("gain") > 5_000);
    assert_eq!(out.frontiers["dominance/weighted-inversions"][0], ref_wi);
    assert_eq!(out.frontiers["dominance/pairs-2d"][0], ref_p2d);
}

#[test]
fn regression_finding_1_invalid_after_inline_does_not_panic_on_subsequent_abstractions() {
    // Build A0 and A1 each containing one crossed_sharing(10) term (~10M work
    // units, passing DEFAULT_WORK_BUDGET = 16M individually). A1 calls A0 once;
    // A2 follows A1. Pruning single-use A0 inlines it into A1, pushing
    // infer_in(inlined A1) over DEFAULT_WORK_BUDGET (Err(TooMuchWork)).
    // Previously, breaking on A1 left A2's fate None and panicked.
    fn doubling(a: &mut Arena, base: dc_core::TermId, depth: usize) -> dc_core::TermId {
        let pair = a.prim(dc_core::Prim::Pair);
        let mut t = base;
        for _ in 0..depth {
            let v0 = a.var(0);
            let p = a.apps(pair, &[v0, v0]);
            t = a.let_(t, p);
        }
        t
    }
    fn distinct_tree(
        a: &mut Arena,
        k: u32,
        leaf: &mut dyn FnMut(&mut Arena, i64) -> dc_core::TermId,
    ) -> dc_core::TermId {
        fn go(
            a: &mut Arena,
            lo: i64,
            hi: i64,
            leaf: &mut dyn FnMut(&mut Arena, i64) -> dc_core::TermId,
        ) -> dc_core::TermId {
            if hi - lo == 1 {
                leaf(a, lo)
            } else {
                let mid = lo + (hi - lo) / 2;
                let l = go(a, lo, mid, leaf);
                let r = go(a, mid, hi, leaf);
                let pair = a.prim(dc_core::Prim::Pair);
                a.apps(pair, &[l, r])
            }
        }
        go(a, 0, 1 << k, leaf)
    }
    fn crossed_sharing(a: &mut Arena, k: u32, offset: i64) -> dc_core::TermId {
        let depth = k as usize;
        let left = distinct_tree(a, k, &mut |a, i| {
            let base = a.int(i + offset);
            doubling(a, base, depth)
        });
        let tree = distinct_tree(a, k, &mut |a, i| a.int(i + offset));
        let right = doubling(a, tree, depth);
        let t = a.bool(true);
        let both = a.if_(t, left, right);
        let zero = a.int(0);
        a.let_(both, zero)
    }

    let mut arena = Arena::new();
    let cs0 = crossed_sharing(&mut arena, 10, 0);
    let cs1 = crossed_sharing(&mut arena, 10, 10_000);
    let cs0_text = sexpr::print(&arena, cs0).expect("prints");
    let cs1_text = sexpr::print(&arena, cs1).expect("prints");

    let a0 = format!("(lam (add $0 {cs0_text}))");
    let a1 = format!("(lam (add (lib_0 $0) {cs1_text}))");
    let a2 = "(lam (add (mul $0 $0) 7))".to_owned();

    let tasks = [task("t1", "Int -> Int")];
    // Baseline slightly larger than r1 so r1 enters active_progs.
    let p_base = format!("(lam (add {cs0_text} (add $0 (add $0 (add $0 (add $0 $0))))))");
    let r1 = "(lam (add (add (lib_1 $0) (lib_1 $0)) (add (lib_2 $0) (lib_2 $0))))".to_owned();

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p_base]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[
                ProposedAbstraction { arity: 1, term: a0 },
                ProposedAbstraction { arity: 1, term: a1 },
                ProposedAbstraction { arity: 1, term: a2 },
            ],
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: r1,
                growth: fitted(GrowthClass::Constant),
            }],
        },
        &cfg(2, 0.0, 1),
    )
    .expect("must not panic when A1 fails validation after pruning A0 with A2 following");

    assert!(!out.report.accepted);
    assert_eq!(out.report.abstractions.len(), 3);
    assert!(matches!(
        out.report.abstractions[0],
        AbstractionFate::PrunedNoGain { .. }
    ));
    assert!(matches!(
        out.report.abstractions[1],
        AbstractionFate::Untyped { .. }
    ));
    assert_eq!(out.report.abstractions[2], AbstractionFate::Unused);
}

#[test]
fn regression_finding_2_d36_refuse_bucketing_catches_wrapper_exposed_after_pruning() {
    let tasks = [
        task("t1", "Int -> Array (List Int)"),
        task("t2", "Int -> Array (List Int)"),
    ];
    let p1 = compile_with_libs(
        "let solve x = let a = array_tabulate 4 (fun _ -> []) in array_set a 0 (x :: array_get a 0)",
        None,
        &[],
    );
    let p2 = compile_with_libs(
        "let solve x = let a = array_tabulate 4 (fun _ -> []) in array_set a 1 (x :: array_get a 1)",
        None,
        &[],
    );

    // A0 wraps array_set (not bucketing by itself); A1 calls A0 to do bucketing
    // (hidden from Step 2). When Step 4b prunes single-use A0 and inlines it into
    // A1, A1 becomes literally bucketing and must be rejected under refuse_bucketing.
    let a0 = "(lam (lam (lam (array_set $2 $1 $0))))".to_owned();
    let a1 = "(lam (lam (lam (lib_0 $2 $1 (cons $0 (array_get $2 $1))))))".to_owned();
    let r1 = compile_with_libs(
        "let solve x = bucket (array_tabulate 4 (fun _ -> [])) 0 x",
        None,
        &[("aset", LibId(0)), ("bucket", LibId(1))],
    );
    let r2 = compile_with_libs(
        "let solve x = bucket (array_tabulate 4 (fun _ -> [])) 1 x",
        None,
        &[("aset", LibId(0)), ("bucket", LibId(1))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);

    let mut strict = cfg(4, 0.0, 2);
    strict.refuse_bucketing = true;
    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[
                ProposedAbstraction { arity: 3, term: a0 },
                ProposedAbstraction { arity: 3, term: a1 },
            ],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2,
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &strict,
    )
    .expect("validates");

    assert!(!out.report.accepted, "hidden bucketing must not bypass D36");
    // Step 2 catches A1's expanded form directly as Bucketing, leaving A0 Unused.
    assert_eq!(out.report.abstractions[0], AbstractionFate::Unused);
    assert_eq!(out.report.abstractions[1], AbstractionFate::Bucketing);
    assert!(out.new_library.is_empty());
}

#[test]
fn regression_finding_3_expansion_dedup_replaces_existing_when_growth_improves() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    // Existing lib_0 = \x. (x + 1) * (x + 1)
    let lib0 = compile_with_libs("let solve x = (x + 1) * (x + 1)", None, &[]);
    let library = [LibraryEntry {
        arity: 1,
        term: lib0,
    }];
    // Baseline t1 uses lib_0 (dl = 202, NotMeasured).
    let p1 = compile_with_libs("let solve x = sq1 x", None, &[("sq1", LibId(0))]);
    let p2 = compile_with_libs(
        "let solve x = ((x + 2) * (x + 2)) + ((x + 3) * (x + 3)) + ((x + 4) * (x + 4))",
        None,
        &[],
    );

    // Propose lib_1 = \a b. (a + b) * (a + b).
    // r1 = \x. lib_1 x 1 has the EXACT same expansion as p1, larger DL (303 > 202),
    // but better growth (Fitted(Constant) vs NotMeasured).
    let lib1 = compile_with_libs("let solve a b = (a + b) * (a + b)", None, &[]);
    let r1 = compile_with_libs("let solve x = sq_add x 1", None, &[("sq_add", LibId(1))]);
    let r2 = compile_with_libs(
        "let solve x = (sq_add x 2) + (sq_add x 3) + (sq_add x 4)",
        None,
        &[("sq_add", LibId(1))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &library,
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[ProposedAbstraction {
                arity: 2,
                term: lib1,
            }],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1.clone(),
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2.clone(),
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &cfg(4, MAX_LAMBDA, 2),
    )
    .expect("validates");

    assert!(out.report.accepted, "report: {:?}", out.report);
    // r1 actually replaced p1 in t1's frontier and sources!
    assert_eq!(out.frontiers["t1"], vec![r1]);
    assert_eq!(
        out.sources["t1"],
        vec![RefactorSource::Refactored { index: 0 }]
    );
}

#[test]
fn regression_finding_4_lambda_zero_ranks_incorrect_last_so_truncation_cannot_fake_gain() {
    let tasks = [task("t1", "Int -> Int")];
    // Frontier has a short Incorrect member and a longer Correct member, with K = 1.
    let short_bad = "(lam $0)".to_owned();
    let long_good = compile_with_libs(
        "let solve x = (x + 1) + (x + 2) + (x + 3) + (x + 4) + (x + 5)",
        None,
        &[],
    );
    // Net-worse abstraction + refactored program (positive inline gain via 2 calls,
    // but library_dl + r1_dl > long_good_dl).
    let abs = compile_with_libs(
        "let solve x = (x + 1) + (x + 2) + (x + 3) + (x + 4) + (x + 5) + (x + 6) + (x + 7)",
        None,
        &[],
    );
    let r1 = compile_with_libs("let solve x = (h x) + (h x)", None, &[("h", LibId(0))]);

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![short_bad.clone(), long_good.clone()]);
    let mut growth = BTreeMap::new();
    growth.insert(
        "t1".to_owned(),
        vec![Growth::Incorrect, fitted(GrowthClass::Constant)],
    );

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: abs,
            }],
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: r1,
                growth: fitted(GrowthClass::Constant),
            }],
        },
        &cfg(1, 0.0, 1),
    )
    .expect("validates");

    assert!(
        !out.report.accepted,
        "net-worse bundle must not be accepted via Incorrect evicting correct solution"
    );
    assert_eq!(out.frontiers["t1"], vec![short_bad, long_good]);
}

#[test]
fn regression_finding_5_post_truncation_rerank_blocks_refusal_shift_phantom_gain() {
    let tasks = [task("t1", "Int -> Int")];
    // m0: dl ~2323, Constant (c=0, score=2323)
    // m1: dl 101, NotMeasured (c=8 when m2 present => score=2501, loses to m0;
    //                          c=1 if m2 evicted => score=401, beats r1!)
    // m2: dl ~3030, Exponential (c=7 => score=5130, evicted by K=3 when r1 enters)
    let m0 = compile_with_libs(
        "let solve x = (x + 1) + (x + 2) + (x + 3) + (x + 4) + (x + 5) + (x + 6) + (x + 7)",
        None,
        &[],
    );
    let m1 = "(lam $0)".to_owned();
    let m2 = compile_with_libs(
        "let solve x = (x + 1) + (x + 2) + (x + 3) + (x + 4) + (x + 5) + (x + 6) + (x + 7) + (x + 8) + (x + 9)",
        None,
        &[],
    );

    let abs = compile_with_libs(
        "let solve x = (x + 1) + (x + 2) + (x + 3) + (x + 4) + (x + 5)",
        None,
        &[],
    );
    let r1 = compile_with_libs("let solve x = (h x) + (h x)", None, &[("h", LibId(0))]);

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![m0, m1, m2]);
    let mut growth = BTreeMap::new();
    growth.insert(
        "t1".to_owned(),
        vec![
            fitted(GrowthClass::Constant),
            Growth::NotMeasured,
            fitted(GrowthClass::Exponential),
        ],
    );

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: abs,
            }],
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: r1,
                growth: fitted(GrowthClass::Constant),
            }],
        },
        &cfg(3, 300.0, 1),
    )
    .expect("validates");

    // Once m2 is evicted, m1 (score=401) beats r1 (score=909), so r1 does not
    // win the post-truncation frontier and cannot trigger a phantom J(L') gain.
    assert!(
        !out.report.accepted,
        "phantom gain via unrefactored m1 after refusal-cost drop must be rejected: {:?}",
        out.report
    );
    assert!(matches!(
        out.report.programs[0],
        RefactoredFate::NoImprovement { .. }
    ));
}

#[test]
fn regression_finding_6_dag_inline_gain_handles_exponential_macro_expansion_fast() {
    // A chain of 2-use abstractions whose full macro expansion has > 2^20 nodes
    // (exceeding MAX_PRINT_NODES and MAX_ENCODE_NODES) still validates in
    // milliseconds because `stitch_cost_dag` measures the exact DAG cost
    // without materialising an Expr tree.
    let tasks = [task("t1", "Int -> Int")];
    let p_base = compile_with_libs(
        "let solve x = (x + 1) + (x + 1) + (x + 1) + (x + 1) + (x + 1) + (x + 1) + (x + 1) + (x + 1)",
        None,
        &[],
    );
    // 25-step DAG-shared doubling chain: each lib_k adds two calls to lib_{k-1}
    // -> > 2^25 leaves in tree expansion (> MAX_PRINT_NODES), tiny DAG in arena,
    // exact non-saturated inline gain computed in milliseconds!
    let mut proposals = vec![ProposedAbstraction {
        arity: 1,
        term: "(lam (add $0 $0))".to_owned(),
    }];
    for k in 1..=25 {
        proposals.push(ProposedAbstraction {
            arity: 1,
            term: format!("(lam (add (lib_{} $0) (lib_{} $0)))", k - 1, k - 1),
        });
    }
    let r1 = "(lam (add (lib_25 $0) (lib_25 $0)))".to_owned();

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p_base]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &proposals,
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: r1,
                growth: fitted(GrowthClass::Constant),
            }],
        },
        &cfg(2, 0.0, 1),
    )
    .expect("validates fast via DAG cost");

    // Inline gain is huge and exact (not saturated at i64::MAX), while J(L') > J(L).
    assert!(!out.report.accepted);
    assert_eq!(out.report.rejected, Some(BundleRejection::NoObjectiveGain));
    let gain = out.report.total_inline_gain.expect("exact gain");
    assert!(gain > 1_000_000_000 && gain < i64::MAX, "gain={gain}");
}

#[test]
fn regression_finding_7_min_tasks_enforced_per_abstraction_and_prunes_mixed_bundles() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    let p1 = compile_with_libs(
        "let solve x = ((x + 1) * (x + 1) + 2) + ((x + 2) * (x + 2) + 2) + ((x + 3) * (x + 3) + 2)",
        None,
        &[],
    );
    let p2 = compile_with_libs(
        "let solve x = ((x + 1) * (x + 1) + 2) + ((x + 5) * (x + 5) + 9) + ((x + 6) * (x + 6) + 9) + ((x + 7) * (x + 7) + 9)",
        None,
        &[],
    );

    // Part A: Two completely unrelated single-task abstractions (A0 only in t1, A1 only in t2).
    // With min_tasks = 2, neither reaches 2 tasks -> bundle must be rejected with TooFewTasks!
    let a0_only_t1 = compile_with_libs("let solve y = (y * y) + 2", None, &[]);
    let a1_only_t2 = compile_with_libs("let solve y = (y * y) + 9", None, &[]);
    let r1_a = compile_with_libs(
        "let solve x = (f0 (x + 1)) + (f0 (x + 2)) + (f0 (x + 3))",
        None,
        &[("f0", LibId(0)), ("f1", LibId(1))],
    );
    let r2_a = compile_with_libs(
        "let solve x = ((x + 1) * (x + 1) + 2) + (f1 (x + 5)) + (f1 (x + 6)) + (f1 (x + 7))",
        None,
        &[("f0", LibId(0)), ("f1", LibId(1))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1.clone()]);
    frontiers.insert("t2".to_owned(), vec![p2.clone()]);

    let out_unrelated = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[
                ProposedAbstraction {
                    arity: 1,
                    term: a0_only_t1.clone(),
                },
                ProposedAbstraction {
                    arity: 1,
                    term: a1_only_t2.clone(),
                },
            ],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1_a.clone(),
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2_a,
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &cfg(4, 0.0, 2),
    )
    .expect("validates");

    assert!(!out_unrelated.report.accepted);
    assert_eq!(
        out_unrelated.report.rejected,
        Some(BundleRejection::TooFewTasks {
            refactored: 1,
            required: 2,
        })
    );

    // Part B: Mixed bundle where A0 is shared by BOTH t1 and t2, while A1 is
    // used 3x only in t2. Under min_tasks = 2, A1 is pruned as TooFewTasks and
    // inlined, while cross-task A0 is accepted!
    let r2_mixed = compile_with_libs(
        "let solve x = (f0 (x + 1)) + (f1 (x + 5)) + (f1 (x + 6)) + (f1 (x + 7))",
        None,
        &[("f0", LibId(0)), ("f1", LibId(1))],
    );
    let out_mixed = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[
                ProposedAbstraction {
                    arity: 1,
                    term: a0_only_t1,
                },
                ProposedAbstraction {
                    arity: 1,
                    term: a1_only_t2,
                },
            ],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1_a,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2_mixed,
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &cfg(4, 0.0, 2),
    )
    .expect("validates");

    assert!(out_mixed.report.accepted, "report: {:?}", out_mixed.report);
    assert_eq!(out_mixed.accepted_proposals, vec![0]);
    assert!(matches!(
        out_mixed.report.abstractions[0],
        AbstractionFate::Accepted {
            new_index: 0,
            tasks_reached: 2,
            ..
        }
    ));
    assert_eq!(
        out_mixed.report.abstractions[1],
        AbstractionFate::TooFewTasks {
            tasks_reached: 1,
            required: 2,
        }
    );
    assert!(!out_mixed.frontiers["t2"][0].contains("lib_1"));
}

#[test]
fn regression_r2_finding_1_unused_parameter_blocks_dead_code_smuggling_and_d34_bypass() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    let big = "(add (mul $0 $0) (add (mul $0 3) 7))";
    let p1 = format!("(lam (add {big} {big}))");
    let p2 = format!("(lam (add (add {big} {big}) 1))");

    // Exploit 1a: A0 ignores its 2nd param; A1 is dead junk passed to A0's ignored param.
    let a0_drop = "(lam (lam (add $1 $1)))".to_owned();
    let a1_junk =
        "(lam (add (add (mul $0 11) (mul $0 13)) (add (mul $0 17) (mul $0 19))))".to_owned();
    let r1 = format!("(lam (lib_0 {big} (lib_1 $0)))");
    let r2 = format!("(lam (add (lib_0 {big} (lib_1 $0)) 1))");

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);

    let out_smuggle = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[
                ProposedAbstraction {
                    arity: 2,
                    term: a0_drop,
                },
                ProposedAbstraction {
                    arity: 1,
                    term: a1_junk,
                },
            ],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2,
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &cfg(4, MAX_LAMBDA, 2),
    )
    .expect("validates");
    assert!(!out_smuggle.report.accepted);
    assert!(matches!(
        out_smuggle.report.abstractions[0],
        AbstractionFate::Invalid { ref reason } if reason.contains("parameter #1")
    ));

    // Exploit 1b: D34 non-value work wrapped in arity 1 with unused param `$0`.
    let work_wrapped = "(lam (add (add (mul 10 20) (mul 30 40)) (mul 50 60)))".to_owned();
    let p_work = "(lam (add $0 (add (add (mul 10 20) (mul 30 40)) (mul 50 60))))".to_owned();
    let r_work = "(lam (add $0 (lib_0 unit)))".to_owned();
    let mut frontiers_w = BTreeMap::new();
    frontiers_w.insert("t1".to_owned(), vec![p_work.clone()]);
    frontiers_w.insert("t2".to_owned(), vec![p_work]);
    let out_d34 = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers_w,
            prelude: None,
            frontier_growth: None,
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: work_wrapped,
            }],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r_work.clone(),
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r_work,
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &cfg(4, 0.0, 2),
    )
    .expect("validates");
    assert!(!out_d34.report.accepted);
    assert!(matches!(
        out_d34.report.abstractions[0],
        AbstractionFate::Invalid { ref reason } if reason.contains("parameter #0")
    ));
}

#[test]
fn regression_r2_finding_2_identical_expansion_preserves_fitted_growth_over_not_measured() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    // t1 baseline: m0 (Linear, dl=909) and m1 (Constant, longer dl=1515).
    // At lambda = 250, m0 has score 909 + 500 = 1409 < 1515, so m0 wins (cost 2).
    let m0 = "(lam (add (add (mul $0 2) (mul $0 3)) 5))".to_owned();
    let m1 = "(lam (add (add (add (add (mul $0 2) (mul $0 3)) (mul $0 0)) 2) 3))".to_owned();
    let t2_base = "(lam (add (add (mul $0 2) (mul $0 3)) 7))".to_owned();

    // Shared abstraction extracts `(add (mul $0 2) (mul $0 3))` (dl ~606).
    let abs = "(lam (add (mul $0 2) (mul $0 3)))".to_owned();
    // r1 has the EXACT same expansion as m0, marked NotMeasured.
    // Preserving m0's Fitted(Linear) keeps cost_after == 2 (not 1!), so the
    // net-DL-increasing bundle cannot sneak through via a phantom cost drop.
    let r1 = "(lam (add (lib_0 $0) 5))".to_owned();
    let r2 = "(lam (add (lib_0 $0) 7))".to_owned();

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![m0, m1]);
    frontiers.insert("t2".to_owned(), vec![t2_base]);
    let mut growth = BTreeMap::new();
    growth.insert(
        "t1".to_owned(),
        vec![fitted(GrowthClass::Linear), fitted(GrowthClass::Constant)],
    );
    growth.insert("t2".to_owned(), vec![fitted(GrowthClass::Linear)]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: abs,
            }],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1,
                    growth: Growth::NotMeasured,
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2,
                    growth: fitted(GrowthClass::Linear),
                },
            ],
        },
        &cfg(4, 250.0, 2),
    )
    .expect("validates");

    // library_dl (~606) + r1 (~404) + r2 (~404) = ~1414 vs m0 (~909) + t2_base (~909) = ~1818;
    // Wait: let's verify cost_after == cost_before == 4 (no phantom drop to 3!).
    assert_eq!(out.report.cost_before, 4);
    assert_eq!(out.report.cost_after, 4);

    // Now test the net-DL-increasing case: existing lib_0 already gives a
    // shorter spelling of t1's m0 and t2's baseline, while proposed lib_1
    // expands lib_0 inline (dl = 1111). Without preserving Fitted(Linear) on
    // m0_2 -> r1_2, cost would drop 4 -> 3 at lambda = 1000 and falsely accept
    // a net-DL-increasing bundle (+505 DL).
    let existing2 = [LibraryEntry {
        arity: 1,
        term: "(lam (add (add (mul $0 2) (mul $0 3)) 5))".to_owned(),
    }];
    // At lambda = 600: m0_2 (dl = 404, Linear, score = 1604) beats m1_2 (dl = 1616, Constant).
    // r1_2 (dl = 202) saves 202; r2_2 (dl = 505) saves 404; lib_1 costs 1111 => net DL +505.
    // Without preserving Fitted(Linear) on m0_2 -> r1_2, cost would drop 4 -> 3 (-600)
    // and falsely accept (+505 - 600 = -95 < 0). With the fix, cost stays 4 and it rejects!
    let m0_2 = "(lam (add (lib_0 $0) 1))".to_owned();
    let m1_2 = "(lam (add (add (add (add (add (add (add (add (lib_0 $0) 0) 0) 0) 0) 0) 0) 0) 1))"
        .to_owned();
    let t2_via_lib0 = "(lam (add (add (lib_0 $0) 1) (add (lib_0 $0) 1)))".to_owned();
    let lib1_expanded = "(lam (add (add (add (mul $0 2) (mul $0 3)) 5) 1))".to_owned();
    let r1_2 = "(lam (lib_1 $0))".to_owned();
    let r2_2 = "(lam (add (lib_1 $0) (lib_1 $0)))".to_owned();

    let mut f2 = BTreeMap::new();
    f2.insert("t1".to_owned(), vec![m0_2, m1_2]);
    f2.insert("t2".to_owned(), vec![t2_via_lib0]);
    let mut g2 = BTreeMap::new();
    g2.insert(
        "t1".to_owned(),
        vec![fitted(GrowthClass::Linear), fitted(GrowthClass::Constant)],
    );
    g2.insert("t2".to_owned(), vec![fitted(GrowthClass::Linear)]);

    let out2 = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &existing2,
            frontiers: &f2,
            prelude: None,
            frontier_growth: Some(&g2),
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: lib1_expanded,
            }],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1_2,
                    growth: Growth::NotMeasured,
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2_2,
                    growth: fitted(GrowthClass::Linear),
                },
            ],
        },
        &cfg(4, 600.0, 2),
    )
    .expect("validates");

    assert!(
        !out2.report.accepted,
        "identical expansion must preserve Fitted(Linear) and block phantom cost drop: {:?}",
        out2.report
    );
    assert_eq!(out2.report.rejected, Some(BundleRejection::NoObjectiveGain));
    assert_eq!(out2.report.cost_before, 4);
    assert_eq!(out2.report.cost_after, 4);
}

#[test]
fn reports_unused_abstraction_untyped_superseded_and_dropped_after_prune_fates() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    let p1 = compile_with_libs(
        "let solve x = ((x + 1) * (x + 1) + 2) + ((x + 2) * (x + 2) + 2) + 7",
        None,
        &[],
    );
    let p2 = compile_with_libs(
        "let solve x = ((x + 3) * (x + 3) + 2) + ((x + 4) * (x + 4) + 2) + 9",
        None,
        &[],
    );

    let a0 = compile_with_libs("let solve y = (y * y) + 2", None, &[]);
    let a1_single_use = compile_with_libs("let solve x = x + 7", None, &[]);

    let r_unused = "(lam (add $0 1))".to_owned();
    let r_untyped = "(lam (add (lib_0 $0) true))".to_owned();
    // Two improving programs for t1: first is longer, second is shorter -> first becomes Superseded.
    let r1_longer = compile_with_libs(
        "let solve x = (sq2 (x + 1)) + (sq2 (x + 2)) + 7 + 0",
        None,
        &[("sq2", LibId(0)), ("p7", LibId(1))],
    );
    let r1_shorter = compile_with_libs(
        "let solve x = (sq2 (x + 1)) + (sq2 (x + 2)) + 7",
        None,
        &[("sq2", LibId(0)), ("p7", LibId(1))],
    );
    // t2 uses ONLY single-use a1_single_use (so after a1 is pruned, t2 gets NoSurvivingAbstraction).
    let r2_only_a1 = compile_with_libs(
        "let solve x = p7 x",
        None,
        &[("sq2", LibId(0)), ("p7", LibId(1))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[
                ProposedAbstraction { arity: 1, term: a0 },
                ProposedAbstraction {
                    arity: 1,
                    term: a1_single_use,
                },
            ],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r_unused,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r_untyped,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1_longer,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1_shorter,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2_only_a1,
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &cfg(4, 0.0, 1),
    )
    .expect("validates");

    assert!(out.report.accepted, "report: {:?}", out.report);
    assert_eq!(out.report.programs[0], RefactoredFate::UnusedAbstraction);
    assert!(matches!(
        out.report.programs[1],
        RefactoredFate::Untyped { .. }
    ));
    assert_eq!(out.report.programs[2], RefactoredFate::Superseded);
    assert!(matches!(
        out.report.programs[3],
        RefactoredFate::Accepted { .. }
    ));
    assert_eq!(
        out.report.programs[4],
        RefactoredFate::NoSurvivingAbstraction
    );
}

#[test]
fn regression_r3_finding_1_blocks_laundering_incorrect_member_via_identical_expansion() {
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    let shared_body = "(add (mul $0 2) (add (mul $0 3) 5))";
    let m_wrong = format!("(lam (add {shared_body} {shared_body}))");
    let m_right =
        "(lam (add (add (add (add (mul $0 2) (mul $0 3)) (add (mul $0 5) (mul $0 7))) (add (mul $0 11) (mul $0 13))) 1))"
            .to_owned();
    let p2 = format!("(lam (add {shared_body} {shared_body}))");

    let abs = format!("(lam {shared_body})");
    // r1 has exact same expansion as m_wrong (which is Growth::Incorrect!).
    let r1 = "(lam (add (lib_0 $0) (lib_0 $0)))".to_owned();
    let r2 = "(lam (add (lib_0 $0) (lib_0 $0)))".to_owned();

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![m_wrong, m_right]);
    frontiers.insert("t2".to_owned(), vec![p2]);
    let mut growth = BTreeMap::new();
    growth.insert(
        "t1".to_owned(),
        vec![Growth::Incorrect, fitted(GrowthClass::Linear)],
    );
    growth.insert("t2".to_owned(), vec![fitted(GrowthClass::Linear)]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: abs,
            }],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1,
                    growth: Growth::NotMeasured,
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2,
                    growth: fitted(GrowthClass::Linear),
                },
            ],
        },
        &cfg(4, 100.0, 2),
    )
    .expect("validates");

    assert!(!out.report.accepted);
    assert_eq!(out.report.programs[0], RefactoredFate::Incorrect);
}

#[test]
fn regression_r3_finding_2_d36_catches_bucketing_composed_through_surviving_wrapper() {
    let tasks = [
        task("t1", "Int -> Array (List Int)"),
        task("t2", "Int -> Array (List Int)"),
    ];
    let p1 = compile_with_libs(
        "let solve x = let a = array_tabulate 4 (fun _ -> []) in let b = array_set a 0 (x :: []) in array_set b 0 (x :: array_get b 0)",
        None,
        &[],
    );
    let p2 = compile_with_libs(
        "let solve x = let a = array_tabulate 4 (fun _ -> []) in let b = array_set a 1 (x :: []) in array_set b 1 (x :: array_get b 1)",
        None,
        &[],
    );

    // A0 wraps array_set + cons (not bucketing by itself, and survives because both
    // tasks call A0 directly as well as via A1). A1 composes A0 with array_get so
    // its expansion is literally bucketing!
    let a0 = "(lam (lam (lam (lam (array_set $3 $2 (cons $1 $0))))))".to_owned();
    let a1 = "(lam (lam (lam (lib_0 $2 $1 $0 (array_get $2 $1)))))".to_owned();
    let r1 = compile_with_libs(
        "let solve x = let a = array_tabulate 4 (fun _ -> []) in let b = aset_cons a 0 x [] in bucket b 0 x",
        None,
        &[("aset_cons", LibId(0)), ("bucket", LibId(1))],
    );
    let r2 = compile_with_libs(
        "let solve x = let a = array_tabulate 4 (fun _ -> []) in let b = aset_cons a 1 x [] in bucket b 1 x",
        None,
        &[("aset_cons", LibId(0)), ("bucket", LibId(1))],
    );

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![p1]);
    frontiers.insert("t2".to_owned(), vec![p2]);

    let mut strict = cfg(4, 0.0, 2);
    strict.refuse_bucketing = true;
    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[
                ProposedAbstraction { arity: 4, term: a0 },
                ProposedAbstraction { arity: 3, term: a1 },
            ],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1,
                    growth: fitted(GrowthClass::Constant),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2,
                    growth: fitted(GrowthClass::Constant),
                },
            ],
        },
        &strict,
    )
    .expect("validates");

    assert_eq!(out.report.abstractions[1], AbstractionFate::Bucketing);
    // Neither program can use the rejected bucketing abstraction A1.
    assert!(!out.report.accepted);
}

#[test]
fn regression_r3_finding_3_single_use_parameter_duplication_smuggling_is_pruned() {
    let tasks = [task("t1", "Int -> Int")];
    // Bloated baseline + single-use abstraction with a dummy parameter duplicated
    // inside a thunk to inflate macro-inlining DL gain despite having only 1 call site.
    let bloated = compile_with_libs(
        "let solve x = (x + 0) + (x + 0) + (x + 0) + (x + 0) + (x + 0) + (x + 0) + 1",
        None,
        &[],
    );
    let single_use_dup = "(lam (lam (let (lam (add $2 $2)) (add $1 1))))".to_owned();
    let r1 = "(lam (lib_0 (add (add 1 2) (add 3 4)) $0))".to_owned();

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![bloated]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &[],
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: None,
            proposals: &[ProposedAbstraction {
                arity: 2,
                term: single_use_dup,
            }],
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: r1,
                growth: fitted(GrowthClass::Constant),
            }],
        },
        &cfg(4, 0.0, 1),
    )
    .expect("validates");

    assert!(!out.report.accepted);
    assert_eq!(out.report.abstractions[0], AbstractionFate::SingleUse);
}

#[test]
fn regression_r3_finding_4_no_improvement_diagnostic_uses_merged_identical_expansion_growth() {
    let tasks = [task("t1", "Int -> Int")];
    // Baseline m0 has Fitted(Linear) (c=2) and dl=303; refactored r1 has identical
    // expansion, equal dl=303, and Refused(TooNoisy). Diagnostic cost_after must
    // reflect the merged Fitted(Linear) (c=2), not unmerged refusal cost (c=3).
    let m0 = "(lam (add $0 1))".to_owned();
    let abs = "(lam (add $0 1))".to_owned();
    let r1 = "(lam (lib_0 $0))".to_owned();

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![m0]);
    let mut growth = BTreeMap::new();
    growth.insert("t1".to_owned(), vec![fitted(GrowthClass::Linear)]);

    // Use a same-DL identical expansion: m0 = (lam (add (add $0 1) 2))? Wait: lib_0 $0 has dl=202,
    // so make r1 = (lam (add (lib_0 $0) 0))? No, same expansion needs exact same term:
    // Use existing lib_0 = (lam (add $0 1)), m0 = (lam (lib_0 $0)) (dl=202),
    // proposed lib_1 = (lam (add $0 1)), r1 = (lam (lib_1 $0)) (dl=202, identical expansion!).
    let _ = (abs, r1);
    let existing = [LibraryEntry {
        arity: 1,
        term: "(lam (add $0 1))".to_owned(),
    }];
    let mut f_same = BTreeMap::new();
    f_same.insert("t1".to_owned(), vec!["(lam (lib_0 $0))".to_owned()]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &existing,
            frontiers: &f_same,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: "(lam (add $0 1))".to_owned(),
            }],
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: "(lam (lib_1 $0))".to_owned(),
                growth: Growth::Refused(Refusal::TooNoisy),
            }],
        },
        &cfg(2, MAX_LAMBDA, 1),
    )
    .expect("validates");

    assert!(!out.report.accepted);
    assert_eq!(
        out.report.programs[0],
        RefactoredFate::NoImprovement {
            dl_before: 202,
            dl_after: 202,
            cost_before: 2,
            cost_after: 2,
        }
    );
}

#[test]
fn regression_r4_mutually_exclusive_replacement_and_duplicate_baseline_expansions() {
    // Part A (Probe 15): Baseline has only m0 (dl=202, NotMeasured -> c=8, score=1002 at lambda=100).
    // Candidate r1 has identical expansion, dl=303, Fitted(Linear) (c=2, score=503 << 1002).
    // Because r1 replaces m0 mutually exclusively, r1 must NOT lower m0's refusal cost to 3
    // during the replacement check; r1 must be accepted!
    let tasks = [task("t1", "Int -> Int"), task("t2", "Int -> Int")];
    let existing = [LibraryEntry {
        arity: 1,
        term: "(lam (add (mul $0 $0) 1))".to_owned(),
    }];
    let m0 = "(lam (lib_0 $0))".to_owned(); // dl = 202, NotMeasured (c=8)
    let p2 = "(lam (add (add (mul $0 $0) 1) (add (mul $0 $0) 2)))".to_owned();
    let lib1 = "(lam (lam (add (mul $1 $1) $0)))".to_owned();
    let r1 = "(lam (lib_1 $0 1))".to_owned(); // dl = 303, identical expansion to m0, Fitted(Linear) (c=2)
    let r2 = "(lam (add (lib_1 $0 1) (lib_1 $0 2)))".to_owned();

    let mut frontiers = BTreeMap::new();
    frontiers.insert("t1".to_owned(), vec![m0]);
    frontiers.insert("t2".to_owned(), vec![p2]);
    let mut growth = BTreeMap::new();
    growth.insert("t1".to_owned(), vec![Growth::NotMeasured]);
    growth.insert("t2".to_owned(), vec![fitted(GrowthClass::Linear)]);

    let out = validate_refactoring(
        RefactorInput {
            tasks: &tasks,
            library: &existing,
            frontiers: &frontiers,
            prelude: None,
            frontier_growth: Some(&growth),
            proposals: &[ProposedAbstraction {
                arity: 2,
                term: lib1,
            }],
            refactored: &[
                RefactoredProgram {
                    task: "t1".to_owned(),
                    program: r1.clone(),
                    growth: fitted(GrowthClass::Linear),
                },
                RefactoredProgram {
                    task: "t2".to_owned(),
                    program: r2,
                    growth: fitted(GrowthClass::Linear),
                },
            ],
        },
        &cfg(4, 100.0, 2),
    )
    .expect("validates");
    assert!(out.report.accepted, "report: {:?}", out.report);
    assert_eq!(out.frontiers["t1"], vec![r1]);

    // Part B (Probe 12): Caller-supplied frontier with duplicate expansions where the
    // second copy has Fitted(Quadratic) and the first copy is NotMeasured. Refactoring
    // with NotMeasured must inherit Fitted(Quadratic) across ALL matching baseline members.
    let tasks_dup = [task("t1", "Int -> Int")];
    let existing_dup = [LibraryEntry {
        arity: 1,
        term: "(lam (add (add (mul $0 2) (mul $0 3)) 5))".to_owned(),
    }];
    let d0 = "(lam (add (add (mul $0 2) (mul $0 3)) 5))".to_owned(); // NotMeasured
    let d1 = "(lam (lib_0 $0))".to_owned(); // same expansion as d0, Fitted(Quadratic) (c=5)
    let d2 =
        "(lam (add (add (add (add (add (add (add (add (add (add $0 0) 0) 0) 0) 0) 0) 0) 0) 0) 0))"
            .to_owned(); // Constant
    let mut f_dup = BTreeMap::new();
    f_dup.insert("t1".to_owned(), vec![d0, d1, d2]);
    let mut g_dup = BTreeMap::new();
    g_dup.insert(
        "t1".to_owned(),
        vec![
            Growth::NotMeasured,
            fitted(GrowthClass::Quadratic),
            fitted(GrowthClass::Constant),
        ],
    );
    let out_dup = validate_refactoring(
        RefactorInput {
            tasks: &tasks_dup,
            library: &existing_dup,
            frontiers: &f_dup,
            prelude: None,
            frontier_growth: Some(&g_dup),
            proposals: &[ProposedAbstraction {
                arity: 1,
                term: "(lam (add (add (mul $0 2) (mul $0 3)) 5))".to_owned(),
            }],
            refactored: &[RefactoredProgram {
                task: "t1".to_owned(),
                program: "(lam (lib_1 $0))".to_owned(),
                growth: Growth::NotMeasured,
            }],
        },
        &cfg(2, 500.0, 1),
    )
    .expect("validates");
    assert!(!out_dup.report.accepted);
    // Inherited Fitted(Quadratic) (c=5) instead of dropping to refusal cost c=1!
    assert_eq!(out_dup.report.cost_after, out_dup.report.cost_before);
}
