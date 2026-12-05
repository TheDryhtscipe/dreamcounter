//! Tests for pull-based LLM abstraction jobs and refactoring validation
//! (decision D44, bead `dreamcounter-3f9a1e`).

use std::collections::BTreeMap;

use dc_driver::refactor::{AbstractionFate, BundleRejection};
use dc_driver::{InProcess, Lambda};
use tempfile::TempDir;

use super::*;
use crate::iterate::finish_iteration;
use crate::naming::next_naming_job;
use crate::proposer::{check_pending, next_batch, submit};
use crate::state::{
    AbstractionChecked, AbstractionIssued, AbstractionSubmitted, Arm, CostClass, CostVerdict,
    Event, LibraryEntry, LlmAbstractionSettings, LogKind, ProgramCost, Rejected, RunConfig, RunId,
    RunState, Standing, StitchSettings, SubmittedAbstraction, SubmittedRefactoring,
};
use crate::store::Store;
use crate::verify::{shipped_prelude, VerifierCache};

const MERGE: &str = "collapse/merge";
const CANCEL: &str = "collapse/cancel";
const ABSORB: &str = "collapse/absorb";

fn base_config(llm_abstractions: Option<LlmAbstractionSettings>) -> RunConfig {
    RunConfig {
        max_memory: dc_tasks::harness::DEFAULT_MAX_MEMORY,
        autodoc: false,
        arm: Arm::Blind,
        library_learning: true,
        seed: 7,
        proposals_per_task: 1,
        programs_per_batch: 1,
        lease_ms: 1000,
        max_unchecked_per_batch: 3,
        frontier_size: 3,
        stitch: StitchSettings::default(),
        prelude: shipped_prelude(),
        compared_with: None,
        approach_hints: false,
        show_received: false,
        refuse_bucketing: false,
        lambda: Lambda::ZERO,
        seed_entries: Vec::new(),
        frozen_library: Vec::new(),
        frozen_library_from: None,
        prefer_efficient: false,
        prior_pool: BTreeMap::new(),
        prefer_efficient_it0_slots: 0,
        skip_gate: false,
        llm_abstractions,
    }
}

/// Reference solution for a collapse variant (`good` or `naive`).
fn collapse_ref(task_name: &str, good: bool) -> String {
    let v = dc_tasks::families::development()
        .into_iter()
        .find(|v| v.family.name() == task_name)
        .unwrap();
    let entry = if good {
        v.references.last().unwrap().entry
    } else {
        v.references.first().unwrap().entry
    };
    format!("{}\nlet solve = {entry}\n", v.source)
}

/// Sets up a run with `tasks`, fills iteration 0 with the given per-task
/// surface programs, checks them, and finishes iteration 0 so iteration 1
/// starts with pending abstraction rounds (if enabled and eligible).
fn setup_after_it0(
    config: RunConfig,
    tasks: &[&str],
    programs: &[(&str, String)],
) -> (TempDir, Store, RunId, VerifierCache) {
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r").unwrap();
    let task_vec: Vec<String> = tasks.iter().map(|t| (*t).to_owned()).collect();
    store.create_run(&run, config, task_vec).unwrap();
    let v = VerifierCache::default();
    let by_task: BTreeMap<&str, &str> = programs.iter().map(|(t, p)| (*t, p.as_str())).collect();
    for i in 0..tasks.len() {
        let worker = format!("w{i}");
        let got = next_batch(&store, &run, &worker, 0, &v)
            .unwrap()
            .batch
            .unwrap();
        let task_name = store
            .state(&run)
            .unwrap()
            .batch(got.batch)
            .unwrap()
            .task
            .clone();
        let prog = by_task
            .get(task_name.as_str())
            .expect("program for task")
            .to_string();
        submit(
            &store,
            &run,
            got.batch,
            &worker,
            &got.token,
            vec![prog],
            None,
            1,
        )
        .unwrap();
    }
    check_pending(&store, &run, &v).unwrap();
    finish_iteration(&store, &run, &mut InProcess).unwrap();
    (dir, store, run, v)
}

/// Finds the anonymous task label (`task_k`) in job `job_id` for `real_task`.
fn anon_label(store: &Store, run: &RunId, job_id: u64, real_task: &str) -> String {
    let state = store.state(run).unwrap();
    let job = state.abstraction_job(job_id).unwrap();
    let pos = job
        .tasks
        .iter()
        .position(|t| t == real_task)
        .expect("task present in job");
    format!("task_{pos}")
}

/// A shared higher-order stack-collapse abstraction that compresses
/// `collapse/merge`, `collapse/cancel`, and `collapse/absorb`.
const COLLAPSE_STACK_ABS: &str = "\
let collapse_stack redex replace xs =
  let push st x =
    bfix (length st + 2)
      (fun self (st, x) ->
        match st with
        | [] -> [x]
        | t :: rest ->
          if redex t x then
            match replace t x with
            | [] -> rest
            | y :: _ -> self (rest, y)
          else x :: st)
      (st, x) in
  reverse (foldl push [] xs)
";

const MERGE_REFACTORED: &str = "\
let solve xs = collapse_stack (fun x y -> x = y) (fun x y -> [x + 1]) xs
";

const CANCEL_REFACTORED: &str = "\
let solve xs = collapse_stack (fun x y -> x + y = 0) (fun x y -> []) xs
";

const ABSORB_REFACTORED: &str = "\
let solve xs = collapse_stack (fun x y -> x - y >= 2) (fun x y -> [(x + y) mod 10]) xs
";

#[test]
fn config_validation_and_backwards_compatibility() {
    // Default is off and omitted from serialized JSON.
    let off = base_config(None);
    let json = serde_json::to_value(&off).unwrap();
    assert!(json.get("llm_abstractions").is_none());
    let roundtrip: RunConfig = serde_json::from_value(json).unwrap();
    assert_eq!(roundtrip.llm_abstractions, None);
    assert!(roundtrip.runs_stitch());

    // Requires library_learning.
    let no_ll = RunConfig {
        library_learning: false,
        llm_abstractions: Some(LlmAbstractionSettings::default()),
        ..base_config(None)
    };
    assert_eq!(
        RunState::create(no_ll, vec![MERGE.into(), CANCEL.into()]),
        Err(Rejected::SettingWithoutLearning("llm_abstractions"))
    );

    // Zero or excessive bounds rejected.
    let zero_rounds = base_config(Some(LlmAbstractionSettings {
        rounds: 0,
        ..Default::default()
    }));
    assert_eq!(
        RunState::create(zero_rounds, vec![MERGE.into(), CANCEL.into()]),
        Err(Rejected::ZeroSetting("llm_abstractions.rounds"))
    );

    let too_many_tasks = base_config(Some(LlmAbstractionSettings {
        min_tasks: 3,
        ..Default::default()
    }));
    assert!(matches!(
        RunState::create(too_many_tasks, vec![MERGE.into(), CANCEL.into()]),
        Err(Rejected::Abstraction(_))
    ));

    // run_stitch false skips Stitch; run_stitch true keeps Stitch.
    let no_stitch = base_config(Some(LlmAbstractionSettings::default()));
    assert!(!no_stitch.runs_stitch());
    let with_stitch = base_config(Some(LlmAbstractionSettings {
        run_stitch: true,
        ..Default::default()
    }));
    assert!(with_stitch.runs_stitch());
}

#[test]
fn off_refuses_jobs_and_batches_do_not_wait() {
    let (_dir, store, run, v) = setup_after_it0(
        base_config(None),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 0);
    assert!(next_abstraction_job(&store, &run, "a", 10, &v).is_err());
    let got = next_batch(&store, &run, "p", 10, &v).unwrap();
    assert!(got.batch.is_some());
}

#[test]
fn fewer_than_min_tasks_solved_leaves_abstractions_pending_zero() {
    // Only 1 task solved, min_tasks = 2 -> no abstraction round queued.
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, "let solve xs = xs".to_owned()), // wrong answer
        ],
    );
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 0);
    let wait = next_abstraction_job(&store, &run, "a", 10, &v)
        .unwrap()
        .wait
        .unwrap();
    assert_eq!(wait.abstractions_pending, 0);
    // Batches proceed immediately.
    assert!(next_batch(&store, &run, "p", 10, &v)
        .unwrap()
        .batch
        .is_some());
}

#[test]
fn prompt_is_anonymised_cost_selected_and_blocks_batches_and_naming() {
    let mut cfg = base_config(Some(LlmAbstractionSettings {
        rounds: 1,
        max_proposals: 3,
        min_tasks: 2,
        run_stitch: false,
    }));
    cfg.autodoc = true;
    let (_dir, store, run, v) = setup_after_it0(
        cfg,
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 1);

    // Batches wait with abstractions_pending == 1.
    let batch_wait = next_batch(&store, &run, "p", 10, &v).unwrap().wait.unwrap();
    assert_eq!(batch_wait.abstractions_pending, 1);
    assert!(batch_wait.reason.contains("dc_next_abstraction_job"));

    // Naming also waits with abstractions_pending == 1.
    let name_wait = next_naming_job(&store, &run, "n", 10, &v)
        .unwrap()
        .wait
        .unwrap();
    assert_eq!(name_wait.abstractions_pending, 1);
    // Every wait has the count, so the reason is what shows that the rounds
    // are why naming waits.
    assert!(
        name_wait.reason.contains("dc_next_abstraction_job"),
        "{name_wait:?}"
    );

    // Abstractor pulls job 0.
    let got = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();
    assert_eq!(got.job, 0);
    assert_eq!(got.round, 0);
    assert_eq!(got.lease_seconds, 1);
    // Prompt is strictly anonymised: contains task_0 and task_1, NEVER real task names.
    assert!(got.prompt.contains("task_0"), "{}", got.prompt);
    assert!(got.prompt.contains("task_1"), "{}", got.prompt);
    assert!(!got.prompt.contains("collapse/merge"), "{}", got.prompt);
    assert!(!got.prompt.contains("collapse/cancel"), "{}", got.prompt);
    assert!(!got.prompt.contains("merge"), "{}", got.prompt);
    assert!(!got.prompt.contains("cancel"), "{}", got.prompt);
    assert!(got.prompt.contains("dc_submit_abstractions"));

    // Same worker gets own-lease wait; another worker gets held-by-other wait.
    let own = next_abstraction_job(&store, &run, "abs-1", 500, &v)
        .unwrap()
        .wait
        .unwrap();
    assert_eq!(own.abstractions_pending, 1);
    assert!(own.reason.contains("you hold abstraction job 0"));

    let held = next_abstraction_job(&store, &run, "abs-2", 500, &v)
        .unwrap()
        .wait
        .unwrap();
    assert_eq!(held.abstractions_pending, 1);

    // After lease expires (10 + 1000 = 1010; at 1011 it is free), abs-2 gets job 1 for round 0.
    let got2 = next_abstraction_job(&store, &run, "abs-2", 1011, &v)
        .unwrap()
        .job
        .unwrap();
    assert_eq!(got2.job, 1);
    assert_eq!(got2.round, 0);
}

#[test]
fn valid_refactoring_extends_library_and_updates_frontiers_atomically() {
    let mut cfg = base_config(Some(LlmAbstractionSettings {
        rounds: 1,
        max_proposals: 3,
        min_tasks: 2,
        run_stitch: false,
    }));
    cfg.autodoc = true;
    let (dir, store, run, v) = setup_after_it0(
        cfg,
        &[MERGE, CANCEL, ABSORB],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
            (ABSORB, collapse_ref(ABSORB, true)),
        ],
    );
    // Iteration 0 did not run Stitch (run_stitch = false).
    assert!(store.state(&run).unwrap().library().is_empty());

    let got = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();
    let t_merge = anon_label(&store, &run, got.job, MERGE);
    let t_cancel = anon_label(&store, &run, got.job, CANCEL);
    let t_absorb = anon_label(&store, &run, got.job, ABSORB);

    let receipt = submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-1",
        &got.token,
        vec![SubmittedAbstraction {
            name: "collapse_stack".to_owned(),
            code: COLLAPSE_STACK_ABS.to_owned(),
        }],
        vec![
            SubmittedRefactoring {
                task: t_merge,
                code: MERGE_REFACTORED.to_owned(),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: CANCEL_REFACTORED.to_owned(),
            },
            SubmittedRefactoring {
                task: t_absorb,
                code: ABSORB_REFACTORED.to_owned(),
            },
        ],
        Some("test-model".to_owned()),
        20,
    )
    .unwrap();
    assert_eq!(receipt.job, 0);
    assert_eq!(receipt.abstractions_received, 1);
    assert_eq!(receipt.programs_received, 3);

    // While awaiting check, abstractions_pending is still 1 and another job is not issued.
    assert_eq!(
        store.state(&run).unwrap().pending_abstraction_check(),
        Some(0)
    );
    let wait = next_abstraction_job(&store, &run, "abs-2", 25, &v)
        .unwrap()
        .wait
        .unwrap();
    assert_eq!(wait.abstractions_pending, 1);
    assert!(wait.reason.contains("being checked"));

    // Run check_pending -> compiles, binds D35 args, verifies examples/gate, measures growth, validates under J(L), commits!
    let checked = check_pending(&store, &run, &v).unwrap();
    assert_eq!(checked.checked, 1);
    assert_eq!(checked.abstraction_claimed_elsewhere, None);

    let state = store.state(&run).unwrap();
    assert_eq!(state.abstractions_pending(), 0);
    assert_eq!(state.pending_abstraction_check(), None);
    assert_eq!(state.library().len(), 1);
    assert_eq!(state.library()[0].arity, 3);
    assert_eq!(state.library()[0].name, None);
    assert_eq!(state.added_in(0), Some(0));
    // With autodoc on, the new entry now waits for naming!
    assert_eq!(state.names_pending(), 1);
    assert_eq!(state.log_count(LogKind::Abstraction), 1);

    // Every task's frontier now has the refactored program using lib_0 at index 0,
    // with a measured Linear cost!
    for t in [MERGE, CANCEL, ABSORB] {
        let frontier = state.frontier(t).unwrap();
        assert!(
            frontier[0].program.contains("lib_0"),
            "{t} frontier[0] should use lib_0: {}",
            frontier[0].program
        );
        match frontier[0].cost.as_ref().expect("cost measured") {
            ProgramCost::Measured {
                verdict: CostVerdict::Class(CostClass::Linear),
                ..
            } => {}
            other => panic!("{t} expected Linear cost, got {other:?}"),
        }
        // kept_frontiers(0) was also updated atomically.
        assert_eq!(
            state.kept_frontiers(0).unwrap().get(t).unwrap()[0].program,
            frontier[0].program
        );
    }

    // Log record contains the full RefactorReport JSON with accepted = true.
    let logs = store.log(&run).unwrap();
    let abs_log = logs
        .iter()
        .find(|r| r.kind == LogKind::Abstraction)
        .expect("abstraction log record");
    let report: AbstractionCheckReport = serde_json::from_str(&abs_log.text).unwrap();
    assert!(report.accepted);
    assert_eq!(report.new_abstractions, 1);
    assert!(report.abstraction_errors.is_empty());
    assert!(report.program_errors.is_empty());
    let refactor = report.refactor.unwrap();
    assert!(refactor.accepted);
    assert_eq!(refactor.tasks_refactored, 3);

    // Fresh store replay from disk produces identical state!
    let fresh = Store::open(dir.path()).unwrap();
    assert_eq!(fresh.state(&run).unwrap(), state);
}

#[test]
fn d35_binds_multi_use_arguments_passed_to_proposed_abstractions() {
    // Propose an abstraction that evaluates its `f` or `val` argument inside a
    // lambda mapped over a list (so D35 MUST let-bind non-free arguments once!).
    // Without D35, passing a non-free computation `expensive` to `val` would
    // recompute it for every element of `xs`, blowing up cost from Linear to
    // Quadratic or timing out.
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    let got = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();
    let t_merge = anon_label(&store, &run, got.job, MERGE);
    let t_cancel = anon_label(&store, &run, got.job, CANCEL);

    // Parameter `tag` is referenced inside `bfix` lambda (so `repeated_parameters`
    // marks it as multi-use!). Refactored programs pass a non-free expression
    // `(0 + 0)` as `tag`. With D35, `(0 + 0)` is let-bound around the call!
    let abs_code = "\
let collapse_tagged tag redex replace xs =
  let push st x =
    bfix (length st + 2)
      (fun self (st, x) ->
        match st with
        | [] -> [x + tag]
        | t :: rest ->
          if redex t x then
            match replace t x with
            | [] -> rest
            | y :: _ -> self (rest, y)
          else (x + tag) :: st)
      (st, x) in
  reverse (foldl push [] xs)
";
    let merge_prog = "\
let solve xs = collapse_tagged (0 + 0) (fun x y -> x = y) (fun x y -> [x + 1]) xs
";
    let cancel_prog = "\
let solve xs = collapse_tagged (0 + 0) (fun x y -> x + y = 0) (fun x y -> []) xs
";
    submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-1",
        &got.token,
        vec![SubmittedAbstraction {
            name: "collapse_tagged".to_owned(),
            code: abs_code.to_owned(),
        }],
        vec![
            SubmittedRefactoring {
                task: t_merge,
                code: merge_prog.to_owned(),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: cancel_prog.to_owned(),
            },
        ],
        None,
        20,
    )
    .unwrap();
    check_pending(&store, &run, &v).unwrap();
    let state = store.state(&run).unwrap();
    assert_eq!(state.library().len(), 1);
    // Stored core term MUST have let-bound `(add 0 0)` before calling `lib_0` (D35)!
    let merge_stored = &state.frontier(MERGE).unwrap()[0].program;
    assert!(
        merge_stored.contains("(let (add 0 0)"),
        "D35 must let-bind non-free multi-use arg `(add 0 0)`: {merge_stored}"
    );
}

#[test]
fn rejected_bundles_leave_library_and_frontiers_unchanged_and_decrement_pending() {
    let mut cfg = base_config(Some(LlmAbstractionSettings {
        rounds: 1,
        max_proposals: 3,
        min_tasks: 2,
        run_stitch: false,
    }));
    cfg.refuse_bucketing = true;
    let (_dir, store, run, v) = setup_after_it0(
        cfg,
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    let before_merge = store.state(&run).unwrap().frontier(MERGE).unwrap().to_vec();
    let before_cancel = store
        .state(&run)
        .unwrap()
        .frontier(CANCEL)
        .unwrap()
        .to_vec();

    let got = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();
    let t_merge = anon_label(&store, &run, got.job, MERGE);
    let t_cancel = anon_label(&store, &run, got.job, CANCEL);

    // Submit: (0) bad name colliding with primitive `map`, (1) D34 non-value nullary,
    // (2) D36 bucketing abstraction, plus a program failing examples.
    submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-1",
        &got.token,
        vec![
            SubmittedAbstraction {
                name: "map".to_owned(),
                code: "let map x = x".to_owned(),
            },
            SubmittedAbstraction {
                name: "bad_nullary".to_owned(),
                code: "let bad_nullary = 1 + 2".to_owned(),
            },
            SubmittedAbstraction {
                name: "push_bucket".to_owned(),
                code: "let push_bucket a k v = array_set a k (v :: array_get a k)".to_owned(),
            },
        ],
        vec![
            SubmittedRefactoring {
                task: t_merge,
                code: "let solve xs = bad_nullary :: xs".to_owned(),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: "let solve xs = xs".to_owned(),
            },
        ],
        None,
        20,
    )
    .unwrap();
    check_pending(&store, &run, &v).unwrap();

    let state = store.state(&run).unwrap();
    assert_eq!(state.abstractions_pending(), 0);
    assert!(state.library().is_empty());
    assert_eq!(state.frontier(MERGE).unwrap(), before_merge.as_slice());
    assert_eq!(state.frontier(CANCEL).unwrap(), before_cancel.as_slice());

    let logs = store.log(&run).unwrap();
    let abs_log = logs
        .iter()
        .find(|r| r.kind == LogKind::Abstraction)
        .unwrap();
    let report: AbstractionCheckReport = serde_json::from_str(&abs_log.text).unwrap();
    assert!(!report.accepted);
    assert_eq!(report.new_abstractions, 0);
    assert_eq!(report.abstraction_errors.len(), 1);
    assert_eq!(report.abstraction_errors[0].stage, "name");
    assert_eq!(report.program_errors.len(), 2);
    let refactor = report.refactor.unwrap();
    assert!(!refactor.accepted);
    assert_eq!(
        refactor.rejected,
        Some(BundleRejection::NoSurvivingAbstractions)
    );
    assert_eq!(
        refactor.abstractions,
        vec![AbstractionFate::NonValueNullary, AbstractionFate::Bucketing]
    );
}

#[test]
fn foreign_repeat_and_claim_lock_handling() {
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    let got = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();

    // Foreign token is refused.
    assert!(submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-1",
        "wrong-token",
        vec![],
        vec![],
        None,
        15,
    )
    .is_err());

    // Valid empty submission ends the round cleanly once checked.
    submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-1",
        &got.token,
        vec![],
        vec![],
        None,
        20,
    )
    .unwrap();

    // Repeat submission for the same job is accepted as Repeat (not evaluated) up to cap.
    assert!(submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-1",
        &got.token,
        vec![],
        vec![],
        None,
        21,
    )
    .is_ok());

    // While another checker holds the abstraction claim lock, check_pending skips it.
    let claim = store
        .try_claim_abstraction_check(&run, got.job)
        .unwrap()
        .unwrap();
    let skipped = check_pending(&store, &run, &v).unwrap();
    assert_eq!(skipped.checked, 0);
    assert_eq!(skipped.abstraction_claimed_elsewhere, Some(got.job));
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 1);

    // Once released, check_pending checks it and clears abstractions_pending.
    claim.release();
    let done = check_pending(&store, &run, &v).unwrap();
    assert_eq!(done.checked, 1);
    assert_eq!(done.abstraction_claimed_elsewhere, None);
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 0);
}

#[test]
fn multi_round_abstractions_build_sequentially() {
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 2,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 2);

    // Round 0: submit collapse_stack -> accepted.
    let job0 = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();
    assert_eq!(job0.round, 0);
    let t_merge = anon_label(&store, &run, job0.job, MERGE);
    let t_cancel = anon_label(&store, &run, job0.job, CANCEL);
    submit_abstractions(
        &store,
        &run,
        job0.job,
        "abs-1",
        &job0.token,
        vec![SubmittedAbstraction {
            name: "collapse_stack".to_owned(),
            code: COLLAPSE_STACK_ABS.to_owned(),
        }],
        vec![
            SubmittedRefactoring {
                task: t_merge,
                code: MERGE_REFACTORED.to_owned(),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: CANCEL_REFACTORED.to_owned(),
            },
        ],
        None,
        20,
    )
    .unwrap();
    check_pending(&store, &run, &v).unwrap();
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 1);
    assert_eq!(store.state(&run).unwrap().library().len(), 1);

    // Round 1 sees fn_0 in its prompt!
    let job1 = next_abstraction_job(&store, &run, "abs-2", 30, &v)
        .unwrap()
        .job
        .unwrap();
    assert_eq!(job1.round, 1);
    assert!(
        job1.prompt.contains("fn_0"),
        "round 1 prompt must show fn_0 from round 0: {}",
        job1.prompt
    );
    // Submit empty bundle for round 1 -> finishes abstraction phase.
    submit_abstractions(
        &store,
        &run,
        job1.job,
        "abs-2",
        &job1.token,
        vec![],
        vec![],
        None,
        40,
    )
    .unwrap();
    check_pending(&store, &run, &v).unwrap();
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 0);
    // Now batches can proceed!
    assert!(next_batch(&store, &run, "p", 50, &v)
        .unwrap()
        .batch
        .is_some());
}

#[test]
fn prompt_selects_cost_optimal_member_under_lambda() {
    // Give MERGE both its naive (n^2, shorter or different) and good (n)
    // programs in iteration 0 with lambda > 0. Verify the abstractor prompt
    // shows the Linear cost-selected member, not the Quadratic one.
    let mut cfg = base_config(Some(LlmAbstractionSettings {
        rounds: 1,
        max_proposals: 3,
        min_tasks: 2,
        run_stitch: false,
    }));
    cfg.proposals_per_task = 2;
    cfg.lambda = Lambda::new(10_000.0).unwrap();
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r").unwrap();
    store
        .create_run(&run, cfg, vec![MERGE.into(), CANCEL.into()])
        .unwrap();
    let v = VerifierCache::default();
    let naive_merge = collapse_ref(MERGE, false);
    let good_merge = collapse_ref(MERGE, true);
    let good_cancel = collapse_ref(CANCEL, true);
    // Submit 2 programs per task (naive + good for MERGE; good x2 for CANCEL).
    let mut merge_seen = 0;
    for i in 0..4 {
        let w = format!("w{i}");
        let got = next_batch(&store, &run, &w, 0, &v).unwrap().batch.unwrap();
        let t = store
            .state(&run)
            .unwrap()
            .batch(got.batch)
            .unwrap()
            .task
            .clone();
        let prog = if t == MERGE {
            merge_seen += 1;
            if merge_seen == 1 {
                naive_merge.clone()
            } else {
                good_merge.clone()
            }
        } else {
            good_cancel.clone()
        };
        submit(&store, &run, got.batch, &w, &got.token, vec![prog], None, 1).unwrap();
    }
    check_pending(&store, &run, &v).unwrap();
    finish_iteration(&store, &run, &mut InProcess).unwrap();

    // Verify frontier[0] of MERGE is the Linear (good) solution and frontier[1] is Quadratic.
    let state = store.state(&run).unwrap();
    let merge_f = state.frontier(MERGE).unwrap();
    assert_eq!(merge_f.len(), 2);
    assert!(matches!(
        merge_f[0].cost,
        Some(ProgramCost::Measured {
            verdict: CostVerdict::Class(CostClass::Linear),
            ..
        })
    ));

    // Also verify select_best_member picks the Linear member even if members are
    // passed in reversed order (Quadratic first, Linear second)!
    let reversed = vec![merge_f[1].clone(), merge_f[0].clone()];
    let prelude = dc_surface::prelude::Prelude::load().unwrap();
    let chosen = select_best_member(&reversed, 0, &prelude, 10_000.0).unwrap();
    assert_eq!(chosen, merge_f[0].program);

    // And the prompt itself shows the Linear member (`foldl`), not `append` (which only
    // appears in collapse_step / naive).
    let job = next_abstraction_job(&store, &run, "abs", 10, &v)
        .unwrap()
        .job
        .unwrap();
    assert!(
        job.prompt.contains("foldl"),
        "expected Linear foldl solution in prompt: {}",
        job.prompt
    );
    assert!(
        !job.prompt.contains("append ("),
        "prompt must not show the Quadratic naive solution: {}",
        job.prompt
    );
}

#[test]
fn expired_lease_first_valid_submission_wins_and_second_is_repeat() {
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    // Worker A pulls job 0 (deadline 1010).
    let job0 = next_abstraction_job(&store, &run, "abs-a", 10, &v)
        .unwrap()
        .job
        .unwrap();
    // Lease expires; worker B pulls job 1 for the same round 0.
    let job1 = next_abstraction_job(&store, &run, "abs-b", 1011, &v)
        .unwrap()
        .job
        .unwrap();
    assert_eq!(job1.job, 1);
    assert_eq!(job1.round, 0);

    // Worker A submits first (after its lease expired -> Standing::Expired, evaluated!).
    let t_merge = anon_label(&store, &run, job0.job, MERGE);
    let t_cancel = anon_label(&store, &run, job0.job, CANCEL);
    submit_abstractions(
        &store,
        &run,
        job0.job,
        "abs-a",
        &job0.token,
        vec![SubmittedAbstraction {
            name: "collapse_stack".to_owned(),
            code: COLLAPSE_STACK_ABS.to_owned(),
        }],
        vec![
            SubmittedRefactoring {
                task: t_merge,
                code: MERGE_REFACTORED.to_owned(),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: CANCEL_REFACTORED.to_owned(),
            },
        ],
        None,
        1050,
    )
    .unwrap();
    assert_eq!(
        store.state(&run).unwrap().pending_abstraction_check(),
        Some(0)
    );

    // Worker B submits second (Standing::Repeat -> kept but does NOT replace job 0!).
    submit_abstractions(
        &store,
        &run,
        job1.job,
        "abs-b",
        &job1.token,
        vec![],
        vec![],
        None,
        1060,
    )
    .unwrap();
    assert_eq!(
        store.state(&run).unwrap().pending_abstraction_check(),
        Some(0)
    );

    // Checking validates job 0 (worker A's winning submission) and accepts it!
    check_pending(&store, &run, &v).unwrap();
    let state = store.state(&run).unwrap();
    assert_eq!(state.abstractions_pending(), 0);
    assert_eq!(state.library().len(), 1);
}

#[test]
fn chained_abstractions_and_unused_pruning_renumber_cleanly() {
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    let job0 = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();
    let t_merge = anon_label(&store, &run, job0.job, MERGE);
    let t_cancel = anon_label(&store, &run, job0.job, CANCEL);

    // Propose an unused helper at index 0, and the real `collapse_stack` at index 1.
    // `validate_refactoring` must prune index 0 as Unused and renumber index 1 -> lib_0!
    submit_abstractions(
        &store,
        &run,
        job0.job,
        "abs-1",
        &job0.token,
        vec![
            SubmittedAbstraction {
                name: "unused_helper".to_owned(),
                code: "let unused_helper x = x + 1".to_owned(),
            },
            SubmittedAbstraction {
                name: "collapse_stack".to_owned(),
                code: COLLAPSE_STACK_ABS.to_owned(),
            },
        ],
        vec![
            SubmittedRefactoring {
                task: t_merge,
                code: MERGE_REFACTORED.to_owned(),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: CANCEL_REFACTORED.to_owned(),
            },
        ],
        None,
        20,
    )
    .unwrap();
    check_pending(&store, &run, &v).unwrap();

    let state = store.state(&run).unwrap();
    assert_eq!(state.library().len(), 1);
    assert_eq!(state.library()[0].arity, 3);
    assert!(state.frontier(MERGE).unwrap()[0].program.contains("lib_0"));
    assert!(!state.frontier(MERGE).unwrap()[0].program.contains("lib_1"));

    let logs = store.log(&run).unwrap();
    let abs_log = logs
        .iter()
        .find(|r| r.kind == LogKind::Abstraction)
        .unwrap();
    let report: AbstractionCheckReport = serde_json::from_str(&abs_log.text).unwrap();
    assert!(report.accepted);
    assert_eq!(report.new_abstractions, 1);
    let refactor = report.refactor.unwrap();
    assert_eq!(refactor.abstractions[0], AbstractionFate::Unused);
    assert!(matches!(
        refactor.abstractions[1],
        AbstractionFate::Accepted { new_index: 0, .. }
    ));
}

#[test]
fn replay_rejects_malformed_abstraction_events_without_mutating_state() {
    let (_dir, store, run, _v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    let mut state = store.state(&run).unwrap();
    assert_eq!(state.abstractions_pending(), 1);

    // Cannot finish iteration while abstractions_pending > 0.
    assert!(state
        .apply(&Event::IterationFinished {
            iteration: 1,
            used: 0
        })
        .is_err());

    // Malformed AbstractionIssued: duplicate task, unknown task, wrong round, bad deadline.
    for bad_issue in [
        AbstractionIssued {
            job: 0,
            iteration: 1,
            round: 0,
            worker: "w".into(),
            token: "t".into(),
            issued_ms: 10,
            deadline_ms: 10,
            tasks: vec![MERGE.into()],
            prompt: "p".into(),
        },
        AbstractionIssued {
            job: 0,
            iteration: 1,
            round: 1,
            worker: "w".into(),
            token: "t".into(),
            issued_ms: 10,
            deadline_ms: 20,
            tasks: vec![MERGE.into()],
            prompt: "p".into(),
        },
        AbstractionIssued {
            job: 0,
            iteration: 1,
            round: 0,
            worker: "w".into(),
            token: "t".into(),
            issued_ms: 10,
            deadline_ms: 20,
            tasks: vec![MERGE.into(), MERGE.into()],
            prompt: "p".into(),
        },
        AbstractionIssued {
            job: 0,
            iteration: 1,
            round: 0,
            worker: "w".into(),
            token: "t".into(),
            issued_ms: 10,
            deadline_ms: 20,
            tasks: vec!["no/such".into()],
            prompt: "p".into(),
        },
    ] {
        assert!(state.apply(&Event::AbstractionIssued(bad_issue)).is_err());
    }

    // Issue valid job 0 and submit it.
    state
        .apply(&Event::AbstractionIssued(AbstractionIssued {
            job: 0,
            iteration: 1,
            round: 0,
            worker: "w".into(),
            token: "tok".into(),
            issued_ms: 10,
            deadline_ms: 1010,
            tasks: vec![MERGE.into(), CANCEL.into()],
            prompt: "p".into(),
        }))
        .unwrap();
    state
        .apply(&Event::AbstractionSubmitted(AbstractionSubmitted {
            job: 0,
            worker: "w".into(),
            token: "tok".into(),
            iteration: 1,
            received_ms: 20,
            model: None,
            abstractions: vec![],
            programs: vec![],
            standing: Standing::OnTime,
        }))
        .unwrap();

    // Malformed AbstractionChecked events must be rejected (and `apply` asserts no mutation).
    for bad_check in [
        // Wrong library_len
        AbstractionChecked {
            job: 0,
            library_len: 1,
            accepted: false,
            new_library: vec![],
            updated_frontiers: BTreeMap::new(),
        },
        // Rejected with non-empty new_library
        AbstractionChecked {
            job: 0,
            library_len: 0,
            accepted: false,
            new_library: vec![LibraryEntry {
                arity: 1,
                term: "(lam $0)".into(),
                name: None,
                doc: None,
            }],
            updated_frontiers: BTreeMap::new(),
        },
        // Accepted with empty new_library
        AbstractionChecked {
            job: 0,
            library_len: 0,
            accepted: true,
            new_library: vec![],
            updated_frontiers: BTreeMap::from([(MERGE.into(), vec![])]),
        },
        // Accepted with named entry (violates D23)
        AbstractionChecked {
            job: 0,
            library_len: 0,
            accepted: true,
            new_library: vec![LibraryEntry {
                arity: 1,
                term: "(lam $0)".into(),
                name: Some("named".into()),
                doc: None,
            }],
            updated_frontiers: BTreeMap::from([(MERGE.into(), vec![])]),
        },
        // Accepted with unknown task
        AbstractionChecked {
            job: 0,
            library_len: 0,
            accepted: true,
            new_library: vec![LibraryEntry {
                arity: 1,
                term: "(lam $0)".into(),
                name: None,
                doc: None,
            }],
            updated_frontiers: BTreeMap::from([("no/such".into(), vec![])]),
        },
    ] {
        assert!(state.apply(&Event::AbstractionChecked(bad_check)).is_err());
    }
}

#[test]
fn unprintable_deep_frontier_member_does_not_deadlock_abstraction_job() {
    // Regression test for Finding 1: a valid solution with 505 chained
    // top-level `let` bindings exceeds `dc_surface::pretty::MAX_PRETTY_DEPTH`
    // (500), so `surface()` returns `None`. `next_abstraction_job` must still
    // issue the job with a fallback note instead of permanently deadlocking.
    let mut deep_merge = String::from("let a0 = 0\n");
    for i in 1..=505 {
        deep_merge.push_str(&format!("let a{i} = a{}\n", i - 1));
    }
    let v_merge = dc_tasks::families::development()
        .into_iter()
        .find(|v| v.family.name() == MERGE)
        .unwrap();
    deep_merge.push_str(v_merge.source);
    deep_merge.push_str("\nlet solve xs = let _ = a505 in merge_good xs\n");

    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[(MERGE, deep_merge), (CANCEL, collapse_ref(CANCEL, true))],
    );
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 1);
    let got = next_abstraction_job(&store, &run, "abs-deep", 10, &v)
        .unwrap()
        .job
        .expect("must issue job instead of deadlocking");
    assert!(
        got.prompt.contains("too large or deeply nested"),
        "expected fallback message in prompt: {}",
        got.prompt
    );
    // Abstractor can submit empty bundle to clear the round and unblock batches.
    submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-deep",
        &got.token,
        vec![],
        vec![],
        None,
        20,
    )
    .unwrap();
    check_pending(&store, &run, &v).unwrap();
    assert_eq!(store.state(&run).unwrap().abstractions_pending(), 0);
    assert!(next_batch(&store, &run, "p", 30, &v)
        .unwrap()
        .batch
        .is_some());
}

#[test]
fn tuple_parameter_abstraction_is_accepted() {
    // Regression test for Finding 2: a non-final tuple parameter
    // `let collapse_pair (redex, replace) xs = ...` has 2 surface parameters
    // but only 1 leading `Term::Lam` because `dc-surface` inserts `let`
    // projections under the first lambda. Arity must be clamped to `leading`.
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    let got = next_abstraction_job(&store, &run, "abs-tuple", 10, &v)
        .unwrap()
        .job
        .unwrap();
    let t_merge = anon_label(&store, &run, got.job, MERGE);
    let t_cancel = anon_label(&store, &run, got.job, CANCEL);

    let tuple_abs = "\
let collapse_pair (redex, replace) xs =
  let push st x =
    bfix (length st + 2)
      (fun self (st, x) ->
        match st with
        | [] -> [x]
        | t :: rest ->
          if redex t x then
            match replace t x with
            | [] -> rest
            | y :: _ -> self (rest, y)
          else x :: st)
      (st, x) in
  reverse (foldl push [] xs)
";
    submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-tuple",
        &got.token,
        vec![SubmittedAbstraction {
            name: "collapse_pair".to_owned(),
            code: tuple_abs.to_owned(),
        }],
        vec![
            SubmittedRefactoring {
                task: t_merge,
                code: "let solve xs = collapse_pair ((fun x y -> x = y), (fun x y -> [x + 1])) xs"
                    .to_owned(),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: "let solve xs = collapse_pair ((fun x y -> x + y = 0), (fun x y -> [])) xs"
                    .to_owned(),
            },
        ],
        None,
        20,
    )
    .unwrap();
    check_pending(&store, &run, &v).unwrap();
    let state = store.state(&run).unwrap();
    assert_eq!(state.library().len(), 1);
    assert_eq!(state.library()[0].arity, 1);
    assert!(state.frontier(MERGE).unwrap()[0].program.contains("lib_0"));
    assert!(state.frontier(CANCEL).unwrap()[0].program.contains("lib_0"));
}

#[test]
fn identical_expansion_refactoring_reuses_measured_cost_even_with_zero_budget() {
    // Regression test for Finding 3: when a refactored program has the exact
    // same full expansion as an already-measured baseline frontier member,
    // `check_pending_abstraction_with_budget` must reuse that Measured cost
    // even when `budget == Duration::ZERO`, never clobbering it with NotMeasured.
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r-zero").unwrap();
    let mut cfg = base_config(Some(LlmAbstractionSettings {
        rounds: 1,
        max_proposals: 3,
        min_tasks: 2,
        run_stitch: false,
    }));
    cfg.lambda = Lambda::new(1000.0).unwrap();
    store
        .create_run(&run, cfg, vec![MERGE.into(), CANCEL.into()])
        .unwrap();
    let v = VerifierCache::default();
    let inline_merge = "\
let solve xs =
  let push st x =
    bfix (length st + 2)
      (fun self (st, x) ->
        match st with
        | [] -> [x]
        | t :: rest ->
          if (fun a b -> a = b) t x then
            match (fun a b -> [a + 1]) t x with
            | [] -> rest
            | y :: _ -> self (rest, y)
          else x :: st)
      (st, x) in
  reverse (foldl push [] xs)
";
    let inline_cancel = "\
let solve xs =
  let push st x =
    bfix (length st + 2)
      (fun self (st, x) ->
        match st with
        | [] -> [x]
        | t :: rest ->
          if (fun a b -> a + b = 0) t x then
            match (fun a b -> []) t x with
            | [] -> rest
            | y :: _ -> self (rest, y)
          else x :: st)
      (st, x) in
  reverse (foldl push [] xs)
";
    for (i, _) in [MERGE, CANCEL].iter().enumerate() {
        let w = format!("w{i}");
        let got = next_batch(&store, &run, &w, 0, &v).unwrap().batch.unwrap();
        let t = store
            .state(&run)
            .unwrap()
            .batch(got.batch)
            .unwrap()
            .task
            .clone();
        let prog = if t == MERGE {
            inline_merge
        } else {
            inline_cancel
        };
        submit(
            &store,
            &run,
            got.batch,
            &w,
            &got.token,
            vec![prog.to_owned()],
            None,
            1,
        )
        .unwrap();
    }
    check_pending(&store, &run, &v).unwrap();
    finish_iteration(&store, &run, &mut InProcess).unwrap();

    let got = next_abstraction_job(&store, &run, "abs-0", 10, &v)
        .unwrap()
        .job
        .unwrap();
    let t_merge = anon_label(&store, &run, got.job, MERGE);
    let t_cancel = anon_label(&store, &run, got.job, CANCEL);
    submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-0",
        &got.token,
        vec![SubmittedAbstraction {
            name: "collapse_stack".to_owned(),
            code: COLLAPSE_STACK_ABS.to_owned(),
        }],
        vec![
            SubmittedRefactoring {
                task: t_merge,
                code: MERGE_REFACTORED.to_owned(),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: CANCEL_REFACTORED.to_owned(),
            },
        ],
        None,
        20,
    )
    .unwrap();

    // Check with ZERO measurement budget: identical expansions must reuse
    // baseline Measured(Linear) costs without clobbering them to NotMeasured!
    let checked = check_pending_abstraction_with_budget(&store, &run, &v, Duration::ZERO).unwrap();
    assert_eq!(checked.checked, 1);
    let state = store.state(&run).unwrap();
    assert_eq!(state.library().len(), 1);
    for t in [MERGE, CANCEL] {
        let m = &state.frontier(t).unwrap()[0];
        assert!(m.program.contains("lib_0"));
        assert!(
            matches!(
                m.cost,
                Some(ProgramCost::Measured {
                    verdict: CostVerdict::Class(CostClass::Linear),
                    ..
                })
            ),
            "{t} cost was clobbered: {:?}",
            m.cost
        );
    }
}

#[test]
fn capped_foreign_abstractions_do_not_pollute_batch_refusals_and_max_proposals_enforced() {
    // Regression test for Finding 5 + max_proposals enforcement.
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 1,
            min_tasks: 2,
            run_stitch: false,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    let got = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();

    // Exceeding max_proposals (1) is refused without committing.
    let too_many = submit_abstractions(
        &store,
        &run,
        got.job,
        "abs-1",
        &got.token,
        vec![
            SubmittedAbstraction {
                name: "a_one".to_owned(),
                code: "let a_one x = x".to_owned(),
            },
            SubmittedAbstraction {
                name: "a_two".to_owned(),
                code: "let a_two x = x".to_owned(),
            },
        ],
        vec![],
        None,
        12,
    );
    assert!(too_many.is_err());

    // 5 foreign submissions (> max_unchecked_per_batch = 3): all refused,
    // none pollute the batch `refused` file!
    for i in 0..5 {
        assert!(submit_abstractions(
            &store,
            &run,
            got.job,
            "abs-1",
            "wrong",
            vec![],
            vec![],
            None,
            13 + i,
        )
        .is_err());
    }
    let refusals = store.refusals(&run).unwrap().total();
    assert_eq!(refusals.foreign, 0);
    assert_eq!(refusals.repeats, 0);
}

#[test]
fn run_stitch_true_combines_stitch_and_llm_abstractions() {
    // Verify `run_stitch: true` runs Stitch during finish_iteration AND queues
    // the LLM abstraction round afterwards.
    let (_dir, store, run, v) = setup_after_it0(
        base_config(Some(LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: true,
        })),
        &[MERGE, CANCEL],
        &[
            (MERGE, collapse_ref(MERGE, true)),
            (CANCEL, collapse_ref(CANCEL, true)),
        ],
    );
    let state = store.state(&run).unwrap();
    assert!(
        !state.library().is_empty(),
        "run_stitch=true should run Stitch in iteration 0"
    );
    assert_eq!(state.abstractions_pending(), 1);
    let got = next_abstraction_job(&store, &run, "abs-1", 10, &v)
        .unwrap()
        .job
        .unwrap();
    assert!(
        got.prompt.contains("fn_0"),
        "prompt after Stitch must show Stitch's fn_0: {}",
        got.prompt
    );
}

/// Tests that came out of the adversarial review of the change: hostile
/// submissions, races, and what an abstractor can learn from its replies.
mod adv {
    use super::*;

    fn settings(rounds: u32, max_proposals: u32) -> LlmAbstractionSettings {
        LlmAbstractionSettings {
            rounds,
            max_proposals,
            min_tasks: 2,
            run_stitch: false,
        }
    }

    fn three(cfg: RunConfig) -> (TempDir, Store, RunId, VerifierCache) {
        setup_after_it0(
            cfg,
            &[MERGE, CANCEL, ABSORB],
            &[
                (MERGE, collapse_ref(MERGE, true)),
                (CANCEL, collapse_ref(CANCEL, true)),
                (ABSORB, collapse_ref(ABSORB, true)),
            ],
        )
    }

    /// Balanced sum of `leaves`.
    fn balanced(leaves: &[String]) -> String {
        if leaves.len() == 1 {
            return leaves[0].clone();
        }
        let (a, b) = leaves.split_at(leaves.len() / 2);
        format!("({}+{})", balanced(a), balanced(b))
    }

    fn big_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn adv_garbage_submission_ends_round() {
        let (dir, store, run, v) = three(base_config(Some(settings(1, 8))));
        let got = next_abstraction_job(&store, &run, "a", 10, &v)
            .unwrap()
            .job
            .unwrap();
        let abs = vec![
            SubmittedAbstraction {
                name: "\0\u{1}\n".into(),
                code: "\0\0\0".into(),
            },
            SubmittedAbstraction {
                name: "dup".into(),
                code: "let dup x = (x, x)".into(),
            },
            SubmittedAbstraction {
                name: "dup".into(),
                code: "let dup x = (x, x)".into(),
            },
            SubmittedAbstraction {
                name: "é".repeat(100),
                code: "é".repeat(30000),
            },
            SubmittedAbstraction {
                name: "selfy".into(),
                code: "let selfy x = selfy x".into(),
            },
            SubmittedAbstraction {
                name: "two".into(),
                code: "let two x = x\nlet other y = y".into(),
            },
            SubmittedAbstraction {
                name: "unusedp".into(),
                code: "let unusedp x y = x".into(),
            },
            SubmittedAbstraction {
                name: "loopy".into(),
                code: "let loopy x = fix (fun self y -> self y) x".into(),
            },
        ];
        let mut progs = Vec::new();
        for label in [
            "task_0",
            "task_00",
            "task_+1",
            "task_-1",
            "task_99999999999999999999999",
            "task_3",
            "",
            "task_1 ",
        ] {
            if label.is_empty() {
                continue;
            }
            progs.push(SubmittedRefactoring {
                task: label.into(),
                code: "let solve xs = loopy xs".into(),
            });
            progs.push(SubmittedRefactoring {
                task: label.into(),
                code: "let solve xs = fst (dup xs)".into(),
            });
            progs.push(SubmittedRefactoring {
                task: label.into(),
                code: "é".repeat(3000),
            });
        }
        submit_abstractions(&store, &run, got.job, "a", &got.token, abs, progs, None, 20).unwrap();
        let done = check_pending(&store, &run, &v).unwrap();
        assert_eq!(done.checked, 1);
        let state = store.state(&run).unwrap();
        assert_eq!(state.abstractions_pending(), 0);
        let logs = store.log(&run).unwrap();
        let text = &logs
            .iter()
            .find(|r| r.kind == LogKind::Abstraction)
            .unwrap()
            .text;
        eprintln!("REPORT {text}");
        let fresh = Store::open(dir.path()).unwrap();
        assert_eq!(fresh.state(&run).unwrap(), state);
    }

    /// Chained abstractions whose written-out expansion is astronomically
    /// large as a tree (N^k) though small as a DAG.
    #[test]
    fn adv_tree_blowup_abstractions() {
        let (_dir, store, run, v) = three(base_config(Some(settings(1, 8))));
        let got = next_abstraction_job(&store, &run, "a", 10, &v)
            .unwrap()
            .job
            .unwrap();
        let n = 2500;
        let mut abs = Vec::new();
        let leaves: Vec<String> = (0..n)
            .map(|i| {
                if i == 0 {
                    "x".to_owned()
                } else {
                    format!("{i}")
                }
            })
            .collect();
        abs.push(SubmittedAbstraction {
            name: "g0".into(),
            code: format!("let g0 x = {}", balanced(&leaves)),
        });
        for k in 1..8 {
            let leaves: Vec<String> = (0..n)
                .map(|i| {
                    if i == 0 {
                        format!("g{} x", k - 1)
                    } else {
                        format!("g{} {i}", k - 1)
                    }
                })
                .collect();
            abs.push(SubmittedAbstraction {
                name: format!("g{k}"),
                code: format!("let g{k} x = {}", balanced(&leaves)),
            });
        }
        for a in &abs {
            assert!(a.code.len() < MAX_PROGRAM_LEN, "{}", a.code.len());
        }
        let t_merge = anon_label(&store, &run, got.job, MERGE);
        let t_cancel = anon_label(&store, &run, got.job, CANCEL);
        let progs = vec![
            SubmittedRefactoring {
                task: t_merge,
                code: format!(
                    "let dead u = g7 u\n{}",
                    MERGE_REFACTORED.replace("collapse_stack", "cs")
                ),
            },
            SubmittedRefactoring {
                task: t_cancel,
                code: format!(
                    "{}\nlet solve xs = let _ = (fun u -> g7 u) in cancel_good xs\n",
                    dc_tasks::families::development()
                        .into_iter()
                        .find(|v| v.family.name() == CANCEL)
                        .unwrap()
                        .source
                ),
            },
        ];
        submit_abstractions(&store, &run, got.job, "a", &got.token, abs, progs, None, 20).unwrap();
        let t = std::time::Instant::now();
        let done = big_stack(move || {
            let r = check_pending(&store, &run, &v);
            let logs = store.log(&run).unwrap();
            if let Some(l) = logs.iter().find(|r| r.kind == LogKind::Abstraction) {
                eprintln!("REPORT {}", &l.text[..l.text.len().min(4000)]);
            }
            (r, store.state(&run).unwrap().abstractions_pending())
        });
        eprintln!("took {:?}", t.elapsed());
        assert_eq!(done.0.unwrap().checked, 1);
        assert_eq!(done.1, 0);
    }

    /// A correct refactoring whose program has a very deep chain of lets.
    #[test]
    fn adv_deep_let_chain_program() {
        let (_dir, store, run, v) = three(base_config(Some(settings(1, 3))));
        let got = next_abstraction_job(&store, &run, "a", 10, &v)
            .unwrap()
            .job
            .unwrap();
        let mut deep = String::from("let a0 = 0\n");
        let n = 3000;
        for i in 1..=n {
            deep.push_str(&format!("let a{i} = a{}\n", i - 1));
        }
        let mk = |body: &str| {
            format!(
                "{deep}{}",
                body.replace(
                    "let solve xs = ",
                    &format!("let solve xs = let _ = a{n} in ")
                )
            )
        };
        let progs = vec![
            SubmittedRefactoring {
                task: anon_label(&store, &run, got.job, MERGE),
                code: mk(MERGE_REFACTORED),
            },
            SubmittedRefactoring {
                task: anon_label(&store, &run, got.job, CANCEL),
                code: mk(CANCEL_REFACTORED),
            },
            SubmittedRefactoring {
                task: anon_label(&store, &run, got.job, ABSORB),
                code: mk(ABSORB_REFACTORED),
            },
        ];
        for p in &progs {
            assert!(p.code.len() < MAX_PROGRAM_LEN, "{}", p.code.len());
        }
        submit_abstractions(
            &store,
            &run,
            got.job,
            "a",
            &got.token,
            vec![SubmittedAbstraction {
                name: "collapse_stack".into(),
                code: COLLAPSE_STACK_ABS.into(),
            }],
            progs,
            None,
            20,
        )
        .unwrap();
        let done = big_stack(move || {
            let r = check_pending(&store, &run, &v);
            let logs = store.log(&run).unwrap();
            if let Some(l) = logs.iter().find(|r| r.kind == LogKind::Abstraction) {
                eprintln!("REPORT {}", &l.text[..l.text.len().min(3000)]);
            }
            (r, store.state(&run).unwrap().abstractions_pending())
        });
        assert_eq!(done.0.unwrap().checked, 1);
        assert_eq!(done.1, 0);
    }

    /// After an accepted abstraction: a second round, naming, the next
    /// iteration's batches, and its finish all still work, and replay agrees.
    #[test]
    fn adv_accept_then_next_iteration() {
        for run_stitch in [false, true] {
            let mut cfg = base_config(Some(LlmAbstractionSettings {
                rounds: 2,
                max_proposals: 3,
                min_tasks: 2,
                run_stitch,
            }));
            cfg.autodoc = true;
            cfg.lambda = Lambda::new(0.5).unwrap();
            let (dir, store, run, v) = three(cfg);
            let lib0 = store.state(&run).unwrap().library().len();
            eprintln!("run_stitch={run_stitch} library after it0: {lib0}");
            let got = next_abstraction_job(&store, &run, "a", 10, &v)
                .unwrap()
                .job
                .unwrap();
            submit_abstractions(
                &store,
                &run,
                got.job,
                "a",
                &got.token,
                vec![SubmittedAbstraction {
                    name: "collapse_stack".into(),
                    code: COLLAPSE_STACK_ABS.into(),
                }],
                vec![
                    SubmittedRefactoring {
                        task: anon_label(&store, &run, got.job, MERGE),
                        code: MERGE_REFACTORED.into(),
                    },
                    SubmittedRefactoring {
                        task: anon_label(&store, &run, got.job, CANCEL),
                        code: CANCEL_REFACTORED.into(),
                    },
                    SubmittedRefactoring {
                        task: anon_label(&store, &run, got.job, ABSORB),
                        code: ABSORB_REFACTORED.into(),
                    },
                ],
                None,
                20,
            )
            .unwrap();
            assert_eq!(check_pending(&store, &run, &v).unwrap().checked, 1);
            let st = store.state(&run).unwrap();
            eprintln!(
                "after round 0: lib {} pending {} names_pending {}",
                st.library().len(),
                st.abstractions_pending(),
                st.names_pending()
            );
            // round 1: empty
            let got = next_abstraction_job(&store, &run, "a", 30, &v)
                .unwrap()
                .job
                .expect("round 1 job");
            assert_eq!(got.round, 1);
            submit_abstractions(
                &store,
                &run,
                got.job,
                "a",
                &got.token,
                vec![],
                vec![],
                None,
                40,
            )
            .unwrap();
            assert_eq!(check_pending(&store, &run, &v).unwrap().checked, 1);
            let st = store.state(&run).unwrap();
            assert_eq!(st.abstractions_pending(), 0);
            // naming
            let mut now = 50;
            while store.state(&run).unwrap().names_pending() > 0 {
                let nj = next_naming_job(&store, &run, "n", now, &v).unwrap();
                let job = nj
                    .job
                    .unwrap_or_else(|| panic!("naming job expected: {:?}", nj.wait));
                crate::naming::submit_naming(
                    &store,
                    &run,
                    "n",
                    job.job,
                    &job.token,
                    &format!("named_{}", job.job),
                    "does a thing",
                )
                .unwrap();
                now += 10;
            }
            // batches of iteration 1
            for i in 0..3 {
                let w = format!("p{i}");
                let nb = next_batch(&store, &run, &w, now, &v).unwrap();
                let b = nb
                    .batch
                    .unwrap_or_else(|| panic!("batch expected: {:?}", nb.wait));
                let task_name = store
                    .state(&run)
                    .unwrap()
                    .batch(b.batch)
                    .unwrap()
                    .task
                    .clone();
                submit(
                    &store,
                    &run,
                    b.batch,
                    &w,
                    &b.token,
                    vec![collapse_ref(&task_name, true)],
                    None,
                    now + 1,
                )
                .unwrap();
            }
            check_pending(&store, &run, &v).unwrap();
            let fin = finish_iteration(&store, &run, &mut InProcess);
            eprintln!(
                "finish it1: {:?}",
                fin.as_ref()
                    .map(|f| f.new_abstractions)
                    .map_err(|e| e.to_string())
            );
            fin.unwrap();
            let state = store.state(&run).unwrap();
            eprintln!(
                "after it1: lib {} pending {}",
                state.library().len(),
                state.abstractions_pending()
            );
            let fresh = Store::open(dir.path()).unwrap();
            assert_eq!(fresh.state(&run).unwrap(), state);
        }
    }

    /// Two checkers at once: one result, no error.
    #[test]
    fn adv_two_checkers_race() {
        let (_dir, store, run, v) = three(base_config(Some(settings(1, 3))));
        let got = next_abstraction_job(&store, &run, "a", 10, &v)
            .unwrap()
            .job
            .unwrap();
        submit_abstractions(
            &store,
            &run,
            got.job,
            "a",
            &got.token,
            vec![SubmittedAbstraction {
                name: "collapse_stack".into(),
                code: COLLAPSE_STACK_ABS.into(),
            }],
            vec![
                SubmittedRefactoring {
                    task: anon_label(&store, &run, got.job, MERGE),
                    code: MERGE_REFACTORED.into(),
                },
                SubmittedRefactoring {
                    task: anon_label(&store, &run, got.job, CANCEL),
                    code: CANCEL_REFACTORED.into(),
                },
            ],
            None,
            20,
        )
        .unwrap();
        let dirp = _dir.path().to_owned();
        let results: Vec<_> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..4)
                .map(|_| {
                    let dirp = dirp.clone();
                    let run = run.clone();
                    s.spawn(move || {
                        let store = Store::open(&dirp).unwrap();
                        check_pending(&store, &run, &VerifierCache::default())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        eprintln!("{results:?}");
        let checked: usize = results.iter().map(|r| r.as_ref().unwrap().checked).sum();
        assert_eq!(checked, 1);
        let state = store.state(&run).unwrap();
        assert_eq!(state.log_count(LogKind::Abstraction), 1);
        assert_eq!(state.library().len(), 1);
    }

    /// Blind arm: the abstractor's own next reply does not say whether its
    /// bundle was accepted. The run's `names_pending` would: it counts the
    /// entries the bundle added.
    #[test]
    fn adv_wait_reply_does_not_tell_acceptance() {
        let mut seen = Vec::new();
        for accept in [true, false] {
            let mut cfg = base_config(Some(settings(1, 3)));
            cfg.autodoc = true;
            let (_d, store, run, v) = three(cfg);
            let got = next_abstraction_job(&store, &run, "a", 10, &v)
                .unwrap()
                .job
                .unwrap();
            let progs = if accept {
                vec![
                    SubmittedRefactoring {
                        task: anon_label(&store, &run, got.job, MERGE),
                        code: MERGE_REFACTORED.into(),
                    },
                    SubmittedRefactoring {
                        task: anon_label(&store, &run, got.job, CANCEL),
                        code: CANCEL_REFACTORED.into(),
                    },
                    SubmittedRefactoring {
                        task: anon_label(&store, &run, got.job, ABSORB),
                        code: ABSORB_REFACTORED.into(),
                    },
                ]
            } else {
                Vec::new()
            };
            submit_abstractions(
                &store,
                &run,
                got.job,
                "a",
                &got.token,
                vec![SubmittedAbstraction {
                    name: "collapse_stack".into(),
                    code: COLLAPSE_STACK_ABS.into(),
                }],
                progs,
                None,
                20,
            )
            .unwrap();
            check_pending(&store, &run, &v).unwrap();
            let wait = next_abstraction_job(&store, &run, "a", 30, &v)
                .unwrap()
                .wait
                .unwrap();
            eprintln!("accepted={accept}: {wait:?}");
            seen.push(wait);
        }
        assert_eq!(seen[0], seen[1], "the reply differs with acceptance");
    }

    /// Programs and abstractions that spin or allocate: the round still ends.
    #[test]
    fn adv_spinning_and_hungry_programs_end_round() {
        let (_dir, store, run, v) = three(base_config(Some(settings(1, 8))));
        let got = next_abstraction_job(&store, &run, "a", 10, &v)
            .unwrap()
            .job
            .unwrap();
        let abs = vec![
            SubmittedAbstraction {
                name: "spin".into(),
                code: "let spin n = bfix n (fun self k -> self (k + 1)) 0".into(),
            },
            SubmittedAbstraction {
                name: "hog".into(),
                code: "let hog n = array_tabulate n (fun i -> [i; i; i])".into(),
            },
            SubmittedAbstraction {
                name: "grow".into(),
                code: "let grow n = foldl (fun acc i -> append acc acc) [1] (range 0 n)".into(),
            },
        ];
        let mut progs = Vec::new();
        for t in [MERGE, CANCEL, ABSORB] {
            let label = anon_label(&store, &run, got.job, t);
            for body in [
                "spin 1000000000000",
                "hog 1000000000000",
                "grow 80",
                "array_size (hog 50000000)",
            ] {
                progs.push(SubmittedRefactoring {
                    task: label.clone(),
                    code: format!("let solve xs = let _ = {body} in xs"),
                });
            }
        }
        submit_abstractions(&store, &run, got.job, "a", &got.token, abs, progs, None, 20).unwrap();
        let t = std::time::Instant::now();
        let done = check_pending(&store, &run, &v).unwrap();
        eprintln!("took {:?}", t.elapsed());
        let logs = store.log(&run).unwrap();
        let text = &logs
            .iter()
            .find(|r| r.kind == LogKind::Abstraction)
            .unwrap()
            .text;
        eprintln!("REPORT {}", &text[..text.len().min(3000)]);
        assert_eq!(done.checked, 1);
        assert_eq!(store.state(&run).unwrap().abstractions_pending(), 0);
    }

    const GATED: &str = "dominance/weighted-inversions";

    fn one_round_two_tasks(cfg: RunConfig) -> (TempDir, Store, RunId, VerifierCache) {
        setup_after_it0(
            cfg,
            &[MERGE, CANCEL],
            &[
                (MERGE, collapse_ref(MERGE, true)),
                (CANCEL, collapse_ref(CANCEL, true)),
            ],
        )
    }

    fn report_of(store: &Store, run: &RunId) -> AbstractionCheckReport {
        let logs = store.log(run).unwrap();
        let text = &logs
            .iter()
            .find(|r| r.kind == LogKind::Abstraction)
            .unwrap()
            .text;
        serde_json::from_str(text).unwrap()
    }

    /// A validation that fails on the bundle or panics ends the round with a rejection
    /// that says why, and does not leave the submission pending.
    #[test]
    fn adv_validation_that_fails_or_panics_ends_the_round() {
        type Boxed = Box<Validate<'static>>;
        let cases: [(Boxed, &str); 2] = [
            (
                Box::new(|_| Err(Failure::Bundle("the validator broke".to_owned()))),
                "the validator broke",
            ),
            (
                Box::new(|_| panic!("boom in validation")),
                "boom in validation",
            ),
        ];
        for (validate, why) in cases {
            let (_d, store, run, v) = one_round_two_tasks(base_config(Some(settings(1, 3))));
            let got = next_abstraction_job(&store, &run, "a", 10, &v)
                .unwrap()
                .job
                .unwrap();
            submit_abstractions(
                &store,
                &run,
                got.job,
                "a",
                &got.token,
                vec![SubmittedAbstraction {
                    name: "collapse_stack".into(),
                    code: COLLAPSE_STACK_ABS.into(),
                }],
                Vec::new(),
                None,
                20,
            )
            .unwrap();
            let done = check_pending_abstraction_with(&store, &run, &*validate).unwrap();
            assert_eq!(done.checked, 1);
            let state = store.state(&run).unwrap();
            assert_eq!(state.abstractions_pending(), 0);
            assert_eq!(state.pending_abstraction_check(), None);
            assert!(state.library().is_empty());
            let report = report_of(&store, &run);
            assert!(!report.accepted);
            assert!(report.refactor.is_none());
            assert!(report.error.as_deref().unwrap().contains(why), "{report:?}");
            // The proposer is no longer held.
            assert!(next_batch(&store, &run, "p", 30, &v)
                .unwrap()
                .batch
                .is_some());
        }
    }

    /// A refactored program that passes its task's examples but not its gate
    /// is turned away, unless the run skips the gate.
    #[test]
    fn adv_gate_turns_away_a_refactored_program() {
        for skip_gate in [false, true] {
            let mut cfg = base_config(Some(settings(1, 3)));
            cfg.skip_gate = skip_gate;
            let (_d, store, run, v) = setup_after_it0(
                cfg,
                &[GATED, MERGE],
                &[
                    (GATED, collapse_ref(GATED, true)),
                    (MERGE, collapse_ref(MERGE, true)),
                ],
            );
            let got = next_abstraction_job(&store, &run, "a", 10, &v)
                .unwrap()
                .job
                .unwrap();
            submit_abstractions(
                &store,
                &run,
                got.job,
                "a",
                &got.token,
                vec![SubmittedAbstraction {
                    name: "collapse_stack".into(),
                    code: COLLAPSE_STACK_ABS.into(),
                }],
                vec![SubmittedRefactoring {
                    task: anon_label(&store, &run, got.job, GATED),
                    code: format!(
                        "{}\nlet solve xs = weighted_inversions_naive xs\n",
                        dc_tasks::families::dominance::SOURCE
                    ),
                }],
                None,
                20,
            )
            .unwrap();
            check_pending(&store, &run, &v).unwrap();
            let report = report_of(&store, &run);
            if skip_gate {
                assert!(report.program_errors.is_empty(), "{report:?}");
            } else {
                assert_eq!(report.program_errors.len(), 1, "{report:?}");
                assert_eq!(report.program_errors[0].stage, "run");
                assert!(
                    report.program_errors[0].error.contains("large input"),
                    "{report:?}"
                );
            }
        }
    }

    /// The run's `max_memory` is the limit when a refactored program runs its
    /// task's examples.
    #[test]
    fn adv_max_memory_limits_a_refactored_program() {
        let low = 32 << 20;
        assert!(low < dc_tasks::harness::DEFAULT_MAX_MEMORY);
        for (max_memory, expected) in [
            (low, "memory limit"),
            (dc_tasks::harness::DEFAULT_MAX_MEMORY, "wrong output"),
        ] {
            let mut cfg = base_config(Some(settings(1, 3)));
            cfg.max_memory = max_memory;
            let (_d, store, run, v) = one_round_two_tasks(cfg);
            let got = next_abstraction_job(&store, &run, "a", 10, &v)
                .unwrap()
                .job
                .unwrap();
            submit_abstractions(
                &store,
                &run,
                got.job,
                "a",
                &got.token,
                vec![SubmittedAbstraction {
                    name: "hog".into(),
                    code: "let hog n = array_tabulate n (fun i -> [i; i; i])".into(),
                }],
                vec![SubmittedRefactoring {
                    task: anon_label(&store, &run, got.job, MERGE),
                    code: "let solve xs = let _ = array_size (hog 200000) in 0 :: xs".into(),
                }],
                None,
                20,
            )
            .unwrap();
            check_pending(&store, &run, &v).unwrap();
            let report = report_of(&store, &run);
            assert_eq!(report.program_errors.len(), 1, "{report:?}");
            assert!(
                report.program_errors[0].error.contains(expected),
                "{max_memory}: {report:?}"
            );
        }
    }

    /// The labels `task_0`, `task_1`, ... do not follow the run's task order
    /// in every job, and each job lists every eligible task once.
    #[test]
    fn adv_task_labels_are_shuffled() {
        let mut shuffled = false;
        for seed in 0..8 {
            let mut cfg = base_config(Some(settings(1, 3)));
            cfg.seed = seed;
            let (_d, store, run, v) = three(cfg);
            let got = next_abstraction_job(&store, &run, "a", 10, &v)
                .unwrap()
                .job
                .unwrap();
            let state = store.state(&run).unwrap();
            let listed = state.abstraction_job(got.job).unwrap().tasks.clone();
            let mut sorted = listed.clone();
            sorted.sort();
            let mut all = state.tasks().to_vec();
            all.sort();
            assert_eq!(sorted, all);
            shuffled |= listed != state.tasks();
        }
        assert!(shuffled, "no seed gave an order other than the run's");
    }

    /// A claim file left for a job that no longer waits is removed by the
    /// next check.
    #[test]
    fn adv_a_stale_claim_file_is_removed() {
        let (_d, store, run, v) = one_round_two_tasks(base_config(Some(settings(1, 3))));
        drop(store.try_claim_abstraction_check(&run, 5).unwrap().unwrap());
        assert_eq!(store.abstraction_check_claims(&run).unwrap(), vec![5]);
        check_pending(&store, &run, &v).unwrap();
        assert!(store.abstraction_check_claims(&run).unwrap().is_empty());
    }

    /// An abstraction that passes a computed argument to an earlier
    /// abstraction, which uses that parameter in a loop, has the argument
    /// bound once in its stored term (D35).
    #[test]
    fn adv_d35_binds_arguments_inside_a_proposed_abstraction() {
        let mut env = CandidateEnv::new(&[], dc_tasks::harness::DEFAULT_MAX_MEMORY).unwrap();
        env.add_abstraction("add_all", "let add_all tag xs = map (fun x -> x + tag) xs")
            .unwrap();
        let caller = env
            .add_abstraction("add_len", "let add_len k xs = add_all (length xs + k) xs")
            .unwrap();
        eprintln!("TERM {}", caller.term);
        assert!(!caller.term.contains("(lib_0 ("), "{}", caller.term);
    }
}

/// Tests that came out of the second review: what a failed check costs, and
/// the fixes that had no test.
mod rev2 {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    fn settings() -> LlmAbstractionSettings {
        LlmAbstractionSettings {
            rounds: 1,
            max_proposals: 3,
            min_tasks: 2,
            run_stitch: false,
        }
    }

    fn two() -> (TempDir, Store, RunId, VerifierCache) {
        setup_after_it0(
            base_config(Some(settings())),
            &[MERGE, CANCEL],
            &[
                (MERGE, collapse_ref(MERGE, true)),
                (CANCEL, collapse_ref(CANCEL, true)),
            ],
        )
    }

    /// `let big x = let a1 = (x, x) in let a2 = (a1, a1) in ... in <tail>`.
    fn pairs(n: usize, tail_is_x: bool) -> String {
        let mut s = String::from("let big x =\n  let a0 = (x, x) in\n");
        for i in 1..=n {
            s.push_str(&format!("  let a{i} = (a{}, a{}) in\n", i - 1, i - 1));
        }
        if tail_is_x {
            s.push_str(&format!("  let _ = a{n} in x\n"));
        } else {
            s.push_str(&format!("  a{n}\n"));
        }
        s
    }

    /// A whole check of a small submission whose abstraction has a type that
    /// doubles 60 times: does the round end?
    #[test]
    fn rev2_doubling_type_submission_ends_the_round() {
        let (_d, store, run, v) = two();
        let got = next_abstraction_job(&store, &run, "a", 10, &v)
            .unwrap()
            .job
            .unwrap();
        let code = pairs(60, true);
        assert!(code.len() < 2000, "{}", code.len());
        submit_abstractions(
            &store,
            &run,
            got.job,
            "a",
            &got.token,
            vec![SubmittedAbstraction {
                name: "big".into(),
                code,
            }],
            Vec::new(),
            None,
            20,
        )
        .unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn(move || {
                let r = check_pending(&store, &run, &v).map(|c| c.checked);
                let _ = tx.send((r, store.state(&run).unwrap().abstractions_pending()));
            })
            .unwrap();
        match rx.recv_timeout(Duration::from_secs(120)) {
            Ok((r, pending)) => {
                assert_eq!(r.unwrap(), 1);
                assert_eq!(pending, 0);
            }
            Err(_) => panic!(
                "the check of a 1.5 kB submission still runs after 120 s; the round is pending"
            ),
        }
    }

    /// A check that cannot be set up, for a cause outside the submission,
    /// leaves the submission pending. A later check validates it.
    #[test]
    fn rev2_a_setup_failure_keeps_the_submission_pending() {
        let (_d, store, run, v) = two();
        let got = next_abstraction_job(&store, &run, "a", 10, &v)
            .unwrap()
            .job
            .unwrap();
        submit_abstractions(
            &store,
            &run,
            got.job,
            "a",
            &got.token,
            vec![SubmittedAbstraction {
                name: "collapse_stack".into(),
                code: COLLAPSE_STACK_ABS.into(),
            }],
            vec![
                SubmittedRefactoring {
                    task: anon_label(&store, &run, got.job, MERGE),
                    code: MERGE_REFACTORED.into(),
                },
                SubmittedRefactoring {
                    task: anon_label(&store, &run, got.job, CANCEL),
                    code: CANCEL_REFACTORED.into(),
                },
            ],
            None,
            20,
        )
        .unwrap();
        let failed = check_pending_abstraction_with(&store, &run, &|_| {
            Err(Failure::Setup(Refused::State(
                "the prelude does not load".to_owned(),
            )))
        });
        assert!(
            matches!(&failed, Err(Refused::State(why)) if why.contains("does not load")),
            "{failed:?}"
        );
        let state = store.state(&run).unwrap();
        assert_eq!(state.abstractions_pending(), 1);
        assert_eq!(state.pending_abstraction_check(), Some(got.job));
        assert!(store
            .log(&run)
            .unwrap()
            .iter()
            .all(|r| r.kind != LogKind::Abstraction));

        assert_eq!(check_pending(&store, &run, &v).unwrap().checked, 1);
        let state = store.state(&run).unwrap();
        assert_eq!(state.abstractions_pending(), 0);
        assert_eq!(state.library().len(), 1);
    }

    /// Time between two sweeps does not count against the sweep budget, and
    /// time inside a sweep does.
    #[test]
    fn rev2_sweep_budget_counts_only_time_inside_a_sweep() {
        let budget = Duration::from_secs(3600);
        let mut sweeps = SweepBudget::new(budget);
        assert!(!sweeps.spend(|out_of_time| out_of_time()));
        // As when a slow program's examples run between two sweeps.
        std::thread::sleep(Duration::from_millis(50));
        assert!(sweeps.left > budget - Duration::from_millis(50));

        let mut sweeps = SweepBudget::new(Duration::from_millis(20));
        let ran_out = sweeps.spend(|out_of_time| {
            std::thread::sleep(Duration::from_millis(40));
            out_of_time()
        });
        assert!(ran_out);
        assert_eq!(sweeps.left, Duration::ZERO);
        // With nothing left, the next sweep is out of time at once.
        assert!(sweeps.spend(|out_of_time| out_of_time()));
    }

    /// Submits a bundle that the real validation accepts, and gives back
    /// what is needed to check it.
    fn good_bundle_pending() -> (TempDir, Store, RunId, VerifierCache, u64) {
        let (d, store, run, v) = two();
        let got = next_abstraction_job(&store, &run, "a", 10, &v)
            .unwrap()
            .job
            .unwrap();
        submit_abstractions(
            &store,
            &run,
            got.job,
            "a",
            &got.token,
            vec![SubmittedAbstraction {
                name: "collapse_stack".into(),
                code: COLLAPSE_STACK_ABS.into(),
            }],
            vec![
                SubmittedRefactoring {
                    task: anon_label(&store, &run, got.job, MERGE),
                    code: MERGE_REFACTORED.into(),
                },
                SubmittedRefactoring {
                    task: anon_label(&store, &run, got.job, CANCEL),
                    code: CANCEL_REFACTORED.into(),
                },
            ],
            None,
            20,
        )
        .unwrap();
        (d, store, run, v, got.job)
    }

    /// The real validation, on a snapshot whose library does not load, fails
    /// as a setup failure: the submission stays pending.
    #[test]
    fn rev2_a_library_that_does_not_load_is_a_setup_failure() {
        let (_d, store, run, _v, job) = good_bundle_pending();
        let failed = check_pending_abstraction_with(&store, &run, &|snap| {
            let mut broken = snap.clone();
            broken.library.push(LibraryEntry {
                arity: 0,
                term: "(not a term".to_owned(),
                name: None,
                doc: None,
            });
            validate_snapshot(&broken, Duration::from_secs(600))
        });
        assert!(
            matches!(&failed, Err(Refused::State(why)) if why.contains("library entry 0")),
            "{failed:?}"
        );
        let state = store.state(&run).unwrap();
        assert_eq!(state.pending_abstraction_check(), Some(job));
        assert_eq!(state.log_count(LogKind::Abstraction), 0);
    }

    /// The real validation, on a snapshot with a frontier member that
    /// `validate_refactoring` refuses, ends the round with a rejection.
    #[test]
    fn rev2_a_validate_refactoring_error_ends_the_round() {
        let (_d, store, run, _v, _job) = good_bundle_pending();
        let done = check_pending_abstraction_with(&store, &run, &|snap| {
            let mut broken = snap.clone();
            let members = broken.frontiers.get_mut(MERGE).unwrap();
            members[0].program = "(lib_99 1)".to_owned();
            validate_snapshot(&broken, Duration::from_secs(600))
        })
        .unwrap();
        assert_eq!(done.checked, 1);
        let state = store.state(&run).unwrap();
        assert_eq!(state.abstractions_pending(), 0);
        assert!(state.library().is_empty());
        assert_eq!(state.log_count(LogKind::Abstraction), 1);
        let logs = store.log(&run).unwrap();
        let text = &logs
            .iter()
            .find(|r| r.kind == LogKind::Abstraction)
            .unwrap()
            .text;
        let report: AbstractionCheckReport = serde_json::from_str(text).unwrap();
        assert!(!report.accepted);
        assert!(
            report
                .error
                .as_deref()
                .unwrap()
                .contains("refactoring validation failed"),
            "{report:?}"
        );
    }
}
