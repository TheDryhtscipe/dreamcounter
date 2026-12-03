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
fn d35_binds_multi_use_arguments_in_proposed_abstractions() {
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
