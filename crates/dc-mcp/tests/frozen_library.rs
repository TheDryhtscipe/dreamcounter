//! A run whose library is another run's final library, frozen (decision
//! D47): `dc_create_run` with `frozen_library_from` copies the library of a
//! run in another state directory, names and docs included, and the new run
//! never changes it.

use std::path::Path;

mod common;

use common::client::Client;
use dc_mcp::state::RunId;
use dc_mcp::store::Store;
use serde_json::{json, Value};

const TASKS: [&str; 3] = ["collapse/merge", "collapse/cancel", "collapse/absorb"];

fn solves(task: &str) -> String {
    let v = dc_tasks::families::development()
        .into_iter()
        .find(|v| v.family.name() == task)
        .unwrap();
    format!(
        "{}\nlet solve = {}\n",
        v.source,
        v.references.last().unwrap().entry
    )
}

/// A program that solves `task` and whose `solve` refers to `abs_0` in a
/// binding it does not use, so it compiles only where `abs_0` is in scope.
fn uses_abs_0(task: &str) -> String {
    let v = dc_tasks::families::development()
        .into_iter()
        .find(|v| v.family.name() == task)
        .unwrap();
    format!(
        "{}\nlet solve xs = let u = abs_0 in {} xs\n",
        v.source,
        v.references.last().unwrap().entry
    )
}

/// Waits until the run has no submission waiting to be checked.
fn wait_for_checks(operator: &mut Client, proposer: &mut Client, run: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        assert!(
            proposer.child.try_wait().unwrap().is_none(),
            "the proposer's server stopped"
        );
        let stats = operator
            .call("dc_proposal_stats", json!({ "run": run }))
            .unwrap();
        let current = stats["iterations"].as_array().unwrap().last().unwrap();
        if current["pending_checks"] == 0 {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "{stats}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// Hands out one batch for each task of `run` in `dir` and submits each
/// program `program` makes for its task. Returns the prompt of the first
/// batch.
fn fill_iteration(
    dir: &Path,
    operator: &mut Client,
    run: &str,
    program: fn(&str) -> String,
) -> String {
    let store = Store::open(dir).unwrap();
    let id = RunId::new(run).unwrap();
    let mut proposer = Client::start_proposer(dir, run);
    let mut first = None;
    for i in 0..TASKS.len() {
        let worker = format!("agent-{i}");
        let got = proposer
            .call("dc_next_batch", json!({ "worker": worker }))
            .unwrap();
        let batch = got["batch"]["batch"].as_u64().expect("a batch");
        first.get_or_insert_with(|| got["batch"]["prompt"].as_str().unwrap().to_owned());
        let task = store
            .read(&id, |s| s.batch(batch).unwrap().task.clone())
            .unwrap();
        proposer
            .call(
                "dc_submit",
                json!({
                    "worker": worker, "batch": batch, "token": got["batch"]["token"],
                    "programs": [program(&task)]
                }),
            )
            .unwrap();
    }
    wait_for_checks(operator, &mut proposer, run);
    first.unwrap()
}

/// The library section of a payload: from its heading to the next.
fn library_section(prompt: &str) -> &str {
    let start = prompt.find("## Library").expect("a library section");
    let rest = &prompt[start..];
    let end = rest[2..].find("\n## ").map_or(rest.len(), |e| e + 3);
    &rest[..end]
}

/// Each entry of `dc_library` as (arity, term, name, doc).
fn entries(library: &Value) -> Vec<(Value, Value, Value, Value)> {
    library["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["arity"].clone(),
                e["term"].clone(),
                e["name"].clone(),
                e["doc"].clone(),
            )
        })
        .collect()
}

fn evaluation_run(run: &str, from_dir: &Path, from_run: &str, learning: bool) -> Value {
    json!({
        "run": run, "seed": 9, "proposals_per_task": 1, "frontier_size": 2,
        "tasks": TASKS, "library_learning": learning,
        "frozen_library_from": { "state_dir": from_dir.to_str().unwrap(), "run": from_run }
    })
}

#[test]
fn an_evaluation_run_starts_with_a_trained_runs_library_and_keeps_it() {
    let trained_dir = tempfile::TempDir::new().unwrap();
    let eval_dir = tempfile::TempDir::new().unwrap();

    // A trained run: one iteration, whose Stitch entries are then named.
    let mut trainer = Client::start(trained_dir.path());
    trainer
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                "stitch_wall_seconds": 120, "stitch_memory_mib": 2048,
                "autodoc": true, "tasks": TASKS
            }),
        )
        .unwrap();
    fill_iteration(trained_dir.path(), &mut trainer, "r1", solves);
    let done = trainer
        .call("dc_finish_iteration", json!({ "run": "r1" }))
        .unwrap();
    let found = done["new_abstractions"].as_u64().unwrap();
    assert!(found > 0, "{done}");

    let mut evaluator = Client::start(eval_dir.path());

    // Not while an entry has no name or doc.
    let unnamed = evaluator
        .call(
            "dc_create_run",
            evaluation_run("early", trained_dir.path(), "r1", false),
        )
        .unwrap_err();
    assert!(unnamed.contains("no name"), "{unnamed}");

    let mut namer = Client::start_namer(trained_dir.path(), "r1");
    for k in 0..found {
        let worker = format!("namer-{k}");
        let job = namer
            .call("dc_next_naming_job", json!({ "worker": worker }))
            .unwrap();
        namer
            .call(
                "dc_submit_naming",
                json!({
                    "worker": worker, "job": job["job"]["job"], "token": job["job"]["token"],
                    "name": format!("abs_{k}"), "doc": format!("Abstraction {k}.")
                }),
            )
            .unwrap();
    }
    let trained_library = trainer.call("dc_library", json!({ "run": "r1" })).unwrap();
    assert_eq!(entries(&trained_library).len() as u64, found);

    // Not in a run that learns a library.
    let learning = evaluator
        .call(
            "dc_create_run",
            evaluation_run("learns", trained_dir.path(), "r1", true),
        )
        .unwrap_err();
    assert!(learning.contains("library_learning"), "{learning}");
    // Not from a directory that is not there, which is not made.
    let gone = trained_dir.path().join("no-such-dir");
    let missing = evaluator
        .call("dc_create_run", evaluation_run("gone", &gone, "r1", false))
        .unwrap_err();
    assert!(missing.contains("no-such-dir"), "{missing}");
    assert!(!gone.exists());
    // Not from a run that is not there.
    let no_run = evaluator
        .call(
            "dc_create_run",
            evaluation_run("none", trained_dir.path(), "r9", false),
        )
        .unwrap_err();
    assert!(no_run.contains("r9"), "{no_run}");

    // The evaluation run, in another state directory.
    let created = evaluator
        .call(
            "dc_create_run",
            evaluation_run("e1", trained_dir.path(), "r1", false),
        )
        .unwrap();
    assert_eq!(
        created["library_size"].as_u64().unwrap(),
        found,
        "{created}"
    );
    assert_eq!(created["library_learning"], false, "{created}");
    assert_eq!(created["unnamed"], 0, "{created}");
    let eval_library = evaluator
        .call("dc_library", json!({ "run": "e1" }))
        .unwrap();
    assert_eq!(entries(&eval_library), entries(&trained_library));

    // Its first payload shows the library as the trained run's does.
    let mut trained_proposer = Client::start_proposer(trained_dir.path(), "r1");
    let trained_batch = trained_proposer
        .call("dc_next_batch", json!({ "worker": "t-0" }))
        .unwrap();
    let trained_prompt = trained_batch["batch"]["prompt"].as_str().unwrap();
    // A batch handed out in the trained run's next iteration changes
    // nothing: the library is the one after 1 iteration ended.
    let mut pinned = evaluation_run("pinned", trained_dir.path(), "r1", false);
    pinned["frozen_library_from"]["iterations_ended"] = json!(1);
    let copied = evaluator.call("dc_create_run", pinned).unwrap();
    let from = copied["frozen_library_from"].as_str().unwrap();
    assert!(from.contains("after 1 iterations ended"), "{from}");
    // The copy is refused if the run has ended another number.
    let mut wrong = evaluation_run("wrong", trained_dir.path(), "r1", false);
    wrong["frozen_library_from"]["iterations_ended"] = json!(3);
    let refused = evaluator.call("dc_create_run", wrong).unwrap_err();
    assert!(refused.contains("has ended 1"), "{refused}");
    let eval_prompt = fill_iteration(eval_dir.path(), &mut evaluator, "e1", uses_abs_0);
    let shown = library_section(&eval_prompt);
    assert!(shown.contains("abs_0"), "{shown}");
    assert!(shown.contains("-- Abstraction 0."), "{shown}");
    assert_eq!(shown, library_section(trained_prompt));

    // Programs that call the library's entries pass.
    let stats = evaluator
        .call("dc_proposal_stats", json!({ "run": "e1" }))
        .unwrap();
    let uptake = &stats["iterations"][0]["library_uptake"];
    assert_eq!(uptake["passed"], 3, "{stats}");
    assert_eq!(uptake["using_library"], 3, "{stats}");

    // Ending the iteration leaves the library as it was.
    let ended = evaluator
        .call("dc_finish_iteration", json!({ "run": "e1" }))
        .unwrap();
    assert_eq!(ended["finished_iteration"], 0, "{ended}");
    assert_eq!(ended["new_abstractions"], 0, "{ended}");
    let after = evaluator
        .call("dc_library", json!({ "run": "e1" }))
        .unwrap();
    assert_eq!(entries(&after), entries(&trained_library));
    let status = evaluator
        .call("dc_run_status", json!({ "run": "e1" }))
        .unwrap();
    assert_eq!(status["iteration"], 1, "{status}");
    assert_eq!(status["unnamed"], 0, "{status}");

    // With every program of the trained run's iteration 1 in, the library
    // after 1 iteration ended is still copied, the same as before.
    let store = Store::open(trained_dir.path()).unwrap();
    let r1 = RunId::new("r1").unwrap();
    let mut batches = vec![("t-0".to_owned(), trained_batch["batch"].clone())];
    for i in 1..TASKS.len() {
        let worker = format!("t-{i}");
        let got = trained_proposer
            .call("dc_next_batch", json!({ "worker": worker }))
            .unwrap();
        batches.push((worker, got["batch"].clone()));
    }
    for (worker, batch) in &batches {
        let id = batch["batch"].as_u64().unwrap();
        let task = store
            .read(&r1, |s| s.batch(id).unwrap().task.clone())
            .unwrap();
        trained_proposer
            .call(
                "dc_submit",
                json!({
                    "worker": worker, "batch": id, "token": batch["token"],
                    "programs": [solves(&task)]
                }),
            )
            .unwrap();
    }
    wait_for_checks(&mut trainer, &mut trained_proposer, "r1");
    let mut due = evaluation_run("due", trained_dir.path(), "r1", false);
    due["frozen_library_from"]["iterations_ended"] = json!(1);
    let copied_again = evaluator.call("dc_create_run", due).unwrap();
    assert_eq!(
        copied_again["frozen_library_from"],
        copied["frozen_library_from"]
    );
}

/// A run with LLM abstractions and no Stitch (the D47 training settings)
/// adds its last round's entries after its last iteration ends. Its library
/// is not final until that round is done, so it cannot be frozen before.
#[test]
fn a_library_is_not_frozen_while_an_abstraction_round_is_pending() {
    let trained_dir = tempfile::TempDir::new().unwrap();
    let eval_dir = tempfile::TempDir::new().unwrap();
    let tasks = ["collapse/merge", "collapse/cancel"];
    let mut trainer = Client::start(trained_dir.path());
    trainer
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                "autodoc": true, "tasks": tasks,
                "llm_abstractions": {
                    "rounds": 1, "max_proposals": 3, "min_tasks": 2, "run_stitch": false
                }
            }),
        )
        .unwrap();
    let store = Store::open(trained_dir.path()).unwrap();
    let id = RunId::new("r1").unwrap();
    let fill = |trainer: &mut Client, tag: &str| {
        let mut proposer = Client::start_proposer(trained_dir.path(), "r1");
        for i in 0..tasks.len() {
            let worker = format!("{tag}-{i}");
            let got = proposer
                .call("dc_next_batch", json!({ "worker": worker }))
                .unwrap();
            let batch = got["batch"]["batch"].as_u64().expect("a batch");
            let task = store
                .read(&id, |s| s.batch(batch).unwrap().task.clone())
                .unwrap();
            proposer
                .call(
                    "dc_submit",
                    json!({
                        "worker": worker, "batch": batch, "token": got["batch"]["token"],
                        "programs": [solves(&task)]
                    }),
                )
                .unwrap();
        }
        wait_for_checks(trainer, &mut proposer, "r1");
    };
    let status = |c: &mut Client| c.call("dc_run_status", json!({ "run": "r1" })).unwrap();

    // Iteration 0, then a round that adds one entry, which is named.
    fill(&mut trainer, "a");
    trainer
        .call("dc_finish_iteration", json!({ "run": "r1" }))
        .unwrap();
    let mut abstractor = Client::start_abstractor(trained_dir.path(), "r1");
    let got = abstractor
        .call("dc_next_abstraction_job", json!({ "worker": "abs-0" }))
        .unwrap();
    let job = got["job"]["job"].as_u64().unwrap();
    let job_tasks = store
        .read(&id, |s| s.abstraction_job(job).unwrap().tasks.clone())
        .unwrap();
    let label = |real: &str| format!("task_{}", job_tasks.iter().position(|t| t == real).unwrap());
    let code = "let collapse_stack redex replace xs =\n  let push st x =\n    bfix (length st + 2)\n      (fun self (st, x) ->\n        match st with\n        | [] -> [x]\n        | t :: rest ->\n          if redex t x then\n            match replace t x with\n            | [] -> rest\n            | y :: _ -> self (rest, y)\n          else x :: st)\n      (st, x) in\n  reverse (foldl push [] xs)\n";
    abstractor
        .call(
            "dc_submit_abstractions",
            json!({
                "worker": "abs-0", "job": job, "token": got["job"]["token"],
                "abstractions": [{ "name": "collapse_stack", "code": code }],
                "programs": [
                    {
                        "task": label("collapse/merge"),
                        "code": "let solve xs = collapse_stack (fun x y -> x = y) (fun x y -> [x + 1]) xs"
                    },
                    {
                        "task": label("collapse/cancel"),
                        "code": "let solve xs = collapse_stack (fun x y -> x + y = 0) (fun x y -> []) xs"
                    }
                ],
                "model": "m"
            }),
        )
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while status(&mut trainer)["abstractions_pending"] != 0 {
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert_eq!(status(&mut trainer)["library_size"], 1);
    let mut namer = Client::start_namer(trained_dir.path(), "r1");
    let naming = namer
        .call("dc_next_naming_job", json!({ "worker": "n" }))
        .unwrap();
    namer
        .call(
            "dc_submit_naming",
            json!({
                "worker": "n", "job": naming["job"]["job"], "token": naming["job"]["token"],
                "name": "collapse_stack", "doc": "Collapses."
            }),
        )
        .unwrap();

    // The last iteration ends; its round has not run.
    fill(&mut trainer, "b");
    let ended = trainer
        .call("dc_finish_iteration", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(ended["status"]["unnamed"], 0, "{ended}");
    assert_ne!(ended["status"]["abstractions_pending"], 0, "{ended}");

    let mut evaluator = Client::start(eval_dir.path());
    let refused = evaluator
        .call(
            "dc_create_run",
            json!({
                "run": "e1", "seed": 9, "proposals_per_task": 1, "frontier_size": 2,
                "tasks": tasks, "library_learning": false,
                "frozen_library_from": {
                    "state_dir": trained_dir.path().to_str().unwrap(), "run": "r1"
                }
            }),
        )
        .unwrap_err();
    assert!(refused.contains("abstraction"), "{refused}");
}
