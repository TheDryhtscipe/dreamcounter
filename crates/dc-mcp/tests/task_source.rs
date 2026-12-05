//! A server binary with its own task source (decision D47): `dc-mcp-fixture`
//! serves renamed copies of three collapse variants, and nothing else. A run
//! goes through it end to end: created, batches handed out, programs
//! submitted and checked, the iteration ended, and the frontier measured.

use std::path::Path;
use std::process::Stdio;

mod common;

use common::client::Client;
use dc_mcp::state::{Check, Event, RunId};
use dc_mcp::store::Store;
use serde_json::{json, Value};

/// The fixture's tasks, and the development task each one copies.
const FIXTURE: [(&str, &str); 3] = [
    ("fixture/merge", "collapse/merge"),
    ("fixture/cancel", "collapse/cancel"),
    ("fixture/absorb", "collapse/absorb"),
];

fn fixture(dir: &Path, args: &[&str]) -> Client {
    Client::start_binary(
        Path::new(env!("CARGO_BIN_EXE_dc-mcp-fixture")),
        dir,
        args,
        Stdio::null(),
    )
}

/// The good reference of the development task `copied`, as a program.
fn solves(copied: &str) -> String {
    let v = dc_tasks::families::development()
        .into_iter()
        .find(|v| v.family.name() == copied)
        .unwrap();
    format!(
        "{}\nlet solve = {}\n",
        v.source,
        v.references.last().unwrap().entry
    )
}

fn copied(task: &str) -> &'static str {
    FIXTURE.iter().find(|(t, _)| *t == task).unwrap().1
}

#[test]
fn a_run_is_served_from_a_task_source_other_than_the_development_corpus() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = fixture(dir.path(), &[]);

    // The fixture's server knows no development task.
    let refused = operator
        .call(
            "dc_create_run",
            json!({
                "run": "dev", "seed": 1, "proposals_per_task": 1, "frontier_size": 2,
                "stitch_wall_seconds": 120, "stitch_memory_mib": 2048,
                "tasks": ["collapse/merge"]
            }),
        )
        .unwrap_err();
    assert!(refused.contains("there is no task"), "{refused}");
    let offered = refused.split("The tasks are:").nth(1).unwrap();
    assert_eq!(
        offered.trim(),
        "fixture/merge, fixture/cancel, fixture/absorb",
        "{refused}"
    );

    // With no tasks named, a run has every task of the source, in order.
    let created = operator
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                "stitch_wall_seconds": 120, "stitch_memory_mib": 2048
            }),
        )
        .unwrap();
    let names: Vec<&str> = FIXTURE.iter().map(|(t, _)| *t).collect();
    let status = operator
        .call("dc_run_status", json!({ "run": "r1" }))
        .unwrap();
    let listed: Vec<&str> = status["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(listed, names, "{created} {status}");

    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r1").unwrap();
    let mut proposer = fixture(dir.path(), &["--proposer", "r1"]);
    for i in 0..FIXTURE.len() {
        let worker = format!("agent-{i}");
        let got = proposer
            .call("dc_next_batch", json!({ "worker": worker }))
            .unwrap();
        let batch = got["batch"]["batch"].as_u64().unwrap();
        let task = store
            .read(&run, |s| s.batch(batch).unwrap().task.clone())
            .unwrap();
        assert!(task.starts_with("fixture/"), "{task}");
        proposer
            .call(
                "dc_submit",
                json!({
                    "worker": worker, "batch": batch, "token": got["batch"]["token"],
                    "programs": [solves(copied(&task))]
                }),
            )
            .unwrap();
    }
    wait_for_checks(&mut operator, &mut proposer, "r1");

    // Each program was checked against its fixture task, and passed.
    let mut checked = Vec::new();
    store
        .for_each_event(&run, |e| {
            if let Event::Checked(c) = e {
                checked.extend(c.checks);
            }
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(checked.len(), FIXTURE.len());
    for check in &checked {
        assert!(matches!(check, Check::Passed { .. }), "{check:?}");
    }

    // The iteration ends: Stitch runs in this binary started again as its
    // worker, and each kept program is measured on its fixture task's sweep.
    let done = operator
        .call("dc_finish_iteration", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(done["finished_iteration"], 0, "{done}");
    assert_eq!(done["programs_used"], 3, "{done}");
    assert_eq!(done["compression"], "ran", "{done}");
    assert_eq!(done["compression_error"], Value::Null, "{done}");

    let frontiers = operator
        .call("dc_frontiers", json!({ "run": "r1" }))
        .unwrap();
    let reported = frontiers["iterations"][0]["tasks"].as_array().unwrap();
    assert_eq!(reported.len(), FIXTURE.len(), "{frontiers}");
    for (task, frontier) in names.iter().zip(reported) {
        assert_eq!(frontier["task"], *task);
        let members = frontier["members"].as_array().unwrap();
        assert_eq!(members.len(), 1, "{frontier}");
        // The good references of collapse are linear.
        let cost = &members[0]["cost"]["measured"];
        assert_eq!(cost["verdict"], json!({ "class": "n" }), "{frontier}");
    }
}

#[test]
fn the_development_server_knows_no_fixture_task() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    let refused = operator
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 1, "proposals_per_task": 1, "frontier_size": 2,
                "stitch_wall_seconds": 120, "stitch_memory_mib": 2048,
                "tasks": ["fixture/merge"]
            }),
        )
        .unwrap_err();
    assert!(refused.contains("there is no task"), "{refused}");
    assert!(refused.contains("collapse/merge"), "{refused}");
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
        if stats["iterations"][0]["pending_checks"] == 0 {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "{stats}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}
