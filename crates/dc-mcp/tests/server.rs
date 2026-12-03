//! The server binary, driven over stdio as an MCP client drives it.
//!
//! The client here is written against the MCP wire format directly, with no
//! code shared with the server, so it checks what a real client would see.

use std::io::{BufRead, BufReader, Lines, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

mod common;

use common::{assert_checks, deepest_programs};
use dc_mcp::prompt::PromptTable;
use dc_mcp::state::{Check, Event, FrontierMember, LibraryEntry, LogKind, LogRecord, RunId};
use dc_mcp::store::Store;
use serde_json::{json, Value};

struct Client {
    child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    next_id: u64,
}

impl Client {
    /// Starts the server on `dir` and does the MCP handshake.
    fn start(dir: &Path) -> Client {
        Client::start_with_stderr(dir, Stdio::null())
    }

    /// As `start`, with the server's standard error connected to `stderr`.
    fn start_with_stderr(dir: &Path, stderr: Stdio) -> Client {
        Client::start_with(dir, &[], stderr)
    }

    /// Starts a proposer's server for `run` in `dir`, in batch mode.
    fn start_proposer(dir: &Path, run: &str) -> Client {
        Client::start_with(dir, &["--proposer", run], Stdio::null())
    }

    /// Starts a proposer's server for `run` in `dir`, in naming mode.
    fn start_namer(dir: &Path, run: &str) -> Client {
        Client::start_with(dir, &["--namer", run], Stdio::null())
    }

    /// Starts a proposer's server for `run` in `dir`, in abstractor mode.
    fn start_abstractor(dir: &Path, run: &str) -> Client {
        Client::start_with(dir, &["--abstractor", run], Stdio::null())
    }

    /// Starts the server on `dir` with `args` after the state directory.
    fn start_with(dir: &Path, args: &[&str], stderr: Stdio) -> Client {
        Client::start_binary(Path::new(env!("CARGO_BIN_EXE_dc-mcp")), dir, args, stderr)
    }

    /// As `start_with`, with the server started from the file `binary`.
    fn start_binary(binary: &Path, dir: &Path, args: &[&str], stderr: Stdio) -> Client {
        let mut child = Command::new(binary)
            .arg("--state-dir")
            .arg(dir)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let mut client = Client {
            child,
            stdin,
            lines,
            next_id: 1,
        };
        let hello = client.request(
            "initialize",
            json!({
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "dc-mcp-test", "version": "0" }
            }),
        );
        assert!(hello["capabilities"]["tools"].is_object(), "{hello}");
        client.send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
        client
    }

    fn send(&mut self, message: &Value) {
        writeln!(self.stdin, "{message}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// Sends a request and returns its id, without waiting for the response.
    fn start_request(&mut self, method: &str, params: Value) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }));
        id
    }

    /// The next response from the server: its id and its `result`.
    fn next_response(&mut self) -> (u64, Value) {
        loop {
            let line = self
                .lines
                .next()
                .expect("the server closed stdout")
                .unwrap();
            let message: Value = serde_json::from_str(&line).unwrap();
            if let Some(id) = message["id"].as_u64() {
                assert!(message["error"].is_null(), "{message}");
                return (id, message["result"].clone());
            }
        }
    }

    /// Sends a request and returns its whole response, error or not. No
    /// other request may be waiting for a response.
    fn raw_request(&mut self, method: &str, params: Value) -> Value {
        let id = self.start_request(method, params);
        loop {
            let line = self
                .lines
                .next()
                .expect("the server closed stdout")
                .unwrap();
            let message: Value = serde_json::from_str(&line).unwrap();
            if message["id"].as_u64() == Some(id) {
                return message;
            }
        }
    }

    /// Sends a request and returns the `result` of its response. No other
    /// request may be waiting for a response.
    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.start_request(method, params);
        let (answered, result) = self.next_response();
        assert_eq!(answered, id);
        result
    }

    /// Calls a tool. Returns its structured content, or its error text.
    fn call(&mut self, tool: &str, arguments: Value) -> Result<Value, String> {
        let result = self.request(
            "tools/call",
            json!({ "name": tool, "arguments": arguments }),
        );
        if result["isError"] == json!(true) {
            Err(result["content"][0]["text"].as_str().unwrap().to_owned())
        } else {
            Ok(result["structuredContent"].clone())
        }
    }

    /// Kills the server with SIGKILL, as a crash would.
    fn kill(mut self) {
        self.child.kill().unwrap();
        self.child.wait().unwrap();
    }
}

#[test]
fn the_server_lists_its_tools() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut client = Client::start(dir.path());
    let tools = client.request("tools/list", json!({}));
    let mut names: Vec<&str> = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "dc_add_note",
            "dc_check_pending",
            "dc_create_run",
            "dc_diversity",
            "dc_finish_iteration",
            "dc_frontiers",
            "dc_library",
            "dc_list_runs",
            "dc_proposal_stats",
            "dc_run_status"
        ]
    );
    for tool in tools["tools"].as_array().unwrap() {
        assert!(
            tool["description"].as_str().is_some_and(|d| d.len() > 20),
            "{tool}"
        );
        assert_eq!(tool["inputSchema"]["type"], "object", "{tool}");
    }
    client.kill();
}

#[test]
fn a_run_survives_a_kill_in_the_middle_of_an_iteration() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut client = Client::start(dir.path());
    assert_eq!(
        client.call("dc_list_runs", json!({})).unwrap(),
        json!({ "runs": [] })
    );

    let created = client
        .call(
            "dc_create_run",
            json!({ "run": "r1", "seed": 5, "proposals_per_task": 2, "frontier_size": 5 }),
        )
        .unwrap();
    assert_eq!(created["run"], "r1");
    assert_eq!(created["arm"], "blind");
    assert_eq!(created["seed"], 5);
    assert_eq!(created["proposals_per_task"], 2);
    assert_eq!(created["iteration"], 0);
    assert_eq!(created["library_size"], 0);
    // With no task list, the run gets the whole development corpus.
    let corpus: Vec<String> = dc_tasks::families::development()
        .iter()
        .map(|v| v.family.name().to_owned())
        .collect();
    assert!(corpus.len() > 3);
    let tasks = created["tasks"].as_array().unwrap();
    let names: Vec<&str> = tasks.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, corpus);
    assert!(tasks.iter().all(|t| t["frontier_size"] == 0));

    // A second server process on the same directory takes the run through an
    // iteration and into the next one. Here it is a store in this process.
    let run = RunId::new("r1").unwrap();
    let other = Store::open(dir.path()).unwrap();
    let log = |kind, iteration, task: &str| {
        Event::Logged(LogRecord {
            kind,
            iteration,
            task: Some(task.to_owned()),
            text: "text".into(),
        })
    };
    let member = |program: &str| FrontierMember {
        program: program.into(),
        cost: None,
    };
    other
        .append(&run, {
            vec![
                log(LogKind::Compression, 0, &corpus[0]),
                log(LogKind::Note, 0, &corpus[0]),
                Event::FrontierSet {
                    task: corpus[0].clone(),
                    members: vec![member("(lam 0)"), member("(lam (lam 1))")],
                },
                Event::LibraryExtended {
                    entries: vec![LibraryEntry {
                        name: None,
                        doc: None,
                        arity: 1,
                        term: "(lam 0)".into(),
                    }],
                },
                Event::IterationFinished {
                    iteration: 0,
                    used: 0,
                },
            ]
        })
        .unwrap();
    other
        .append(&run, vec![log(LogKind::Compression, 1, &corpus[1])])
        .unwrap();

    // The first server sees those changes.
    let before = client
        .call("dc_run_status", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(before["iteration"], 1);
    assert_eq!(before["library_size"], 1);
    assert_eq!(before["tasks"][0]["frontier_size"], 2);
    assert_eq!(before["tasks"][1]["frontier_size"], 0);
    assert_eq!(
        before["log_counts"],
        json!({ "compression": 2, "note": 1, "recovery": 0, "abstraction": 0 })
    );

    client.kill();
    let mut client = Client::start(dir.path());
    assert_eq!(
        client
            .call("dc_run_status", json!({ "run": "r1" }))
            .unwrap(),
        before
    );
    assert_eq!(
        client.call("dc_list_runs", json!({})).unwrap(),
        json!({ "runs": ["r1"] })
    );
    client.kill();
}

#[test]
fn a_server_killed_while_it_writes_keeps_every_note_it_acknowledged() {
    let dir = tempfile::TempDir::new().unwrap();
    let run = RunId::new("r1").unwrap();
    let mut client = Client::start(dir.path());
    let task = dc_tasks::families::development()[0]
        .family
        .name()
        .to_owned();
    client
        .call(
            "dc_create_run",
            json!({ "run": "r1", "seed": 5, "proposals_per_task": 2, "frontier_size": 5, "tasks": [task] }),
        )
        .unwrap();
    // Take the run into its second iteration, so the kill is inside one.
    Store::open(dir.path())
        .unwrap()
        .append(
            &run,
            vec![Event::IterationFinished {
                iteration: 0,
                used: 0,
            }],
        )
        .unwrap();

    // Ask for many notes at once, and kill the server when some are
    // acknowledged and the rest are still being written.
    const ASKED: usize = 300;
    const WAITED_FOR: usize = 40;
    let text = |i: usize| format!("note {i} {}", "x".repeat(2000));
    let mut ids = std::collections::HashMap::new();
    for i in 0..ASKED {
        let id = client.start_request(
            "tools/call",
            json!({ "name": "dc_add_note", "arguments": { "run": "r1", "text": text(i) } }),
        );
        ids.insert(id, i);
    }
    let mut acknowledged = Vec::new();
    while acknowledged.len() < WAITED_FOR {
        let (id, result) = client.next_response();
        assert_eq!(result["isError"], json!(false), "{result}");
        assert_eq!(result["structuredContent"]["iteration"], 1);
        acknowledged.push(ids[&id]);
    }
    client.kill();

    let logged: Vec<String> = Store::open(dir.path())
        .unwrap()
        .log(&run)
        .unwrap()
        .into_iter()
        .map(|record| {
            assert_eq!(record.iteration, 1);
            record.text
        })
        .collect();
    for i in &acknowledged {
        assert!(
            logged.contains(&text(*i)),
            "note {i} was acknowledged and is not in the run"
        );
    }
    let mut distinct = logged.clone();
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), logged.len(), "a note is in the run twice");
    assert!(
        logged.len() < ASKED,
        "the server finished before it was killed"
    );

    // A new server has the same run and goes on with it.
    let mut client = Client::start(dir.path());
    let status = client
        .call("dc_run_status", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(status["iteration"], 1);
    assert_eq!(status["log_counts"]["note"], logged.len());
    let status = client
        .call(
            "dc_add_note",
            json!({ "run": "r1", "text": "after the restart" }),
        )
        .unwrap();
    assert_eq!(status["log_counts"]["note"], logged.len() + 1);
    client.kill();
}

#[test]
fn a_locked_run_does_not_hold_up_the_rest_of_the_server() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut client = Client::start(dir.path());
    let task = dc_tasks::families::development()[0]
        .family
        .name()
        .to_owned();
    for run in ["held", "free"] {
        client
            .call(
                "dc_create_run",
                json!({ "run": run, "seed": 1, "proposals_per_task": 1, "frontier_size": 5, "tasks": [task] }),
            )
            .unwrap();
    }
    let lock = std::fs::File::open(dir.path().join("held")).unwrap();
    lock.lock().unwrap();

    let waiting = client.start_request(
        "tools/call",
        json!({ "name": "dc_add_note", "arguments": { "run": "held", "text": "waits" } }),
    );
    // While that call waits for the lock, the server answers these.
    let ping = client.start_request("ping", json!({}));
    assert_eq!(client.next_response().0, ping);
    let list = client.start_request(
        "tools/call",
        json!({ "name": "dc_list_runs", "arguments": {} }),
    );
    let (id, result) = client.next_response();
    assert_eq!(id, list);
    assert_eq!(
        result["structuredContent"],
        json!({ "runs": ["free", "held"] })
    );
    let other = client.start_request(
        "tools/call",
        json!({ "name": "dc_add_note", "arguments": { "run": "free", "text": "goes" } }),
    );
    let (id, result) = client.next_response();
    assert_eq!(id, other);
    assert_eq!(result["structuredContent"]["log_counts"]["note"], 1);

    drop(lock);
    let (id, result) = client.next_response();
    assert_eq!(id, waiting);
    assert_eq!(result["structuredContent"]["log_counts"]["note"], 1);
    client.kill();
}

#[test]
fn a_torn_tail_is_reported_in_the_run_even_with_standard_error_closed() {
    let dir = tempfile::TempDir::new().unwrap();
    let task = dc_tasks::families::development()[0]
        .family
        .name()
        .to_owned();
    let mut client = Client::start(dir.path());
    client
        .call(
            "dc_create_run",
            json!({ "run": "r1", "seed": 1, "proposals_per_task": 1, "frontier_size": 5, "tasks": [task] }),
        )
        .unwrap();
    client
        .call("dc_add_note", json!({ "run": "r1", "text": "one" }))
        .unwrap();
    client.kill();
    let journal = dir.path().join("r1").join("journal");
    let mut bytes = std::fs::read(&journal).unwrap();
    bytes.extend_from_slice(b"2 0000 half a record");
    std::fs::write(&journal, bytes).unwrap();

    // A server whose standard error nobody reads: every write to it fails.
    let mut client = Client::start_with_stderr(dir.path(), Stdio::piped());
    drop(client.child.stderr.take());
    let status = client
        .call("dc_run_status", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(status["log_counts"]["recovery"], 0);
    for (i, text) in ["two", "three"].into_iter().enumerate() {
        let status = client
            .call("dc_add_note", json!({ "run": "r1", "text": text }))
            .unwrap();
        assert_eq!(status["log_counts"]["note"], 2 + i);
        assert_eq!(status["log_counts"]["recovery"], 1);
    }
    let mut files: Vec<String> = std::fs::read_dir(dir.path().join("r1"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files.len(), 2, "{files:?}");
    assert_eq!(files[0], "journal");
    assert_eq!(
        std::fs::read(dir.path().join("r1").join(&files[1])).unwrap(),
        b"2 0000 half a record"
    );
    client.kill();
}

#[test]
fn bad_requests_are_tool_errors_and_change_nothing() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut client = Client::start(dir.path());
    let first = dc_tasks::families::development()[0]
        .family
        .name()
        .to_owned();
    let create = |run: &str, tasks: Value| json!({ "run": run, "seed": 1, "proposals_per_task": 1, "frontier_size": 5, "tasks": tasks });

    let error = client
        .call("dc_run_status", json!({ "run": "none" }))
        .unwrap_err();
    assert!(error.contains("no run"), "{error}");
    // A Stitch setting that is refused is named as the tool names it, in
    // the tool's unit.
    for (setting, value, said) in [
        (
            "stitch_iterations",
            0,
            "stitch_iterations must be at least 1",
        ),
        (
            "stitch_wall_seconds",
            0,
            "stitch_wall_seconds must be at least 1",
        ),
        (
            "stitch_memory_mib",
            511,
            "stitch_memory_mib must be at least 512",
        ),
        ("max_memory_mib", 0, "max_memory_mib must be at least 1"),
        (
            "max_memory_mib",
            1_048_577,
            "max_memory_mib must be at most 1048576",
        ),
        // 2^44 MiB is more bytes than a u64 holds.
        (
            "max_memory_mib",
            1_u64 << 44,
            "max_memory_mib must be at most 1048576",
        ),
    ] {
        let mut arguments = create("s1", json!([first]));
        arguments[setting] = json!(value);
        let error = client.call("dc_create_run", arguments).unwrap_err();
        assert_eq!(error, said);
    }
    let error = client
        .call("dc_run_status", json!({ "run": "s1" }))
        .unwrap_err();
    assert!(error.contains("no run"), "{error}");
    let error = client
        .call("dc_create_run", create("../up", json!([first])))
        .unwrap_err();
    assert!(error.contains("run id"), "{error}");
    let error = client
        .call("dc_run_status", json!({ "run": "a/b" }))
        .unwrap_err();
    assert!(error.contains("run id"), "{error}");
    let error = client
        .call("dc_add_note", json!({ "run": "none", "text": "x" }))
        .unwrap_err();
    assert!(error.contains("no run"), "{error}");
    // A long bad argument is not repeated in full.
    let error = client
        .call("dc_run_status", json!({ "run": "A".repeat(100_000) }))
        .unwrap_err();
    assert!(
        error.contains("run id") && error.len() < 400,
        "{}",
        error.len()
    );
    let long_task = "t".repeat(100_000);
    let error = client
        .call("dc_create_run", create("r1", json!([long_task])))
        .unwrap_err();
    assert!(
        error.contains("no task") && error.len() < 2000,
        "{}",
        error.len()
    );
    // Arguments a tool does not have are refused, not ignored.
    let id = client.start_request(
        "tools/call",
        json!({ "name": "dc_list_runs", "arguments": { "extra": 1 } }),
    );
    let refused = loop {
        let line = client.lines.next().unwrap().unwrap();
        let message: Value = serde_json::from_str(&line).unwrap();
        if message["id"] == json!(id) {
            break message;
        }
    };
    assert!(
        !refused["error"].is_null() || refused["result"]["isError"] == json!(true),
        "{refused}"
    );
    let error = client
        .call("dc_create_run", create("r1", json!(["no-such-task"])))
        .unwrap_err();
    assert!(error.contains("no-such-task"), "{error}");
    let error = client
        .call("dc_create_run", create("r1", json!([])))
        .unwrap_err();
    assert!(error.contains("at least one task"), "{error}");
    let error = client
        .call("dc_create_run", create("r1", json!([first, first])))
        .unwrap_err();
    assert!(error.contains("twice"), "{error}");
    let error = client
        .call(
            "dc_create_run",
            json!({ "run": "r1", "seed": 1, "proposals_per_task": 0, "frontier_size": 5 }),
        )
        .unwrap_err();
    assert!(error.contains("proposals_per_task"), "{error}");
    assert_eq!(
        client.call("dc_list_runs", json!({})).unwrap(),
        json!({ "runs": [] })
    );
    // Only the store's own directory was touched.
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

    let made = client
        .call("dc_create_run", create("r1", json!([first])))
        .unwrap();
    assert_eq!(
        made["tasks"],
        json!([{ "name": first, "frontier_size": 0 }])
    );
    let error = client
        .call("dc_create_run", create("r1", json!([first])))
        .unwrap_err();
    assert!(error.contains("already"), "{error}");
    assert_eq!(
        client
            .call("dc_run_status", json!({ "run": "r1" }))
            .unwrap(),
        made
    );
    client.kill();
}

/// λ (decision D4) is an arm setting: two runs compared with each other may
/// differ in it, a run does not take it from the run it is compared with,
/// and `dc_run_status` reports it.
#[test]
fn compared_runs_may_differ_in_lambda_and_a_bad_lambda_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut client = Client::start(dir.path());
    let base = json!({ "seed": 7, "proposals_per_task": 2, "frontier_size": 3 });
    let create = |client: &mut Client, extra: Value| {
        let mut arguments = base.clone();
        for (k, v) in extra.as_object().unwrap() {
            arguments[k] = v.clone();
        }
        client.call("dc_create_run", arguments)
    };
    let plain = create(&mut client, json!({ "run": "plain" })).unwrap();
    assert_eq!(plain["lambda"], json!(0.0));
    let weighted = create(
        &mut client,
        json!({ "run": "weighted", "lambda": 2500.0, "compared_with": "plain" }),
    )
    .unwrap();
    assert_eq!(weighted["lambda"], json!(2500.0));
    let third = create(
        &mut client,
        json!({ "run": "third", "compared_with": "weighted" }),
    )
    .unwrap();
    assert_eq!(third["lambda"], json!(0.0));
    // An LLM-only baseline selects frontiers too, so it may have a lambda.
    let baseline = create(
        &mut client,
        json!({ "run": "baseline", "library_learning": false, "lambda": 1.0 }),
    )
    .unwrap();
    assert_eq!(baseline["lambda"], json!(1.0));
    for bad in [json!(-1.0), json!(1e30)] {
        let error = create(&mut client, json!({ "run": "x", "lambda": bad })).unwrap_err();
        assert!(error.contains("lambda"), "{error}");
    }
    client.kill();
}

/// The settings of decision D36 are arm settings: two runs compared with
/// each other may differ in them, a run does not take them from the run it
/// is compared with, and `dc_run_status` reports them.
#[test]
fn compared_runs_may_differ_in_seed_entries_and_refuse_bucketing() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut client = Client::start(dir.path());
    let seeds = json!([
        {
            "term": "(lam (lam (lam (let (array_get $2 $0) \
                     (array_set $2 $0 (cons $1 (array_get $2 $0)))))))",
            "arity": 1, "name": "bucket_push_index",
            "doc": "Puts index i onto the list in the bucket of keys[i]."
        },
        {
            "term": "(lam (lam (foldl (lib_0 $0) (array_tabulate 16384 (lam nil)) $1)))",
            "arity": 2, "name": "group_indices_by_key",
            "doc": "Folds the indices into 16384 buckets by key, with bucket_push_index."
        }
    ]);
    let base = json!({ "seed": 7, "proposals_per_task": 2, "frontier_size": 3 });
    let create = |client: &mut Client, extra: Value| {
        let mut arguments = base.clone();
        for (k, v) in extra.as_object().unwrap() {
            arguments[k] = v.clone();
        }
        client.call("dc_create_run", arguments)
    };
    let with = create(&mut client, json!({ "run": "with", "seed_entries": seeds })).unwrap();
    assert_eq!(
        with["seed_entries"],
        json!(["bucket_push_index", "group_indices_by_key"])
    );
    assert_eq!(with["refuse_bucketing"], json!(false));
    // The entries join the library when iteration 0 ends, not before.
    assert_eq!(with["library_size"], 0);

    let without = create(
        &mut client,
        json!({ "run": "without", "refuse_bucketing": true, "compared_with": "with" }),
    )
    .unwrap();
    assert_eq!(without["refuse_bucketing"], json!(true));
    assert_eq!(without["seed_entries"], json!([]));
    assert_eq!(without["compared_with"]["run"], "with");
    // A run compared with a refusing run does not refuse unless asked to.
    let third = create(
        &mut client,
        json!({ "run": "third", "compared_with": "without" }),
    )
    .unwrap();
    assert_eq!(third["refuse_bucketing"], json!(false));
    assert_eq!(third["seed_entries"], json!([]));

    // Both change the library, so a run that learns none refuses them.
    for extra in [
        json!({ "run": "x", "library_learning": false, "refuse_bucketing": true }),
        json!({ "run": "x", "library_learning": false, "seed_entries": seeds }),
    ] {
        let error = create(&mut client, extra).unwrap_err();
        assert!(error.contains("library_learning"), "{error}");
    }
    // An entry that does not type is refused with its index, and no run is
    // made.
    let mut wrong = seeds.clone();
    wrong[1]["term"] = json!("(lam (lam (add $0 true)))");
    let error = create(&mut client, json!({ "run": "x", "seed_entries": wrong })).unwrap_err();
    assert!(error.contains("seed entry 1"), "{error}");
    let mut unnamed = seeds.clone();
    unnamed[0].as_object_mut().unwrap().remove("name");
    assert!(create(&mut client, json!({ "run": "x", "seed_entries": unnamed })).is_err());
    let error = client
        .call("dc_run_status", json!({ "run": "x" }))
        .unwrap_err();
    assert!(error.contains("no run"), "{error}");
    client.kill();
}

/// A baseline run made with `compared_with` takes the settings it does not
/// give from the run it is compared with, is refused if a setting it gives
/// differs, and reports the pairing with that run's iteration (D24).
#[test]
fn a_run_compared_with_another_shares_its_settings_or_is_refused() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut client = Client::start(dir.path());
    let names: Vec<String> = dc_tasks::families::development()
        .iter()
        .take(2)
        .map(|v| v.family.name().to_owned())
        .collect();
    let main = client
        .call(
            "dc_create_run",
            json!({
                "run": "main", "seed": 7, "proposals_per_task": 2, "frontier_size": 3,
                "tasks": names, "programs_per_batch": 4, "lease_seconds": 60,
                "max_unchecked_per_batch": 2, "max_memory_mib": 64,
                "approach_hints": true, "show_received": true
            }),
        )
        .unwrap();
    assert_eq!(main["compared_with"], Value::Null);
    assert_eq!(main["max_memory_mib"], 64);
    // A run made without the setting has the harness's default.
    let plain = client
        .call(
            "dc_create_run",
            json!({ "run": "plain", "seed": 7, "proposals_per_task": 2, "frontier_size": 3 }),
        )
        .unwrap();
    assert_eq!(
        plain["max_memory_mib"],
        dc_tasks::harness::DEFAULT_MAX_MEMORY >> 20
    );
    assert_eq!(main["programs_per_batch"], 4);
    assert_eq!(main["lease_seconds"], 60);
    // The payload settings are reported, and are off unless asked for (D32).
    assert_eq!(
        (&main["approach_hints"], &main["show_received"]),
        (&json!(true), &json!(true))
    );
    assert_eq!(
        (&plain["approach_hints"], &plain["show_received"]),
        (&json!(false), &json!(false))
    );
    let base = json!({
        "run": "base", "seed": 7, "proposals_per_task": 2, "frontier_size": 3,
        "library_learning": false, "compared_with": "main"
    });

    // A setting given that differs refuses the run, and the error names
    // every such setting.
    for (setting, value) in [
        ("seed", json!(8)),
        ("proposals_per_task", json!(1)),
        ("frontier_size", json!(4)),
        ("programs_per_batch", json!(1)),
        ("lease_seconds", json!(1800)),
        ("tasks", json!([names[1], names[0]])),
        ("max_unchecked_per_batch", json!(5)),
        ("max_memory_mib", json!(65)),
        ("approach_hints", json!(false)),
        ("show_received", json!(false)),
    ] {
        let mut arguments = base.clone();
        arguments[setting] = value;
        let error = client.call("dc_create_run", arguments).unwrap_err();
        assert!(
            error.contains(setting) && error.contains("main"),
            "{setting}: {error}"
        );
    }
    let mut two = base.clone();
    two["seed"] = json!(8);
    two["programs_per_batch"] = json!(1);
    let error = client.call("dc_create_run", two).unwrap_err();
    assert!(
        error.contains("seed") && error.contains("programs_per_batch"),
        "{error}"
    );
    let error = client
        .call("dc_run_status", json!({ "run": "base" }))
        .unwrap_err();
    assert!(error.contains("no run"), "{error}");

    // The run compared with must exist and be another run.
    let mut missing = base.clone();
    missing["compared_with"] = json!("none");
    let error = client.call("dc_create_run", missing).unwrap_err();
    assert!(error.contains("no run"), "{error}");
    let mut itself = base.clone();
    itself["compared_with"] = json!("base");
    let error = client.call("dc_create_run", itself).unwrap_err();
    assert!(error.contains("itself"), "{error}");
    let mut bad = base.clone();
    bad["compared_with"] = json!("../main");
    let error = client.call("dc_create_run", bad).unwrap_err();
    assert!(
        error.starts_with("compared_with: ") && error.contains("run id"),
        "{error}"
    );

    // A run that runs no Stitch takes no Stitch setting, and reports none.
    let mut stitched = base.clone();
    stitched["stitch_iterations"] = json!(3);
    let error = client.call("dc_create_run", stitched).unwrap_err();
    assert!(error.contains("stitch_iterations"), "{error}");

    // Settings not given are the compared run's, not the defaults.
    let made = client.call("dc_create_run", base.clone()).unwrap();
    assert_eq!(made["programs_per_batch"], 4);
    assert_eq!(made["lease_seconds"], 60);
    assert_eq!(made["max_unchecked_per_batch"], 2);
    assert_eq!(made["max_memory_mib"], 64);
    assert_eq!(made["approach_hints"], true);
    assert_eq!(made["show_received"], true);
    let tasks: Vec<&str> = made["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(tasks, names);
    assert_eq!(made["stitch"], Value::Null);
    assert_eq!(made["library_learning"], false);
    assert_eq!(
        made["compared_with"],
        json!({ "run": "main", "iteration": 0 })
    );

    // The pairing is part of the run: another server reads it back.
    drop(client);
    let mut again = Client::start(dir.path());
    let status = again
        .call("dc_run_status", json!({ "run": "base" }))
        .unwrap();
    assert_eq!(
        status["compared_with"],
        json!({ "run": "main", "iteration": 0 })
    );
    let status = again
        .call("dc_run_status", json!({ "run": "main" }))
        .unwrap();
    assert_eq!(status["compared_with"], Value::Null);
    assert_ne!(status["stitch"], Value::Null);
}

#[test]
fn the_binary_refuses_to_start_without_a_state_directory() {
    let output = Command::new(env!("CARGO_BIN_EXE_dc-mcp")).output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--state-dir"));
}

/// The names of the tools a server lists, sorted.
fn tool_names(client: &mut Client) -> Vec<String> {
    let tools = client.request("tools/list", json!({}));
    let mut names: Vec<String> = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect();
    names.sort_unstable();
    names
}

/// A program that solves collapse/merge: its good reference.
fn solves_merge() -> String {
    let v = dc_tasks::families::development()
        .into_iter()
        .find(|v| v.family.name() == "collapse/merge")
        .unwrap();
    format!(
        "{}\nlet solve = {}\n",
        v.source,
        v.references.last().unwrap().entry
    )
}

#[test]
fn a_proposer_sees_only_its_tools_and_gets_no_results() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    let created = operator
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 1, "frontier_size": 5,
                "tasks": ["collapse/merge", "collapse/cancel"]
            }),
        )
        .unwrap();
    // Naming is off unless asked for (D23).
    assert_eq!(created["autodoc"], false);
    assert_eq!(created["unnamed"], 0);

    // A batch-mode server lists the two batch tools only (decision D23).
    let mut proposer = Client::start_proposer(dir.path(), "r1");
    assert_eq!(tool_names(&mut proposer), ["dc_next_batch", "dc_submit"]);
    // A naming-mode server lists the two naming tools only.
    let mut namer = Client::start_namer(dir.path(), "r1");
    assert_eq!(
        tool_names(&mut namer),
        ["dc_next_naming_job", "dc_submit_naming"]
    );
    let operator_tools = [
        ("dc_run_status", json!({ "run": "r1" })),
        ("dc_list_runs", json!({})),
        ("dc_proposal_stats", json!({ "run": "r1" })),
        ("dc_frontiers", json!({ "run": "r1" })),
        ("dc_library", json!({ "run": "r1" })),
        ("dc_diversity", json!({ "run": "r1" })),
        (
            "dc_create_run",
            json!({ "run": "r2", "seed": 1, "tasks": ["collapse/merge"] }),
        ),
        ("dc_check_pending", json!({ "run": "r1" })),
        ("dc_finish_iteration", json!({ "run": "r1" })),
        ("dc_add_note", json!({ "run": "r1", "text": "a note" })),
    ];
    let naming_tools = [
        ("dc_next_naming_job", json!({ "worker": "agent-1" })),
        (
            "dc_submit_naming",
            json!({ "worker": "agent-1", "job": 0, "token": "t", "name": "abc", "doc": "A." }),
        ),
    ];
    let batch_tools = [
        ("dc_next_batch", json!({ "worker": "agent-1" })),
        (
            "dc_submit",
            json!({ "worker": "agent-1", "batch": 0, "token": "t", "programs": [] }),
        ),
    ];
    // Neither mode takes an operator's tool or the other mode's tools.
    for (client, refused_tools) in [
        (&mut proposer, operator_tools.iter().chain(&naming_tools)),
        (&mut namer, operator_tools.iter().chain(&batch_tools)),
    ] {
        for (tool, arguments) in refused_tools {
            let refused = client.raw_request(
                "tools/call",
                json!({ "name": tool, "arguments": arguments }),
            );
            assert_eq!(refused["error"]["message"], "tool not found", "{refused}");
        }
    }
    // The refused calls left nothing behind: no batch was issued.
    let status = operator
        .call("dc_run_status", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(status["batches_issued"], 0, "{status}");
    namer.kill();

    let first = proposer
        .call("dc_next_batch", json!({ "worker": "agent-1" }))
        .unwrap();
    assert_eq!(first["batch"]["batch"], 0);
    assert_eq!(first["batch"]["programs_wanted"], 1);
    let prompt = first["batch"]["prompt"].as_str().unwrap();
    assert!(prompt.contains("solve : List Int -> List Int"), "{prompt}");
    assert!(!prompt.contains("collapse/"));
    let second = proposer
        .call("dc_next_batch", json!({ "worker": "agent-2" }))
        .unwrap();
    assert_eq!(second["batch"]["batch"], 1);
    let none = proposer
        .call("dc_next_batch", json!({ "worker": "agent-3" }))
        .unwrap();
    assert!(none["batch"].is_null(), "{none}");
    assert!(none["wait"]["retry_after_seconds"].as_u64().unwrap() >= 1);

    // A right and a wrong program get the same kind of reply.
    let good = proposer
        .call(
            "dc_submit",
            json!({
                "worker": "agent-1", "batch": 0, "token": first["batch"]["token"],
                "programs": [solves_merge()], "model": "test-model"
            }),
        )
        .unwrap();
    let bad = proposer
        .call(
            "dc_submit",
            json!({
                "worker": "agent-2", "batch": 1, "token": second["batch"]["token"],
                "programs": ["let solve = ("]
            }),
        )
        .unwrap();
    assert_eq!(good, json!({ "batch": 0, "received": 1 }));
    assert_eq!(bad, json!({ "batch": 1, "received": 1 }));
    let unknown = proposer.call(
        "dc_submit",
        json!({ "worker": "agent-1", "batch": 9, "token": "t", "programs": [] }),
    );
    assert!(unknown.unwrap_err().contains("batch 9 was not issued"));
    // Batch 1's token does not open batch 0, even with batch 0's worker id.
    let wrong = proposer.call(
        "dc_submit",
        json!({
            "worker": "agent-1", "batch": 0, "token": second["batch"]["token"],
            "programs": []
        }),
    );
    assert!(wrong.unwrap_err().contains("token"));
    // Batch 0 keeps three foreign submissions; the next is counted, not kept.
    for kept in [true, true, false] {
        let again = proposer.call(
            "dc_submit",
            json!({
                "worker": "agent-1", "batch": 0, "token": "not-the-token",
                "programs": ["let solve xs = xs"]
            }),
        );
        let why = again.unwrap_err();
        assert_eq!(why.contains("counted but not kept"), !kept, "{why}");
    }

    // The operator sees what came in, once the server has checked it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let stats = loop {
        let stats = operator
            .call("dc_proposal_stats", json!({ "run": "r1" }))
            .unwrap();
        if stats["iterations"][0]["pending_checks"] == 0 {
            break stats;
        }
        assert!(std::time::Instant::now() < deadline, "{stats}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let it = &stats["iterations"][0];
    assert_eq!(it["tasks"][0]["received"], 1);
    assert_eq!(it["quota_in"], true);
    assert_eq!(it["tasks_solved"], 1);
    assert_eq!(it["submissions"], 5);
    assert_eq!(it["foreign"], 3);
    assert_eq!(it["refused_foreign"], 1);
    assert_eq!(it["refused_repeats"], 0);
    assert_eq!(it["tasks"][0]["passed"], 1);
    assert_eq!(it["tasks"][1]["compiled"], 0);
    let status = operator
        .call("dc_run_status", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(status["batches_issued"], 2);
    assert_eq!(status["current"]["quota_in"], true);
    assert_eq!(status["current"]["refused_foreign"], 1);

    // Payloads and submissions are in the journal as they were sent.
    proposer.kill();
    operator.kill();
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r1").unwrap();
    let mut payloads = Vec::new();
    let mut programs = Vec::new();
    let mut prompts = PromptTable::default();
    store
        .for_each_event(&run, |e| {
            prompts.see(&e);
            match e {
                Event::BatchIssued(b) => payloads.push(prompts.payload_text(&b).unwrap()),
                Event::Submitted(s) => programs.push((s.programs, s.model)),
                _ => {}
            }
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    let sent: Value = serde_json::from_str(&payloads[0]).unwrap();
    assert_eq!(sent, first["batch"]);
    assert_eq!(
        programs,
        [
            (vec![solves_merge()], Some("test-model".to_owned())),
            (vec!["let solve = (".to_owned()], None),
            (vec![], None),
            // The refused fourth foreign submission is not here.
            (vec!["let solve xs = xs".to_owned()], None),
            (vec!["let solve xs = xs".to_owned()], None),
        ]
    );
    assert_eq!(store.refusals(&run).unwrap().iteration(0).foreign, 1);
}

/// The checks of the run's checked submissions, in the order they were
/// checked.
fn checks(dir: &Path, run: &str) -> Vec<Vec<Check>> {
    let mut checks = Vec::new();
    Store::open(dir)
        .unwrap()
        .for_each_event(&RunId::new(run).unwrap(), |e| {
            if let Event::Checked(c) = e {
                checks.push(c.checks);
            }
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    checks
}

/// Waits until the run has no submission waiting to be checked.
fn wait_for_checks(operator: &mut Client, proposer: &mut Client, run: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        // A stack overflow in a check aborts the proposer's server.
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

#[test]
fn the_deepest_programs_a_proposer_can_send_do_not_crash_the_server() {
    let programs = deepest_programs();
    let texts: Vec<String> = programs.iter().map(|p| p.text.clone()).collect();
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    // One task, so every batch is its.
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 64, "frontier_size": 5,
                "programs_per_batch": 32, "tasks": ["collapse/merge"]
            }),
        )
        .unwrap();

    // Sent to a live server, which checks them in the background.
    let mut proposer = Client::start_proposer(dir.path(), "r1");
    let first = proposer
        .call("dc_next_batch", json!({ "worker": "agent-1" }))
        .unwrap();
    proposer
        .call(
            "dc_submit",
            json!({
                "worker": "agent-1", "batch": first["batch"]["batch"],
                "token": first["batch"]["token"], "programs": texts
            }),
        )
        .unwrap();
    wait_for_checks(&mut operator, &mut proposer, "r1");
    let done = checks(dir.path(), "r1");
    assert_eq!(done.len(), 1);
    assert_checks(&programs, &done[0]);
    proposer.kill();

    // Left unchecked by a server that stopped, and checked when the next one
    // starts.
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r1").unwrap();
    let held = dc_mcp::proposer::next_batch(&store, &run, "agent-2", 0, &Default::default())
        .unwrap()
        .batch
        .unwrap();
    dc_mcp::proposer::submit(
        &store,
        &run,
        held.batch,
        "agent-2",
        &held.token,
        texts,
        None,
        1,
    )
    .unwrap();
    let mut proposer = Client::start_proposer(dir.path(), "r1");
    wait_for_checks(&mut operator, &mut proposer, "r1");
    let done = checks(dir.path(), "r1");
    assert_eq!(done.len(), 2);
    assert_checks(&programs, &done[1]);
    proposer.kill();

    // The program that passed, in the frontier of a task, is too deep to show
    // in another task's prompt, and is left out.
    let deep = done[0]
        .iter()
        .find_map(|c| match c {
            Check::Passed { program } => Some(program.clone()),
            _ => None,
        })
        .unwrap();
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "r2", "seed": 5, "proposals_per_task": 1, "frontier_size": 5,
                "tasks": ["collapse/merge", "collapse/cancel"]
            }),
        )
        .unwrap();
    let r2 = RunId::new("r2").unwrap();
    let frontiers = |program: &str| -> Vec<Event> {
        ["collapse/merge", "collapse/cancel"]
            .map(|task| Event::FrontierSet {
                task: task.to_owned(),
                members: vec![FrontierMember {
                    program: program.to_owned(),
                    cost: None,
                }],
            })
            .to_vec()
    };
    const SOLVED: &str = "Programs that solve other tasks";
    store.append(&r2, frontiers(&deep)).unwrap();
    let mut proposer = Client::start_proposer(dir.path(), "r2");
    let batch = proposer
        .call("dc_next_batch", json!({ "worker": "agent-1" }))
        .unwrap();
    let prompt = batch["batch"]["prompt"].as_str().unwrap();
    assert!(!prompt.contains(SOLVED), "{prompt}");
    // A program that can be shown is shown.
    store.append(&r2, frontiers("(lam $0)")).unwrap();
    let batch = proposer
        .call("dc_next_batch", json!({ "worker": "agent-2" }))
        .unwrap();
    let prompt = batch["batch"]["prompt"].as_str().unwrap();
    assert!(prompt.contains(SOLVED), "{prompt}");
    proposer.kill();
    operator.kill();
}

#[test]
fn the_operator_can_check_what_a_stopped_proposer_left() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 1, "frontier_size": 5,
                "tasks": ["collapse/merge"]
            }),
        )
        .unwrap();
    // A proposer server took a submission and stopped before checking it.
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r1").unwrap();
    let sent = dc_mcp::proposer::next_batch(&store, &run, "a", 0, &Default::default())
        .unwrap()
        .batch
        .unwrap();
    dc_mcp::proposer::submit(
        &store,
        &run,
        0,
        "a",
        &sent.token,
        vec![solves_merge()],
        None,
        1,
    )
    .unwrap();
    let stats = operator
        .call("dc_proposal_stats", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(stats["iterations"][0]["pending_checks"], 1);
    assert_eq!(stats["iterations"][0]["quota_in"], false);

    let report = operator
        .call("dc_check_pending", json!({ "run": "r1", "workers": 3 }))
        .unwrap();
    assert_eq!(
        report,
        json!({
            "run": "r1", "checked": 1, "pending_checks": 0, "claimed_elsewhere": [], "workers": 3
        })
    );
    let stats = operator
        .call("dc_proposal_stats", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(stats["iterations"][0]["quota_in"], true);
    assert_eq!(stats["iterations"][0]["tasks"][0]["passed"], 1);

    // Without workers, the call picks a number of them itself.
    let report = operator
        .call("dc_check_pending", json!({ "run": "r1" }))
        .unwrap();
    let workers = report["workers"].as_u64().unwrap();
    assert!((1..=64).contains(&workers), "{report}");
    for workers in [0, 65] {
        let refused = operator
            .call(
                "dc_check_pending",
                json!({ "run": "r1", "workers": workers }),
            )
            .unwrap_err();
        assert!(refused.contains("workers"), "{refused}");
    }
}

/// A check whose claimant stopped is taken up when a proposer waits for it,
/// though no submission comes in and no server starts.
#[test]
fn a_proposer_that_waits_for_an_abandoned_check_gets_it_done() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 1, "frontier_size": 5,
                "tasks": ["collapse/merge"]
            }),
        )
        .unwrap();
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r1").unwrap();
    let sent = dc_mcp::proposer::next_batch(&store, &run, "a", 0, &Default::default())
        .unwrap()
        .batch
        .unwrap();
    dc_mcp::proposer::submit(
        &store,
        &run,
        0,
        "a",
        &sent.token,
        vec![solves_merge()],
        None,
        1,
    )
    .unwrap();
    // Another checker claims the check, so the new server's first checks
    // leave it alone.
    let claim = store.try_claim_check(&run, 0).unwrap().unwrap();
    let mut proposer = Client::start_proposer(dir.path(), "r1");
    let wait = proposer
        .call("dc_next_batch", json!({ "worker": "b" }))
        .unwrap();
    assert!(
        wait["wait"]["reason"]
            .as_str()
            .unwrap()
            .contains("being checked"),
        "{wait}"
    );
    // Time for the server's checks so far to finish.
    std::thread::sleep(std::time::Duration::from_millis(500));
    let pending = |operator: &mut Client| {
        operator
            .call("dc_proposal_stats", json!({ "run": "r1" }))
            .unwrap()["iterations"][0]["pending_checks"]
            .clone()
    };
    assert_eq!(pending(&mut operator), 1);
    // The operator sees which batch another checker holds.
    let report = operator
        .call("dc_check_pending", json!({ "run": "r1", "workers": 1 }))
        .unwrap();
    assert_eq!(
        report,
        json!({
            "run": "r1", "checked": 0, "pending_checks": 1, "claimed_elsewhere": [0], "workers": 1
        })
    );

    // The claimant stops without checking.
    drop(claim);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        proposer
            .call("dc_next_batch", json!({ "worker": "b" }))
            .unwrap();
        if pending(&mut operator) == 0 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the abandoned check was not taken up"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert_eq!(checks(dir.path(), "r1").len(), 1);
    proposer.kill();
    operator.kill();
}

#[test]
fn a_proposer_server_needs_a_run_that_exists() {
    let dir = tempfile::TempDir::new().unwrap();
    for (mode, run) in [
        ("--proposer", "nosuch"),
        ("--proposer", "Not A Run"),
        ("--namer", "nosuch"),
        ("--namer", "Not A Run"),
        ("--abstractor", "nosuch"),
        ("--abstractor", "Not A Run"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_dc-mcp"))
            .arg("--state-dir")
            .arg(dir.path())
            .args([mode, run])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{mode} {run}");
        // Refused for the run, not for a flag the binary does not know.
        assert!(!stderr.is_empty() && !stderr.contains("usage"), "{stderr}");
    }
    for mode in [
        &["--proposer"][..],
        &["--namer"],
        &["--abstractor"],
        &["--proposer", "r1", "--namer", "r1"],
        &["--proposer", "r1", "--abstractor", "r1"],
        &["--namer", "r1", "--abstractor", "r1"],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_dc-mcp"))
            .arg("--state-dir")
            .arg(dir.path())
            .args(mode)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{mode:?}");
    }
}

/// A program that solves `task`: its good reference.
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

/// The whole loop through the binaries: proposers fill an iteration, the
/// operator ends it, Stitch runs in a worker process that is this binary
/// started again, and proposers then work against the new library.
#[test]
fn the_operator_ends_an_iteration_and_proposers_get_the_new_library() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    let tasks = ["collapse/merge", "collapse/cancel", "collapse/absorb"];
    let created = operator
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                "stitch_wall_seconds": 120, "stitch_memory_mib": 2048,
                "autodoc": true, "tasks": tasks
            }),
        )
        .unwrap();
    assert_eq!(created["frontier_size"], 2);
    assert_eq!(
        created["stitch"],
        json!({ "iterations": 3, "max_arity": 2, "wall_seconds": 120, "memory_mib": 2048 })
    );

    // Not before the iteration's programs are in.
    let early = operator
        .call("dc_finish_iteration", json!({ "run": "r1" }))
        .unwrap_err();
    assert!(early.contains("cannot end yet"), "{early}");

    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("r1").unwrap();
    let mut proposer = Client::start_proposer(dir.path(), "r1");
    for i in 0..tasks.len() {
        let worker = format!("agent-{i}");
        let got = proposer
            .call("dc_next_batch", json!({ "worker": worker }))
            .unwrap();
        let batch = got["batch"]["batch"].as_u64().unwrap();
        assert!(!got["batch"]["prompt"].as_str().unwrap().contains("fn_0"));
        let task = store
            .read(&run, |s| s.batch(batch).unwrap().task.clone())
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
    wait_for_checks(&mut operator, &mut proposer, "r1");

    let done = operator
        .call("dc_finish_iteration", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(done["finished_iteration"], 0);
    assert_eq!(done["programs_used"], 3);
    // The worker process ran Stitch to the end. A worker that could not be
    // started is an error, and one that failed says "failed".
    assert_eq!(done["compression"], "ran", "{done}");
    assert_eq!(done["compression_error"], Value::Null);
    let found = done["new_abstractions"].as_u64().unwrap();
    assert!(found > 0, "{done}");
    let status = &done["status"];
    assert_eq!(status["iteration"], 1);
    assert_eq!(status["library_size"].as_u64().unwrap(), found);
    assert_eq!(status["log_counts"]["compression"], 1);
    for task in status["tasks"].as_array().unwrap() {
        assert_eq!(task["frontier_size"], 1, "{task}");
    }
    assert_eq!(status["current"]["quota_in"], false);
    assert_eq!(status["unnamed"].as_u64().unwrap(), found);

    // Each task had one program, the good reference. With no time to
    // measure, its class still comes from the kept frontier's cost.
    let diversity = operator
        .call(
            "dc_diversity",
            json!({ "run": "r1", "iteration": 0, "growth": true, "deadline_seconds": 0 }),
        )
        .unwrap();
    let iteration = &diversity["iterations"][0];
    assert_eq!(iteration["iteration"], 0, "{diversity}");
    for task in iteration["tasks"].as_array().unwrap() {
        assert_eq!(task["passed"], 1, "{task}");
        assert_eq!(task["distinct_expanded"], 1, "{task}");
        assert_eq!(task["mean_distance"], Value::Null, "{task}");
        assert_eq!(task["distinct_classes"], 1, "{task}");
        assert_eq!(
            task["groups"][0]["growth"],
            json!({ "verdict": { "class": "n" } }),
            "{task}"
        );
    }
    assert_eq!(iteration["summary"]["passed"], 3, "{diversity}");
    let too_long = operator
        .call(
            "dc_diversity",
            json!({ "run": "r1", "deadline_seconds": 3601 }),
        )
        .unwrap_err();
    assert!(too_long.contains("at most 3600"), "{too_long}");

    // Each kept program was measured on its task's sweep, and the cost is
    // in the journal: a new store reads it back from the file.
    let fresh = Store::open(dir.path()).unwrap();
    let kept = fresh
        .read(&run, |s| s.kept_frontiers(0).cloned().unwrap())
        .unwrap();
    assert_eq!(kept.len(), tasks.len());
    let frontiers = operator
        .call("dc_frontiers", json!({ "run": "r1" }))
        .unwrap();
    let iterations = frontiers["iterations"].as_array().unwrap();
    assert_eq!(iterations.len(), 1, "{frontiers}");
    assert_eq!(iterations[0]["iteration"], 0);
    let reported = iterations[0]["tasks"].as_array().unwrap();
    assert_eq!(reported.len(), tasks.len());
    for (task, frontier) in tasks.iter().zip(reported) {
        assert_eq!(frontier["task"], *task);
        let members = frontier["members"].as_array().unwrap();
        assert_eq!(members.len(), 1, "{frontier}");
        let cost = &members[0]["cost"]["measured"];
        // The good references of collapse are linear.
        assert_eq!(cost["verdict"], json!({ "class": "n" }), "{frontier}");
        let sizes = cost["sizes"].as_array().unwrap();
        assert!(sizes.len() >= 4, "{frontier}");
        for size in sizes {
            assert_eq!(size["steps"].as_array().unwrap().len(), 5, "{size}");
            assert!(size["median"].as_u64().unwrap() > 0, "{size}");
        }
        // What the tool reports is what the journal holds.
        let stored = serde_json::to_value(&kept[*task]).unwrap();
        assert_eq!(frontier["members"], stored);
    }
    let one = operator
        .call("dc_frontiers", json!({ "run": "r1", "iteration": 0 }))
        .unwrap();
    assert_eq!(one, frontiers);
    let unfinished = operator
        .call("dc_frontiers", json!({ "run": "r1", "iteration": 1 }))
        .unwrap_err();
    assert!(unfinished.contains("has not finished"), "{unfinished}");

    // The same again is refused: iteration 1 has no programs yet.
    let again = operator
        .call("dc_finish_iteration", json!({ "run": "r1" }))
        .unwrap_err();
    assert!(again.contains("iteration 1 cannot end yet"), "{again}");
    assert_eq!(created["autodoc"], true);

    // No batch until each new function is named (decision D23).
    let waiting = proposer
        .call("dc_next_batch", json!({ "worker": "agent-9" }))
        .unwrap();
    assert_eq!(waiting["batch"], Value::Null);
    let reason = waiting["wait"]["reason"].as_str().unwrap();
    assert!(reason.contains("dc_next_naming_job"), "{reason}");
    // A naming-mode server of the same run names them.
    let mut namer = Client::start_namer(dir.path(), "r1");
    for k in 0..found {
        let worker = format!("namer-{k}");
        let job = namer
            .call("dc_next_naming_job", json!({ "worker": worker }))
            .unwrap();
        let prompt = job["job"]["prompt"].as_str().unwrap();
        assert!(prompt.contains(&format!("let fn_{k} = ")), "{prompt}");
        let named = namer
            .call(
                "dc_submit_naming",
                json!({
                    "worker": worker, "job": job["job"]["job"], "token": job["job"]["token"],
                    "name": format!("abs_{k}"), "doc": format!("Abstraction {k}.")
                }),
            )
            .unwrap();
        assert_eq!(named["name"], format!("abs_{k}"), "{named}");
    }
    let none = namer
        .call("dc_next_naming_job", json!({ "worker": "namer-x" }))
        .unwrap();
    assert_eq!(none["job"], Value::Null, "{none}");
    let status = operator
        .call("dc_run_status", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(status["unnamed"], 0, "{status}");

    // The library, with each entry's name, doc and the iteration that
    // added it, is what the journal holds.
    let library = operator.call("dc_library", json!({ "run": "r1" })).unwrap();
    assert_eq!(library["iteration"], 1, "{library}");
    let entries = library["entries"].as_array().unwrap();
    let stored = Store::open(dir.path())
        .unwrap()
        .read(&run, |s| s.library().to_vec())
        .unwrap();
    assert_eq!(entries.len() as u64, found, "{library}");
    for (k, (entry, kept)) in entries.iter().zip(&stored).enumerate() {
        assert_eq!(entry["index"], k, "{entry}");
        assert_eq!(entry["arity"], kept.arity, "{entry}");
        assert_eq!(entry["term"], kept.term.as_str(), "{entry}");
        assert_eq!(entry["name"], format!("abs_{k}"), "{entry}");
        assert_eq!(entry["doc"], format!("Abstraction {k}."), "{entry}");
        assert_eq!(entry["iteration_added"], 0, "{entry}");
    }
    let given = operator
        .call("dc_library", json!({ "run": "r1", "iteration": 1 }))
        .unwrap();
    assert_eq!(given, library);
    // Iteration 0's programs had no library.
    let first = operator
        .call("dc_library", json!({ "run": "r1", "iteration": 0 }))
        .unwrap();
    assert_eq!(first["entries"], json!([]), "{first}");
    let later = operator
        .call("dc_library", json!({ "run": "r1", "iteration": 2 }))
        .unwrap_err();
    assert!(later.contains("has not started"), "{later}");

    // The proposer's server, which was running all along, hands out work
    // for iteration 1 with the new library, and checks a program that uses
    // it.
    let got = proposer
        .call("dc_next_batch", json!({ "worker": "agent-9" }))
        .unwrap();
    let prompt = got["batch"]["prompt"].as_str().unwrap();
    assert!(prompt.contains("-- Abstraction 0.\nabs_0 : "), "{prompt}");
    assert!(!prompt.contains("fn_0"), "{prompt}");
    let batch = got["batch"]["batch"].as_u64().unwrap();
    let task = store
        .read(&run, |s| s.batch(batch).unwrap().task.clone())
        .unwrap();
    proposer
        .call(
            "dc_submit",
            json!({
                "worker": "agent-9", "batch": batch, "token": got["batch"]["token"],
                "programs": [uses_abs_0(&task)]
            }),
        )
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let stats = loop {
        let stats = operator
            .call("dc_proposal_stats", json!({ "run": "r1" }))
            .unwrap();
        let now = &stats["iterations"][1];
        if now["pending_checks"] == 0 && now["submissions"] == 1 {
            break stats;
        }
        assert!(std::time::Instant::now() < deadline, "{stats}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    assert_eq!(stats["iterations"][1]["tasks_solved"], 1, "{stats}");
    // The program that passed refers to entry 0; iteration 0's programs had no
    // library to call.
    assert_eq!(
        stats["iterations"][1]["library_uptake"],
        json!({
            "passed": 1, "using_library": 1,
            "entries": [{ "entry": 0, "name": "abs_0", "programs": 1, "tasks": [task] }]
        }),
        "{stats}"
    );
    assert_eq!(
        stats["iterations"][0]["library_uptake"],
        json!({ "passed": 3, "using_library": 0, "entries": [] }),
        "{stats}"
    );
}

/// A program that solves `task` and whose `solve` refers to `abs_0` in a
/// binding it does not use. The compiler keeps the binding, so the
/// reference is in the compiled program, and uptake counts references.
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

/// Makes the run `r1` of three tasks and gives each task one program that
/// solves it, through a proposer's server.
fn a_run_ready_to_end(dir: &Path, operator: &mut Client) {
    let tasks = ["collapse/merge", "collapse/cancel", "collapse/absorb"];
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "r1", "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                "stitch_wall_seconds": 120, "stitch_memory_mib": 2048,
                "tasks": tasks
            }),
        )
        .unwrap();
    let store = Store::open(dir).unwrap();
    let run = RunId::new("r1").unwrap();
    let mut proposer = Client::start_proposer(dir, "r1");
    for i in 0..tasks.len() {
        let worker = format!("agent-{i}");
        let got = proposer
            .call("dc_next_batch", json!({ "worker": worker }))
            .unwrap();
        let batch = got["batch"]["batch"].as_u64().unwrap();
        let task = store
            .read(&run, |s| s.batch(batch).unwrap().task.clone())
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
    wait_for_checks(operator, &mut proposer, "r1");
}

/// Runs `command` with `to` appended, and checks that it succeeds.
#[cfg(target_os = "linux")]
fn run_in_child(command: &[&str], to: &Path) {
    let status = Command::new(command[0])
        .args(&command[1..])
        .arg(to)
        .status()
        .unwrap();
    assert!(status.success(), "{command:?} {to:?}: {status}");
}

/// A server whose file was replaced after it started, as an upgrade does,
/// still starts its own build as the worker.
#[cfg(target_os = "linux")]
#[test]
fn a_server_whose_file_was_replaced_still_runs_its_own_worker() {
    let bin = tempfile::TempDir::new().unwrap();
    let binary = bin.path().join("dc-mcp");
    // Files made here are made by child processes. A file this process wrote
    // keeps a write descriptor that a parallel test's fork can inherit, and
    // executing it then fails with "Text file busy".
    run_in_child(&["cp", env!("CARGO_BIN_EXE_dc-mcp")], &binary);
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start_binary(&binary, dir.path(), &[], Stdio::null());
    a_run_ready_to_end(dir.path(), &mut operator);

    // Another program takes the path. Started as the worker, it would fail.
    let other = bin.path().join("other");
    let made = Command::new("sh")
        .args([
            "-c",
            "printf '#!/bin/sh\\nexit 2\\n' > \"$1\" && chmod 755 \"$1\"",
            "sh",
        ])
        .arg(&other)
        .status()
        .unwrap();
    assert!(made.success());
    std::fs::rename(&other, &binary).unwrap();
    assert_eq!(Command::new(&binary).status().unwrap().code(), Some(2));

    let done = operator
        .call("dc_finish_iteration", json!({ "run": "r1" }))
        .unwrap();
    assert_eq!(done["compression"], "ran", "{done}");
    assert!(done["new_abstractions"].as_u64().unwrap() > 0, "{done}");
}

#[test]
fn the_binary_is_its_own_stitch_worker() {
    // A worker reads a request on standard input and refuses one that does
    // not parse, as `dc-stitch-worker` does.
    let mut child = Command::new(env!("CARGO_BIN_EXE_dc-mcp"))
        .arg("--stitch-worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"not a request")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("dc-stitch-worker"), "{stderr}");
    assert!(!stderr.contains("usage"), "{stderr}");
    assert!(output.stdout.is_empty());

    // With anything after it, the argument is not the worker's.
    let output = Command::new(env!("CARGO_BIN_EXE_dc-mcp"))
        .args(["--stitch-worker", "--state-dir"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("usage"));
}

/// A run's status reports the iteration of the run it is compared with,
/// not its own.
#[test]
fn a_compared_run_reports_the_other_runs_iteration() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    let tasks = ["collapse/merge"];
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "main", "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                "library_learning": false, "tasks": tasks
            }),
        )
        .unwrap();
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("main").unwrap();
    let mut proposer = Client::start_proposer(dir.path(), "main");
    let got = proposer
        .call("dc_next_batch", json!({ "worker": "w" }))
        .unwrap();
    let batch = got["batch"]["batch"].as_u64().unwrap();
    let task = store
        .read(&run, |s| s.batch(batch).unwrap().task.clone())
        .unwrap();
    proposer
        .call(
            "dc_submit",
            json!({ "worker": "w", "batch": batch, "token": got["batch"]["token"],
                    "programs": [solves(&task)] }),
        )
        .unwrap();
    wait_for_checks(&mut operator, &mut proposer, "main");
    operator
        .call("dc_finish_iteration", json!({ "run": "main" }))
        .unwrap();
    let base = operator
        .call(
            "dc_create_run",
            json!({ "run": "base", "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                    "library_learning": false, "compared_with": "main" }),
        )
        .unwrap();
    assert_eq!(base["iteration"], 0);
    assert_eq!(
        base["compared_with"],
        json!({ "run": "main", "iteration": 1 })
    );
}

/// Decision D39: `prefer_efficient` and `prior_pool` add task-independent
/// efficiency guidance and fixed earlier programs to payloads, are paired
/// across `compared_with`, survive restarts, and validate their inputs.
#[test]
fn d39_prefer_efficient_and_prior_pool_settings_and_payloads() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    let tasks = ["collapse/merge", "collapse/cancel"];
    let pool_prog = "let solve xs = xs -- prior baseline";
    let main = operator
        .call(
            "dc_create_run",
            json!({
                "run": "main",
                "seed": 11,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "tasks": tasks,
                "prefer_efficient": true,
                "prior_pool": {
                    "collapse/merge": [pool_prog]
                }
            }),
        )
        .unwrap();
    assert_eq!(main["prefer_efficient"], json!(true));
    assert_eq!(main["prior_pool"], json!({ "collapse/merge": [pool_prog] }));

    // A plain run defaults both off / empty.
    let plain = operator
        .call(
            "dc_create_run",
            json!({
                "run": "plain",
                "seed": 11,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks
            }),
        )
        .unwrap();
    assert_eq!(plain["prefer_efficient"], json!(false));
    assert_eq!(plain["prior_pool"], json!({}));

    // Pairing inherits both when absent, and rejects mismatches.
    let err_eff = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-eff",
                "seed": 11,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "compared_with": "main",
                "prefer_efficient": false
            }),
        )
        .unwrap_err();
    assert!(err_eff.contains("prefer_efficient"), "{err_eff}");

    let err_pool = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-pool",
                "seed": 11,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "compared_with": "main",
                "prior_pool": {}
            }),
        )
        .unwrap_err();
    assert!(err_pool.contains("prior_pool"), "{err_pool}");

    let paired = operator
        .call(
            "dc_create_run",
            json!({
                "run": "paired",
                "seed": 11,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "compared_with": "main"
            }),
        )
        .unwrap();
    assert_eq!(paired["prefer_efficient"], json!(true));
    assert_eq!(
        paired["prior_pool"],
        json!({ "collapse/merge": [pool_prog] })
    );

    // Payloads on `main`: both tasks get ## Efficiency; only collapse/merge
    // gets ## Earlier programs for this task with the fenced program.
    let store = Store::open(dir.path()).unwrap();
    let run_id = RunId::new("main").unwrap();
    let mut proposer = Client::start_proposer(dir.path(), "main");
    let mut saw_merge = false;
    let mut saw_cancel = false;
    for w in ["w0", "w1"] {
        let got = proposer
            .call("dc_next_batch", json!({ "worker": w }))
            .unwrap();
        let batch = got["batch"]["batch"].as_u64().unwrap();
        let prompt = got["batch"]["prompt"].as_str().unwrap();
        let task = store
            .read(&run_id, |s| s.batch(batch).unwrap().task.clone())
            .unwrap();
        assert!(prompt.contains("## Efficiency"), "{prompt}");
        if task == "collapse/merge" {
            saw_merge = true;
            assert!(
                prompt.contains("## Earlier programs for this task"),
                "{prompt}"
            );
            assert!(prompt.contains(pool_prog), "{prompt}");
        } else {
            saw_cancel = true;
            assert!(
                !prompt.contains("## Earlier programs for this task"),
                "{prompt}"
            );
        }
    }
    assert!(saw_merge && saw_cancel);

    // Validation failures.
    let err_both = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-both",
                "seed": 1,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks,
                "show_received": true,
                "prior_pool": { "collapse/merge": [pool_prog] }
            }),
        )
        .unwrap_err();
    assert!(
        err_both.contains("prior_pool") && err_both.contains("show_received"),
        "{err_both}"
    );

    let err_task = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-task",
                "seed": 1,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks,
                "prior_pool": { "sorted-order/distinct": [pool_prog] }
            }),
        )
        .unwrap_err();
    assert!(err_task.contains("sorted-order/distinct"), "{err_task}");

    let err_many = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-many",
                "seed": 1,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks,
                "prior_pool": {
                    "collapse/merge": ["p1", "p2", "p3", "p4", "p5"]
                }
            }),
        )
        .unwrap_err();
    assert!(err_many.contains("collapse/merge"), "{err_many}");

    let err_empty = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-empty",
                "seed": 1,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks,
                "prior_pool": { "collapse/merge": ["   "] }
            }),
        )
        .unwrap_err();
    assert!(err_empty.contains("empty"), "{err_empty}");

    let err_empty_list = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-empty-list",
                "seed": 1,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks,
                "prior_pool": { "collapse/merge": [] }
            }),
        )
        .unwrap_err();
    assert!(err_empty_list.contains("at least one"), "{err_empty_list}");

    let err_huge = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-huge",
                "seed": 1,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks,
                "prior_pool": { "collapse/merge": ["x".repeat(64 * 1024 + 1)] }
            }),
        )
        .unwrap_err();
    assert!(err_huge.contains("65536"), "{err_huge}");

    // Settings survive a server restart.
    drop(proposer);
    drop(operator);
    let mut reopened = Client::start(dir.path());
    let st = reopened
        .call("dc_run_status", json!({ "run": "paired" }))
        .unwrap();
    assert_eq!(st["prefer_efficient"], json!(true));
    assert_eq!(st["prior_pool"], json!({ "collapse/merge": [pool_prog] }));
}

/// Decision D40: `prefer_efficient_it0_slots` applies `## Efficiency` only to
/// slots `0..k` of iteration 0, and `skip_gate` lets a naive program that
/// passes examples (but would fail the gate) pass on a gated family.
#[test]
fn d40_prefer_efficient_it0_slots_and_skip_gate() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    let main = operator
        .call(
            "dc_create_run",
            json!({
                "run": "main",
                "seed": 19,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "library_learning": false,
                "tasks": ["collapse/merge"],
                "prefer_efficient_it0_slots": 1,
                "skip_gate": true
            }),
        )
        .unwrap();
    assert_eq!(main["prefer_efficient_it0_slots"], json!(1));
    assert_eq!(main["skip_gate"], json!(true));

    // Defaults are 0 and false.
    let plain = operator
        .call(
            "dc_create_run",
            json!({
                "run": "plain",
                "seed": 19,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "library_learning": false,
                "tasks": ["collapse/merge"]
            }),
        )
        .unwrap();
    assert_eq!(plain["prefer_efficient_it0_slots"], json!(0));
    assert_eq!(plain["skip_gate"], json!(false));

    // Pairing inherits both and rejects mismatches.
    let err_slots = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-slots",
                "seed": 19,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "library_learning": false,
                "compared_with": "main",
                "prefer_efficient_it0_slots": 2
            }),
        )
        .unwrap_err();
    assert!(
        err_slots.contains("prefer_efficient_it0_slots"),
        "{err_slots}"
    );

    let err_gate = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-gate",
                "seed": 19,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "library_learning": false,
                "compared_with": "main",
                "skip_gate": false
            }),
        )
        .unwrap_err();
    assert!(err_gate.contains("skip_gate"), "{err_gate}");

    let paired = operator
        .call(
            "dc_create_run",
            json!({
                "run": "paired",
                "seed": 19,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "library_learning": false,
                "compared_with": "main"
            }),
        )
        .unwrap();
    assert_eq!(paired["prefer_efficient_it0_slots"], json!(1));
    assert_eq!(paired["skip_gate"], json!(true));

    // Validation: mutually exclusive with prefer_efficient, and <= proposals_per_task.
    let err_both = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-both",
                "seed": 1,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "library_learning": false,
                "tasks": ["collapse/merge"],
                "prefer_efficient": true,
                "prefer_efficient_it0_slots": 1
            }),
        )
        .unwrap_err();
    assert!(
        err_both.contains("prefer_efficient_it0_slots") && err_both.contains("prefer_efficient"),
        "{err_both}"
    );

    let err_over = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-over",
                "seed": 1,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "library_learning": false,
                "tasks": ["collapse/merge"],
                "prefer_efficient_it0_slots": 3
            }),
        )
        .unwrap_err();
    assert!(
        err_over.contains("prefer_efficient_it0_slots"),
        "{err_over}"
    );

    // Iteration 0: slot 0 gets ## Efficiency, slot 1 does not.
    let mut proposer = Client::start_proposer(dir.path(), "main");
    let b0 = proposer
        .call("dc_next_batch", json!({ "worker": "w0" }))
        .unwrap();
    let b1 = proposer
        .call("dc_next_batch", json!({ "worker": "w1" }))
        .unwrap();
    assert!(
        b0["batch"]["prompt"]
            .as_str()
            .unwrap()
            .contains("## Efficiency"),
        "slot 0 in it0 must have ## Efficiency"
    );
    assert!(
        !b1["batch"]["prompt"]
            .as_str()
            .unwrap()
            .contains("## Efficiency"),
        "slot 1 in it0 must not have ## Efficiency"
    );
    for (w, b) in [("w0", &b0), ("w1", &b1)] {
        proposer
            .call(
                "dc_submit",
                json!({
                    "worker": w,
                    "batch": b["batch"]["batch"],
                    "token": b["batch"]["token"],
                    "programs": [solves("collapse/merge")]
                }),
            )
            .unwrap();
    }
    wait_for_checks(&mut operator, &mut proposer, "main");
    operator
        .call("dc_finish_iteration", json!({ "run": "main" }))
        .unwrap();

    // Iteration 1: neither slot gets ## Efficiency.
    let b2 = proposer
        .call("dc_next_batch", json!({ "worker": "w2" }))
        .unwrap();
    assert!(
        !b2["batch"]["prompt"]
            .as_str()
            .unwrap()
            .contains("## Efficiency"),
        "iteration 1 must not have ## Efficiency"
    );

    // skip_gate: naive dominance program passes examples (passes with skip_gate=true)
    // while a wrong program still fails check_examples.
    let naive_dom = format!(
        "{}\nlet solve xs = weighted_inversions_naive xs\n",
        dc_tasks::families::dominance::SOURCE
    );
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "dom-ungated",
                "seed": 1,
                "proposals_per_task": 2,
                "frontier_size": 2,
                "library_learning": false,
                "tasks": ["dominance/weighted-inversions"],
                "skip_gate": true
            }),
        )
        .unwrap();
    let mut dom_p = Client::start_proposer(dir.path(), "dom-ungated");
    let d0 = dom_p
        .call("dc_next_batch", json!({ "worker": "d0" }))
        .unwrap();
    let d0_prompt = d0["batch"]["prompt"].as_str().unwrap();
    assert!(
        !d0_prompt.contains("evaluation steps") && !d0_prompt.contains("8192"),
        "skip_gate=true prompt must omit gate size and step limits: {d0_prompt}"
    );
    dom_p
        .call(
            "dc_submit",
            json!({
                "worker": "d0",
                "batch": d0["batch"]["batch"],
                "token": d0["batch"]["token"],
                "programs": [naive_dom]
            }),
        )
        .unwrap();
    let d1 = dom_p
        .call("dc_next_batch", json!({ "worker": "d1" }))
        .unwrap();
    dom_p
        .call(
            "dc_submit",
            json!({
                "worker": "d1",
                "batch": d1["batch"]["batch"],
                "token": d1["batch"]["token"],
                "programs": ["let solve xs = 0"]
            }),
        )
        .unwrap();
    wait_for_checks(&mut operator, &mut dom_p, "dom-ungated");
    let stats = operator
        .call("dc_proposal_stats", json!({ "run": "dom-ungated" }))
        .unwrap();
    let t0 = &stats["iterations"][0]["tasks"][0];
    assert_eq!(t0["programs"], json!(2));
    assert_eq!(
        t0["passed"],
        json!(1),
        "naive passes without gate, wrong still fails: {t0}"
    );
}

/// Dedicated `--abstractor <run>` server lockdown and end-to-end pull-based
/// LLM abstraction workflow through the real `dc-mcp` binary (decision D44).
#[test]
fn abstractor_server_lockdown_and_end_to_end_refactoring_workflow() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    let tasks = ["collapse/merge", "collapse/cancel"];

    // Stitch settings are refused when llm_abstractions has run_stitch off.
    let bad = operator
        .call(
            "dc_create_run",
            json!({
                "run": "bad-stitch",
                "seed": 1,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks,
                "stitch_iterations": 2,
                "llm_abstractions": { "rounds": 1, "max_proposals": 3, "min_tasks": 2 }
            }),
        )
        .unwrap_err();
    assert!(bad.contains("run_stitch"), "{bad}");

    // Create baseline Stitch run and an LLM-abstractions run compared_with it.
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "stitch-arm",
                "seed": 5,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "tasks": tasks
            }),
        )
        .unwrap();
    let created = operator
        .call(
            "dc_create_run",
            json!({
                "run": "llm-arm",
                "seed": 5,
                "proposals_per_task": 1,
                "frontier_size": 2,
                "autodoc": true,
                "compared_with": "stitch-arm",
                "llm_abstractions": { "rounds": 1, "max_proposals": 3, "min_tasks": 2, "run_stitch": false }
            }),
        )
        .unwrap();
    assert!(created["stitch"].is_null(), "{created}");
    assert_eq!(created["abstractions_pending"], 0);
    assert_eq!(created["log_counts"]["abstraction"], 0);
    assert_eq!(
        created["llm_abstractions"],
        json!({ "rounds": 1, "max_proposals": 3, "min_tasks": 2, "run_stitch": false })
    );

    // Locked-down --abstractor server exposes ONLY the two abstractor tools.
    let mut abstractor = Client::start_abstractor(dir.path(), "llm-arm");
    let listed = abstractor.request("tools/list", json!({}));
    let mut names: Vec<&str> = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["dc_next_abstraction_job", "dc_submit_abstractions"]);

    for forbidden in [
        "dc_next_batch",
        "dc_submit",
        "dc_next_naming_job",
        "dc_submit_naming",
        "dc_run_status",
        "dc_list_runs",
    ] {
        let resp =
            abstractor.raw_request("tools/call", json!({ "name": forbidden, "arguments": {} }));
        assert!(
            resp.get("error").is_some(),
            "abstractor server must refuse {forbidden}: {resp}"
        );
    }

    // Fill iteration 0 via proposer server.
    let store = Store::open(dir.path()).unwrap();
    let run = RunId::new("llm-arm").unwrap();
    let mut proposer = Client::start_proposer(dir.path(), "llm-arm");
    for i in 0..tasks.len() {
        let worker = format!("p-{i}");
        let got = proposer
            .call("dc_next_batch", json!({ "worker": worker }))
            .unwrap();
        let batch = got["batch"]["batch"].as_u64().unwrap();
        let task = store
            .state(&run)
            .unwrap()
            .batch(batch)
            .unwrap()
            .task
            .clone();
        proposer
            .call(
                "dc_submit",
                json!({
                    "worker": worker,
                    "batch": batch,
                    "token": got["batch"]["token"],
                    "programs": [solves(&task)]
                }),
            )
            .unwrap();
    }
    wait_for_checks(&mut operator, &mut proposer, "llm-arm");

    // Finish iteration 0: Stitch is off; abstractions_pending becomes 1.
    let finished = operator
        .call("dc_finish_iteration", json!({ "run": "llm-arm" }))
        .unwrap();
    assert_eq!(finished["compression"], "off");
    assert_eq!(finished["new_abstractions"], 0);
    assert_eq!(finished["status"]["abstractions_pending"], 1);
    assert_eq!(finished["status"]["library_size"], 0);

    // Proposer and namer wait while abstractions_pending == 1.
    let batch_wait = proposer
        .call("dc_next_batch", json!({ "worker": "p-wait" }))
        .unwrap();
    assert!(batch_wait["batch"].is_null());
    assert_eq!(batch_wait["wait"]["abstractions_pending"], 1);

    let mut namer = Client::start_namer(dir.path(), "llm-arm");
    let name_wait = namer
        .call("dc_next_naming_job", json!({ "worker": "n-wait" }))
        .unwrap();
    assert!(name_wait["job"].is_null());
    assert_eq!(name_wait["wait"]["abstractions_pending"], 1);
    assert!(
        name_wait["wait"]["reason"]
            .as_str()
            .unwrap()
            .contains("dc_next_abstraction_job"),
        "{name_wait}"
    );

    // Abstractor pulls job 0 and submits a real higher-order abstraction + refactorings.
    let got_abs = abstractor
        .call("dc_next_abstraction_job", json!({ "worker": "abs-0" }))
        .unwrap();
    let job_id = got_abs["job"]["job"].as_u64().unwrap();
    let token = got_abs["job"]["token"].as_str().unwrap().to_owned();
    let prompt = got_abs["job"]["prompt"].as_str().unwrap();
    assert!(prompt.contains("task_0") && prompt.contains("task_1"));
    assert!(!prompt.contains("collapse/merge") && !prompt.contains("collapse/cancel"));

    let job_tasks = store
        .state(&run)
        .unwrap()
        .abstraction_job(job_id)
        .unwrap()
        .tasks
        .clone();
    let label_for = |real: &str| {
        let idx = job_tasks.iter().position(|t| t == real).unwrap();
        format!("task_{idx}")
    };

    let abs_code = "\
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
    let receipt = abstractor
        .call(
            "dc_submit_abstractions",
            json!({
                "worker": "abs-0",
                "job": job_id,
                "token": token,
                "abstractions": [{ "name": "collapse_stack", "code": abs_code }],
                "programs": [
                    {
                        "task": label_for("collapse/merge"),
                        "code": "let solve xs = collapse_stack (fun x y -> x = y) (fun x y -> [x + 1]) xs"
                    },
                    {
                        "task": label_for("collapse/cancel"),
                        "code": "let solve xs = collapse_stack (fun x y -> x + y = 0) (fun x y -> []) xs"
                    }
                ],
                "model": "test-abstractor"
            }),
        )
        .unwrap();
    assert_eq!(receipt["job"], job_id);
    assert_eq!(receipt["abstractions_received"], 1);
    assert_eq!(receipt["programs_received"], 2);

    // Wait for background check (or dc_check_pending) to finish validation.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        let status = operator
            .call("dc_run_status", json!({ "run": "llm-arm" }))
            .unwrap();
        if status["abstractions_pending"] == 0 {
            assert_eq!(status["library_size"], 1);
            assert_eq!(status["unnamed"], 1);
            assert_eq!(status["log_counts"]["abstraction"], 1);
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "abstraction check did not finish: {status}"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
    }

    // dc_library reports entry 0 with iteration_added = 0; dc_frontiers shows lib_0.
    let lib = operator
        .call("dc_library", json!({ "run": "llm-arm" }))
        .unwrap();
    assert_eq!(lib["entries"].as_array().unwrap().len(), 1);
    assert_eq!(lib["entries"][0]["iteration_added"], 0);
    assert_eq!(lib["entries"][0]["arity"], 3);

    let frontiers = operator
        .call("dc_frontiers", json!({ "run": "llm-arm", "iteration": 0 }))
        .unwrap();
    for tf in frontiers["iterations"][0]["tasks"].as_array().unwrap() {
        let prog = tf["members"][0]["program"].as_str().unwrap();
        assert!(prog.contains("lib_0"), "expected refactored member: {tf}");
    }

    // Namer names entry 0 -> then proposer gets iteration 1 batch showing the named entry!
    let nj = namer
        .call("dc_next_naming_job", json!({ "worker": "n-0" }))
        .unwrap();
    namer
        .call(
            "dc_submit_naming",
            json!({
                "worker": "n-0",
                "job": nj["job"]["job"],
                "token": nj["job"]["token"],
                "name": "collapse_stack",
                "doc": "Fold a list with a stack rewrite rule."
            }),
        )
        .unwrap();

    let next = proposer
        .call("dc_next_batch", json!({ "worker": "p-next" }))
        .unwrap();
    assert!(next["batch"].is_object(), "{next}");
    assert!(
        next["batch"]["prompt"]
            .as_str()
            .unwrap()
            .contains("collapse_stack"),
        "{next}"
    );

    abstractor.kill();
    namer.kill();
    proposer.kill();
    operator.kill();
}

/// Every other tool is refused on the abstractor's server even when called
/// with valid arguments.
#[test]
fn adv_abstractor_lockdown_with_valid_arguments() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    for run in ["a-run", "other"] {
        operator
            .call(
                "dc_create_run",
                json!({
                    "run": run, "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                    "tasks": ["collapse/merge", "collapse/cancel"],
                    "llm_abstractions": { "rounds": 1 }
                }),
            )
            .unwrap();
    }
    let mut abstractor = Client::start_abstractor(dir.path(), "a-run");
    for (tool, args) in [
        ("dc_next_batch", json!({ "worker": "w" })),
        (
            "dc_submit",
            json!({ "worker": "w", "batch": 0, "token": "t", "programs": ["let solve xs = xs"] }),
        ),
        ("dc_next_naming_job", json!({ "worker": "w" })),
        (
            "dc_submit_naming",
            json!({ "worker": "w", "job": 0, "token": "t", "name": "n", "doc": "d" }),
        ),
        ("dc_run_status", json!({ "run": "a-run" })),
        ("dc_list_runs", json!({})),
        ("dc_frontiers", json!({ "run": "a-run" })),
        ("dc_library", json!({ "run": "a-run" })),
        ("dc_proposal_stats", json!({ "run": "a-run" })),
        ("dc_diversity", json!({ "run": "a-run" })),
        ("dc_check_pending", json!({ "run": "a-run" })),
        ("dc_finish_iteration", json!({ "run": "a-run" })),
        ("dc_add_note", json!({ "run": "a-run", "text": "x" })),
        (
            "dc_create_run",
            json!({ "run": "zzz", "seed": 1, "proposals_per_task": 1, "frontier_size": 2, "tasks": ["collapse/merge"] }),
        ),
    ] {
        let resp = abstractor.raw_request("tools/call", json!({ "name": tool, "arguments": args }));
        eprintln!("{tool}: {resp}");
        assert!(
            resp.get("error").is_some(),
            "{tool} was not refused: {resp}"
        );
        assert!(resp.get("result").is_none(), "{tool}: {resp}");
    }
    // Its own tools cannot be pointed at another run.
    let resp = abstractor.raw_request(
        "tools/call",
        json!({ "name": "dc_next_abstraction_job", "arguments": { "worker": "w", "run": "other" } }),
    );
    eprintln!("extra run arg: {resp}");
    assert!(
        resp.get("error").is_some() || resp["result"]["isError"] == json!(true),
        "{resp}"
    );
    let ok = abstractor
        .call("dc_next_abstraction_job", json!({ "worker": "w" }))
        .unwrap();
    eprintln!("own tool: {ok}");
    assert!(operator
        .call("dc_run_status", json!({ "run": "zzz" }))
        .is_err());
    abstractor.kill();
}

/// The arguments the lockdown test uses are valid on the
/// servers that do have each tool, so a refusal there is the lockdown's.
#[test]
fn rev2_lockdown_arguments_are_valid_where_the_tool_exists() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    operator
        .call(
            "dc_create_run",
            json!({
                "run": "a-run", "seed": 5, "proposals_per_task": 1, "frontier_size": 2,
                "tasks": ["collapse/merge", "collapse/cancel"],
                "llm_abstractions": { "rounds": 1 }
            }),
        )
        .unwrap();
    let mut proposer = Client::start_proposer(dir.path(), "a-run");
    let mut namer = Client::start_namer(dir.path(), "a-run");
    let mut bad = Vec::new();
    for (who, tool, args) in [
        (1, "dc_next_batch", json!({ "worker": "w" })),
        (
            1,
            "dc_submit",
            json!({ "worker": "w", "batch": 0, "token": "t", "programs": ["let solve xs = xs"] }),
        ),
        (2, "dc_next_naming_job", json!({ "worker": "w" })),
        (
            2,
            "dc_submit_naming",
            json!({ "worker": "w", "job": 0, "token": "t", "name": "n", "doc": "d" }),
        ),
        (0, "dc_run_status", json!({ "run": "a-run" })),
        (0, "dc_list_runs", json!({})),
        (0, "dc_frontiers", json!({ "run": "a-run" })),
        (0, "dc_library", json!({ "run": "a-run" })),
        (0, "dc_proposal_stats", json!({ "run": "a-run" })),
        (0, "dc_diversity", json!({ "run": "a-run" })),
        (0, "dc_check_pending", json!({ "run": "a-run" })),
        (0, "dc_finish_iteration", json!({ "run": "a-run" })),
        (0, "dc_add_note", json!({ "run": "a-run", "text": "x" })),
        (
            0,
            "dc_create_run",
            json!({ "run": "zzz", "seed": 1, "proposals_per_task": 1, "frontier_size": 2, "tasks": ["collapse/merge"] }),
        ),
    ] {
        let client = match who {
            0 => &mut operator,
            1 => &mut proposer,
            _ => &mut namer,
        };
        let resp = client.raw_request("tools/call", json!({ "name": tool, "arguments": args }));
        let short: String = resp.to_string().chars().take(160).collect();
        eprintln!("REV2 {tool}: {short}");
        if resp.get("error").is_some() {
            bad.push(tool);
        }
    }
    assert!(bad.is_empty(), "arguments not valid for: {bad:?}");
}

/// `dc_run_status` has no `llm_abstractions` key for a
/// run without the setting, and has it for a run with it.
#[test]
fn rev2_run_status_leaves_llm_abstractions_out_when_off() {
    let dir = tempfile::TempDir::new().unwrap();
    let mut operator = Client::start(dir.path());
    let off = operator
        .call(
            "dc_create_run",
            json!({ "run": "off", "seed": 1, "proposals_per_task": 1, "frontier_size": 2, "tasks": ["collapse/merge"] }),
        )
        .unwrap();
    let on = operator
        .call(
            "dc_create_run",
            json!({ "run": "on", "seed": 1, "proposals_per_task": 1, "frontier_size": 2, "tasks": ["collapse/merge"], "llm_abstractions": { "rounds": 1, "min_tasks": 1 } }),
        )
        .unwrap();
    assert!(
        off.as_object().unwrap().get("llm_abstractions").is_none(),
        "{off}"
    );
    assert!(on["llm_abstractions"].is_object(), "{on}");
}
