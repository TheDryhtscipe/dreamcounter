//! A client for the server binaries, written against the MCP wire format
//! directly, with no code shared with the server.

use std::io::{BufRead, BufReader, Lines, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{json, Value};

/// A connection to a server binary.
pub struct Client {
    pub child: Child,
    pub stdin: ChildStdin,
    pub lines: Lines<BufReader<ChildStdout>>,
    pub next_id: u64,
}

impl Client {
    /// Starts the server on `dir` and does the MCP handshake.
    pub fn start(dir: &Path) -> Client {
        Client::start_with_stderr(dir, Stdio::null())
    }

    /// As `start`, with the server's standard error connected to `stderr`.
    pub fn start_with_stderr(dir: &Path, stderr: Stdio) -> Client {
        Client::start_with(dir, &[], stderr)
    }

    /// Starts a proposer's server for `run` in `dir`, in batch mode.
    pub fn start_proposer(dir: &Path, run: &str) -> Client {
        Client::start_with(dir, &["--proposer", run], Stdio::null())
    }

    /// Starts a proposer's server for `run` in `dir`, in naming mode.
    pub fn start_namer(dir: &Path, run: &str) -> Client {
        Client::start_with(dir, &["--namer", run], Stdio::null())
    }

    /// Starts a proposer's server for `run` in `dir`, in abstractor mode.
    pub fn start_abstractor(dir: &Path, run: &str) -> Client {
        Client::start_with(dir, &["--abstractor", run], Stdio::null())
    }

    /// Starts the server on `dir` with `args` after the state directory.
    pub fn start_with(dir: &Path, args: &[&str], stderr: Stdio) -> Client {
        Client::start_binary(Path::new(env!("CARGO_BIN_EXE_dc-mcp")), dir, args, stderr)
    }

    /// As `start_with`, with the server started from the file `binary`.
    pub fn start_binary(binary: &Path, dir: &Path, args: &[&str], stderr: Stdio) -> Client {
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

    pub fn send(&mut self, message: &Value) {
        writeln!(self.stdin, "{message}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// Sends a request and returns its id, without waiting for the response.
    pub fn start_request(&mut self, method: &str, params: Value) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }));
        id
    }

    /// The next response from the server: its id and its `result`.
    pub fn next_response(&mut self) -> (u64, Value) {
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
    pub fn raw_request(&mut self, method: &str, params: Value) -> Value {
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
    pub fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.start_request(method, params);
        let (answered, result) = self.next_response();
        assert_eq!(answered, id);
        result
    }

    /// Calls a tool. Returns its structured content, or its error text.
    pub fn call(&mut self, tool: &str, arguments: Value) -> Result<Value, String> {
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
    pub fn kill(mut self) {
        self.child.kill().unwrap();
        self.child.wait().unwrap();
    }
}
