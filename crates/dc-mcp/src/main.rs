//! `dc-mcp --state-dir <dir>`: serves the operator's tools for the runs in
//! `<dir>` over stdio.
//!
//! `dc-mcp --state-dir <dir> --proposer <run>`: serves a proposer's batch
//! tools, `dc_next_batch` and `dc_submit`, for the run `<run>` in `<dir>`
//! over stdio. The run must exist.
//!
//! `dc-mcp --state-dir <dir> --namer <run>`: the same, with a proposer's
//! naming tools, `dc_next_naming_job` and `dc_submit_naming`, instead.
//!
//! `dc-mcp --state-dir <dir> --abstractor <run>`: the same, with an
//! abstractor's tools, `dc_next_abstraction_job` and `dc_submit_abstractions`,
//! instead (decision D44).
//!
//! `dc-mcp --stitch-worker`: runs Stitch once, as the worker process of the
//! operator's `dc_finish_iteration` (`dc_compress::worker`). The server
//! starts it; it reads a request on standard input.

use std::process::ExitCode;

fn main() -> ExitCode {
    dc_mcp::cli::main("dc-mcp", dc_tasks::families::development)
}
