# dreamcounter

dreamcounter is a research project in DreamCoder-style library learning. It aims at algorithmic primitives, such as divide and conquer, sliding windows, memoised recursion, and monotone stacks, rather than domain helpers. Given it is aimed at research within mathematics explicitly using LLMs, it is also coded in partnership with Claude and Gemini.

The research bet is this: an objective that rewards an abstraction for reducing the computational cost growth of solutions, not only their description length, will separate algorithmic ideas from shorthand.

## Status

- Phase 1 (literature and language specification) is done.
- Phase 2 (the core language) is done: parser, type inference, evaluator with exact step counts, library expansion, prelude, property tests, and a throughput baseline. Evaluations also enforce per-run memory limits through a counting allocator.
- Phase 3 (task corpus) is done. Five development families are built: collapse games, sorted-order queries, constrained subsequence counting, dominance counting, and ordered chains (decisions D25 and D28). A corpus run checks every reference program against its oracle. Dominance counting and ordered chains include large-input gates that turn away quadratic programs. Four candidate held-out families are built outside this repository, and the project lead picks one without saying which (decision D14).
- Phase 4 (the baseline loop) runs end to end. `dc-propose` starts locked-down proposer sessions, and `dc-mcp` hands them batches, checks submissions in parallel, and ends iterations with Stitch compression and naming jobs. The loop also tracks library uptake and proposal diversity, enforces memory limits, and avoids macro-expansion cost traps (decisions D34 and D35). A run can turn library learning off to give the LLM-only baseline, and `dc-compare` runs paired statistical tests across seeds (decision D33).
- Baseline comparisons (18 November to 2 December 2026) established the measurement setup. On ordered chains, showing unverified same-round programs (`show_received`) raised a position-order mistake from 0.141 to 0.374 (12 pairs, p = 0.001, decision D37). With `show_received` off and the D35 fix, library learning showed no pass-rate gain over the baseline (0.795 against 0.824, 12 pairs, p = 0.189). Its 95% interval [−0.073, +0.014] ruled out a 0.10 effect, while library runs used 9.3% fewer output tokens. The results log has the full details.
- Phase 5 (the cost-aware objective) is running head-to-head comparisons. `dc-mcp` measures program growth before each iteration step, and `dc-driver` selects frontiers under `J(L)` at a run's `lambda` (decisions D4, D27, D38, and D41). On sorted-order and collapse tasks with two efficiency-prompted slots in iteration 0 (decision D40), cost-aware selection (`lambda = 2^64`) outperformed size-only selection (`lambda = 0`). In unprompted sorted-order iterations, the `n log n`-or-better rate was 0.435 against 0.000 (12 pairs, p = 0.0005, 95% interval [+0.386, +0.483]). A confound check holding `lambda = 2^64` fixed in both arms gave 0.457 with library learning against 0.063 without it (12 pairs, p = 0.0005). The learned library therefore accounts for most of the gain, rather than cost-selected sibling examples alone. Two limits apply: iteration-0 diversity came from those two prompted slots, and tasks needing structure beyond a learned sort saw little lift under Stitch.
- Phase 6 (structural abstraction) has started. An offline evaluation of E-Stitch (run as a separate process to preserve MIT and Apache-2.0 licensing) beside Stitch is complete. Higher-order abstraction caused the compression jump on dominance tasks (from 1.04x to 1.27x), rather than algebraic rewrites. Because E-Stitch has encoding, deduplication, and memory gaps, work on LLM-proposed abstractions validated by refactoring gain under `J(L)` is now in progress (decision D42).

## Phases

1. Literature and language specification.
2. Core language: the `dc` language, a typed lambda calculus with an exact step-count cost model, written in Rust.
3. Task corpus with input generators, oracles, and growth estimation.
4. Baseline loop modelled on LILO: LLM proposals and Stitch compression. The loop runs as an MCP server that Claude sessions pull proposal jobs from (decision D11).
5. Cost-aware library objective, compared with pure description length.
6. Structural abstraction: e-graph rewrites and LLM-proposed abstractions validated by refactoring gain.

## Crates

The code is a Cargo workspace under `crates/`:

| Crate | Contents |
|---|---|
| `dc-alloc` | Global counting allocator that tracks each thread's live heap bytes for per-evaluation memory limits |
| `dc-core` | Hash-consed term arena, primitive table, types, Hindley–Milner type inference, and library-abstraction expansion |
| `dc-surface` | Surface syntax (lexer, parser, desugarer, and pretty-printer) and the prelude, written in `dc` |
| `dc-eval` | CEK evaluator with exact step counting, fuel, and per-evaluation memory limits |
| `dc-stitch` | Serialisation of `dc` terms to and from the Stitch format |
| `dc-compress` | Library learning: runs Stitch on `dc` programs and decodes the abstractions it finds |
| `dc-driver` | One iteration of the loop (frontier selection under description length or `J(L)`, Stitch compression, and library update), and the cost-aware objective `J(L)` |
| `dc-mcp` | MCP server that keeps run state on disk, hands out proposal batches and naming jobs, checks submissions in parallel, measures program costs, ends iterations, and reports run statistics and diversity |
| `dc-propose` | Starts locked-down Claude Code sessions that take batches or naming jobs from a `dc-mcp` run |
| `dc-compare` | Paired statistical analysis of two-arm comparisons across seeds (decision D33), printing text and JSON reports |
| `dc-tasks` | Task format, seeded input generators, oracles, growth estimators, and the task families |
| `dc-bench` | Evaluator throughput benchmark |

## Running the loop

The project lead starts every proposer launch (decision D11). To run the loop:

1. Build the binaries with `cargo build --release -p dc-mcp -p dc-propose`.
2. Connect an MCP client to `dc-mcp --state-dir <dir>`. This is the operator's server.
3. Create a run with `dc_create_run`. Set `lambda` above 0 for cost-aware frontier selection, or 0 for description length alone.
4. Start proposer sessions:

   ```bash
   dc-propose --state-dir <dir> --run <run> --model <model id> --log-dir <dir> --sessions <n> --parallel <n>
   ```

   `dc-propose` uses the `dc-mcp` beside its own executable. To use another, give `--dc-mcp` an absolute path. Each session runs in its own temporary directory, so a relative path does not start the server.
5. When the batches are in, finish pending checks with `dc_check_pending`, then end the iteration with `dc_finish_iteration`.
6. Run `dc-propose` again for the next iteration. If the run has library functions waiting for names, its first sessions name them.

`dc_run_status`, `dc_frontiers`, `dc_library`, `dc_proposal_stats`, and `dc_diversity` report on a run. `dc-propose` writes `summary.json` to its log directory. To analyse a paired comparison of two arms, build `dc-compare` and run `dc-compare <spec.json>`.

## Building and testing

The toolchain is pinned in `rust-toolchain.toml`.

To run the format and lint checks that CI runs, and the tests that your changes can affect, run:

```bash
scripts/gate.sh
```

The gate compares your files with the commit where your branch left `origin/main`. It tests the packages with changed files and the packages that depend on them. It tests every package in these cases:

- A changed file is outside `crates/` and `docs/`.
- A changed file is under `crates/` and in no package.
- Your branch and `origin/main` have no commit in common.
- `dc-tasks` is one of the packages to test.
- No changed file is in a package.

To test every package, run:

```bash
GATE_FULL=1 scripts/gate.sh
```

When the gate tests every package, it runs the tests as parallel shards (`scripts/test-shard.sh`), as CI does. CI tests every package. CI also builds the API documentation with `cargo doc --workspace --no-deps --locked`.

To run the throughput benchmark, run:

```bash
cargo run --release -p dc-bench
```

The benchmark takes the options `--threads`, `--reps`, `--batch`, and `--warmup`.

## Documentation

The `docs/` directory holds the project documentation:

- `docs/context/`: the original project brief.
- `docs/reference/`: the `dc` language specification and the literature notes.
- `docs/decisions/`: design decisions, with the alternatives considered.
- `docs/findings/`: the results log, a dated record of every experiment.

## Licence

dreamcounter is licensed under either of these, at your option:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT licence ([LICENSE-MIT](LICENSE-MIT))
