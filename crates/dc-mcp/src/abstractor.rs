//! Pull-based LLM abstraction jobs and refactoring validation (decision D44,
//! bead `dreamcounter-3f9a1e`).
//!
//! Mirrors D23 naming jobs and D20 batch jobs, backed by
//! [`dc_driver::refactor::validate_refactoring`] (decision D42).
//!
//! When a run has [`RunConfig::llm_abstractions`](crate::state::RunConfig::llm_abstractions)
//! enabled, finishing an iteration with at least `min_tasks` solved tasks
//! queues `rounds` sequential abstraction rounds. While any round is pending
//! (`abstractions_pending > 0`), `dc_next_batch` and `dc_next_naming_job` wait.
//! An abstractor connected to `dc-mcp --abstractor <run>` pulls one job with
//! `dc_next_abstraction_job`, sees the current library and anonymised
//! cost-selected frontier programs (`task_0`, `task_1`, ...), and submits
//! candidate abstractions plus refactored programs with
//! `dc_submit_abstractions`.
//!
//! [`check_pending_abstraction`] (called by [`crate::proposer::check_pending`],
//! background checkers, and `dc_check_pending`) validates the submission
//! without holding the run's lock:
//! 1. Surface-compiles proposed abstractions in order with D35 multi-use
//!    argument binding, Hindley-Milner type inference, and expansion.
//! 2. Surface-compiles refactored programs against the existing library plus
//!    valid proposed abstractions with D35 multi-use argument binding, checks
//!    their task types, and runs each task's examples and gate (respecting
//!    `skip_gate` and `max_memory`).
//! 3. Measures verified refactored programs on their tasks' growth sweeps
//!    within the measurement budget.
//! 4. Calls [`dc_driver::refactor::validate_refactoring`] under `J(L)` at the
//!    run's `lambda`, `frontier_size`, `refuse_bucketing`, and `min_tasks`.
//! 5. Commits [`Event::Logged`] ([`LogKind::Abstraction`]) and
//!    [`Event::AbstractionChecked`] atomically: extending the library and
//!    updating refactored frontiers with measured costs on acceptance, or
//!    leaving them unchanged on rejection while advancing the round.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write as _;
use std::panic::{self, AssertUnwindSafe};
use std::time::{Duration, Instant};

use dc_compress::library_names;
use dc_core::types::{check, infer};
use dc_core::{sexpr, Arena, Expander, LibDef, LibId, Scheme, Term, TermId};
use dc_driver::objective::{self, Growth, Member};
use dc_driver::refactor::{
    validate_refactoring, ProposedAbstraction, RefactorConfig, RefactorInput, RefactorReport,
    RefactorSource, RefactoredProgram,
};
use dc_driver::{stitch_cost, TaskSpec};
use dc_surface::prelude::{Prelude, PreludeMode};
use dc_surface::TopLevel;
use dc_tasks::harness::{check_examples, check_gate, CheckFailure, HarnessConfig, RunFailure};
use dc_tasks::task::TaskFamily;
use rmcp::schemars;
use serde::{Deserialize, Serialize};

use crate::arguments::{bind_arguments, repeated_parameters};
use crate::cost::{self, measure_program, MEASURE_BUDGET, OUT_OF_TIME};
use crate::naming::{builtin_names, is_generated, MAX_ENTRY_NAME_LEN};
use crate::prompt::{library as render_library, mix, prelude, primitives, surface, GUIDE};
use crate::proposer::{new_token, Refused, Wait, MAX_NAME_LEN, MAX_PROGRAM_LEN};
use crate::state::{
    AbstractionChecked, AbstractionIssued, AbstractionSubmitted, Event, FrontierMember,
    LibraryEntry, LlmAbstractionSettings, LogKind, LogRecord, ProgramCost, RunId, RunState,
    Standing, SubmittedAbstraction, SubmittedRefactoring,
};
use crate::store::Store;
use crate::verify::{
    check_prelude, library_name, shipped_prelude, task, Verifier, VerifierCache, ENTRY,
    MAX_ERROR_LEN,
};

/// The most refactored programs one abstraction submission may hold.
pub const MAX_REFACTORED_PROGRAMS: usize = 64;

/// The largest arity allowed for a proposed abstraction.
pub const MAX_ABSTRACTION_ARITY: u32 = 16;

/// What an abstractor's [`Wait`] gives as `names_pending`, whatever the run
/// has. An accepted bundle adds unnamed entries, so the true count would tell
/// the abstractor whether its last submission was accepted, and how many of
/// its abstractions joined the library.
const BLIND_NAMES_PENDING: u64 = 0;

/// An abstraction job as the abstractor gets it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AbstractionPayload {
    /// The job's number. Pass it to `dc_submit_abstractions`.
    pub job: u64,
    /// The job's token. Pass it to `dc_submit_abstractions`.
    pub token: String,
    /// The abstraction round within the current iteration (0-based).
    pub round: u32,
    /// How long the job is held for you, in seconds.
    pub lease_seconds: u64,
    /// The library, anonymised frontier programs, rules, and language guide.
    pub prompt: String,
}

/// What `dc_next_abstraction_job` returns: a job, or why there is none now.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NextAbstractionJob {
    /// The job, if there is one.
    pub job: Option<AbstractionPayload>,
    /// Why there is no job, if there is none.
    pub wait: Option<Wait>,
}

/// What `dc_submit_abstractions` returns. Blind-arm acknowledgement only.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AbstractionReceipt {
    /// The job.
    pub job: u64,
    /// How many abstractions came in.
    pub abstractions_received: usize,
    /// How many refactored programs came in.
    pub programs_received: usize,
}

/// Surface compilation / naming / typing / expansion failure for one proposed
/// abstraction before [`dc_driver::refactor::validate_refactoring`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AbstractionCompileError {
    /// Index in the submitted `abstractions` list.
    pub index: usize,
    /// Submitted name.
    pub name: String,
    /// Stage that failed (`"name"`, `"compile"`, `"type"`, `"expand"`).
    pub stage: String,
    /// Human-readable error text.
    pub error: String,
}

/// Surface compilation / typing / oracle / gate failure for one refactored
/// program before [`dc_driver::refactor::validate_refactoring`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramCheckError {
    /// Index in the submitted `programs` list.
    pub index: usize,
    /// Submitted anonymous task label (e.g. `"task_0"`).
    pub task: String,
    /// Stage that failed (`"task"`, `"compile"`, `"type"`, `"run"`).
    pub stage: String,
    /// Human-readable error text.
    pub error: String,
}

/// Full report of validating one abstraction submission, logged under
/// [`LogKind::Abstraction`] as JSON.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AbstractionCheckReport {
    /// The abstraction job.
    pub job: u64,
    /// The round within the iteration.
    pub round: u32,
    /// Whether the bundle was accepted.
    pub accepted: bool,
    /// How many abstractions joined the library (0 when rejected).
    pub new_abstractions: usize,
    /// Surface-level errors for proposed abstractions that failed before
    /// `validate_refactoring`.
    pub abstraction_errors: Vec<AbstractionCompileError>,
    /// Surface-level errors for refactored programs that failed before
    /// `validate_refactoring`.
    pub program_errors: Vec<ProgramCheckError>,
    /// Quantitative report from `dc_driver::refactor::validate_refactoring`.
    pub refactor: Option<RefactorReport>,
    /// Why the server could not validate the submission, if it could not.
    /// The round then ends with the bundle rejected, so that a submission
    /// the server cannot check does not hold the run for good.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// What [`check_pending_abstraction`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AbstractionChecks {
    /// How many abstraction submissions it checked (0 or 1).
    pub checked: usize,
    /// The abstraction job claimed by another checker, if any.
    pub claimed_elsewhere: Option<u64>,
}

fn check_label(what: &str, value: &str) -> Result<(), Refused> {
    if value.is_empty() || value.len() > MAX_NAME_LEN {
        return Err(Refused::Request(format!(
            "the {what} must have 1 to {MAX_NAME_LEN} bytes"
        )));
    }
    Ok(())
}

/// Cuts an error string at [`MAX_ERROR_LEN`] bytes on a UTF-8 char boundary.
fn cut_error(mut s: String) -> String {
    if s.len() > MAX_ERROR_LEN {
        let mut end = MAX_ERROR_LEN;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
        s.push_str("...");
    }
    s
}

/// Selects the cost-selected baseline frontier member of `members` under
/// `lambda` (using [`objective::select`]), returning its core s-expression.
///
/// Matches `dc_driver::refactor::validate_refactoring`: if `stitch_cost` fails
/// to encode a member, it falls back to `u64::MAX` rather than dropping the
/// member. If no member parses cleanly, falls back to the first non-`Incorrect`
/// member so an eligible task can never deadlock an abstraction round.
fn select_best_member<'a>(
    members: &'a [FrontierMember],
    library_len: usize,
    prelude: &Prelude,
    lambda: f64,
) -> Option<&'a str> {
    let first_non_incorrect = members
        .iter()
        .find(|m| !matches!(m.cost, Some(ProgramCost::Incorrect { .. })))
        .map(|m| m.program.as_str());
    let first_non_incorrect = first_non_incorrect?;
    let Some(names) = u32::try_from(library_len)
        .ok()
        .and_then(|len| library_names(len, Some(prelude)).ok())
    else {
        return Some(first_non_incorrect);
    };
    let mut arena = Arena::new();
    let mut eligible_indices = Vec::with_capacity(members.len());
    let mut driver_members = Vec::with_capacity(members.len());
    for (idx, m) in members.iter().enumerate() {
        let growth = cost::growth(m.cost.as_ref());
        if growth == Growth::Incorrect {
            continue;
        }
        let dl = sexpr::parse(&mut arena, &m.program)
            .ok()
            .and_then(|term| stitch_cost(&arena, term, &names).ok())
            .unwrap_or(u64::MAX);
        eligible_indices.push(idx);
        driver_members.push(Member { dl, growth });
    }
    match objective::select(&driver_members, lambda).ok().flatten() {
        Some(sel) => Some(members[eligible_indices[sel.index]].program.as_str()),
        None => Some(first_non_incorrect),
    }
}

/// Builds the anonymised, deterministically shuffled task list and prompt for
/// an abstraction job.
fn build_abstraction_prompt(
    state: &RunState,
    verifier: &Verifier,
    settings: LlmAbstractionSettings,
    job: u64,
    token: &str,
) -> Result<(Vec<String>, String), Refused> {
    let lambda = state.config().lambda.get();
    let mut entries: Vec<(String, String, Option<String>)> = Vec::new();
    for task_name in state.tasks() {
        let Some(members) = state.frontier(task_name) else {
            continue;
        };
        let Some(selected) =
            select_best_member(members, state.library().len(), verifier.prelude(), lambda)
        else {
            continue;
        };
        let body = surface(verifier, selected);
        let family = task(task_name)
            .ok_or_else(|| Refused::State(format!("there is no task {task_name:?}")))?;
        entries.push((task_name.clone(), family.signature().to_string(), body));
    }
    if entries.is_empty() {
        return Err(Refused::State(
            "no task has a baseline frontier member for abstraction".to_owned(),
        ));
    }

    // Deterministically permute task order so anonymous task_0..task_{m-1}
    // labels do not reveal corpus ordering.
    let mut rng = mix(state
        .config()
        .seed
        .wrapping_add(state.iteration().rotate_left(17))
        .wrapping_add(job.rotate_left(33)));
    for i in (1..entries.len()).rev() {
        rng = mix(rng);
        let j = (rng as usize) % (i + 1);
        entries.swap(i, j);
    }

    let task_names: Vec<String> = entries.iter().map(|(name, _, _)| name.clone()).collect();
    let mut out = format!(
        "You are proposing reusable library abstractions in the dc language by \
         refactoring frontier programs across tasks. Look for shared structural \
         patterns (including higher-order skeletons) that reduce total description \
         length across at least {min_tasks} distinct tasks.\n\n\
         Call dc_submit_abstractions with job {job}, token \"{token}\", your list of \
         `abstractions` (at most {max_proposals}; pass an empty list if no shared \
         abstraction improves the corpus), and your list of refactored `programs` \
         keyed by anonymous task label (`task_0`, `task_1`, ...). Call it once. You \
         will get an acknowledgement; validation runs in the background.\n\n\
         Rules for each proposed abstraction:\n\
         - Give a `name` (1 to {MAX_ENTRY_NAME_LEN} bytes, dc variable name starting \
           with a lower-case letter or '_', not a keyword, not `{ENTRY}`, not fn_ \
           followed by digits, not a primitive or prelude function, not an existing \
           library function name, and distinct across your proposals) and `code`.\n\
         - Write `code` as a single top-level `let <name> p1 p2 ... = <expr>` \
           definition. Put local helpers inside with `let ... in ...`, or propose \
           helper abstractions earlier in `abstractions` so later ones can call them.\n\
         - Use every declared parameter at least once in the body.\n\
         - A 0-parameter abstraction must be a value (a lambda, literal, primitive, \
           or library reference), not a computation that redoes work at each use.\n\
         - Arguments passed to a library function are evaluated at most once per call.\n",
        min_tasks = settings.min_tasks,
        max_proposals = settings.max_proposals,
    );
    if state.config().refuse_bucketing {
        out.push_str(
            "- Bucketing abstractions (putting a value onto a list in an array slot, \
             such as `array_set a k (v :: array_get a k)`, or helpers that call one) \
             are refused.\n",
        );
    }
    if !state.config().lambda.is_zero() {
        out.push_str(
            "- Refactored programs are evaluated for both description length and \
             asymptotic time complexity: preserve or improve asymptotic cost as well \
             as reducing code size.\n",
        );
    }
    out.push_str(
        "- Each surviving abstraction must be called at least twice in total, reach \
         at least the required number of distinct refactored tasks, strictly save \
         description length over macro-inlining, and strictly improve the corpus \
         objective.\n\n\
         Rules for each refactored program:\n\
         - Give `task` (`task_0`, `task_1`, ...) and `code` (a full dc program \
           defining `solve` with the exact type shown for that task, calling one or \
           more of your proposed abstractions by name).\n\n",
    );

    let lib_section = render_library(state, verifier);
    if !lib_section.is_empty() {
        out.push_str(&lib_section);
    }

    out.push_str("## Frontier programs\n\n");
    for (idx, (_, sig, body)) in entries.iter().enumerate() {
        match body {
            Some(body) => out.push_str(&format!(
                "### task_{idx}\n\n{ENTRY} : {sig}\nlet {ENTRY} = {body}\n\n"
            )),
            None => out.push_str(&format!(
                "### task_{idx}\n\n{ENTRY} : {sig}\n(its program is too large or deeply nested \
                 to show in surface syntax)\n\n"
            )),
        }
    }

    out.push_str(GUIDE);
    out.push('\n');
    out.push_str(&primitives());
    out.push('\n');
    out.push_str(&prelude(verifier));
    Ok((task_names, out))
}

/// Hands `worker` the next abstraction job of `run` at `now_ms`, or says why
/// there is none.
pub fn next_abstraction_job(
    store: &Store,
    run: &RunId,
    worker: &str,
    now_ms: u64,
    verifiers: &VerifierCache,
) -> Result<NextAbstractionJob, Refused> {
    check_label("worker id", worker)?;
    store.commit(run, |state| {
        check_prelude(state.config(), shipped_prelude())
            .map_err(|e| Refused::State(e.to_string()))?;
        let Some(settings) = state.config().llm_abstractions else {
            return Err(Refused::Request(
                "this run does not use LLM abstraction jobs (llm_abstractions is off)".to_owned(),
            ));
        };
        if state.abstractions_pending() == 0 {
            let reply = NextAbstractionJob {
                job: None,
                wait: Some(Wait {
                    reason: "no abstraction job is pending".to_owned(),
                    retry_after_seconds: 60,
                    names_pending: BLIND_NAMES_PENDING,
                    abstractions_pending: 0,
                }),
            };
            return Ok((reply, Vec::new()));
        }
        if state.pending_abstraction_check().is_some() {
            let reply = NextAbstractionJob {
                job: None,
                wait: Some(Wait {
                    reason: "an abstraction submission has come in and is being checked".to_owned(),
                    retry_after_seconds: 1,
                    names_pending: BLIND_NAMES_PENDING,
                    abstractions_pending: state.abstractions_pending(),
                }),
            };
            return Ok((reply, Vec::new()));
        }
        if let Some((job, j)) = state
            .live_abstraction(now_ms)
            .find(|(_, j)| j.worker == worker)
        {
            let left = (j.deadline_ms - now_ms).div_ceil(1000).max(1);
            let reply = NextAbstractionJob {
                job: None,
                wait: Some(Wait {
                    reason: format!(
                        "you hold abstraction job {job}; submit it with dc_submit_abstractions \
                         before you ask for another. If you no longer have it, it is released \
                         when its lease ends, in {left} seconds"
                    ),
                    retry_after_seconds: left,
                    names_pending: BLIND_NAMES_PENDING,
                    abstractions_pending: state.abstractions_pending(),
                }),
            };
            return Ok((reply, Vec::new()));
        }
        if let Some(first) = state
            .live_abstraction(now_ms)
            .map(|(_, j)| j.deadline_ms)
            .min()
        {
            let left = (first - now_ms).div_ceil(1000).max(1);
            let reply = NextAbstractionJob {
                job: None,
                wait: Some(Wait {
                    reason: "the current abstraction round is held by another job".to_owned(),
                    retry_after_seconds: left,
                    names_pending: BLIND_NAMES_PENDING,
                    abstractions_pending: state.abstractions_pending(),
                }),
            };
            return Ok((reply, Vec::new()));
        }
        let verifier = verifiers
            .get_or_build(state.library(), state.config().max_memory)
            .map_err(|e| Refused::State(e.to_string()))?;
        let job = state.abstraction_job_count();
        let round = state.current_abstraction_round();
        let token = new_token()?;
        let (tasks, prompt) = build_abstraction_prompt(state, &verifier, settings, job, &token)?;
        let lease_ms = state.config().lease_ms;
        let event = Event::AbstractionIssued(AbstractionIssued {
            job,
            iteration: state.iteration(),
            round,
            worker: worker.to_owned(),
            token: token.clone(),
            issued_ms: now_ms,
            deadline_ms: now_ms.saturating_add(lease_ms),
            tasks,
            prompt: prompt.clone(),
        });
        let reply = NextAbstractionJob {
            job: Some(AbstractionPayload {
                job,
                token,
                round,
                lease_seconds: lease_ms / 1000,
                prompt,
            }),
            wait: None,
        };
        Ok((reply, vec![event]))
    })
}

/// Takes in proposed abstractions and refactored programs for `job` of `run`.
/// Commits immediately as [`Event::AbstractionSubmitted`]; validation runs in
/// [`check_pending_abstraction`].
#[allow(clippy::too_many_arguments)]
pub fn submit_abstractions(
    store: &Store,
    run: &RunId,
    job: u64,
    worker: &str,
    token: &str,
    abstractions: Vec<SubmittedAbstraction>,
    programs: Vec<SubmittedRefactoring>,
    model: Option<String>,
    now_ms: u64,
) -> Result<AbstractionReceipt, Refused> {
    check_label("worker id", worker)?;
    check_label("token", token)?;
    if let Some(m) = &model {
        check_label("model name", m)?;
    }
    if abstractions.len() > crate::state::MAX_PROPOSED_ABSTRACTIONS as usize {
        return Err(Refused::Request(format!(
            "a submission holds at most {} proposed abstractions",
            crate::state::MAX_PROPOSED_ABSTRACTIONS
        )));
    }
    for (i, a) in abstractions.iter().enumerate() {
        check_label(&format!("abstraction {i} name"), &a.name)?;
        if a.code.len() > MAX_PROGRAM_LEN {
            return Err(Refused::Request(format!(
                "abstraction {i} code has at most {MAX_PROGRAM_LEN} bytes"
            )));
        }
    }
    if programs.len() > MAX_REFACTORED_PROGRAMS {
        return Err(Refused::Request(format!(
            "a submission holds at most {MAX_REFACTORED_PROGRAMS} refactored programs"
        )));
    }
    for (i, p) in programs.iter().enumerate() {
        check_label(&format!("program {i} task label"), &p.task)?;
        if p.code.len() > MAX_PROGRAM_LEN {
            return Err(Refused::Request(format!(
                "program {i} code has at most {MAX_PROGRAM_LEN} bytes"
            )));
        }
    }
    let receipt = AbstractionReceipt {
        job,
        abstractions_received: abstractions.len(),
        programs_received: programs.len(),
    };
    let (standing, kept) = store.commit(run, |state| -> Result<_, Refused> {
        let standing = state
            .abstraction_standing(job, worker, token, now_ms)
            .ok_or_else(|| {
                Refused::Request(format!("abstraction job {job} was not issued in this run"))
            })?;
        if standing.evaluated() {
            if let Some(settings) = state.config().llm_abstractions {
                if abstractions.len() > settings.max_proposals as usize {
                    return Err(Refused::Request(format!(
                        "this run allows at most {} proposed abstraction(s) per submission",
                        settings.max_proposals
                    )));
                }
            }
        }
        if !state.abstraction_keeps(job, standing) {
            // Do not record into the batch `refused` file (`dc_proposal_stats`
            // tracks proposer batch refusals separately from abstraction jobs).
            return Ok(((standing, false), Vec::new()));
        }
        let event = Event::AbstractionSubmitted(AbstractionSubmitted {
            job,
            worker: worker.to_owned(),
            token: token.to_owned(),
            iteration: state.iteration(),
            received_ms: now_ms,
            model,
            abstractions,
            programs,
            standing,
        });
        Ok(((standing, true), vec![event]))
    })?;
    match (standing, kept) {
        (Standing::Foreign, true) => Err(Refused::Request(format!(
            "abstraction job {job} was not sent to worker {worker:?} with that token; the \
             submission is kept but will not be checked"
        ))),
        (Standing::Foreign, false) => Err(Refused::Request(format!(
            "abstraction job {job} was not sent to worker {worker:?} with that token; the run \
             keeps no more such submissions for this job, so this one is not kept"
        ))),
        (_, false) => Err(Refused::Request(format!(
            "abstraction job {job} already has its submission, and the run keeps no more for it, \
             so this one is not kept. Ask dc_next_abstraction_job for new work"
        ))),
        (_, true) => Ok(receipt),
    }
}

/// Checks a candidate abstraction's local surface name.
fn check_candidate_name(name: &str, taken: &BTreeSet<String>) -> Result<(), String> {
    if name.is_empty() || name.len() > MAX_ENTRY_NAME_LEN {
        return Err(format!(
            "the name must have 1 to {MAX_ENTRY_NAME_LEN} bytes"
        ));
    }
    if !dc_surface::is_variable_name(name) {
        return Err(format!(
            "{name:?} is not a variable name: it must start with a lower-case letter or '_', \
             have only letters, digits, '_' and '\\'', and not be a keyword"
        ));
    }
    if name == ENTRY {
        return Err(format!("{name:?} is the name of the entry point"));
    }
    if is_generated(name) {
        return Err(format!(
            "{name:?} has the form of a generated name (fn_ and digits)"
        ));
    }
    if builtin_names().contains(name) {
        return Err(format!("{name:?} is a primitive or prelude function"));
    }
    if taken.contains(name) {
        return Err(format!(
            "{name:?} is already taken by another library function"
        ));
    }
    Ok(())
}

/// Counts leading `Term::Lam` nodes of `term`.
fn leading_lambdas(arena: &Arena, mut term: TermId) -> u32 {
    let mut n = 0u32;
    while let Term::Lam(body) = arena.get(term) {
        n = n.saturating_add(1);
        term = body;
    }
    n
}

/// Compilation and verification environment for one abstraction submission:
/// starts from the run's existing library `L` and grows as valid proposed
/// abstractions are added.
struct CandidateEnv {
    arena: Arena,
    prelude: Prelude,
    top: TopLevel,
    defs: Vec<LibDef>,
    expander: Expander,
    schemes: Vec<Scheme>,
    repeated: Vec<Vec<bool>>,
    taken_names: BTreeSet<String>,
    /// Existing library entries followed by valid proposed abstractions
    /// (with `name: None, doc: None` on the proposed ones so `Verifier::new`
    /// can build an expansion-only verifier for growth sweeps).
    extended_entries: Vec<LibraryEntry>,
    harness: HarnessConfig,
}

impl CandidateEnv {
    fn new(library: &[LibraryEntry], max_memory: u64) -> Result<CandidateEnv, Refused> {
        let prelude = Prelude::load()
            .map_err(|e| Refused::State(format!("the prelude does not load: {e}")))?;
        let mut arena = Arena::new();
        let mut top = prelude.top_level(PreludeMode::On);
        let mut defs = Vec::with_capacity(library.len());
        let mut schemes = Vec::with_capacity(library.len());
        let mut taken_names = BTreeSet::new();
        for (index, entry) in library.iter().enumerate() {
            let bad =
                |why: String| Refused::State(format!("library entry {index} is wrong: {why}"));
            let term = sexpr::parse(&mut arena, &entry.term).map_err(|e| bad(e.to_string()))?;
            let scheme = infer(&arena, term, &prelude.with_libs(&schemes))
                .map_err(|e| bad(e.to_string()))?;
            let term = prelude.expand(&mut arena, term);
            defs.push(LibDef {
                arity: entry.arity,
                term,
            });
            schemes.push(scheme);
            let id = u32::try_from(index).map_err(|_| bad("too many entries".to_owned()))?;
            let reference = arena.lib(LibId(id));
            top.define_inline(&arena, &library_name(index), reference)
                .map_err(|e| bad(e.to_string()))?;
            if let Some(name) = &entry.name {
                top.define_inline(&arena, name, reference)
                    .map_err(|e| bad(e.to_string()))?;
                taken_names.insert(name.clone());
            }
        }
        let mut expander = Expander::new(&mut arena, &defs)
            .map_err(|e| Refused::State(format!("library does not expand: {e}")))?;
        let mut repeated = Vec::with_capacity(defs.len());
        for (index, def) in defs.iter().enumerate() {
            let id = u32::try_from(index)
                .map_err(|_| Refused::State("library has too many entries".to_owned()))?;
            let lib_ref = arena.lib(LibId(id));
            let whole = expander.expand(&mut arena, lib_ref).map_err(|e| {
                Refused::State(format!("library entry {index} does not expand: {e}"))
            })?;
            repeated.push(repeated_parameters(&arena, whole, def.arity));
        }
        Ok(CandidateEnv {
            arena,
            prelude,
            top,
            defs,
            expander,
            schemes,
            repeated,
            taken_names,
            extended_entries: library.to_vec(),
            harness: HarnessConfig {
                max_memory,
                ..HarnessConfig::default()
            },
        })
    }

    /// Compiles, D35-binds, types, prints, and expands one proposed
    /// abstraction. On error or panic, leaves `self` unchanged for later
    /// proposals.
    fn add_abstraction(
        &mut self,
        name: &str,
        code: &str,
    ) -> Result<ProposedAbstraction, (&'static str, String)> {
        let added =
            panic::catch_unwind(AssertUnwindSafe(|| self.add_abstraction_stages(name, code)));
        match added {
            Ok(res) => res,
            Err(payload) => {
                let why = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                Err((
                    "compile",
                    format!("the server failed while compiling the abstraction: {why}"),
                ))
            }
        }
    }

    fn add_abstraction_stages(
        &mut self,
        name: &str,
        code: &str,
    ) -> Result<ProposedAbstraction, (&'static str, String)> {
        check_candidate_name(name, &self.taken_names).map_err(|e| ("name", e))?;
        let parsed = dc_surface::parse_program("abstraction", code)
            .map_err(|e| ("compile", e.to_string()))?;
        if parsed.len() != 1 {
            return Err((
                "compile",
                format!(
                    "expected exactly 1 top-level definition (`let {name} ... = ...`), found {}",
                    parsed.len()
                ),
            ));
        }
        if parsed[0].name != name {
            return Err((
                "compile",
                format!(
                    "expected top-level definition named {name:?}, found {:?}",
                    parsed[0].name
                ),
            ));
        }
        let mut local_top = self.top.clone();
        local_top
            .add_source("abstraction", code)
            .map_err(|e| ("compile", e.to_string()))?;
        let mut scratch_arena = self.arena.clone();
        let raw = local_top
            .close_definition(&mut scratch_arena, name)
            .map_err(|e| ("compile", e.to_string()))?;
        // D35: bind multi-use arguments to existing and earlier proposed entries.
        let term = bind_arguments(&mut scratch_arena, raw, &self.repeated);
        // Tuple parameters in dc-surface insert `let` projections inside their
        // lambda before later parameters' lambdas, so macro arity cannot exceed
        // the number of leading `Term::Lam` nodes.
        let leading = leading_lambdas(&scratch_arena, term);
        let arity = if !parsed[0].params.is_empty() {
            u32::try_from(parsed[0].params.len())
                .unwrap_or(u32::MAX)
                .min(leading)
        } else {
            leading
        };
        if arity > MAX_ABSTRACTION_ARITY {
            return Err((
                "compile",
                format!(
                    "abstraction {name:?} has arity {arity}; maximum is {MAX_ABSTRACTION_ARITY}"
                ),
            ));
        }
        let scheme = infer(&scratch_arena, term, &self.prelude.with_libs(&self.schemes))
            .map_err(|e| ("type", e.to_string()))?;
        let printed = sexpr::print(&scratch_arena, term)
            .map_err(|e| ("compile", format!("abstraction is too large to keep: {e}")))?;
        let prelude_expanded = self.prelude.expand(&mut scratch_arena, term);
        let new_idx = self.defs.len();
        let id = u32::try_from(new_idx)
            .map(LibId)
            .map_err(|_| ("expand", "too many library entries".to_owned()))?;
        let mut new_defs = self.defs.clone();
        new_defs.push(LibDef {
            arity,
            term: prelude_expanded,
        });
        let mut new_expander =
            Expander::new(&mut scratch_arena, &new_defs).map_err(|e| ("expand", e.to_string()))?;
        let lib_ref = scratch_arena.lib(id);
        let whole = new_expander
            .expand(&mut scratch_arena, lib_ref)
            .map_err(|e| ("expand", e.to_string()))?;
        let rep = repeated_parameters(&scratch_arena, whole, arity);
        let mut new_top = self.top.clone();
        new_top
            .define_inline(&scratch_arena, name, lib_ref)
            .map_err(|e| ("name", e.to_string()))?;

        // All checks passed; commit into `self`.
        self.arena = scratch_arena;
        self.top = new_top;
        self.defs = new_defs;
        self.expander = new_expander;
        self.schemes.push(scheme);
        self.repeated.push(rep);
        self.taken_names.insert(name.to_owned());
        self.extended_entries.push(LibraryEntry {
            arity,
            term: printed.clone(),
            name: None,
            doc: None,
        });
        Ok(ProposedAbstraction {
            arity,
            term: printed,
        })
    }

    /// Compiles, D35-binds, types, and runs a candidate refactored program
    /// against `family`'s examples and gate (unless `skip_gate` is true).
    fn check_program(
        &self,
        family: &dyn TaskFamily,
        code: &str,
        skip_gate: bool,
    ) -> Result<String, (&'static str, String)> {
        let checked = panic::catch_unwind(AssertUnwindSafe(|| {
            self.check_program_stages(family, code, skip_gate)
        }));
        match checked {
            Ok(res) => res.map_err(|(stage, err)| (stage, cut_error(err))),
            Err(payload) => {
                let why = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                Err((
                    "run",
                    cut_error(format!(
                        "the server failed while checking the program: {why}"
                    )),
                ))
            }
        }
    }

    fn check_program_stages(
        &self,
        family: &dyn TaskFamily,
        code: &str,
        skip_gate: bool,
    ) -> Result<String, (&'static str, String)> {
        let mut local_top = self.top.clone();
        let names = local_top
            .add_source("program", code)
            .map_err(|e| ("compile", e.to_string()))?;
        if !names.iter().any(|n| n == ENTRY) {
            return Err((
                "compile",
                format!("the program has no definition named '{ENTRY}'"),
            ));
        }
        let mut arena = self.arena.clone();
        let raw = local_top
            .close_definition(&mut arena, ENTRY)
            .map_err(|e| ("compile", e.to_string()))?;
        // D35: bind multi-use arguments for both existing library entries and
        // valid proposed abstractions.
        let program = bind_arguments(&mut arena, raw, &self.repeated);
        let libs = self.prelude.with_libs(&self.schemes);
        check(&arena, program, &libs, &family.signature()).map_err(|e| ("type", e.to_string()))?;
        let stored = sexpr::print(&arena, program)
            .map_err(|e| ("run", format!("the program is too large to keep: {e}")))?;
        let expanded = self.prelude.expand(&mut arena, program);
        let mut expander = self.expander.clone();
        let expanded = expander
            .expand(&mut arena, expanded)
            .map_err(|e| ("run", format!("the program does not expand: {e}")))?;
        let res = check_examples(family, &arena, expanded, &self.harness).and_then(|passed| {
            if skip_gate {
                Ok(None)
            } else {
                check_gate(family, &arena, &passed, &self.harness)
            }
        });
        match res {
            Ok(_) => Ok(stored),
            Err(CheckFailure::Type(e)) => Err(("type", e.to_string())),
            Err(CheckFailure::Example { index, failure }) => Err((
                "run",
                format!("example {index}: {}", describe_failure(&failure)),
            )),
            Err(CheckFailure::Gate { index, failure }) => Err((
                "run",
                format!("large input {index}: {}", describe_failure(&failure)),
            )),
            Err(other) => Err(("run", format!("{other:?}"))),
        }
    }
}

fn describe_failure(failure: &RunFailure) -> String {
    match failure {
        RunFailure::Timeout { fuel } => format!("ran out of fuel ({fuel} steps)"),
        RunFailure::MemoryLimit { limit } => format!("hit the memory limit ({limit} bytes)"),
        RunFailure::Error { kind, steps } => {
            format!("runtime error ({kind:?} after {steps} steps)")
        }
        RunFailure::WrongOutput { .. } => "wrong output".to_owned(),
    }
}

/// Parses an anonymous label `"task_<k>"` (canonical decimal, no leading
/// zeros) and maps it through `task_map`.
fn resolve_task_label<'a>(label: &str, task_map: &'a [String]) -> Option<&'a str> {
    let rest = label.strip_prefix("task_")?;
    let idx: usize = rest.parse().ok()?;
    if rest != idx.to_string() {
        return None;
    }
    task_map.get(idx).map(String::as_str)
}

/// Snapshot read under the run's lock for validating one pending abstraction
/// submission without holding the lock.
#[derive(Clone)]
struct PendingSnapshot {
    job: u64,
    iteration: u64,
    round: u32,
    task_map: Vec<String>,
    abstractions: Vec<SubmittedAbstraction>,
    programs: Vec<SubmittedRefactoring>,
    tasks: Vec<String>,
    library: Vec<LibraryEntry>,
    frontiers: BTreeMap<String, Vec<FrontierMember>>,
    frontier_size: usize,
    refuse_bucketing: bool,
    lambda: dc_driver::Lambda,
    min_tasks: usize,
    max_memory: u64,
    skip_gate: bool,
}

fn snapshot_pending(state: &RunState, job: u64) -> Option<PendingSnapshot> {
    let pending = state.pending_abstraction()?;
    if pending.job != job {
        return None;
    }
    let issued = state.abstraction_job(job)?;
    let settings = state.config().llm_abstractions?;
    Some(PendingSnapshot {
        job,
        iteration: state.iteration(),
        round: pending.round,
        task_map: issued.tasks.clone(),
        abstractions: pending.abstractions.clone(),
        programs: pending.programs.clone(),
        tasks: state.tasks().to_vec(),
        library: state.library().to_vec(),
        frontiers: state
            .tasks()
            .iter()
            .map(|t| (t.clone(), state.frontier(t).unwrap_or_default().to_vec()))
            .collect(),
        frontier_size: state.config().frontier_size as usize,
        refuse_bucketing: state.config().refuse_bucketing,
        lambda: state.config().lambda,
        min_tasks: settings.min_tasks as usize,
        max_memory: state.config().max_memory,
        skip_gate: state.config().skip_gate,
    })
}

/// Checks any pending abstraction submission of `run` using [`MEASURE_BUDGET`].
pub fn check_pending_abstraction(
    store: &Store,
    run: &RunId,
    verifiers: &VerifierCache,
) -> Result<AbstractionChecks, Refused> {
    check_pending_abstraction_with_budget(store, run, verifiers, MEASURE_BUDGET)
}

/// The `(AbstractionChecked, Logged)` events of a validated submission.
type CheckEvents = (Event, Event);

/// What validates a pending submission from its snapshot.
type Validate<'a> = dyn Fn(&PendingSnapshot) -> Result<CheckEvents, Failure> + 'a;

/// Why a pending submission could not be validated.
#[derive(Debug)]
enum Failure {
    /// The server could not set up the check: the run's library, the
    /// prelude, or a task of the run did not load. The cause is not in the
    /// submission, so the submission stays pending and a later check tries
    /// again, as for a batch's submissions.
    Setup(Refused),
    /// `validate_refactoring` or the load of the extended library failed, in
    /// words. Trying again would fail the same way, so the round ends with
    /// the bundle rejected. `validate_refactoring` also checks the run's
    /// library and frontiers before the bundle, so the cause is not always
    /// in the bundle; the setup has loaded the same library by then.
    Bundle(String),
}

impl From<Refused> for Failure {
    fn from(e: Refused) -> Failure {
        Failure::Setup(e)
    }
}

/// The events that end `snap`'s round with its bundle rejected because the
/// server could not validate it, for the reason `why`.
fn unvalidated(snap: &PendingSnapshot, why: String) -> (Event, Event) {
    let report = AbstractionCheckReport {
        job: snap.job,
        round: snap.round,
        accepted: false,
        new_abstractions: 0,
        abstraction_errors: Vec::new(),
        program_errors: Vec::new(),
        refactor: None,
        error: Some(cut_error(why)),
    };
    let log_event = Event::Logged(LogRecord {
        kind: LogKind::Abstraction,
        iteration: snap.iteration,
        task: None,
        text: serde_json::to_string(&report)
            .expect("an abstraction check report serialises to JSON"),
    });
    let checked_event = Event::AbstractionChecked(AbstractionChecked {
        job: snap.job,
        library_len: snap.library.len() as u64,
        accepted: false,
        new_library: Vec::new(),
        updated_frontiers: BTreeMap::new(),
    });
    (checked_event, log_event)
}

/// Validates `snap` with `validate`. A [`Failure::Setup`] is an error, and
/// the submission stays pending. A [`Failure::Bundle`] or a panic gives a
/// rejection that says why, so that a bundle the server cannot validate does
/// not hold the run for good. A panic may have a cause outside the bundle;
/// the server cannot tell. It writes each such rejection to standard error.
fn validate_or_reject(
    snap: &PendingSnapshot,
    validate: &Validate<'_>,
) -> Result<CheckEvents, Refused> {
    let why = match panic::catch_unwind(AssertUnwindSafe(|| validate(snap))) {
        Ok(Ok(events)) => return Ok(events),
        Ok(Err(Failure::Setup(e))) => return Err(e),
        Ok(Err(Failure::Bundle(why))) => {
            format!("the submission could not be validated: {why}")
        }
        Err(payload) => {
            let why = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            format!("the server failed while validating the submission: {why}")
        }
    };
    // Standard error may be closed.
    let _ = writeln!(
        std::io::stderr(),
        "dc-mcp: abstraction job {} ends its round rejected: {why}",
        snap.job
    );
    Ok(unvalidated(snap, why))
}

/// Checks any pending abstraction submission of `run` with `budget` for
/// growth-sweep measurements.
pub fn check_pending_abstraction_with_budget(
    store: &Store,
    run: &RunId,
    _verifiers: &VerifierCache,
    budget: Duration,
) -> Result<AbstractionChecks, Refused> {
    check_pending_abstraction_with(store, run, &|snap| validate_snapshot(snap, budget))
}

/// Checks any pending abstraction submission of `run`, validating it with
/// `validate`.
fn check_pending_abstraction_with(
    store: &Store,
    run: &RunId,
    validate: &Validate<'_>,
) -> Result<AbstractionChecks, Refused> {
    store
        .read(run, |state| {
            check_prelude(state.config(), shipped_prelude())
        })?
        .map_err(|e| Refused::State(e.to_string()))?;
    let left = store.abstraction_check_claims(run)?;
    let (waiting, stale) = store.read(run, |state| {
        let waiting = state.pending_abstraction_check();
        let stale: Vec<u64> = left
            .iter()
            .copied()
            .filter(|&j| waiting != Some(j))
            .collect();
        (waiting, stale)
    })?;
    store.remove_settled_abstraction_claims(run, &stale)?;
    let Some(job) = waiting else {
        return Ok(AbstractionChecks::default());
    };
    let Some(claim) = store.try_claim_abstraction_check(run, job)? else {
        return Ok(AbstractionChecks {
            checked: 0,
            claimed_elsewhere: Some(job),
        });
    };
    let (snap, journal) = store.read_journal(run, |state| {
        check_prelude(state.config(), shipped_prelude()).map(|()| snapshot_pending(state, job))
    })?;
    let snap = match snap {
        Ok(snap) => snap,
        Err(changed) => {
            claim.release();
            return Err(Refused::State(changed.to_string()));
        }
    };
    let Some(snap) = snap else {
        claim.release();
        return Ok(AbstractionChecks::default());
    };

    // Run full validation without holding the run's lock, releasing freed
    // heap memory afterwards (mirroring batch checks).
    let validated = crate::blocking::releasing(|| validate_or_reject(&snap, validate));
    let (checked_event, log_event) = match validated {
        Ok(events) => events,
        Err(e) => {
            claim.release();
            return Err(e);
        }
    };

    let wrote: Option<bool> = store.commit_to(run, journal, |state| -> Result<_, Refused> {
        let still = state.pending_abstraction_check() == Some(snap.job)
            && state.library().len() == snap.library.len()
            && state.iteration() == snap.iteration;
        Ok(if still {
            (true, vec![log_event.clone(), checked_event.clone()])
        } else {
            (false, Vec::new())
        })
    })?;
    claim.release();
    Ok(AbstractionChecks {
        checked: usize::from(wrote == Some(true)),
        claimed_elsewhere: None,
    })
}

/// Priority of a stored [`ProgramCost`] when reusing costs across identical
/// full expansions (matching `dc_driver::refactor::merge_identical_expansion_growth`).
fn reusable_cost_priority(cost: &ProgramCost) -> Option<u8> {
    match cost {
        ProgramCost::Incorrect { .. } => Some(3),
        ProgramCost::Measured { .. } => match cost::growth(Some(cost)) {
            Growth::Fitted(_) | Growth::GateFast | Growth::TimedOut => Some(2),
            _ => Some(1),
        },
        ProgramCost::Refused { .. } | ProgramCost::NotMeasured { .. } => None,
    }
}

/// The time one submission's growth sweeps may take in all. It counts only
/// the time inside [`SweepBudget::spend`]: the examples and gates of the
/// submission's programs run between the sweeps, and must not use up the
/// budget of the programs after them.
struct SweepBudget {
    left: Duration,
}

impl SweepBudget {
    fn new(budget: Duration) -> SweepBudget {
        SweepBudget { left: budget }
    }

    /// Runs `work`, which gets a test of whether the budget has run out,
    /// and takes the time `work` took off the budget.
    fn spend<T>(&mut self, work: impl FnOnce(&mut dyn FnMut() -> bool) -> T) -> T {
        let started = Instant::now();
        let deadline = started + self.left;
        let done = work(&mut || Instant::now() >= deadline);
        self.left = self.left.saturating_sub(started.elapsed());
        done
    }
}

/// Validates one pending abstraction submission snapshot and produces the
/// atomic `(Event::AbstractionChecked, Event::Logged)` pair.
fn validate_snapshot(snap: &PendingSnapshot, budget: Duration) -> Result<CheckEvents, Failure> {
    let mut env = CandidateEnv::new(&snap.library, snap.max_memory)?;

    // 1. Compile, D35-bind, type, and expand each proposed abstraction.
    let mut valid_proposals: Vec<ProposedAbstraction> = Vec::new();
    let mut abstraction_errors: Vec<AbstractionCompileError> = Vec::new();
    for (index, sub) in snap.abstractions.iter().enumerate() {
        match env.add_abstraction(&sub.name, &sub.code) {
            Ok(prop) => valid_proposals.push(prop),
            Err((stage, error)) => abstraction_errors.push(AbstractionCompileError {
                index,
                name: sub.name.clone(),
                stage: stage.to_owned(),
                error: cut_error(error),
            }),
        }
    }

    // 2. Build expansion verifier for growth sweeps over L ∪ valid_proposals,
    //    and index baseline frontier costs by full expansion in a shared arena
    //    so identical-expansion refactorings reuse existing measured/incorrect
    //    costs instead of re-measuring or downgrading on budget expiry.
    let extended_verifier = if !valid_proposals.is_empty() {
        Some(
            Verifier::new(&env.extended_entries, snap.max_memory)
                .map_err(|e| Failure::Bundle(format!("extended library failed to load: {e}")))?,
        )
    } else {
        None
    };

    let mut expand_arena = env.arena.clone();
    let mut expand_ext = env.expander.clone();
    let mut baseline_by_expansion: HashMap<(String, TermId), ProgramCost> = HashMap::new();
    for (task_name, members) in &snap.frontiers {
        for m in members {
            let Some(cost) = &m.cost else {
                continue;
            };
            let Some(prio) = reusable_cost_priority(cost) else {
                continue;
            };
            let Ok(term) = sexpr::parse(&mut expand_arena, &m.program) else {
                continue;
            };
            let term = env.prelude.expand(&mut expand_arena, term);
            let Ok(expanded) = expand_ext.expand(&mut expand_arena, term) else {
                continue;
            };
            let key = (task_name.clone(), expanded);
            let replace = baseline_by_expansion
                .get(&key)
                .and_then(reusable_cost_priority)
                .is_none_or(|old| prio > old);
            if replace {
                baseline_by_expansion.insert(key, cost.clone());
            }
        }
    }

    // 3. Compile, D35-bind, verify examples/gate, and measure growth sweeps
    //    (reusing known baseline costs for identical expansions) for each
    //    refactored program.
    let mut sweeps = SweepBudget::new(budget);
    let mut refactored: Vec<RefactoredProgram> = Vec::new();
    let mut verified_costs: Vec<ProgramCost> = Vec::new();
    let mut program_errors: Vec<ProgramCheckError> = Vec::new();
    for (index, sub) in snap.programs.iter().enumerate() {
        let Some(real_task) = resolve_task_label(&sub.task, &snap.task_map) else {
            program_errors.push(ProgramCheckError {
                index,
                task: sub.task.clone(),
                stage: "task".to_owned(),
                error: format!(
                    "{:?} is not a task label of this job (expected task_0..task_{})",
                    sub.task,
                    snap.task_map.len().saturating_sub(1)
                ),
            });
            continue;
        };
        let family = task(real_task)
            .ok_or_else(|| Refused::State(format!("there is no task {real_task:?}")))?;
        match env.check_program(&*family, &sub.code, snap.skip_gate) {
            Ok(stored) => {
                let reused = sexpr::parse(&mut expand_arena, &stored)
                    .ok()
                    .and_then(|t| {
                        let t = env.prelude.expand(&mut expand_arena, t);
                        expand_ext.expand(&mut expand_arena, t).ok()
                    })
                    .and_then(|expanded| {
                        baseline_by_expansion.get(&(real_task.to_owned(), expanded))
                    });
                let prog_cost = match reused {
                    Some(known) if reusable_cost_priority(known).is_some_and(|p| p >= 2) => {
                        // Identical full expansion to a Fitted, TimedOut, or
                        // Incorrect baseline member: by D1 it takes identical
                        // steps, so reuse it directly without re-measuring.
                        known.clone()
                    }
                    fallback => {
                        let measured = match &extended_verifier {
                            Some(v) => sweeps.spend(|out_of_time| {
                                measure_program(v, real_task, &stored, out_of_time, OUT_OF_TIME)
                            }),
                            None => ProgramCost::NotMeasured {
                                reason: "no valid proposed abstractions to measure against"
                                    .to_owned(),
                            },
                        };
                        match (&measured, fallback) {
                            (
                                ProgramCost::NotMeasured { .. } | ProgramCost::Refused { .. },
                                Some(known),
                            ) => known.clone(),
                            _ => measured,
                        }
                    }
                };
                let growth = cost::growth(Some(&prog_cost));
                refactored.push(RefactoredProgram {
                    task: real_task.to_owned(),
                    program: stored,
                    growth,
                });
                verified_costs.push(prog_cost);
            }
            Err((stage, error)) => program_errors.push(ProgramCheckError {
                index,
                task: sub.task.clone(),
                stage: stage.to_owned(),
                error,
            }),
        }
    }

    // 4. Validate refactoring gain under J(L) in dc-driver.
    let mut task_specs = Vec::with_capacity(snap.tasks.len());
    for name in &snap.tasks {
        let family =
            task(name).ok_or_else(|| Refused::State(format!("there is no task {name:?}")))?;
        task_specs.push(TaskSpec {
            name: name.clone(),
            signature: family.signature(),
        });
    }
    let driver_lib: Vec<dc_driver::LibraryEntry> = snap
        .library
        .iter()
        .map(|e| dc_driver::LibraryEntry {
            arity: e.arity,
            term: e.term.clone(),
        })
        .collect();
    let baseline_frontiers: BTreeMap<String, Vec<String>> = snap
        .tasks
        .iter()
        .map(|t| {
            let texts = snap
                .frontiers
                .get(t)
                .map(|ms| ms.iter().map(|m| m.program.clone()).collect())
                .unwrap_or_default();
            (t.clone(), texts)
        })
        .collect();
    let baseline_growth: BTreeMap<String, Vec<Growth>> = snap
        .tasks
        .iter()
        .map(|t| {
            let gs = snap
                .frontiers
                .get(t)
                .map(|ms| ms.iter().map(|m| cost::growth(m.cost.as_ref())).collect())
                .unwrap_or_default();
            (t.clone(), gs)
        })
        .collect();
    let prelude =
        Prelude::load().map_err(|e| Refused::State(format!("the prelude does not load: {e}")))?;
    let input = RefactorInput {
        tasks: &task_specs,
        library: &driver_lib,
        frontiers: &baseline_frontiers,
        prelude: Some(&prelude),
        frontier_growth: Some(&baseline_growth),
        proposals: &valid_proposals,
        refactored: &refactored,
    };
    let cfg = RefactorConfig {
        frontier_size: snap.frontier_size,
        refuse_bucketing: snap.refuse_bucketing,
        lambda: snap.lambda,
        min_tasks: snap.min_tasks,
    };
    let outcome = validate_refactoring(input, &cfg)
        .map_err(|e| Failure::Bundle(format!("refactoring validation failed: {e}")))?;

    // 5. Build atomic commit events.
    let accepted = outcome.report.accepted;
    let (new_library, updated_frontiers) = if accepted {
        let new_library: Vec<LibraryEntry> = outcome
            .new_library
            .iter()
            .map(|e| LibraryEntry {
                arity: e.arity,
                term: e.term.clone(),
                name: None,
                doc: None,
            })
            .collect();
        let mut updated_frontiers = BTreeMap::new();
        for t in &snap.tasks {
            let texts = outcome
                .frontiers
                .get(t)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let sources = outcome
                .sources
                .get(t)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let members: Vec<FrontierMember> = texts
                .iter()
                .zip(sources)
                .map(|(program, source)| {
                    let cost = match source {
                        RefactorSource::ExistingMember { task, index } => snap
                            .frontiers
                            .get(task)
                            .and_then(|ms| ms.get(*index))
                            .and_then(|m| m.cost.clone()),
                        RefactorSource::Refactored { index } => verified_costs.get(*index).cloned(),
                    };
                    FrontierMember {
                        program: program.clone(),
                        cost,
                    }
                })
                .collect();
            let changed = snap.frontiers.get(t).is_none_or(|old| *old != members);
            if changed {
                updated_frontiers.insert(t.clone(), members);
            }
        }
        (new_library, updated_frontiers)
    } else {
        (Vec::new(), BTreeMap::new())
    };

    let report = AbstractionCheckReport {
        job: snap.job,
        round: snap.round,
        accepted,
        new_abstractions: new_library.len(),
        abstraction_errors,
        program_errors,
        refactor: Some(outcome.report),
        error: None,
    };
    let log_event = Event::Logged(LogRecord {
        kind: LogKind::Abstraction,
        iteration: snap.iteration,
        task: None,
        text: serde_json::to_string(&report)
            .expect("an abstraction check report serialises to JSON"),
    });
    let checked_event = Event::AbstractionChecked(AbstractionChecked {
        job: snap.job,
        library_len: snap.library.len() as u64,
        accepted,
        new_library,
        updated_frontiers,
    });
    Ok((checked_event, log_event))
}

#[cfg(test)]
#[path = "abstractor_tests.rs"]
mod tests;
