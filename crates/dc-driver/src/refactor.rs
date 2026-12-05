//! Validation of proposed abstractions by corpus refactoring gain under `J(L)`
//! (decision D42, bead `dreamcounter-5648f7`).
//!
//! [`validate_refactoring`] takes a run's tasks, existing library `L`,
//! frontiers `F` with measured cost growth, and a candidate bundle of proposed
//! abstractions plus pre-verified refactored programs. It accepts the bundle
//! only when every surviving abstraction passes well-formedness, typing, D34,
//! D36, per-abstraction task-reachability (`min_tasks`), and exact marginal
//! macro-inlining gain checks, total inline gain is strictly positive, and
//! `J(L') < J(L)` by exact gap comparison at [`RefactorConfig::lambda`].

use std::collections::{BTreeMap, HashMap, HashSet};

use dc_compress::expand_prelude;
use dc_core::sexpr::MAX_PRINT_NODES;
use dc_core::term::children;
use dc_core::{sexpr, Arena, Expander, LibDef, LibId, Scheme, Term, TermId};
use dc_surface::prelude::Prelude;
use serde::{Deserialize, Serialize};

use crate::bucketing;
use crate::objective::{self, member_costs, Member};
use crate::{
    check_in, infer_in, inline_new_libs, is_value, names, print, replace_nodes, stitch_cost,
    DriverError, Growth, Lambda, Library, LibraryEntry, TaskSpec,
};

/// A candidate abstraction proposed to extend the library.
///
/// In `term`, `lib_i` for `i < library.len()` refers to the existing library,
/// and `lib_{library.len() + j}` refers to earlier proposed abstraction `j`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProposedAbstraction {
    /// The number of parameters (leading lambdas filled in by macro expansion).
    pub arity: u32,
    /// The closed core term `λ^arity. body`, as an s-expression.
    pub term: String,
}

/// A verified refactored program for one task, using the existing library,
/// the prelude, and one or more proposed abstractions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefactoredProgram {
    /// The task this program solves.
    pub task: String,
    /// The closed core term as an s-expression.
    pub program: String,
    /// Its measured cost growth from the task's growth sweep.
    pub growth: Growth,
}

/// Settings for [`validate_refactoring`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefactorConfig {
    /// Maximum number of programs kept in each task's frontier. Must be positive.
    pub frontier_size: usize,
    /// Whether bucketing abstractions are refused (decision D36).
    pub refuse_bucketing: bool,
    /// Cost weight λ of `J(L)` (decisions D4, D27, D38).
    pub lambda: Lambda,
    /// Minimum number of distinct refactored tasks that must reach each
    /// surviving abstraction (directly or transitively).
    pub min_tasks: usize,
}

/// Input to [`validate_refactoring`].
#[derive(Clone, Copy, Debug)]
pub struct RefactorInput<'a> {
    /// The run's tasks, in the run's order.
    pub tasks: &'a [TaskSpec],
    /// The existing library. Entry `i` is `lib_i`.
    pub library: &'a [LibraryEntry],
    /// The current frontier of each task, best first.
    pub frontiers: &'a BTreeMap<String, Vec<String>>,
    /// The prelude that programs were compiled against, or `None`.
    pub prelude: Option<&'a Prelude>,
    /// Measured cost growth of each existing frontier member, in frontier order.
    pub frontier_growth: Option<&'a BTreeMap<String, Vec<Growth>>>,
    /// Candidate abstractions proposed to extend `library`.
    pub proposals: &'a [ProposedAbstraction],
    /// Pre-verified refactored programs calling the proposed abstractions.
    pub refactored: &'a [RefactoredProgram],
}

/// Where a member of a task's new frontier came from.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RefactorSource {
    /// Member `index` of the task's frontier before refactoring.
    ExistingMember {
        /// The task name.
        task: String,
        /// Its index in the input frontier.
        index: usize,
    },
    /// Refactored program `index` of [`RefactorInput::refactored`].
    Refactored {
        /// Its index in `RefactorInput::refactored`.
        index: usize,
    },
}

/// What happened to one proposed abstraction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum AbstractionFate {
    /// Survived pruning and joined the library at `new_index` (relative to the
    /// appended entries).
    Accepted {
        /// Index among the appended entries.
        new_index: usize,
        /// Stitch cost (`DL`) of the abstraction.
        dl: u64,
        /// Marginal DL saved by keeping this abstraction rather than
        /// macro-inlining it into later surviving abstractions and active
        /// refactored programs.
        marginal_inline_gain: i64,
        /// Number of distinct refactored tasks that reach this abstraction
        /// directly or transitively.
        tasks_reached: usize,
    },
    /// Failed syntax, printability, closedness, arity, reference, expansion,
    /// or encoding checks.
    Invalid {
        /// Why it was rejected.
        reason: String,
    },
    /// Nullary abstraction whose body is not a value (decision D34).
    NonValueNullary,
    /// Bucketing abstraction refused by `refuse_bucketing` (decision D36).
    Bucketing,
    /// Failed Hindley-Milner type inference.
    Untyped {
        /// The type error.
        error: String,
    },
    /// Not referenced directly or transitively by any active refactored program.
    Unused,
    /// Pruned because macro-inlining it did not strictly increase total DL.
    PrunedNoGain {
        /// The non-positive marginal inline gain.
        marginal_inline_gain: i64,
    },
    /// Pruned because it was referenced at only one call site across the
    /// remaining abstractions and refactored programs (parameter duplication
    /// at a single site is a local `let` binding, not a reusable abstraction).
    SingleUse,
    /// Pruned from a mixed bundle because fewer than `min_tasks` distinct
    /// refactored tasks reached it while other abstractions met `min_tasks`.
    TooFewTasks {
        /// Distinct refactored tasks that reached this abstraction.
        tasks_reached: usize,
        /// Minimum required by [`RefactorConfig::min_tasks`].
        required: usize,
    },
    /// Survived pruning, but the whole bundle failed a final acceptance gate.
    BundleRejected {
        /// Stitch cost (`DL`) of the abstraction.
        dl: u64,
        /// Marginal inline gain it achieved before bundle rejection.
        marginal_inline_gain: i64,
        /// Distinct refactored tasks that reached it.
        tasks_reached: usize,
    },
}

/// What happened to one proposed refactored program.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum RefactoredFate {
    /// Accepted into its task's frontier as the selected member.
    Accepted {
        /// Baseline selected member's DL.
        dl_before: u64,
        /// Refactored program's DL under the new library.
        dl_after: u64,
        /// Baseline selected member's `C(p)`.
        cost_before: u32,
        /// Refactored program's `C(p)` in the post-truncation frontier.
        cost_after: u32,
    },
    /// Unknown task, bad syntax, too large, open, bad lib ref, failed expand/encode.
    Invalid {
        /// Why it was rejected.
        reason: String,
    },
    /// Its task had no correct baseline solution in the frontier.
    NoBaselineSolution,
    /// Marked `Growth::Incorrect` by the caller.
    Incorrect,
    /// Failed to type against its task's signature.
    Untyped {
        /// The type error.
        error: String,
    },
    /// Referenced no valid proposed abstraction.
    UnusedAbstraction,
    /// Did not strictly improve its task's objective term as the selected
    /// member of the post-truncation frontier.
    NoImprovement {
        /// Baseline selected member's DL.
        dl_before: u64,
        /// Refactored program's DL.
        dl_after: u64,
        /// Baseline selected member's `C(p)`.
        cost_before: u32,
        /// Refactored program's `C(p)`.
        cost_after: u32,
    },
    /// Valid and improved the frontier, but another refactored program for the
    /// same task won under `J(L)`.
    Superseded,
    /// After pruning abstractions, it no longer referenced any surviving
    /// abstraction.
    NoSurvivingAbstraction,
    /// After pruning abstractions, inlining them caused it to fail checks or
    /// no longer improve the baseline frontier.
    DroppedAfterPrune {
        /// Why it was dropped.
        reason: String,
    },
    /// Survived pruning, but the whole bundle failed a final acceptance gate.
    BundleRejected {
        /// Baseline selected member's DL.
        dl_before: u64,
        /// Refactored program's DL.
        dl_after: u64,
        /// Baseline selected member's `C(p)`.
        cost_before: u32,
        /// Refactored program's `C(p)`.
        cost_after: u32,
    },
}

/// Why the bundle was rejected overall.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum BundleRejection {
    /// No proposed abstractions survived validation and marginal-gain pruning.
    NoSurvivingAbstractions,
    /// No surviving abstraction reached at least `min_tasks` distinct tasks.
    TooFewTasks {
        /// Largest distinct task count reached by any surviving abstraction.
        refactored: usize,
        /// Minimum tasks required by [`RefactorConfig::min_tasks`].
        required: usize,
    },
    /// Joint macro-inlining of all surviving abstractions did not show strictly
    /// positive net DL reduction.
    NoInlineGain {
        /// The non-positive total inline gain.
        total_inline_gain: i64,
    },
    /// `J(L')` did not strictly improve on `J(L)` at `lambda`.
    NoObjectiveGain,
}

/// Full quantitative report of one refactoring validation pass, suitable for
/// the run's log.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefactorReport {
    /// The cost weight `λ` used for validation.
    pub lambda: Lambda,
    /// Whether the bundle was accepted.
    pub accepted: bool,
    /// Why the bundle was rejected, if `accepted` is false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected: Option<BundleRejection>,
    /// `DL(L)` before refactoring.
    pub library_dl_before: u64,
    /// `DL(L')` after refactoring (equals `library_dl_before` when rejected).
    pub library_dl_after: u64,
    /// `Σ_t DL(selected_t | L)` before refactoring.
    pub corpus_dl_before: u64,
    /// `Σ_t DL(selected_t | L')` after refactoring (equals `corpus_dl_before` when rejected).
    pub corpus_dl_after: u64,
    /// `Σ_t C(selected_t)` before refactoring.
    pub cost_before: u64,
    /// `Σ_t C(selected_t)` after refactoring (equals `cost_before` when rejected).
    pub cost_after: u64,
    /// Total DL saved by keeping the surviving abstractions instead of
    /// macro-inlining all of them into the active refactored programs.
    /// `None` if no abstractions survived pruning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_inline_gain: Option<i64>,
    /// Number of distinct tasks refactored by the surviving bundle (0 when rejected).
    pub tasks_refactored: usize,
    /// Fate of each proposed abstraction, in input order.
    pub abstractions: Vec<AbstractionFate>,
    /// Fate of each proposed refactored program, in input order.
    pub programs: Vec<RefactoredFate>,
}

/// Result of [`validate_refactoring`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefactorOutcome {
    /// Surviving abstractions appended to the library (empty if rejected).
    pub new_library: Vec<LibraryEntry>,
    /// Original indices in [`RefactorInput::proposals`] for each entry in
    /// `new_library` (empty if rejected).
    pub accepted_proposals: Vec<usize>,
    /// Updated frontiers (unchanged if rejected), ranked best-first under
    /// `J(L')` at `lambda`.
    pub frontiers: BTreeMap<String, Vec<String>>,
    /// Origin of each member in `frontiers`.
    pub sources: BTreeMap<String, Vec<RefactorSource>>,
    /// Quantitative report of the validation pass.
    pub report: RefactorReport,
}

/// One checked baseline member of a task's frontier.
#[derive(Clone, Debug)]
struct BaselineMember {
    index: usize,
    text: String,
    program: TermId,
    expanded: TermId,
    dl: u64,
    growth: Growth,
}

/// Checked baseline state of one task.
#[derive(Clone, Debug)]
struct TaskBaseline {
    members: Vec<BaselineMember>,
    selected: Option<objective::Selection>,
}

/// One currently surviving proposed abstraction.
#[derive(Clone, Debug)]
struct ActiveLib {
    orig_idx: usize,
    def: LibDef,
    dl: u64,
}

/// One currently surviving refactored program (at most one per task).
#[derive(Clone, Debug)]
struct ActiveProg {
    orig_idx: usize,
    task_idx: usize,
    term: TermId,
    expanded: TermId,
    dl: u64,
    growth: Growth,
    dl_before: u64,
    cost_before: u32,
    cost_after: u32,
}

/// A member in a candidate new frontier before ranking and truncation.
struct FrontierCandidate {
    source: RefactorSource,
    program: TermId,
    expanded: TermId,
    dl: u64,
    growth: Growth,
}

/// Saturating conversion from `i128` to `i64` for JSON report fields.
fn clamp_i64(v: i128) -> i64 {
    i64::try_from(v).unwrap_or(if v < 0 { i64::MIN } else { i64::MAX })
}

/// Saturating conversion from `u128` to `u64` for JSON report fields.
fn clamp_u64(v: u128) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

/// Exact signed difference `a - b` clamped to `i128`, without overflow.
fn diff_u128(a: u128, b: u128) -> i128 {
    if a >= b {
        i128::try_from(a - b).unwrap_or(i128::MAX)
    } else {
        let mag = b - a;
        i128::try_from(mag).map_or(i128::MIN, |m| -m)
    }
}

/// Exact Stitch description length of `root` computed directly over the
/// hash-consed [`Arena`] DAG in `O(|DAG|)` time without allocating an `Expr`
/// tree or hitting `MAX_ENCODE_NODES`. Matches [`stitch_cost`] on every
/// encodable term (see `dc_stitch::to_expr` and `expr_cost`).
fn stitch_cost_dag(arena: &Arena, root: TermId, memo: &mut HashMap<TermId, u128>) -> u128 {
    let mut stack = vec![(root, false)];
    while let Some((id, ready)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        let term = arena.get(id);
        if !ready {
            stack.push((id, true));
            for c in children(&term) {
                if !memo.contains_key(&c) {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let m = |c: TermId| memo[&c];
        let cost = match term {
            Term::Var(_)
            | Term::Int(_)
            | Term::Bool(_)
            | Term::Unit
            | Term::Prim(_)
            | Term::Lib(_) => 100,
            Term::Lam(b) => 1u128.saturating_add(m(b)),
            Term::App(f, a) => 1u128.saturating_add(m(f)).saturating_add(m(a)),
            // (let_ x (lam_0 b)) = App(App(Sym(let_), x), TaggedLam(0, b))
            Term::Let(x, b) => 103u128.saturating_add(m(x)).saturating_add(m(b)),
            // (if_ c t e) = App(App(App(Sym(if_), c), t), e)
            Term::If(c, t, e) => 103u128
                .saturating_add(m(c))
                .saturating_add(m(t))
                .saturating_add(m(e)),
            // (and_ a b) / (or_ a b) = App(App(Sym, a), b)
            Term::And(a, b) | Term::Or(a, b) => 102u128.saturating_add(m(a)).saturating_add(m(b)),
        };
        memo.insert(id, cost);
    }
    memo[&root]
}

/// Sum of exact DAG Stitch costs over `terms`.
fn total_dag_dl(arena: &Arena, terms: &[TermId]) -> u128 {
    let mut memo = HashMap::new();
    let mut total = 0u128;
    for &t in terms {
        total = total.saturating_add(stitch_cost_dag(arena, t, &mut memo));
    }
    total
}

/// Counts leading `Term::Lam` wrappers up to `limit`.
fn leading_lambdas(arena: &Arena, mut id: TermId, limit: u32) -> u32 {
    let mut n = 0;
    while n < limit {
        match arena.get(id) {
            Term::Lam(body) => {
                n += 1;
                id = body;
            }
            _ => break,
        }
    }
    n
}

/// Checks that every parameter `0..arity` occurs at least once in `term` after
/// stripping `arity` leading `Term::Lam` wrappers (matching
/// `dc_stitch::DecodeError::UnusedParameter`). Returns the smallest unused
/// parameter index, or `None` if all parameters occur.
fn unused_parameter(arena: &Arena, mut term: TermId, arity: u32) -> Option<u32> {
    if arity == 0 {
        return None;
    }
    for _ in 0..arity {
        match arena.get(term) {
            Term::Lam(body) => term = body,
            _ => return Some(0),
        }
    }
    let mut used = vec![false; arity as usize];
    let mut seen: HashSet<(TermId, u32)> = HashSet::new();
    let mut stack: Vec<(TermId, u32)> = vec![(term, 0)];
    while let Some((id, depth)) = stack.pop() {
        if !seen.insert((id, depth)) {
            continue;
        }
        match arena.get(id) {
            Term::Var(v) => {
                if v >= depth && v - depth < arity {
                    let param = arity - 1 - (v - depth);
                    used[param as usize] = true;
                }
            }
            Term::Lam(b) => stack.push((b, depth + 1)),
            Term::Let(x, b) => {
                stack.push((x, depth));
                stack.push((b, depth + 1));
            }
            other => {
                for c in children(&other) {
                    stack.push((c, depth));
                }
            }
        }
    }
    used.iter()
        .position(|&u| !u)
        .map(|i| u32::try_from(i).expect("arity fits u32"))
}

/// Preserves stronger growth information when a refactored candidate has the
/// exact same full expansion as an existing frontier member (by D1 / spec §7
/// invariant 2, identical expansions take identical steps on every input).
fn merge_identical_expansion_growth(existing: Growth, candidate: Growth) -> Growth {
    match (existing, candidate) {
        (Growth::Incorrect, _) => Growth::Incorrect,
        (
            Growth::Fitted(_) | Growth::GateFast | Growth::TimedOut,
            Growth::NotMeasured | Growth::Refused(_),
        ) => existing,
        _ => candidate,
    }
}

/// Counts total AST occurrences (saturating at `u64::MAX`) of `target` in
/// `root`, using DAG memoisation so identical subterms that are hash-consed in
/// `arena` still count each syntactic occurrence in the written tree.
fn ast_lib_occurrences(arena: &Arena, root: TermId, target: LibId) -> u64 {
    let mut memo: HashMap<TermId, u64> = HashMap::new();
    let mut stack = vec![(root, false)];
    while let Some((id, ready)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        let term = arena.get(id);
        if !ready {
            stack.push((id, true));
            for c in children(&term) {
                if !memo.contains_key(&c) {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let count = match term {
            Term::Lib(l) if l == target => 1,
            other => children(&other)
                .into_iter()
                .fold(0u64, |acc, c| acc.saturating_add(memo[&c])),
        };
        memo.insert(id, count);
    }
    memo[&root]
}

/// Total syntactic call-site occurrences of `LibId(old_len + idx)` across all
/// later surviving abstractions and all active refactored programs.
fn total_call_sites(
    arena: &Arena,
    old_len: usize,
    idx: usize,
    active_libs: &[ActiveLib],
    active_progs: &[ActiveProg],
) -> u64 {
    let target = LibId(u32::try_from(old_len + idx).expect("library id fits u32"));
    let mut total = 0u64;
    for lib in &active_libs[idx + 1..] {
        total = total.saturating_add(ast_lib_occurrences(arena, lib.def.term, target));
    }
    for prog in active_progs {
        total = total.saturating_add(ast_lib_occurrences(arena, prog.term, target));
    }
    total
}

/// All non-prelude `LibId` references in `root`, sorted and deduplicated.
fn non_prelude_libs(arena: &Arena, prelude: Option<&Prelude>, root: TermId) -> Vec<(TermId, u32)> {
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    let mut out = Vec::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let term = arena.get(id);
        if let Term::Lib(l) = term {
            if prelude.is_some_and(|p| p.name(l).is_some()) {
                continue;
            }
            out.push((id, l.0));
        }
        stack.extend(children(&term));
    }
    out.sort_by_key(|&(_, l)| l);
    out
}

/// Whether `root` references any learned library id `>= old_len`.
fn uses_new_lib(arena: &Arena, prelude: Option<&Prelude>, old_len: usize, root: TermId) -> bool {
    non_prelude_libs(arena, prelude, root)
        .iter()
        .any(|&(_, l)| (l as usize) >= old_len)
}

/// Sorts `pool` best first under `J(L)` at `lambda`, placing `Growth::Incorrect`
/// members last at every `lambda` (including `lambda = 0`, where correct members
/// are sorted stably by `dl`).
fn order_candidates(pool: &mut Vec<FrontierCandidate>, lambda: Lambda) {
    let members: Vec<Member> = pool
        .iter()
        .map(|p| Member {
            dl: p.dl,
            growth: p.growth,
        })
        .collect();
    let ranked = objective::rank(&members, lambda.get()).expect("Lambda is valid");
    let mut taken: Vec<Option<FrontierCandidate>> = pool.drain(..).map(Some).collect();
    pool.extend(
        ranked
            .into_iter()
            .map(|i| taken[i].take().expect("rank gives each position once")),
    );
}

/// Folds [`merge_identical_expansion_growth`] across every member in `members`
/// whose full expansion equals `expanded`.
fn merged_expansion_growth(
    members: impl IntoIterator<Item = (TermId, Growth)>,
    expanded: TermId,
    candidate: Growth,
) -> Growth {
    members
        .into_iter()
        .filter(|&(exp, _)| exp == expanded)
        .fold(candidate, |acc, (_, existing)| {
            merge_identical_expansion_growth(existing, acc)
        })
}

/// Builds a task's candidate frontier by merging `base` with an optional
/// refactored program `cand` (deduplicating by full expansion in favour of the
/// better member under `lambda`), ranking, truncating to `frontier_size`, and
/// re-ranking after truncation so the result is always ordered best-first under
/// its own post-truncation `member_costs`.
fn evaluate_task_frontier(
    task_name: &str,
    base: &TaskBaseline,
    cand: Option<FrontierCandidate>,
    frontier_size: usize,
    lambda: Lambda,
) -> (Vec<FrontierCandidate>, Option<objective::Selection>) {
    let mut pool: Vec<FrontierCandidate> = base
        .members
        .iter()
        .map(|m| FrontierCandidate {
            source: RefactorSource::ExistingMember {
                task: task_name.to_owned(),
                index: m.index,
            },
            program: m.program,
            expanded: m.expanded,
            dl: m.dl,
            growth: m.growth,
        })
        .collect();

    if let Some(mut c) = cand {
        let dup_indices: Vec<usize> = pool
            .iter()
            .enumerate()
            .filter(|(_, m)| m.expanded == c.expanded)
            .map(|(i, _)| i)
            .collect();
        if !dup_indices.is_empty() {
            // Merge growth knowledge across ALL baseline members with identical expansion.
            c.growth = merged_expansion_growth(
                pool.iter().map(|m| (m.expanded, m.growth)),
                c.expanded,
                c.growth,
            );
            // Compare mutually exclusively: existing pool vs pool with duplicates replaced by `c`.
            let members_before: Vec<Member> = pool
                .iter()
                .map(|m| Member {
                    dl: m.dl,
                    growth: m.growth,
                })
                .collect();
            let costs_before = member_costs(&members_before);

            let mut members_after: Vec<Member> =
                Vec::with_capacity(pool.len() - dup_indices.len() + 1);
            let mut c_pos = 0usize;
            let mut inserted = false;
            for m in &pool {
                if m.expanded == c.expanded {
                    if !inserted {
                        c_pos = members_after.len();
                        members_after.push(Member {
                            dl: c.dl,
                            growth: c.growth,
                        });
                        inserted = true;
                    }
                } else {
                    members_after.push(Member {
                        dl: m.dl,
                        growth: m.growth,
                    });
                }
            }
            let costs_after = member_costs(&members_after);
            let cand_cost = costs_after[c_pos].expect("candidate is not Incorrect");

            // `c` replaces the duplicates if it strictly beats every duplicate in `pool`.
            let replaces = dup_indices
                .iter()
                .all(|&dup_idx| match costs_before[dup_idx] {
                    None => true,
                    Some(dup_cost) => objective::improves(
                        u128::from(pool[dup_idx].dl),
                        u64::from(dup_cost.c),
                        u128::from(c.dl),
                        u64::from(cand_cost.c),
                        lambda,
                    ),
                });
            if replaces {
                let first_dup = dup_indices[0];
                let mut next_pool = Vec::with_capacity(pool.len() - dup_indices.len() + 1);
                let mut c_opt = Some(c);
                for (idx, m) in pool.into_iter().enumerate() {
                    if idx == first_dup {
                        next_pool.push(c_opt.take().expect("inserted once"));
                    } else if !dup_indices.contains(&idx) {
                        next_pool.push(m);
                    }
                }
                pool = next_pool;
            }
        } else {
            pool.push(c);
        }
        order_candidates(&mut pool, lambda);
        pool.truncate(frontier_size);
        // Re-rank after truncation in case evicting a slower fitted member
        // lowered the refusal cost of a kept unfitted member.
        order_candidates(&mut pool, lambda);
    }

    let obj_members: Vec<Member> = pool
        .iter()
        .map(|m| Member {
            dl: m.dl,
            growth: m.growth,
        })
        .collect();
    let sel = objective::select(&obj_members, lambda.get()).expect("Lambda is valid");
    (pool, sel)
}

/// Checks whether a candidate refactored program wins the post-truncation
/// frontier for `task_name` and strictly improves on `base.selected` under
/// `lambda`. Returns `(won, cost_after)`.
#[allow(clippy::too_many_arguments)]
fn check_task_improvement(
    task_name: &str,
    base: &TaskBaseline,
    source: RefactorSource,
    term: TermId,
    expanded: TermId,
    dl_after: u64,
    growth: Growth,
    frontier_size: usize,
    lambda: Lambda,
) -> (bool, u32) {
    let base_sel = base.selected.expect("baseline has a solution");
    let (pool, sel) = evaluate_task_frontier(
        task_name,
        base,
        Some(FrontierCandidate {
            source: source.clone(),
            program: term,
            expanded,
            dl: dl_after,
            growth,
        }),
        frontier_size,
        lambda,
    );
    if let (Some(first), Some(sel)) = (pool.first(), sel) {
        if first.source == source
            && objective::improves(
                u128::from(base_sel.dl),
                u64::from(base_sel.cost.c),
                u128::from(sel.dl),
                u64::from(sel.cost.c),
                lambda,
            )
        {
            return (true, sel.cost.c);
        }
    }
    // Candidate did not win: compute its C(p) against the baseline frontier for diagnostics,
    // using the same identical-expansion growth merge that evaluate_task_frontier applied.
    let diag_growth = merged_expansion_growth(
        base.members.iter().map(|m| (m.expanded, m.growth)),
        expanded,
        growth,
    );
    let mut combined: Vec<Member> = base
        .members
        .iter()
        .filter(|m| m.expanded != expanded)
        .map(|m| Member {
            dl: m.dl,
            growth: m.growth,
        })
        .collect();
    let cand_pos = combined.len();
    combined.push(Member {
        dl: dl_after,
        growth: diag_growth,
    });
    let costs = member_costs(&combined);
    let cost_after = costs[cand_pos].expect("candidate is not Incorrect").c;
    (false, cost_after)
}

/// Computes, for each entry in `active_libs`, the set of distinct task indices
/// in `active_progs` that reach it directly or transitively through later
/// entries of `active_libs`.
fn reachable_tasks(
    arena: &Arena,
    prelude: Option<&Prelude>,
    old_len: usize,
    active_libs: &[ActiveLib],
    active_progs: &[ActiveProg],
) -> Vec<HashSet<usize>> {
    let m = active_libs.len();
    let mut reached: Vec<HashSet<usize>> = vec![HashSet::new(); m];
    for p in active_progs {
        for &(_, l) in &non_prelude_libs(arena, prelude, p.term) {
            if let Some(k) = (l as usize).checked_sub(old_len).filter(|&k| k < m) {
                reached[k].insert(p.task_idx);
            }
        }
    }
    for k in (0..m).rev() {
        if reached[k].is_empty() {
            continue;
        }
        let tasks_k: Vec<usize> = reached[k].iter().copied().collect();
        for &(_, l) in &non_prelude_libs(arena, prelude, active_libs[k].def.term) {
            if let Some(j) = (l as usize).checked_sub(old_len).filter(|&j| j < k) {
                for &t in &tasks_k {
                    reached[j].insert(t);
                }
            }
        }
    }
    reached
}

/// Builds an [`Expander`] over `old_defs` plus `active_libs` (with prelude expanded).
fn build_expander(
    arena: &mut Arena,
    prelude: Option<&Prelude>,
    old_defs: &[LibDef],
    active_libs: &[ActiveLib],
) -> Result<Expander, String> {
    let expandable: Vec<LibDef> = old_defs
        .iter()
        .chain(active_libs.iter().map(|a| &a.def))
        .map(|d| LibDef {
            arity: d.arity,
            term: expand_prelude(prelude, arena, d.term),
        })
        .collect();
    Expander::new(arena, &expandable).map_err(|e| e.to_string())
}

/// Builds the unchanged baseline frontiers and sources for a rejected bundle.
fn baseline_output(
    tasks: &[TaskSpec],
    baselines: &[TaskBaseline],
) -> (
    BTreeMap<String, Vec<String>>,
    BTreeMap<String, Vec<RefactorSource>>,
) {
    let mut frontiers = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for (task, base) in tasks.iter().zip(baselines) {
        frontiers.insert(
            task.name.clone(),
            base.members.iter().map(|m| m.text.clone()).collect(),
        );
        sources.insert(
            task.name.clone(),
            base.members
                .iter()
                .map(|m| RefactorSource::ExistingMember {
                    task: task.name.clone(),
                    index: m.index,
                })
                .collect(),
        );
    }
    (frontiers, sources)
}

/// Context shared across Step 4 pruning helpers.
struct PruneCtx<'a> {
    prelude: Option<&'a Prelude>,
    tasks: &'a [TaskSpec],
    baselines: &'a [TaskBaseline],
    old_defs: &'a [LibDef],
    old_schemes: &'a [Scheme],
    old_bucketing: &'a [bool],
    cfg: &'a RefactorConfig,
}

/// Applies a pruning decision that removes `prune_idx` from `active_libs` by
/// macro-inlining it into the remaining `active_libs` and `active_progs`,
/// re-enforcing D36 (`refuse_bucketing`), printability, Hindley-Milner typing,
/// abstraction usage, and post-truncation task improvement.
fn apply_prune(
    arena: &mut Arena,
    ctx: &PruneCtx<'_>,
    prune_idx: usize,
    active_libs: &mut Vec<ActiveLib>,
    active_progs: &mut Vec<ActiveProg>,
    abs_fates: &mut [Option<AbstractionFate>],
    prog_fates: &mut [Option<RefactoredFate>],
) -> Result<(), DriverError> {
    let old_len = ctx.old_defs.len();
    let m = active_libs.len();
    let mut mask = vec![false; m];
    mask[prune_idx] = true;
    let defs: Vec<LibDef> = active_libs.iter().map(|l| l.def).collect();
    let prog_terms: Vec<TermId> = active_progs.iter().map(|p| p.term).collect();

    let (mut cur_libs, mut cur_progs) =
        match inline_new_libs(arena, old_len, &defs, &mask, &prog_terms)? {
            Ok(pair) => pair,
            Err(reason) => {
                return Err(DriverError::Library {
                    index: old_len,
                    reason,
                })
            }
        };
    let mut kept_origs: Vec<usize> = active_libs
        .iter()
        .enumerate()
        .filter(|&(j, _)| j != prune_idx)
        .map(|(_, l)| l.orig_idx)
        .collect();

    // Re-enforce D36: inlining a wrapper can expose a bucketing pattern in a
    // later abstraction. Inline out any newly-bucketing entries until clean.
    if ctx.cfg.refuse_bucketing {
        while !cur_libs.is_empty() {
            let mut flags: Vec<bool> = ctx.old_bucketing.to_vec();
            for def in &cur_libs {
                let flag = bucketing::is_bucketing(arena, def.term, |l| {
                    flags.get(l as usize).copied().unwrap_or(false)
                });
                flags.push(flag);
            }
            let newly_bucketing = &flags[old_len..];
            if !newly_bucketing.contains(&true) {
                break;
            }
            for (&orig_idx, &is_b) in kept_origs.iter().zip(newly_bucketing) {
                if is_b {
                    abs_fates[orig_idx] = Some(AbstractionFate::Bucketing);
                }
            }
            let (next_libs, next_progs) =
                match inline_new_libs(arena, old_len, &cur_libs, newly_bucketing, &cur_progs)? {
                    Ok(pair) => pair,
                    Err(reason) => {
                        return Err(DriverError::Library {
                            index: old_len,
                            reason,
                        })
                    }
                };
            kept_origs = kept_origs
                .into_iter()
                .zip(newly_bucketing)
                .filter(|&(_, &is_b)| !is_b)
                .map(|(orig_idx, _)| orig_idx)
                .collect();
            cur_libs = next_libs;
            cur_progs = next_progs;
        }
    }

    // Re-verify printability, encoding cost, and Hindley-Milner typing for every
    // remaining abstraction. If any fails, assign fates to ALL remaining
    // entries (including entries after the failing one) so no fate stays None.
    let cur_names = names(old_len + cur_libs.len(), ctx.prelude)?;
    let mut next_libs: Vec<ActiveLib> = Vec::with_capacity(cur_libs.len());
    let mut next_schemes: Vec<Scheme> = ctx.old_schemes.to_vec();
    let mut invalid_after_inline = false;

    for (&orig_idx, &def) in kept_origs.iter().zip(&cur_libs) {
        if arena.tree_size(def.term, MAX_PRINT_NODES).is_none() {
            abs_fates[orig_idx] = Some(AbstractionFate::Invalid {
                reason: format!(
                    "abstraction exceeds {MAX_PRINT_NODES} nodes after inlining pruned entry"
                ),
            });
            invalid_after_inline = true;
            break;
        }
        let dl = match stitch_cost(arena, def.term, &cur_names) {
            Ok(c) => c,
            Err(e) => {
                abs_fates[orig_idx] = Some(AbstractionFate::Invalid {
                    reason: e.to_string(),
                });
                invalid_after_inline = true;
                break;
            }
        };
        match infer_in(arena, ctx.prelude, def.term, &next_schemes) {
            Ok(s) => {
                next_schemes.push(s);
                next_libs.push(ActiveLib { orig_idx, def, dl });
            }
            Err(e) => {
                abs_fates[orig_idx] = Some(AbstractionFate::Untyped {
                    error: e.to_string(),
                });
                invalid_after_inline = true;
                break;
            }
        }
    }

    if invalid_after_inline {
        for orig_idx in kept_origs {
            if abs_fates[orig_idx].is_none() {
                abs_fates[orig_idx] = Some(AbstractionFate::Unused);
            }
        }
        for prog in active_progs.drain(..) {
            prog_fates[prog.orig_idx] = Some(RefactoredFate::DroppedAfterPrune {
                reason: "a remaining abstraction failed validation after pruning".to_owned(),
            });
        }
        active_libs.clear();
        return Ok(());
    }

    *active_libs = next_libs;

    // Re-validate each active refactored program against remaining abstractions
    // and its task's baseline frontier.
    let mut next_progs = Vec::with_capacity(active_progs.len());
    for (mut p, inlined_term) in active_progs.drain(..).zip(cur_progs) {
        if !uses_new_lib(arena, ctx.prelude, old_len, inlined_term) {
            prog_fates[p.orig_idx] = Some(RefactoredFate::NoSurvivingAbstraction);
            continue;
        }
        if arena.tree_size(inlined_term, MAX_PRINT_NODES).is_none() {
            prog_fates[p.orig_idx] = Some(RefactoredFate::DroppedAfterPrune {
                reason: format!("exceeds {MAX_PRINT_NODES} nodes after pruning"),
            });
            continue;
        }
        if let Err(e) = check_in(
            arena,
            ctx.prelude,
            inlined_term,
            &next_schemes,
            &ctx.tasks[p.task_idx].signature,
        ) {
            prog_fates[p.orig_idx] = Some(RefactoredFate::DroppedAfterPrune {
                reason: e.to_string(),
            });
            continue;
        }
        let new_dl = match stitch_cost(arena, inlined_term, &cur_names) {
            Ok(c) => c,
            Err(e) => {
                prog_fates[p.orig_idx] = Some(RefactoredFate::DroppedAfterPrune {
                    reason: e.to_string(),
                });
                continue;
            }
        };
        let (still_improves, new_cost) = check_task_improvement(
            &ctx.tasks[p.task_idx].name,
            &ctx.baselines[p.task_idx],
            RefactorSource::Refactored { index: p.orig_idx },
            inlined_term,
            p.expanded,
            new_dl,
            p.growth,
            ctx.cfg.frontier_size,
            ctx.cfg.lambda,
        );
        if !still_improves {
            prog_fates[p.orig_idx] = Some(RefactoredFate::DroppedAfterPrune {
                reason: "no longer improves task objective after pruning".to_owned(),
            });
            continue;
        }
        p.term = inlined_term;
        p.dl = new_dl;
        p.cost_after = new_cost;
        next_progs.push(p);
    }
    *active_progs = next_progs;
    Ok(())
}

/// Validates a bundle of proposed abstractions and refactored programs under
/// `J(L)` (decision D42).
pub fn validate_refactoring(
    input: RefactorInput<'_>,
    cfg: &RefactorConfig,
) -> Result<RefactorOutcome, DriverError> {
    if cfg.frontier_size == 0 {
        return Err(DriverError::NoFrontier);
    }

    // Step 1: Validate existing tasks, library, and frontiers.
    let mut by_task: HashMap<&str, usize> = HashMap::new();
    for (i, t) in input.tasks.iter().enumerate() {
        if by_task.insert(t.name.as_str(), i).is_some() {
            return Err(DriverError::DuplicateTask(t.name.clone()));
        }
    }
    if let Some(t) = input
        .frontiers
        .keys()
        .find(|t| !by_task.contains_key(t.as_str()))
    {
        return Err(DriverError::UnknownTask(t.clone()));
    }

    let mut arena = Arena::new();
    let mut library = Library::load(&mut arena, input.prelude, input.library)?;
    let old_len = library.defs.len();
    let old_names = names(old_len, input.prelude)?;

    let mut library_dl_before: u128 = 0;
    for (index, def) in library.defs.iter().enumerate() {
        let c = stitch_cost(&arena, def.term, &old_names).map_err(|e| DriverError::Library {
            index,
            reason: e.to_string(),
        })?;
        library_dl_before += u128::from(c);
    }

    let mut baselines: Vec<TaskBaseline> = Vec::with_capacity(input.tasks.len());
    let mut corpus_dl_before: u128 = 0;
    let mut cost_before: u64 = 0;
    for task in input.tasks {
        let texts = input
            .frontiers
            .get(&task.name)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let growths = input
            .frontier_growth
            .and_then(|g| g.get(&task.name))
            .map(Vec::as_slice)
            .unwrap_or_default();
        let mut members = Vec::with_capacity(texts.len());
        for (index, text) in texts.iter().enumerate() {
            let (program, expanded) =
                library
                    .check(&mut arena, text, &task.signature)
                    .map_err(|reason| DriverError::Member {
                        task: task.name.clone(),
                        index,
                        reason,
                    })?;
            let dl = stitch_cost(&arena, program, &old_names).unwrap_or(u64::MAX);
            let growth = growths.get(index).copied().unwrap_or(Growth::NotMeasured);
            members.push(BaselineMember {
                index,
                text: text.clone(),
                program,
                expanded,
                dl,
                growth,
            });
        }
        let obj_members: Vec<Member> = members
            .iter()
            .map(|m| Member {
                dl: m.dl,
                growth: m.growth,
            })
            .collect();
        let selected = objective::select(&obj_members, cfg.lambda.get()).expect("Lambda is valid");
        if let Some(sel) = selected {
            corpus_dl_before += u128::from(sel.dl);
            cost_before = cost_before.saturating_add(u64::from(sel.cost.c));
        }
        baselines.push(TaskBaseline { members, selected });
    }

    // Compute bucketing flags of existing library entries for D36.
    let mut old_bucketing: Vec<bool> = Vec::with_capacity(old_len);
    for def in &library.defs {
        let flag = bucketing::is_bucketing(&arena, def.term, |l| {
            old_bucketing.get(l as usize).copied().unwrap_or(false)
        });
        old_bucketing.push(flag);
    }
    let mut bucketing_flags = old_bucketing.clone();

    // Step 2: Validate candidate abstractions individually.
    let mut abs_fates: Vec<Option<AbstractionFate>> = vec![None; input.proposals.len()];
    let mut raw_to_dense: Vec<Option<usize>> = vec![None; input.proposals.len()];
    let mut active_libs: Vec<ActiveLib> = Vec::new();
    let mut schemes: Vec<Scheme> = library.schemes.clone();

    for (i, prop) in input.proposals.iter().enumerate() {
        let term = match sexpr::parse(&mut arena, &prop.term) {
            Ok(t) => t,
            Err(e) => {
                abs_fates[i] = Some(AbstractionFate::Invalid {
                    reason: e.to_string(),
                });
                continue;
            }
        };
        if arena.tree_size(term, MAX_PRINT_NODES).is_none() {
            abs_fates[i] = Some(AbstractionFate::Invalid {
                reason: format!("abstraction has more than {MAX_PRINT_NODES} nodes written out"),
            });
            continue;
        }
        if !arena.is_closed(term) {
            abs_fates[i] = Some(AbstractionFate::Invalid {
                reason: "abstraction is not closed".to_owned(),
            });
            continue;
        }
        let lams = leading_lambdas(&arena, term, prop.arity);
        if lams < prop.arity {
            abs_fates[i] = Some(AbstractionFate::Invalid {
                reason: format!(
                    "abstraction has arity {} but only {lams} leading lambdas",
                    prop.arity
                ),
            });
            continue;
        }
        if let Some(param) = unused_parameter(&arena, term, prop.arity) {
            abs_fates[i] = Some(AbstractionFate::Invalid {
                reason: format!("parameter #{param} does not occur in the abstraction body"),
            });
            continue;
        }

        let refs = non_prelude_libs(&arena, input.prelude, term);
        let mut ref_err: Option<String> = None;
        let mut remap: HashMap<TermId, TermId> = HashMap::new();
        for (node, l) in refs {
            let l_usize = l as usize;
            if l_usize >= old_len + i {
                ref_err = Some(format!("it uses lib_{l}, which is not an earlier entry"));
                break;
            }
            if let Some(j) = l_usize.checked_sub(old_len) {
                match raw_to_dense[j] {
                    Some(dense) => {
                        let new_id = u32::try_from(old_len + dense)
                            .map_err(|_| DriverError::LibraryTooLarge)?;
                        if new_id != l {
                            remap.insert(node, arena.intern(Term::Lib(LibId(new_id))));
                        }
                    }
                    None => {
                        ref_err = Some(format!(
                            "it uses proposed abstraction {j} (lib_{l}), which was rejected"
                        ));
                        break;
                    }
                }
            }
        }
        if let Some(reason) = ref_err {
            abs_fates[i] = Some(AbstractionFate::Invalid { reason });
            continue;
        }
        let remapped = if remap.is_empty() {
            term
        } else {
            let mut memo = HashMap::new();
            replace_nodes(&mut arena, term, &remap, &mut memo)
        };

        // D34: nullary non-value abstractions are rejected.
        if prop.arity == 0 && !is_value(&arena, remapped) {
            abs_fates[i] = Some(AbstractionFate::NonValueNullary);
            continue;
        }

        // D36: bucketing check.
        let is_bucket = bucketing::is_bucketing(&arena, remapped, |l| {
            bucketing_flags.get(l as usize).copied().unwrap_or(false)
        });
        if cfg.refuse_bucketing && is_bucket {
            abs_fates[i] = Some(AbstractionFate::Bucketing);
            continue;
        }

        let dense_names = names(old_len + active_libs.len(), input.prelude)?;
        let dl = match stitch_cost(&arena, remapped, &dense_names) {
            Ok(c) => c,
            Err(e) => {
                abs_fates[i] = Some(AbstractionFate::Invalid {
                    reason: e.to_string(),
                });
                continue;
            }
        };

        let scheme = match infer_in(&arena, input.prelude, remapped, &schemes) {
            Ok(s) => s,
            Err(e) => {
                abs_fates[i] = Some(AbstractionFate::Untyped {
                    error: e.to_string(),
                });
                continue;
            }
        };

        // When refuse_bucketing is enabled, also check the expanded form so a
        // surviving non-bucketing wrapper cannot hide a bucketing composition.
        // Closedness, leading lambdas, and backward-only references are already
        // checked above, so skipping redundant per-proposal expansion when
        // refuse_bucketing is false avoids O(M^2) expansion work.
        let candidate = ActiveLib {
            orig_idx: i,
            def: LibDef {
                arity: prop.arity,
                term: remapped,
            },
            dl,
        };
        active_libs.push(candidate);
        if cfg.refuse_bucketing {
            let mut step_expander =
                match build_expander(&mut arena, input.prelude, &library.defs, &active_libs) {
                    Ok(exp) => exp,
                    Err(reason) => {
                        active_libs.pop();
                        abs_fates[i] = Some(AbstractionFate::Invalid { reason });
                        continue;
                    }
                };
            let bare_abs = expand_prelude(input.prelude, &mut arena, remapped);
            let expanded_abs = match step_expander.expand(&mut arena, bare_abs) {
                Ok(e) => e,
                Err(e) => {
                    active_libs.pop();
                    abs_fates[i] = Some(AbstractionFate::Invalid {
                        reason: e.to_string(),
                    });
                    continue;
                }
            };
            if bucketing::is_bucketing(&arena, expanded_abs, |_| false) {
                active_libs.pop();
                abs_fates[i] = Some(AbstractionFate::Bucketing);
                continue;
            }
        }

        let dense_idx = active_libs.len() - 1;
        raw_to_dense[i] = Some(dense_idx);
        schemes.push(scheme);
        bucketing_flags.push(is_bucket);
    }

    // Step 3: Validate refactored programs individually.
    let mut prog_fates: Vec<Option<RefactoredFate>> = vec![None; input.refactored.len()];
    let mut best_by_task: HashMap<usize, ActiveProg> = HashMap::new();
    let valid_names = names(old_len + active_libs.len(), input.prelude)?;
    let mut valid_expander = if active_libs.is_empty() {
        None
    } else {
        Some(
            build_expander(&mut arena, input.prelude, &library.defs, &active_libs).map_err(
                |reason| DriverError::Library {
                    index: old_len,
                    reason,
                },
            )?,
        )
    };

    for (r_idx, r) in input.refactored.iter().enumerate() {
        let Some(&task_idx) = by_task.get(r.task.as_str()) else {
            prog_fates[r_idx] = Some(RefactoredFate::Invalid {
                reason: format!("the run has no task {:?}", r.task),
            });
            continue;
        };
        let baseline = &baselines[task_idx];
        let Some(base_sel) = baseline.selected else {
            prog_fates[r_idx] = Some(RefactoredFate::NoBaselineSolution);
            continue;
        };
        if r.growth == Growth::Incorrect {
            prog_fates[r_idx] = Some(RefactoredFate::Incorrect);
            continue;
        }
        let term = match sexpr::parse(&mut arena, &r.program) {
            Ok(t) => t,
            Err(e) => {
                prog_fates[r_idx] = Some(RefactoredFate::Invalid {
                    reason: e.to_string(),
                });
                continue;
            }
        };
        if arena.tree_size(term, MAX_PRINT_NODES).is_none() {
            prog_fates[r_idx] = Some(RefactoredFate::Invalid {
                reason: format!("the program has more than {MAX_PRINT_NODES} nodes written out"),
            });
            continue;
        }
        if !arena.is_closed(term) {
            prog_fates[r_idx] = Some(RefactoredFate::Invalid {
                reason: "the program is not closed".to_owned(),
            });
            continue;
        }

        let refs = non_prelude_libs(&arena, input.prelude, term);
        let mut ref_err: Option<String> = None;
        let mut uses_proposed = false;
        let mut remap: HashMap<TermId, TermId> = HashMap::new();
        for (node, l) in refs {
            let l_usize = l as usize;
            if l_usize >= old_len + input.proposals.len() {
                ref_err = Some(format!("unknown library lib_{l}"));
                break;
            }
            if let Some(j) = l_usize.checked_sub(old_len) {
                match raw_to_dense[j] {
                    Some(dense) => {
                        uses_proposed = true;
                        let new_id = u32::try_from(old_len + dense)
                            .map_err(|_| DriverError::LibraryTooLarge)?;
                        if new_id != l {
                            remap.insert(node, arena.intern(Term::Lib(LibId(new_id))));
                        }
                    }
                    None => {
                        ref_err = Some(format!(
                            "it uses proposed abstraction {j} (lib_{l}), which was rejected"
                        ));
                        break;
                    }
                }
            }
        }
        if let Some(reason) = ref_err {
            prog_fates[r_idx] = Some(RefactoredFate::Invalid { reason });
            continue;
        }
        if !uses_proposed {
            prog_fates[r_idx] = Some(RefactoredFate::UnusedAbstraction);
            continue;
        }
        let remapped = if remap.is_empty() {
            term
        } else {
            let mut memo = HashMap::new();
            replace_nodes(&mut arena, term, &remap, &mut memo)
        };

        let bare = expand_prelude(input.prelude, &mut arena, remapped);
        let expanded = match valid_expander.as_mut() {
            Some(exp) => match exp.expand(&mut arena, bare) {
                Ok(e) => e,
                Err(e) => {
                    prog_fates[r_idx] = Some(RefactoredFate::Invalid {
                        reason: e.to_string(),
                    });
                    continue;
                }
            },
            None => unreachable!("uses_proposed implies active_libs is non-empty"),
        };

        // Never launder a known Growth::Incorrect baseline member via identical expansion.
        if baseline
            .members
            .iter()
            .any(|m| m.expanded == expanded && m.growth == Growth::Incorrect)
        {
            prog_fates[r_idx] = Some(RefactoredFate::Incorrect);
            continue;
        }

        if let Err(e) = check_in(
            &arena,
            input.prelude,
            remapped,
            &schemes,
            &input.tasks[task_idx].signature,
        ) {
            prog_fates[r_idx] = Some(RefactoredFate::Untyped {
                error: e.to_string(),
            });
            continue;
        }

        let dl_after = match stitch_cost(&arena, remapped, &valid_names) {
            Ok(c) => c,
            Err(e) => {
                prog_fates[r_idx] = Some(RefactoredFate::Invalid {
                    reason: e.to_string(),
                });
                continue;
            }
        };

        let (improves_task, cost_after) = check_task_improvement(
            &input.tasks[task_idx].name,
            baseline,
            RefactorSource::Refactored { index: r_idx },
            remapped,
            expanded,
            dl_after,
            r.growth,
            cfg.frontier_size,
            cfg.lambda,
        );
        if !improves_task {
            prog_fates[r_idx] = Some(RefactoredFate::NoImprovement {
                dl_before: base_sel.dl,
                dl_after,
                cost_before: base_sel.cost.c,
                cost_after,
            });
            continue;
        }

        let cand = ActiveProg {
            orig_idx: r_idx,
            task_idx,
            term: remapped,
            expanded,
            dl: dl_after,
            growth: r.growth,
            dl_before: base_sel.dl,
            cost_before: base_sel.cost.c,
            cost_after,
        };
        match best_by_task.get(&task_idx) {
            None => {
                best_by_task.insert(task_idx, cand);
            }
            Some(prev) => {
                if objective::improves(
                    u128::from(prev.dl),
                    u64::from(prev.cost_after),
                    u128::from(cand.dl),
                    u64::from(cand.cost_after),
                    cfg.lambda,
                ) {
                    prog_fates[prev.orig_idx] = Some(RefactoredFate::Superseded);
                    best_by_task.insert(task_idx, cand);
                } else {
                    prog_fates[r_idx] = Some(RefactoredFate::Superseded);
                }
            }
        }
    }

    let mut active_progs: Vec<ActiveProg> = best_by_task.into_values().collect();
    active_progs.sort_by_key(|p| p.task_idx);

    let prune_ctx = PruneCtx {
        prelude: input.prelude,
        tasks: input.tasks,
        baselines: &baselines,
        old_defs: &library.defs,
        old_schemes: &library.schemes,
        old_bucketing: &old_bucketing,
        cfg,
    };

    // Step 4: Fixed-point pruning loop (unused, non-positive marginal inline
    // gain, and mixed-bundle per-abstraction min_tasks).
    let mut marginal_gains: Vec<i128> = Vec::new();
    loop {
        // 4a. Drop unreachable abstractions.
        if active_libs.is_empty() || active_progs.is_empty() {
            for lib in active_libs.drain(..) {
                abs_fates[lib.orig_idx] = Some(AbstractionFate::Unused);
            }
            for prog in active_progs.drain(..) {
                prog_fates[prog.orig_idx] = Some(RefactoredFate::NoSurvivingAbstraction);
            }
            break;
        }
        let reached = reachable_tasks(&arena, input.prelude, old_len, &active_libs, &active_progs);
        if reached.iter().any(HashSet::is_empty) {
            let mut old_to_new: Vec<Option<usize>> = vec![None; active_libs.len()];
            let mut next_id = 0usize;
            for (k, tasks_k) in reached.iter().enumerate() {
                if tasks_k.is_empty() {
                    abs_fates[active_libs[k].orig_idx] = Some(AbstractionFate::Unused);
                } else {
                    old_to_new[k] = Some(next_id);
                    next_id += 1;
                }
            }
            let mut remap: HashMap<TermId, TermId> = HashMap::new();
            for (k, new_k) in old_to_new.iter().enumerate() {
                if let Some(nk) = new_k {
                    if *nk != k {
                        let from =
                            u32::try_from(old_len + k).map_err(|_| DriverError::LibraryTooLarge)?;
                        let to = u32::try_from(old_len + *nk)
                            .map_err(|_| DriverError::LibraryTooLarge)?;
                        let from_node = arena.intern(Term::Lib(LibId(from)));
                        let to_node = arena.intern(Term::Lib(LibId(to)));
                        remap.insert(from_node, to_node);
                    }
                }
            }
            let mut memo = HashMap::new();
            let mut kept_libs = Vec::with_capacity(next_id);
            for (k, mut lib) in active_libs.drain(..).enumerate() {
                if old_to_new[k].is_some() {
                    if !remap.is_empty() {
                        lib.def.term = replace_nodes(&mut arena, lib.def.term, &remap, &mut memo);
                    }
                    kept_libs.push(lib);
                }
            }
            active_libs = kept_libs;
            if !remap.is_empty() {
                for p in &mut active_progs {
                    p.term = replace_nodes(&mut arena, p.term, &remap, &mut memo);
                }
            }
            if active_libs.is_empty() {
                for prog in active_progs.drain(..) {
                    prog_fates[prog.orig_idx] = Some(RefactoredFate::NoSurvivingAbstraction);
                }
                break;
            }
            let cur_names = names(old_len + active_libs.len(), input.prelude)?;
            for lib in &mut active_libs {
                lib.dl = stitch_cost(&arena, lib.def.term, &cur_names)
                    .map_err(|_| DriverError::TooLarge)?;
            }
            for p in &mut active_progs {
                p.dl =
                    stitch_cost(&arena, p.term, &cur_names).map_err(|_| DriverError::TooLarge)?;
            }
            continue;
        }

        // 4b. Check exact marginal inline gain of each surviving abstraction
        // (reverse order) using exact DAG Stitch costs.
        let m = active_libs.len();
        marginal_gains = vec![0; m];
        let dl_with_all: u128 = active_libs
            .iter()
            .map(|l| u128::from(l.dl))
            .chain(active_progs.iter().map(|p| u128::from(p.dl)))
            .sum();
        let defs: Vec<LibDef> = active_libs.iter().map(|l| l.def).collect();
        let prog_terms: Vec<TermId> = active_progs.iter().map(|p| p.term).collect();

        let mut pruned = false;
        for i in (0..m).rev() {
            let mut mask = vec![false; m];
            mask[i] = true;
            let (inlined_libs, inlined_progs) =
                match inline_new_libs(&mut arena, old_len, &defs, &mask, &prog_terms)? {
                    Ok(pair) => pair,
                    Err(reason) => {
                        return Err(DriverError::Library {
                            index: old_len,
                            reason,
                        })
                    }
                };
            let all_inlined_terms: Vec<TermId> = inlined_libs
                .iter()
                .map(|d| d.term)
                .chain(inlined_progs.iter().copied())
                .collect();
            let dl_without = total_dag_dl(&arena, &all_inlined_terms);
            let gain = diff_u128(dl_without, dl_with_all);
            let uses = total_call_sites(&arena, old_len, i, &active_libs, &active_progs);
            if gain <= 0 || uses < 2 {
                abs_fates[active_libs[i].orig_idx] = Some(if gain <= 0 {
                    AbstractionFate::PrunedNoGain {
                        marginal_inline_gain: clamp_i64(gain),
                    }
                } else {
                    AbstractionFate::SingleUse
                });
                apply_prune(
                    &mut arena,
                    &prune_ctx,
                    i,
                    &mut active_libs,
                    &mut active_progs,
                    &mut abs_fates,
                    &mut prog_fates,
                )?;
                pruned = true;
                break;
            }
            marginal_gains[i] = gain;
        }
        if pruned {
            continue;
        }

        // 4c. Per-abstraction min_tasks check: if some abstractions meet
        // min_tasks and others do not (mixed bundle), prune the ones below
        // min_tasks so genuine cross-task abstractions still survive. If none
        // meet min_tasks, leave them for Step 5 to report TooFewTasks cleanly.
        let under: Vec<usize> = reached
            .iter()
            .enumerate()
            .filter(|&(_, s)| s.len() < cfg.min_tasks)
            .map(|(k, _)| k)
            .collect();
        if !under.is_empty() && under.len() < m {
            let k = *under.last().expect("under is non-empty");
            abs_fates[active_libs[k].orig_idx] = Some(AbstractionFate::TooFewTasks {
                tasks_reached: reached[k].len(),
                required: cfg.min_tasks,
            });
            apply_prune(
                &mut arena,
                &prune_ctx,
                k,
                &mut active_libs,
                &mut active_progs,
                &mut abs_fates,
                &mut prog_fates,
            )?;
            continue;
        }

        break;
    }

    // Helper to finish with rejection (unchanged library and frontiers).
    let reject_bundle = |reason: BundleRejection,
                         total_inline_gain: Option<i64>,
                         abs_fates: Vec<Option<AbstractionFate>>,
                         prog_fates: Vec<Option<RefactoredFate>>|
     -> RefactorOutcome {
        let (frontiers, sources) = baseline_output(input.tasks, &baselines);
        RefactorOutcome {
            new_library: Vec::new(),
            accepted_proposals: Vec::new(),
            frontiers,
            sources,
            report: RefactorReport {
                lambda: cfg.lambda,
                accepted: false,
                rejected: Some(reason),
                library_dl_before: clamp_u64(library_dl_before),
                library_dl_after: clamp_u64(library_dl_before),
                corpus_dl_before: clamp_u64(corpus_dl_before),
                corpus_dl_after: clamp_u64(corpus_dl_before),
                cost_before,
                cost_after: cost_before,
                total_inline_gain,
                tasks_refactored: 0,
                abstractions: abs_fates
                    .into_iter()
                    .map(|f| f.expect("every abstraction has a fate"))
                    .collect(),
                programs: prog_fates
                    .into_iter()
                    .map(|f| f.expect("every program has a fate"))
                    .collect(),
            },
        }
    };

    if active_libs.is_empty() || active_progs.is_empty() {
        return Ok(reject_bundle(
            BundleRejection::NoSurvivingAbstractions,
            None,
            abs_fates,
            prog_fates,
        ));
    }

    // Step 5: Compute exact joint inline gain, candidate frontiers, and final J(L) gate.
    let reached = reachable_tasks(&arena, input.prelude, old_len, &active_libs, &active_progs);
    let tasks_refactored = active_progs.len();
    let max_abs_tasks = reached.iter().map(HashSet::len).max().unwrap_or(0);
    let min_abs_tasks = reached.iter().map(HashSet::len).min().unwrap_or(0);

    let all_defs: Vec<LibDef> = active_libs.iter().map(|l| l.def).collect();
    let prog_terms: Vec<TermId> = active_progs.iter().map(|p| p.term).collect();
    let mask_all = vec![true; active_libs.len()];
    let dl_with_all: u128 = active_libs
        .iter()
        .map(|l| u128::from(l.dl))
        .chain(active_progs.iter().map(|p| u128::from(p.dl)))
        .sum();
    let (_, inlined_progs) =
        match inline_new_libs(&mut arena, old_len, &all_defs, &mask_all, &prog_terms)? {
            Ok(pair) => pair,
            Err(reason) => {
                return Err(DriverError::Library {
                    index: old_len,
                    reason,
                })
            }
        };
    let dl_inlined_all = total_dag_dl(&arena, &inlined_progs);
    let total_inline_gain = diff_u128(dl_inlined_all, dl_with_all);
    let total_inline_gain_i64 = clamp_i64(total_inline_gain);

    // Build candidate new frontiers using the exact same post-truncation
    // re-ranked frontier construction that check_task_improvement verified.
    let progs_by_task: HashMap<usize, &ActiveProg> =
        active_progs.iter().map(|p| (p.task_idx, p)).collect();

    let mut cand_frontiers = BTreeMap::new();
    let mut cand_sources = BTreeMap::new();
    let mut corpus_dl_after: u128 = 0;
    let mut cost_after: u64 = 0;

    for (task_idx, (task, base)) in input.tasks.iter().zip(&baselines).enumerate() {
        let cand = progs_by_task.get(&task_idx).map(|p| FrontierCandidate {
            source: RefactorSource::Refactored { index: p.orig_idx },
            program: p.term,
            expanded: p.expanded,
            dl: p.dl,
            growth: p.growth,
        });
        let (pool, sel) =
            evaluate_task_frontier(&task.name, base, cand, cfg.frontier_size, cfg.lambda);
        if let Some(sel) = sel {
            corpus_dl_after += u128::from(sel.dl);
            cost_after = cost_after.saturating_add(u64::from(sel.cost.c));
        }

        let texts = pool
            .iter()
            .map(|m| print(&arena, m.program))
            .collect::<Result<Vec<String>, DriverError>>()?;
        cand_frontiers.insert(task.name.clone(), texts);
        cand_sources.insert(
            task.name.clone(),
            pool.into_iter().map(|m| m.source).collect(),
        );
    }

    let added_lib_dl: u128 = active_libs.iter().map(|l| u128::from(l.dl)).sum();
    let library_dl_after = library_dl_before + added_lib_dl;

    let rejection = if min_abs_tasks < cfg.min_tasks {
        Some(BundleRejection::TooFewTasks {
            refactored: max_abs_tasks,
            required: cfg.min_tasks,
        })
    } else if total_inline_gain <= 0 {
        Some(BundleRejection::NoInlineGain {
            total_inline_gain: total_inline_gain_i64,
        })
    } else if !objective::improves(
        library_dl_before + corpus_dl_before,
        cost_before,
        library_dl_after + corpus_dl_after,
        cost_after,
        cfg.lambda,
    ) {
        Some(BundleRejection::NoObjectiveGain)
    } else {
        None
    };

    if let Some(reason) = rejection {
        for (k, lib) in active_libs.iter().enumerate() {
            abs_fates[lib.orig_idx] = Some(AbstractionFate::BundleRejected {
                dl: lib.dl,
                marginal_inline_gain: clamp_i64(marginal_gains[k]),
                tasks_reached: reached[k].len(),
            });
        }
        for p in &active_progs {
            prog_fates[p.orig_idx] = Some(RefactoredFate::BundleRejected {
                dl_before: p.dl_before,
                dl_after: p.dl,
                cost_before: p.cost_before,
                cost_after: p.cost_after,
            });
        }
        return Ok(reject_bundle(
            reason,
            Some(total_inline_gain_i64),
            abs_fates,
            prog_fates,
        ));
    }

    // Accepted!
    let mut new_library = Vec::with_capacity(active_libs.len());
    let mut accepted_proposals = Vec::with_capacity(active_libs.len());
    for (k, lib) in active_libs.iter().enumerate() {
        new_library.push(LibraryEntry {
            arity: lib.def.arity,
            term: print(&arena, lib.def.term)?,
        });
        accepted_proposals.push(lib.orig_idx);
        abs_fates[lib.orig_idx] = Some(AbstractionFate::Accepted {
            new_index: k,
            dl: lib.dl,
            marginal_inline_gain: clamp_i64(marginal_gains[k]),
            tasks_reached: reached[k].len(),
        });
    }
    for p in &active_progs {
        prog_fates[p.orig_idx] = Some(RefactoredFate::Accepted {
            dl_before: p.dl_before,
            dl_after: p.dl,
            cost_before: p.cost_before,
            cost_after: p.cost_after,
        });
    }

    Ok(RefactorOutcome {
        new_library,
        accepted_proposals,
        frontiers: cand_frontiers,
        sources: cand_sources,
        report: RefactorReport {
            lambda: cfg.lambda,
            accepted: true,
            rejected: None,
            library_dl_before: clamp_u64(library_dl_before),
            library_dl_after: clamp_u64(library_dl_after),
            corpus_dl_before: clamp_u64(corpus_dl_before),
            corpus_dl_after: clamp_u64(corpus_dl_after),
            cost_before,
            cost_after,
            total_inline_gain: Some(total_inline_gain_i64),
            tasks_refactored,
            abstractions: abs_fates
                .into_iter()
                .map(|f| f.expect("every abstraction has a fate"))
                .collect(),
            programs: prog_fates
                .into_iter()
                .map(|f| f.expect("every program has a fate"))
                .collect(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stitch_cost;
    use dc_surface::prelude::{Prelude, PreludeMode};

    #[test]
    fn dag_stitch_cost_matches_stitch_cost_on_all_term_constructs() {
        let prelude = Prelude::load().expect("prelude");
        let mut arena = Arena::new();
        let mut env = prelude.top_level(PreludeMode::On);
        let l0 = arena.intern(Term::Lib(LibId(0)));
        env.define_inline(&arena, "helper", l0).expect("define");
        let src = r#"
            let solve xs =
              let n = length xs in
              if (n > 0 && n < 10) || n == 42 then
                let p = (helper n, ()) in
                fst p + 1
              else
                match xs with
                | [] -> 0
                | x :: rest -> x + length rest
        "#;
        env.add_source("test", src).expect("parse");
        let term = env.close_definition(&mut arena, "solve").expect("close");
        let lib_names = names(1, Some(&prelude)).expect("names");
        let via_expr = stitch_cost(&arena, term, &lib_names).expect("encodes");
        let mut memo = HashMap::new();
        let via_dag = stitch_cost_dag(&arena, term, &mut memo);
        assert_eq!(via_dag, u128::from(via_expr));
    }

    #[test]
    fn dag_stitch_cost_computes_exact_cost_past_max_print_nodes() {
        // Build a 22-level shared DAG in the arena: 22 nodes, 2^22 > MAX_PRINT_NODES
        // leaves when written out as a tree. `stitch_cost` refuses it as TooLarge,
        // while `stitch_cost_dag` computes its exact cost in O(22) steps.
        let mut arena = Arena::new();
        let mut t = arena.int(1);
        let mut expected = 100u128;
        for _ in 0..22 {
            t = arena.app(t, t);
            expected = 1 + expected + expected;
        }
        assert!(arena.tree_size(t, MAX_PRINT_NODES).is_none());
        let lib_names = names(0, None).expect("names");
        assert!(stitch_cost(&arena, t, &lib_names).is_err());
        let mut memo = HashMap::new();
        assert_eq!(stitch_cost_dag(&arena, t, &mut memo), expected);
    }
}
