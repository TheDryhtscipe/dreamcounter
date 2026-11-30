//! The task format (spec §9).
//!
//! A task family is a problem stated for every input size `n`: "sum a list of
//! `n` integers", say. It gives
//!
//! * a dc type signature that every solution must have,
//! * a natural-language description, which is what the LLM sees,
//! * example inputs and outputs for the prompt,
//! * a generator `generate(n, seed)` of inputs of size `n`,
//! * an oracle in Rust, independent of dc, that gives the expected output for
//!   any input,
//! * the sweep of sizes over which cost growth is measured, and
//! * optionally a [`Gate`]: a few large inputs with their own fuel, which a
//!   program must also answer within that fuel (decision D25).
//!
//! The generator receives a [`TaskRng`] seeded from `(n, seed)` rather than
//! the seed itself, so a family cannot reach for another source of randomness
//! by accident: the same `(n, seed)` always gives the same input. Use
//! [`generate_input`] to call it.
//!
//! Values are `!Send`, so a family builds them on the thread that uses them;
//! the harness is single-threaded.

use dc_core::Scheme;
use dc_eval::Value;

use crate::growth::DEFAULT_SIZES;
use crate::rng::TaskRng;

/// One input to a task: the arguments a solution is applied to, in order.
pub type Inputs = Vec<Value>;

/// An input and its expected output, shown in the prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Example {
    /// The arguments, in order.
    pub inputs: Inputs,
    /// The expected result.
    pub output: Value,
}

impl Example {
    /// An example with the given arguments and expected result.
    pub fn new(inputs: Inputs, output: Value) -> Example {
        Example { inputs, output }
    }
}

/// Large inputs that a candidate must also answer, each within the gate's
/// fuel (decision D25). A gate checks only these inputs and this fuel. A
/// family chooses them so that programs of a growth class it means to turn
/// away run out of fuel on at least one of them, and so that inputs which
/// are a worst case for common algorithms are among them. The family's
/// description states their size and the fuel. The prompt does not show
/// them, so a program cannot be fitted to their answers.
#[derive(Debug, Clone, PartialEq)]
pub struct Gate {
    /// The inputs and their expected results.
    pub inputs: Vec<Example>,
    /// The fuel the candidate gets for each, capped by the harness's
    /// [`max_gate_fuel`](crate::harness::HarnessConfig::max_gate_fuel).
    pub fuel: u64,
}

/// A task family (spec §9).
pub trait TaskFamily {
    /// A short, unique identifier, for logs and results tables.
    fn name(&self) -> &str;

    /// The type every solution must have. Its type variables are rigid: a
    /// solution must work for every choice of them.
    fn signature(&self) -> Scheme;

    /// The task in natural language, as shown to the LLM.
    fn description(&self) -> &str;

    /// The task in natural language without any gate size or evaluation-step
    /// limits, used when a run skips the gate (decision D40). Families without
    /// a gate use [`TaskFamily::description`].
    fn description_without_gate(&self) -> &str {
        self.description()
    }

    /// Example inputs and outputs for the prompt. A candidate must reproduce
    /// all of them before its cost is measured.
    fn examples(&self) -> Vec<Example>;

    /// An input of size `n`, drawn from `rng` and nothing else.
    fn generate(&self, n: u64, rng: &mut TaskRng) -> Inputs;

    /// The expected output for `inputs`, computed in Rust without dc.
    fn oracle(&self, inputs: &[Value]) -> Value;

    /// The gate, if the family has one. A candidate solves the family only
    /// if it passes the examples and then the gate. The default is none.
    fn gate(&self) -> Option<Gate> {
        None
    }

    /// The sizes of the growth sweep, strictly increasing and positive. The
    /// default is `16, 32, ..., 1024`; families whose reference solutions are
    /// super-polynomial declare smaller sweeps.
    fn sizes(&self) -> Vec<u64> {
        DEFAULT_SIZES.to_vec()
    }

    /// The answer to `inputs` under a wrong reading of the task that
    /// solvers are known to make, if the family names one. It is for
    /// counting that mistake in recorded results (decision D36), and takes
    /// no part in checking a candidate. The default is none.
    fn known_mistake(&self, _inputs: &[Value]) -> Option<Value> {
        None
    }
}

/// The input of size `n` for seed `seed`: `family.generate(n, TaskRng::new(n, seed))`.
pub fn generate_input<F: TaskFamily + ?Sized>(family: &F, n: u64, seed: u64) -> Inputs {
    family.generate(n, &mut TaskRng::new(n, seed))
}
