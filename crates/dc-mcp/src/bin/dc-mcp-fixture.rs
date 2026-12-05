//! `dc-mcp-fixture`: `dc-mcp` with its own task source, for the tests of a
//! server binary that serves tasks outside the development corpus
//! (decision D47). Its tasks are renamed copies of three collapse variants,
//! `fixture/merge`, `fixture/cancel`, and `fixture/absorb`. It takes the
//! arguments `dc-mcp` takes.

use std::process::ExitCode;

use dc_core::Scheme;
use dc_eval::Value;
use dc_tasks::families::CorpusVariant;
use dc_tasks::rng::TaskRng;
use dc_tasks::task::{Example, Gate, Inputs, TaskFamily};

/// A task family under another name.
struct Renamed {
    name: &'static str,
    inner: Box<dyn TaskFamily>,
}

impl TaskFamily for Renamed {
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> Scheme {
        self.inner.signature()
    }
    fn description(&self) -> &str {
        self.inner.description()
    }
    fn description_without_gate(&self) -> &str {
        self.inner.description_without_gate()
    }
    fn examples(&self) -> Vec<Example> {
        self.inner.examples()
    }
    fn generate(&self, n: u64, rng: &mut TaskRng) -> Inputs {
        self.inner.generate(n, rng)
    }
    fn oracle(&self, inputs: &[Value]) -> Value {
        self.inner.oracle(inputs)
    }
    fn gate(&self) -> Option<Gate> {
        self.inner.gate()
    }
    fn sizes(&self) -> Vec<u64> {
        self.inner.sizes()
    }
    fn known_mistake(&self, inputs: &[Value]) -> Option<Value> {
        self.inner.known_mistake(inputs)
    }
}

/// The fixture's tasks, each with the references of the variant it copies.
fn fixture() -> Vec<CorpusVariant> {
    let copies = [
        ("fixture/merge", "collapse/merge"),
        ("fixture/cancel", "collapse/cancel"),
        ("fixture/absorb", "collapse/absorb"),
    ];
    let mut development = dc_tasks::families::development();
    copies
        .iter()
        .map(|&(name, copied)| {
            let at = development
                .iter()
                .position(|v| v.family.name() == copied)
                .unwrap_or_else(|| panic!("there is no development task {copied:?}"));
            let v = development.swap_remove(at);
            CorpusVariant {
                family: Box::new(Renamed {
                    name,
                    inner: v.family,
                }),
                source: v.source,
                references: v.references,
            }
        })
        .collect()
}

fn main() -> ExitCode {
    dc_mcp::cli::main("dc-mcp-fixture", fixture)
}
