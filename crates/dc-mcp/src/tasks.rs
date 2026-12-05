//! Where a server finds its tasks (decision D47).
//!
//! A server binary serves one task source for the whole process. `dc-mcp`
//! serves the development corpus ([`dc_tasks::families::development`]); a
//! binary that serves other tasks, such as the held-out family's, installs
//! its source with [`install`] before anything looks a task up, which
//! [`crate::cli::main`] does. With nothing installed, the source is the
//! development corpus. A source cannot change once a task has been looked
//! up, so one process never mixes two.
//!
//! A binary that serves other tasks must start through [`crate::cli::main`],
//! or call [`install`] before it builds a server: a server built with
//! nothing installed serves the development corpus.

use std::sync::OnceLock;

use dc_tasks::families::CorpusVariant;
use dc_tasks::task::TaskFamily;

/// The tasks a server binary serves: every variant, with its references, in
/// the order a run lists them. Each call makes them afresh.
pub type TaskSource = fn() -> Vec<CorpusVariant>;

static SOURCE: OnceLock<TaskSource> = OnceLock::new();

/// Makes `source` the task source of this process.
///
/// # Errors
///
/// If a source was installed already, or a task was looked up already (which
/// fixes the source as the development corpus).
pub fn install(source: TaskSource) -> Result<(), String> {
    SOURCE
        .set(source)
        .map_err(|_| "the task source was fixed already".to_owned())
}

/// The task source of this process.
fn source() -> TaskSource {
    *SOURCE.get_or_init(|| dc_tasks::families::development)
}

/// Every variant the server serves, with its references, in order.
pub fn variants() -> Vec<CorpusVariant> {
    source()()
}

/// The names of the tasks a run can have, in order.
pub fn names() -> Vec<String> {
    variants()
        .iter()
        .map(|v| v.family.name().to_owned())
        .collect()
}

/// The variant of the task named `name`, or `None`.
pub fn variant(name: &str) -> Option<CorpusVariant> {
    variants().into_iter().find(|v| v.family.name() == name)
}

/// The task named `name`, or `None`.
pub fn task(name: &str) -> Option<Box<dyn TaskFamily>> {
    variant(name).map(|v| v.family)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nothing() -> Vec<CorpusVariant> {
        Vec::new()
    }

    #[test]
    fn the_source_cannot_change_once_a_task_was_looked_up() {
        let before = names();
        assert!(before.contains(&"collapse/merge".to_owned()));
        assert!(install(nothing).is_err());
        assert_eq!(names(), before);
        assert!(task("collapse/merge").is_some());
    }
}
