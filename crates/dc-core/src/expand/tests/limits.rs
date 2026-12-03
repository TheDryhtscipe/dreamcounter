//! The step limit and de Bruijn index overflow: expansion of untrusted libraries
//! and programs ends with an error, not with a panic or unbounded work.

use super::*;

/// The doubling chain of `n` libraries: library 0 is `first`, and library `k` is
/// `λ. lib_(k-1) (lib_(k-1) $0)`, so its expansion nests `first`'s body `2^k` deep.
fn doubling_chain(a: &mut Arena, first: &str, n: u32) -> Vec<LibDef> {
    let mut libs = vec![LibDef {
        arity: 1,
        term: parse(a, first),
    }];
    for k in 1..n {
        let src = format!("(lam (lib_{0} (lib_{0} $0)))", k - 1);
        libs.push(LibDef {
            arity: 1,
            term: parse(a, &src),
        });
    }
    libs
}

/// A body with let binders: every level moves the argument under two more binders.
const LET_BODY: &str = "(lam (let 0 (let 0 (add $2 $2))))";
/// A body with no binder.
const PLAIN_BODY: &str = "(lam (add $0 1))";

/// The library at which `Expander::with_step_limit` refuses `libs`. Checks that
/// the refusal names `limit` and that the arena grew by at most `limit` nodes.
#[track_caller]
fn refused_at(a: &mut Arena, libs: &[LibDef], limit: u64) -> u32 {
    let before = a.len();
    let err = Expander::with_step_limit(a, libs, limit)
        .map(|_| ())
        .expect_err("the chain is over the limit");
    let added = u64::try_from(a.len() - before).unwrap();
    assert!(
        added <= limit,
        "{added} nodes added under a limit of {limit}"
    );
    match err {
        ExpandError::TooLarge {
            lib: Some(LibId(l)),
            limit: named,
        } => {
            assert_eq!(named, limit);
            l
        }
        other => panic!("expected TooLarge for a library, got {other:?}"),
    }
}

#[test]
fn a_doubling_chain_over_the_limit_is_refused() {
    for first in [LET_BODY, PLAIN_BODY] {
        let mut a = Arena::new();
        let libs = doubling_chain(&mut a, first, 16);
        // Library k's expansion has at least 2^k nodes, so 4096 steps cannot reach
        // library 12; they do cover the first few libraries.
        let at = refused_at(&mut a, &libs, 4096);
        assert!((4..=12).contains(&at), "{first}: refused at library {at}");
    }
}

#[test]
fn a_32_entry_doubling_chain_is_refused_under_the_default_limit() {
    for first in [LET_BODY, PLAIN_BODY] {
        let mut a = Arena::new();
        let libs = doubling_chain(&mut a, first, 32);
        let before = a.len();
        let err = Expander::new(&mut a, &libs).map(|_| ()).unwrap_err();
        assert!(
            matches!(
                err,
                ExpandError::TooLarge {
                    lib: Some(_),
                    limit: DEFAULT_STEP_LIMIT
                }
            ),
            "{first}: {err:?}"
        );
        assert!(u64::try_from(a.len() - before).unwrap() <= DEFAULT_STEP_LIMIT);
        assert_eq!(expand(&mut a, &libs, libs[0].term), Err(err));
    }
}

#[test]
fn a_doubling_chain_under_the_limit_expands_as_before() {
    for first in [LET_BODY, PLAIN_BODY] {
        let mut a = Arena::new();
        let libs = doubling_chain(&mut a, first, 5);
        let prog = parse(&mut a, "(lam (lib_4 (lib_2 $0)))");
        let want = naive_expand(&mut a, &libs, prog);
        assert_eq!(expand(&mut a, &libs, prog), Ok(want), "{first}");
    }
    // By hand: library k adds 1 to its argument 2^k times.
    let mut a = Arena::new();
    let libs = doubling_chain(&mut a, PLAIN_BODY, 11);
    let prog = parse(&mut a, "(lib_10 3)");
    let (add, one) = (a.prim(Prim::Add), a.int(1));
    let mut want = a.int(3);
    for _ in 0..1024 {
        want = a.apps(add, &[want, one]);
    }
    assert_eq!(expand(&mut a, &libs, prog), Ok(want));
}

/// The smallest limit under which `libs` are accepted, found by trying each limit
/// from 0. Checks that every smaller limit is refused with `TooLarge`.
fn smallest_limit(libs: &[(&str, u32)], max: u64) -> u64 {
    for limit in 0..=max {
        let mut a = Arena::new();
        let libs = defs(&mut a, libs);
        match Expander::with_step_limit(&mut a, &libs, limit) {
            Ok(_) => return limit,
            Err(ExpandError::TooLarge {
                lib: Some(_),
                limit: named,
            }) => assert_eq!(named, limit),
            Err(other) => panic!("limit {limit}: {other:?}"),
        }
    }
    panic!("no limit up to {max} accepts the libraries");
}

#[test]
fn the_libraries_share_one_limit() {
    let one = ("(lam (lam (pair (add $1 $0) (pair $1 $0))))", 2);
    let user = ("(lam (lib_0 (lib_0 $0 1) (lib_0 2 $0)))", 1);
    let first = smallest_limit(&[one], 1000);
    let both = smallest_limit(&[one, user], 1000);
    assert!(first > 0, "a library body costs at least one step");
    assert!(both > first, "the second library adds to the first's steps");
    // A limit that covers the first library but not both names the second.
    let mut a = Arena::new();
    let libs = defs(&mut a, &[one, user]);
    for limit in [first, both - 1] {
        assert_eq!(
            Expander::with_step_limit(&mut a, &libs, limit).map(|_| ()),
            Err(ExpandError::TooLarge {
                lib: Some(LibId(1)),
                limit
            })
        );
    }
    // Every limit from the smallest up is accepted.
    for limit in [both, both + 1, u64::MAX] {
        assert!(Expander::with_step_limit(&mut a, &libs, limit).is_ok());
    }
}

#[test]
fn each_program_gets_the_whole_limit_and_a_refusal_leaves_the_expander_usable() {
    let mut a = Arena::new();
    let libs = defs(&mut a, &[("(lam (lam (add $1 $0)))", 1)]);
    let limit = 2000;
    let mut ex = Expander::with_step_limit(&mut a, &libs, limit).expect("libraries");
    let big = nested_open_uses(&mut a, 5000);
    let small = nested_open_uses(&mut a, 50);
    let want = {
        let mut plain = Expander::new(&mut a, &libs).expect("libraries");
        plain.expand(&mut a, small).expect("expand")
    };
    let before = a.len();
    assert_eq!(
        ex.expand(&mut a, big),
        Err(ExpandError::TooLarge { lib: None, limit })
    );
    assert!(u64::try_from(a.len() - before).unwrap() <= limit);
    // 100 programs of at least 50 steps each: far more than 2000 steps in total.
    for _ in 0..100 {
        assert_eq!(ex.expand(&mut a, small), Ok(want));
    }
    assert_eq!(
        ex.expand(&mut a, big),
        Err(ExpandError::TooLarge { lib: None, limit })
    );
}

#[test]
fn an_index_too_large_to_store_is_an_error() {
    let mut a = Arena::new();
    // The argument moves under one binder, so its free variable goes up by one.
    let under_one = ("(lam (lam $1))", 1);
    let libs = defs(&mut a, &[under_one]);
    let lib = a.lib(LibId(0));
    let top = a.var(u32::MAX);
    let prog = a.app(lib, top);
    assert_eq!(
        expand(&mut a, &libs, prog),
        Err(ExpandError::IndexOverflow { lib: None })
    );
    // One below the top still fits.
    let below = a.var(u32::MAX - 1);
    let prog = a.app(lib, below);
    let want = a.lam(top);
    assert_eq!(expand(&mut a, &libs, prog), Ok(want));
    // A program that only mentions the top index is unchanged, binders included.
    let bound = a.lam(top);
    let twice = a.app(bound, top);
    assert_eq!(expand(&mut a, &libs, twice), Ok(twice));
    // An argument holding the top index that is dropped, or not moved, is fine.
    let libs = defs(&mut a, &[under_one, ("(lam (lam 7))", 1), ("(lam $0)", 1)]);
    let (drop, keep) = (a.lib(LibId(1)), a.lib(LibId(2)));
    let dropped = a.app(drop, top);
    let seven = a.int(7);
    let want = a.lam(seven);
    assert_eq!(expand(&mut a, &libs, dropped), Ok(want));
    let kept = a.app(keep, bound);
    assert_eq!(expand(&mut a, &libs, kept), Ok(bound));
    // A library with the top index free is not closed.
    let open = [LibDef {
        arity: 1,
        term: bound,
    }];
    assert_eq!(
        Expander::new(&mut a, &open).map(|_| ()),
        Err(ExpandError::NotClosed {
            lib: LibId(0),
            free_depth: u32::MAX
        })
    );
}

#[test]
fn renamings_report_positions_and_shifts_too_large_to_store() {
    let mut rs = Renamings::new();
    // A shift of u32::MAX, then one more.
    let top = rs.after_shift(IDENTITY, u32::MAX).unwrap();
    assert_eq!(rs.after_shift(top, 1), Err(Overflow));
    assert_eq!(rs.apply(top, 0), Ok(u32::MAX));
    assert_eq!(rs.apply(top, 1), Err(Overflow));
    // Two breakpoints whose shifts sum past u32::MAX.
    let two = rs.cons(0, 1, IDENTITY).unwrap();
    let two = rs.lift(two).unwrap();
    let two = rs.after_shift(two, u32::MAX).unwrap();
    assert_eq!(rs.apply(two, 0), Ok(u32::MAX));
    assert_eq!(rs.apply(two, 1), Err(Overflow));
    // A breakpoint at u32::MAX cannot go under one more binder, and a breakpoint
    // cannot sit before it at a gap that puts it past u32::MAX.
    let high = rs.cons(u32::MAX, 1, IDENTITY).unwrap();
    assert_eq!(rs.lift(high), Err(Overflow));
    assert_eq!(rs.cons(1, 1, high), Err(Overflow));
    let low = rs.cons(1, 1, IDENTITY).unwrap();
    assert_eq!(rs.cons(u32::MAX, 1, low), Err(Overflow));
    assert!(rs.cons(u32::MAX - 1, 1, low).is_ok());
}

#[test]
fn renaming_walks_are_charged_to_the_limit() {
    let mut rs = Renamings::new();
    let r = interned(&mut rs, &[(0, 1), (2, 1), (5, 1)]);
    assert_eq!(rs.take_steps(), 0);
    // `apply` walks the breakpoints at or below the index.
    assert_eq!(rs.apply(r, 4), Ok(6));
    assert_eq!(rs.take_steps(), 2);
    assert_eq!(rs.take_steps(), 0);
    // `restrict` walks the breakpoints it keeps, once: the cut is memoised.
    rs.restrict(r, 4).unwrap();
    assert_eq!(rs.take_steps(), 2);
    rs.restrict(r, 4).unwrap();
    assert_eq!(rs.take_steps(), 0);
}

/// Expands `prog` under `libs` with no limit. Gives the steps the program took
/// and the nodes it added to the arena.
fn steps_and_growth(a: &mut Arena, libs: &[LibDef], prog: TermId) -> (u64, u64) {
    let mut ex = Expander::with_step_limit(a, libs, u64::MAX).expect("libraries");
    let before = a.len();
    ex.expand(a, prog).expect("expand");
    (ex.spent, u64::try_from(a.len() - before).unwrap())
}

#[test]
fn eta_binders_are_charged_so_the_arena_grows_by_at_most_a_node_a_step() {
    let mut a = Arena::new();
    // `λ#0 ... #499. #0`: a use with one argument is a handful of tasks, and its
    // expansion is 499 new lambdas around the argument.
    let n = 500u32;
    let mut term = a.var(n - 1);
    for _ in 0..n {
        term = a.lam(term);
    }
    let libs = [LibDef { arity: n, term }];
    let lib = a.lib(LibId(0));
    let five = a.int(5);
    let prog = a.app(lib, five);
    let (spent, grown) = steps_and_growth(&mut a, &libs, prog);
    assert_eq!(grown, u64::from(n) - 1, "one node for each η binder");
    assert!(grown <= spent, "{grown} nodes in {spent} steps");
}

#[test]
fn a_bare_reference_is_the_prepared_library_in_one_step() {
    // Small enough to check against substitution.
    let mut a = Arena::new();
    let libs = doubling_chain(&mut a, LET_BODY, 5);
    let lib = a.lib(LibId(4));
    let want = naive_expand(&mut a, &libs, lib);
    assert_eq!(expand(&mut a, &libs, lib), Ok(want));
    // The expansion of library 13 has more than 2^13 nodes, and it is already
    // built: a reference with no argument must not walk it again.
    let mut a = Arena::new();
    let libs = doubling_chain(&mut a, LET_BODY, 14);
    let lib = a.lib(LibId(13));
    let seven = a.int(7);
    let pair = a.prim(Prim::Pair);
    let prog = a.apps(pair, &[lib, seven]);
    let (spent, grown) = steps_and_growth(&mut a, &libs, prog);
    assert!(spent <= 10, "{spent} steps for a bare reference");
    assert!(grown <= 2, "{grown} nodes for a bare reference");
    // A library of no parameters is its body.
    check(
        &[("(add 1 2)", 0)],
        "(pair lib_0 lib_0)",
        "(pair (add 1 2) (add 1 2))",
    );
}

#[test]
fn the_arguments_of_a_use_are_charged() {
    let mut a = Arena::new();
    // 500 parameters, none used: the use is one task with one subtask, and
    // collecting its 500 arguments is the rest of the work.
    let n = 500u32;
    let mut term = a.int(7);
    for _ in 0..n {
        term = a.lam(term);
    }
    let libs = [LibDef { arity: n, term }];
    let lib = a.lib(LibId(0));
    let args: Vec<TermId> = (0..n).map(|i| a.int(i64::from(i))).collect();
    let prog = a.apps(lib, &args);
    let (spent, _) = steps_and_growth(&mut a, &libs, prog);
    assert!(spent >= u64::from(n), "{spent} steps for {n} arguments");
}

#[test]
fn renaming_walks_are_charged_to_the_program() {
    let mut a = Arena::new();
    let libs = defs(&mut a, &[("(lam (lam $1))", 1)]);
    // `λ. L (λ. L (λ. ... (λ. body)))` with n uses, where body mentions each of the
    // 2n + 1 binders around its expansion's position. Each use and each lambda adds
    // a breakpoint, so renaming the body's variables walks about n^2 breakpoints,
    // in a number of tasks linear in n.
    let n = 300u32;
    let pair = a.prim(Prim::Pair);
    let mut body = a.var(0);
    for j in 1..=n {
        let v = a.var(j);
        body = a.apps(pair, &[v, body]);
    }
    let lib = a.lib(LibId(0));
    let mut t = body;
    for _ in 0..n {
        let l = a.lam(t);
        t = a.app(lib, l);
    }
    let prog = a.lam(t);
    let mut ex = Expander::with_step_limit(&mut a, &libs, u64::MAX).expect("libraries");
    let planned_before = ex.planned;
    ex.expand(&mut a, prog).expect("expand");
    let planned = u64::try_from(ex.planned - planned_before).unwrap();
    let n = u64::from(n);
    assert!(planned <= 20 * n, "{planned} subtasks for {n} levels");
    assert!(
        ex.spent >= n * n / 4,
        "{} steps for {n} levels: the walks are not charged",
        ex.spent
    );
}

#[test]
fn a_large_run_leaves_no_large_table_behind() {
    let mut a = Arena::new();
    let libs = defs(&mut a, &[("(lam (lam (pair $1 $0)))", 1)]);
    let mut ex = Expander::new(&mut a, &libs).expect("libraries");
    let capacity = |ex: &Expander| {
        [
            ex.memo.capacity(),
            ex.sites.capacity(),
            ex.renamings.points.capacity(),
            ex.renamings.index.capacity(),
            ex.renamings.restricted.capacity(),
        ]
    };
    let big = lambda_nested_open_uses(&mut a, 50_000);
    ex.expand(&mut a, big).expect("expand");
    let after = capacity(&ex);
    assert!(
        after.iter().all(|&c| c <= 4 * KEPT_CAPACITY),
        "capacities after a large program: {after:?}"
    );
    // The same after a run that is refused, and after library bodies.
    let mut small = Expander::with_step_limit(&mut a, &libs, 100_000).expect("libraries");
    assert!(small.expand(&mut a, big).is_err());
    let after = capacity(&small);
    assert!(
        after.iter().all(|&c| c <= 4 * KEPT_CAPACITY),
        "capacities after a refused program: {after:?}"
    );
    let chain = doubling_chain(&mut a, LET_BODY, 14);
    let ex = Expander::new(&mut a, &chain).expect("libraries");
    let after = capacity(&ex);
    assert!(
        after.iter().all(|&c| c <= 4 * KEPT_CAPACITY),
        "capacities after large library bodies: {after:?}"
    );
}

#[test]
fn the_limit_errors_say_what_was_too_large() {
    let lib = ExpandError::TooLarge {
        lib: Some(LibId(3)),
        limit: 10,
    };
    assert_eq!(
        lib.to_string(),
        "library lib_3 is too large to expand: the libraries up to it need more than 10 steps"
    );
    let prog = ExpandError::TooLarge {
        lib: None,
        limit: 10,
    };
    assert_eq!(
        prog.to_string(),
        "the program is too large to expand: it needs more than 10 steps"
    );
    assert_eq!(
        ExpandError::IndexOverflow {
            lib: Some(LibId(3))
        }
        .to_string(),
        "the expansion of library lib_3 has a de Bruijn index above 4294967295"
    );
    assert_eq!(
        ExpandError::IndexOverflow { lib: None }.to_string(),
        "the expansion of the program has a de Bruijn index above 4294967295"
    );
}
