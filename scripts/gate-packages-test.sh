#!/usr/bin/env bash
# Tests scripts/gate-packages.sh. It copies the workspace's manifests,
# crates and scripts into a new repository in a temporary directory, with
# one commit that is also its origin/main, makes changes there, and checks
# the answer to each. The checks rely on these facts of the workspace:
# dc-propose depends on dc-mcp, dc-mcp on dc-tasks, and nothing depends on
# dc-propose or dc-bench.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -r Cargo.toml Cargo.lock rust-toolchain.toml crates scripts "$tmp"
cd "$tmp"
# Use the new repository even if the caller's environment names another
# (GIT_DIR and the like, as git sets them for its hooks).
# shellcheck disable=SC2046
unset $(command git rev-parse --local-env-vars)
git() { command git -c user.name=test -c user.email=test@example.invalid "$@"; }
git init -q
git add -A
git commit -q -m base
git update-ref refs/remotes/origin/main HEAD
base=$(git rev-parse HEAD)
failures=0

# Back to the base commit, with no other file and origin/main at the base.
reset() {
    git reset -q --hard "$base"
    git clean -q -f -d
    git update-ref refs/remotes/origin/main "$base"
}

# expect <want> <what> [VAR=value]: the answer is exactly <want>.
expect() {
    local want="$1" what="$2" got
    shift 2
    if ! got=$(env "$@" scripts/gate-packages.sh); then
        got="(it failed)"
    fi
    if [[ "$got" != "$want" ]]; then
        echo "FAIL: $what: got '$got', not '$want'" >&2
        failures=$((failures + 1))
    fi
}

expect all "no change"

echo "// a change" >>crates/dc-propose/src/main.rs
expect dc-propose "a file of dc-propose changed, not staged"
expect all "the same with GATE_FULL=1" GATE_FULL=1
expect dc-propose "the same with GATE_FULL=0" GATE_FULL=0
git add -A
expect dc-propose "the change staged"
git commit -q -m change
expect dc-propose "the change committed"
echo "// new" >crates/dc-bench/src/new.rs
expect "dc-bench dc-propose" "and an untracked file in dc-bench"
mkdir -p docs
echo new >docs/new.md
expect "dc-bench dc-propose" "and an untracked file in docs/"
echo "# a change" >>Cargo.toml
expect all "and the workspace manifest changed"

reset
mkdir -p docs
echo new >docs/new.md
expect all "only a file in docs/"

reset
echo "// a change" >>crates/dc-mcp/src/lib.rs
got=$(scripts/gate-packages.sh)
if [[ " $got " != *" dc-mcp "* || " $got " != *" dc-propose "* || " $got " == *" dc-tasks "* ]]; then
    echo "FAIL: a file of dc-mcp changed: got '$got'" >&2
    failures=$((failures + 1))
fi

reset
echo "// a change" >>crates/dc-tasks/src/lib.rs
expect all "a file of dc-tasks changed"

reset
git mv crates/dc-tasks/tests/sorted_order.rs crates/dc-bench/sorted_order.rs
git commit -q -m rename
expect all "a file moved out of dc-tasks into dc-bench"

reset
git mv crates/dc-bench/src/main.rs crates/dc-propose/src/moved.rs
git commit -q -m rename
expect "dc-bench dc-propose" "a file moved out of dc-bench into dc-propose"

reset
rm crates/dc-bench/src/main.rs
expect dc-bench "a file of dc-bench deleted, not staged"

reset
echo "// a change" >>crates/dc-propose/src/main.rs
git update-ref -d refs/remotes/origin/main
expect all "no origin/main"

# A failure of affected-packages.sh, even after it names a package, is a
# failure here.
reset
echo "// a change" >>crates/dc-propose/src/main.rs
printf '#!/usr/bin/env bash\ncat >/dev/null\necho dc-propose\nexit 1\n' >scripts/affected-packages.sh
if got=$(scripts/gate-packages.sh 2>/dev/null); then
    echo "FAIL: affected-packages.sh failed: got '$got', not a failure" >&2
    failures=$((failures + 1))
fi

if [[ "$failures" -ne 0 ]]; then
    echo "gate-packages-test: $failures failures" >&2
    exit 1
fi
echo "gate-packages-test: ok"
