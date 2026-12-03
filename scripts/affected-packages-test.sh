#!/usr/bin/env bash
# Tests scripts/affected-packages.sh against this workspace. Each check
# gives paths and says what the answer must be: exactly, or which packages
# it must and must not name. The checks rely on these facts of the
# workspace: dc-propose depends on dc-mcp, dc-mcp on dc-tasks, dc-tasks on
# dc-core, and neither dc-tasks nor dc-core depends on dc-mcp. dc-tasks
# depends on dc-surface only as a dev dependency.
set -euo pipefail
cd "$(dirname "$0")/.."
failures=0

fail() {
    echo "FAIL: $1" >&2
    failures=$((failures + 1))
}

# answer <path>...: the script's answer to those paths, on one line.
answer() {
    printf '%s\n' "$@" | scripts/affected-packages.sh | tr '\n' ' ' | sed 's/ $//'
}

# exactly <want> <path>...
exactly() {
    local want="$1" got
    shift
    got=$(answer "$@")
    if [[ "$got" != "$want" ]]; then
        fail "paths ($*): got '$got', not '$want'"
    fi
}

# names <with> <without> <path>...: the answer has each package of <with>
# and none of <without>, and is not `all`.
names() {
    local with="$1" without="$2" got p
    shift 2
    got=" $(answer "$@") "
    if [[ "$got" == " all " ]]; then
        fail "paths ($*): got 'all'"
    fi
    for p in $with; do
        [[ "$got" == *" $p "* ]] || fail "paths ($*): '$got' lacks $p"
    done
    for p in $without; do
        [[ "$got" != *" $p "* ]] || fail "paths ($*): '$got' has $p"
    done
}

# A package's own files, and the packages that depend on it.
names "dc-mcp dc-propose" "dc-tasks dc-core dc-eval" crates/dc-mcp/src/lib.rs
names "dc-propose" "dc-mcp dc-tasks dc-core" crates/dc-propose/src/main.rs
names "dc-tasks dc-mcp dc-propose" "dc-core dc-eval" crates/dc-tasks/tests/chains.rs
names "dc-core dc-tasks dc-mcp dc-propose" "" crates/dc-core/src/lib.rs
# A dev dependency counts: the tests of dc-tasks use dc-surface.
names "dc-surface dc-tasks" "dc-core" crates/dc-surface/src/lib.rs
# Several packages: the answer covers each.
names "dc-bench dc-propose" "dc-mcp dc-tasks" crates/dc-bench/src/main.rs crates/dc-propose/Cargo.toml
# docs/ affects nothing, alone or beside a package.
exactly "" docs/decisions/a.md
exactly "" docs/a.md docs/guides/b.md
names "dc-propose" "dc-mcp" docs/a.md crates/dc-propose/src/main.rs
# No path, and blank lines.
exactly ""
exactly "" ""
# Anything else is `all`, alone or beside a package or docs/.
exactly all Cargo.toml
exactly all Cargo.lock
exactly all rust-toolchain.toml
exactly all scripts/gate.sh
exactly all .github/workflows/ci.yml
exactly all README.md
exactly all crates/dc-propose/src/main.rs Cargo.lock
exactly all docs/a.md Cargo.lock
# Under crates/ but in no package.
exactly all crates/no-such-package/src/lib.rs
exactly all crates/dc-mcp
exactly all crates/dc-mcp-other/src/lib.rs
# Not the docs/ at the root.
names "dc-mcp" "" crates/dc-mcp/docs/a.md
exactly all docsx/a.md
# A last line without its newline still counts.
got=$(printf 'docs/a.md\nCargo.lock' | scripts/affected-packages.sh)
[[ "$got" == all ]] || fail "a last line without a newline: got '$got', not 'all'"

# If cargo fails, even after it prints a line, the script fails.
stub=$(mktemp -d)
trap 'rm -rf "$stub"' EXIT
real=$(command -v cargo)
cat >"$stub/cargo" <<STUB
#!/usr/bin/env bash
"$real" "\$@" | head -n 1
exit 1
STUB
chmod +x "$stub/cargo"
if got=$(echo crates/dc-core/src/lib.rs | PATH="$stub:$PATH" scripts/affected-packages.sh 2>/dev/null); then
    fail "cargo failed: got '$got', not a failure"
fi

if [[ "$failures" -ne 0 ]]; then
    echo "affected-packages-test: $failures failures" >&2
    exit 1
fi
echo "affected-packages-test: ok"
