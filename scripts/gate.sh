#!/usr/bin/env bash
# Local gate: the format and lint checks CI runs, and the tests the
# branch's changes can affect.
#
# The format and lint checks cover the whole workspace. CI runs every
# test. The gate runs the tests scripts/gate-packages.sh names: those of
# the packages the branch's changes can affect, or every test. GATE_FULL=1
# asks for every test.
#
# Every test: the shards of scripts/test-shard.sh, all at the same time, as
# CI runs them in parallel jobs. Each shard's output is kept in a file and
# printed whole, in the order the shards are listed, once that shard and
# those before it have ended. The gate waits for every shard, then fails if
# any shard failed.
#
# Some packages: `cargo test` on those packages, with no test left out.
set -euo pipefail
cd "$(dirname "$0")/.."
export RUSTFLAGS="-D warnings"
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked
scripts/affected-packages-test.sh
scripts/gate-packages-test.sh

packages=$(scripts/gate-packages.sh)
if [[ "$packages" != all ]]; then
    read -r -a names <<<"$packages"
    args=()
    for name in "${names[@]}"; do args+=(-p "$name"); done
    echo "gate: testing only ${names[*]}; GATE_FULL=1 tests every package"
    cargo test --locked "${args[@]}"
    echo "gate: passed for ${names[*]}"
    exit 0
fi
echo "gate: testing every package"
# Build once, so that the shards do not wait on each other's builds.
cargo test --workspace --locked --no-run

list=$(scripts/test-shard.sh --list)
read -r -a shards <<<"$(tr -d '[]"' <<<"$list" | tr ',' ' ')"
if [[ ${#shards[@]} -eq 0 ]]; then
    echo "gate: scripts/test-shard.sh --list names no shard: $list" >&2
    exit 1
fi

logs=$(mktemp -d)
pids=()
# A gate that ends early stops the shards that have not ended. Each shard
# is the leader of a process group of its own (setsid), so that its cargo
# and its test binaries stop with it. To stop the gate, send it SIGINT,
# SIGTERM or SIGHUP. SIGKILL leaves the shards running, as does a signal to
# the gate's process group alone.
stop_shards() {
    for pid in "${pids[@]}"; do
        if [[ -n "$pid" ]]; then
            kill -- "-$pid" 2>/dev/null || true
        fi
    done
    rm -rf "$logs"
}
trap stop_shards EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for shard in "${shards[@]}"; do
    setsid scripts/test-shard.sh "$shard" >"$logs/$shard" 2>&1 &
    pids+=("$!")
done

failed=()
for i in "${!shards[@]}"; do
    shard="${shards[$i]}"
    status=0
    wait "${pids[$i]}" || status=$?
    # It has ended: its process id may now be another process's.
    pids[i]=""
    echo "==== shard $shard: exit status $status ===="
    cat "$logs/$shard"
    if [[ "$status" -ne 0 ]]; then
        failed+=("$shard")
    fi
done
if [[ ${#failed[@]} -ne 0 ]]; then
    echo "gate: failed shards: ${failed[*]}" >&2
    exit 1
fi
echo "gate: every shard passed: ${shards[*]}"
