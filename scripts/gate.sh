#!/usr/bin/env bash
# Local gate: the same checks CI runs.
#
# The tests run as the shards of scripts/test-shard.sh, all at the same
# time, as CI runs them in parallel jobs. Together the shards run every
# test of `cargo test --workspace --locked`. Each shard's output is kept in
# a file and printed whole, in the order the shards are listed, once that
# shard and those before it have ended. The gate waits for every shard,
# then fails if any shard failed.
set -euo pipefail
cd "$(dirname "$0")/.."
export RUSTFLAGS="-D warnings"
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked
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
