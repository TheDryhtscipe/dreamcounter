#!/usr/bin/env bash
# Says which tests scripts/gate.sh runs: prints `all`, or the names of the
# packages to test, on one line.
#
# The packages are those scripts/affected-packages.sh names for the changed
# files: the files that differ from the merge base of HEAD and origin/main,
# committed or not, and the untracked files. A renamed file counts at its
# old path and at its new one.
#
# The answer is `all` if GATE_FULL=1 is set, if there is no merge base, if
# no changed file can affect a test, if affected-packages.sh says `all`,
# or if dc-tasks is affected. The named shards of scripts/test-shard.sh
# hold the slow tests, which are all in dc-tasks; gate.sh runs the shards
# only when it tests every package.
set -euo pipefail
cd "$(dirname "$0")/.."

SHARDED_PACKAGE=dc-tasks

if [[ "${GATE_FULL:-}" == 1 ]]; then
    echo all
    exit 0
fi
if ! base=$(git merge-base HEAD origin/main 2>/dev/null); then
    echo all
    exit 0
fi
differing=$(git diff --name-only --no-renames "$base")
untracked=$(git ls-files --others --exclude-standard)
packages=$(printf '%s\n%s\n' "$differing" "$untracked" | scripts/affected-packages.sh | tr '\n' ' ')
packages=${packages% }
if [[ -z "$packages" || "$packages" == all || " $packages " == *" $SHARDED_PACKAGE "* ]]; then
    echo all
    exit 0
fi
echo "$packages"
