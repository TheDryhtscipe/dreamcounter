#!/usr/bin/env bash
# Names the workspace packages whose tests a set of changed files can
# affect, so that scripts/gate.sh can leave out the tests of the others.
#
#   scripts/affected-packages.sh < paths
#
# Reads paths, one per line, relative to the repository root. Prints `all`,
# or the names of the affected packages, one per line, sorted. It prints
# nothing if no path can affect a test.
#
# A path under docs/ affects nothing: no package reads those files. A path
# under crates/<dir>/, where <dir> is a workspace package, changes that
# package. Any other path gives `all`: the workspace manifest, the lock
# file, the toolchain, the scripts, the CI workflow, and a directory under
# crates/ that is not a package now (one that was deleted, say). The
# affected packages are the changed ones and every workspace package that
# depends on one of them, directly or through others, as a normal, build
# or dev dependency.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)

# One line per workspace package: its name and its directory under the root.
members=$(cargo tree --workspace --locked --depth 0 --prefix none |
    sed -n 's|^\([^ ]*\) v[^ ]* (\(.*\))$|\1 \2|p' |
    while read -r name dir; do
        echo "$name ${dir#"$root"/}"
    done)
if [[ -z "$members" ]]; then
    echo "affected-packages: cargo tree names no workspace package" >&2
    exit 1
fi

changed=()
# The last line may lack its newline.
while IFS= read -r path || [[ -n "$path" ]]; do
    [[ -z "$path" ]] && continue
    if [[ "$path" == docs/* ]]; then
        continue
    fi
    found=""
    while read -r name dir; do
        if [[ "$path" == "$dir"/* ]]; then
            found="$name"
        fi
    done <<<"$members"
    if [[ -z "$found" ]]; then
        echo all
        exit 0
    fi
    changed+=("$found")
done

if [[ ${#changed[@]} -eq 0 ]]; then
    exit 0
fi
for name in "${changed[@]}"; do
    # The package and every package that depends on it. The lines of
    # workspace packages are the ones with a path under the root.
    cargo tree --workspace --locked --invert "$name" --prefix none \
        --edges normal,build,dev |
        while read -r dependent _ dir _; do
            if [[ "$dir" == "($root/"* ]]; then
                echo "$dependent"
            fi
        done
done | sort -u
