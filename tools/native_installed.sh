#!/bin/sh
set -eu

for interpreter in python python3; do
    if command -v "$interpreter"; then
        echo "error: $interpreter is present in the test image" >&2
        exit 1
    fi
done

(cd /payload && sha256sum -c ./*.sha256)
mkdir /tmp/install
tar -xzf /payload/*.tar.gz -C /tmp/install
package=$(echo /tmp/install/*)
cd /tmp
cat "$package/VERSION"

now() {
    date +%s%3N
}

solve_and_verify() {
    "$1" solve --instance "$2" --seed 7 --max-evaluations 2000 --threads 1 > /tmp/solution.json
    "$1" verify --instance "$2" --solution /tmp/solution.json
}

expect_core() {
    grep -qF "\"git_revision\":\"${1:?missing core revision}\"" /tmp/solution.json
}

expect_usage_error() {
    status=0
    "$@" > /tmp/stdout 2> /tmp/stderr || status=$?
    if [ "$status" -ne 2 ] || [ -s /tmp/stdout ]; then
        echo "error: expected a usage error from: $*" >&2
        exit 1
    fi
    head -n 1 /tmp/stderr
}

runtime() {
    "$package/bin/rko" --help
    expect_usage_error "$package/bin/rko" solve
    expect_usage_error "$package/bin/rko-knapsack" solve --algorithms SA
    revision=$(sed -n 's/^revision=//p' "$package/VERSION")
    for family in knapsack tsp; do
        for instance in "$package/instances/$family"/*; do
            started=$(now)
            solve_and_verify "$package/bin/rko-$family" "$instance"
            echo "runtime_milliseconds $family $(basename "$instance") $(($(now) - started))"
            expect_core "$revision"
        done
    done
}

authoring() {
    export CARGO_HOME=/tmp/cargo
    for family in knapsack tsp; do
        rm -rf "$CARGO_HOME"
        started=$(now)
        "$package/bin/rko" new "/tmp/my-$family" --family "$family" --core-rev "$CORE_REVISION"
        building=$(now)
        cargo build --release --locked --manifest-path "/tmp/my-$family/Cargo.toml"
        built=$(now)
        for instance in "/tmp/my-$family/instances"/*; do
            solve_and_verify "/tmp/my-$family/target/release/my-$family" "$instance"
            expect_core "$CORE_REVISION"
        done
        finished=$(now)
        echo "cold_build_milliseconds $family $((built - building))"
        echo "end_to_end_milliseconds $family $((finished - started))"
        cargo test --release --locked --manifest-path "/tmp/my-$family/Cargo.toml"
    done
}

"$1"
