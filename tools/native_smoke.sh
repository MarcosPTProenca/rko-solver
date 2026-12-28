#!/bin/sh
set -eu

runtime_image=debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c
build_image=rust:1.90-slim-bookworm@sha256:64232e656c058f4468e8d024e990acff04f0fd5a5c0a88a574dc37773d7325c9

if [ "$#" -ne 2 ]; then
    echo 'usage: tools/native_smoke.sh ARCHIVE PUSHED_CORE_REVISION' >&2
    exit 2
fi
tools=$(cd "$(dirname "$0")" && pwd)
payload=$(mktemp -d)
trap 'rm -rf "$payload"' EXIT
cp "$1" "$1.sha256" "$tools/native_installed.sh" "$payload/"
chmod -R u=rwX,go=rX "$payload"

run() {
    docker run --rm --user "$(id -u):$(id -g)" -v "$payload:/payload:ro" "$@"
}

run --network none "$runtime_image" sh /payload/native_installed.sh runtime
run -e CORE_REVISION="$2" "$build_image" sh /payload/native_installed.sh authoring
