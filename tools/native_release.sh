#!/bin/sh
set -eu

image=rust:1.90-slim-bookworm@sha256:64232e656c058f4468e8d024e990acff04f0fd5a5c0a88a574dc37773d7325c9

if [ "$#" -ne 1 ]; then
    echo 'usage: tools/native_release.sh OUTPUT_DIRECTORY' >&2
    exit 2
fi
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
changes=$(git -C "$root" status --porcelain)
if [ -n "$changes" ]; then
    echo 'error: the release is built from a commit; commit or remove the pending changes' >&2
    exit 1
fi
revision=$(git -C "$root" rev-parse HEAD)
epoch=$(git -C "$root" log -1 --format=%ct)
mkdir -p "$1"
output=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
source="$work/source"
mkdir "$source"
git -C "$root" archive --output "$work/source.tar" "$revision"
tar -xf "$work/source.tar" -C "$source"
chmod -R u=rwX,go=rX "$source"
docker run --rm --user "$(id -u):$(id -g)" \
    -v "$source:/src:ro" -v "$output:/out" \
    -e RKO_CORE_REVISION="$revision" -e SOURCE_DATE_EPOCH="$epoch" \
    "$image" sh /src/tools/native_package.sh
