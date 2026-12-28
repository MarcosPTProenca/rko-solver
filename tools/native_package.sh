#!/bin/sh
set -eu

export CARGO_HOME=/tmp/cargo CARGO_TARGET_DIR=/tmp/target
umask 022
cd /src

cargo build --release --locked -p rko-cli
for family in knapsack tsp; do
    cargo build --release --locked --manifest-path "examples/native-$family/Cargo.toml"
done

version=$(cargo pkgid -p rko-cli)
version=${version##*[#@]}
core_version=$(cargo pkgid -p rko-core)
core_version=${core_version##*[#@]}
target=$(rustc --print host-tuple)
toolchain=$(rustc --version)
name="rko-$version-$target"
package="/tmp/$name"
rust_notices="$(rustc --print sysroot)/share/doc/rust"

mkdir -p "$package/bin" "$package/instances" "$package/licenses/rust"
for binary in rko rko-knapsack rko-tsp; do
    cp "$CARGO_TARGET_DIR/release/$binary" "$package/bin/"
done
for family in knapsack tsp; do
    cp -R "examples/native-$family/instances" "$package/instances/$family"
done
cp LICENSE NOTICE "$package/"
cp engines/NATIVE_THIRD_PARTY_LICENSES.txt "$package/THIRD_PARTY_LICENSES.txt"
cp -R "$rust_notices/COPYRIGHT-library.html" "$rust_notices/COPYRIGHT.html" "$rust_notices/licenses" \
    "$package/licenses/rust/"
{
    echo "version=$version"
    echo "revision=$RKO_CORE_REVISION"
    echo "core_version=$core_version"
    echo "target=$target"
    echo "toolchain=$toolchain"
} > "$package/VERSION"
chmod -R u=rwX,go=rX "$package"

tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
    -C /tmp -cf "/tmp/$name.tar" "$name"
gzip -n < "/tmp/$name.tar" > "/out/$name.tar.gz"
cd /out
sha256sum "$name.tar.gz" > "$name.tar.gz.sha256"
cat "$name.tar.gz.sha256"
