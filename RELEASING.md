# Releases

Nothing in the Rust product is published, and merging code publishes nothing. A release needs
the owner's separate authorization (#108).

Earlier Python prereleases stay on [PyPI](https://pypi.org/project/rko-solver/) and are not
changed. Their release procedure is preserved at revision
[`284653b`](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/RELEASING.md).

Before a first native release the owner decides: distribution channel, version scheme, signing,
supported targets and support policy. The candidate then needs:

- a clean commit built by `tools/native_release.sh`;
- `tools/native_smoke.sh ARCHIVE REVISION` on images without Python;
- a current `engines/NATIVE_THIRD_PARTY_LICENSES.txt` and reviewed `NOTICE`;
- a changelog entry that lists breaking changes.
