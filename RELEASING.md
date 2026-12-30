# Releases

Merging code publishes nothing. Every release needs the owner's separate authorization (#108).
One native release exists: the [`rko-v0.1.0` pre-release](https://github.com/MarcosPTProenca/rko-solver/releases/tag/rko-v0.1.0), built from `f9bceda`, a GitHub
release with an unsigned archive for Linux x86_64 and no support or compatibility guarantee.

Earlier Python prereleases stay on [PyPI](https://pypi.org/project/rko-solver/) and are not
changed. Their release procedure is preserved at revision
[`284653b`](https://github.com/MarcosPTProenca/rko-solver/blob/284653b/RELEASING.md).

Before a later release the owner confirms: distribution channel, version scheme, signing,
supported targets and support policy. The candidate then needs:

- a clean commit built by `tools/native_release.sh`;
- `tools/native_smoke.sh ARCHIVE REVISION` on images without Python;
- a current `engines/NATIVE_THIRD_PARTY_LICENSES.txt` and reviewed `NOTICE`;
- a changelog entry that lists breaking changes.
