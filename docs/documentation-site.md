# Building and publishing the documentation

[Documentation index](index.md) · [Development status](status.md) ·
[Contributor guidelines](https://github.com/MarcosPTProenca/rko-solver/blob/main/CONTRIBUTING.md)

The website uses **mdBook** with its built-in theme and search. The maintained `docs/*.md` pages are
the single source for both GitHub readers and the site. No theme fork, custom JavaScript, backend or
account service is required. This is one **development** site, not versioned stable-release
documentation.

## Build and preview

From the repository root:

```bash
cargo install mdbook --locked --version 0.5.4
cargo xtask docs
mdbook serve
```

`cargo xtask docs` stages the public pages in `target/docs-source`, builds `site/` and checks it. Both
directories are ignored by Git. `mdbook serve` reports its local address, normally
`http://localhost:3000/`, and rebuilds from the staged pages; run `cargo xtask docs --stage` after
editing a page. Stop with Ctrl+C. Building or running RKO does **not** need mdBook.

## What may be published

`docs/SUMMARY.md` is the navigation and the explicit publication allowlist. Only the pages it lists are
staged, so nothing else under `docs/` reaches the site or its search index: ignored Markdown, plans,
audits, datasets, JSON and local reports stay out. A tracked page that it does not list fails the
build. Do not add a report demo or dataset without separately reviewing its content and provenance.

Links to repository files outside `docs/` deliberately point to the public GitHub
repository: CONTRIBUTING, NOTICE, benchmark references, source files and workflow
files are **not copied into the website**. Avoid `../README.md` or similar escaping
site links. Use maintained documentation links or deliberate repository URLs.

Staging also adds a development warning to every page, using the version from
`engines/rust/rko-core/Cargo.toml`. It points to source installation and to support and release
limitations. It must never imply that main equals a published stable release.

## Validation

```bash
cargo test -p xtask docs
cargo xtask docs
```

The tests stage a repository with private local files and verify that they never reach the site. The
build then resolves every local link, asset and anchor of the rendered pages under `/rko-solver/`, not
merely `/`, and fails on any mdBook warning. External links are deliberate references, not a promise of
perpetual availability.

`book.toml` redirects the addresses of the earlier site, such as `/rko-solver/status/`, to the current
ones, such as `/rko-solver/status.html`.

Existing library CI continues to execute the maintained quickstart/README/adapter/
validation/diagram examples. Building the website itself does **not** execute code
fences, profiling experiments, solver runs or user callbacks.

## Deployment and owner setup

The development site is published at [RKO documentation](https://marcosptproenca.github.io/rko-solver/).
Repository or Pages-path changes must keep `book.toml`, README, project metadata
and subpath tests synchronized. A successful deployment does not imply a stable
package release. Pages settings remain owner-controlled.

For a first deployment in a new repository or fork, the owner must:

1. Open **Settings → Pages → Build and deployment → Source: GitHub Actions**.
2. Confirm the `github-pages` environment permits protected `main` deployments;
   add required reviewers if desired. This workflow never deploys a PR branch.
3. Merge the documentation PR, or run the **Documentation** workflow manually on
   **main** after enabling Pages. Watch its build and deployment jobs.
4. Open the successful deployment URL and verify navigation/search and the development
   warning under the configured project path. Keep the verified URL in README and
   crate metadata synchronized. Do not invent a stable release or an install command.

The workflow builds/checks PRs with read-only repository permissions. Only its
main-only deployment job requests `pages: write` and `id-token: write`, uses the
`github-pages` environment, and configures/deploys the uploaded Pages artifact.
Reviewed Node-24-compatible official actions are pinned to commit SHAs. No personal
access token, `gh-pages` force push or long-lived publishing credential is needed.
The configuration action does not auto-enable Pages; missing owner setup should
produce an explicit deployment failure, not a falsely advertised live site.

## Recover a bad deployment

Fix or revert the offending source/configuration through a normal PR; merging to
main rebuilds and redeploys the site. Alternatively dispatch the workflow on main
after a known-good revert. Preserve Git history rather than rewriting a publishing
branch. If owner approval is enabled, approve the `github-pages` environment after
review. Owner-controlled unpublishing remains a Pages setting, not an automated
operation in this repository.

Custom domains, translated/versioned documentation, API documentation, a web
playground and public report demos are intentionally deferred. Package publishing,
and licensing confirmation remain separate plans.
