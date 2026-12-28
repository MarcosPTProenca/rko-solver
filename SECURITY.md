# Security policy

`rko-solver` is an alpha project maintained by one owner. Reports are handled on a best-effort
basis; there is no guaranteed response time.

## Supported versions

| Version | Security fixes |
| --- | --- |
| Development `main` | Yes |
| Published Python prereleases | No |

Fixes are not backported. See [installation and version boundaries](docs/installation.md) for how a
published package differs from `main`.

## Reporting a vulnerability

Report privately. If the repository's **Security** tab offers **Report a vulnerability**, use it.
If it does not, open a public issue that only asks for a private channel. Do not put exploit
details, affected data, credentials or tokens in that issue.

Please include the affected version or commit, the algorithms and thread count, a minimal
reproduction, and the impact you expect. Do not publish details until a fix is available or the
owner agrees to a disclosure date.

## Scope

In scope: vulnerabilities in `rko-core`, the command line, problem templates, the isolation of
`rko-evolve`, the build workflows and release archives.

Out of scope, by design (see [current limitations](docs/status.md)):

- A problem package is native code that you compile and run. Only build packages you trust.
- Decoder evolution is experimental. It reduces the risk of generated code but is not a service
  for hostile code.
