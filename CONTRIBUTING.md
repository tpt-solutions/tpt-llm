# Contributing

Issues and pull requests are both welcome. For a larger change, open an issue first so the design can be agreed.

Before opening a pull request, run the same checks CI runs:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check licenses bans sources
```

Contributions are licensed `MIT OR Apache-2.0`. No C/C++ build dependencies and no Apache-only crates: `cargo deny` enforces this. Add a test for every behaviour you change. Numerical code should come with a finite-difference or reference check, as the existing autodiff and optimiser code does.

Security problems: see [SECURITY.md](SECURITY.md). Please do not report them in a public issue.
