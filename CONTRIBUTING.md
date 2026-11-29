# Contributing to hermiferro

Thank you for your interest in contributing to `hermiferro`.

## Development setup

- Rust 1.98 or newer (`rustfmt` and `clippy` components installed).
- Python 3.10 or newer (standard library only for FFI smoke tests).
- Optional: Typst 0.15+ and `matplotlib` / `numpy` for rebuilding the PDF manuals and release site.

## Running checks locally

Use `-j1` when building on memory-constrained machines:

```sh
cargo fmt --package hermiferro -- --check
cargo clippy --locked -j1 --all-targets -- -D warnings
cargo clippy --locked -j1 --all-targets --features ffi,experimental-projection,native-lapack -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked -j1 --no-deps --features ffi,experimental-projection,native-lapack
cargo test --locked -j1
cargo test --locked -j1 --features ffi,experimental-projection,native-lapack
make ffi-smoke FEATURES=ffi
```

## Pull request guidelines

1. Keep changes focused and add regression tests covering numerical edge cases or FFI contract changes.
2. Never relax original-data residual validation (`primal_affine`, `dual_affine`, `relative_gap`, `complementarity`, and primal/dual cone violations).
3. Do not commit compiled binaries, personal benchmark scratch outputs, or solver license files.
4. All contributions are licensed under Apache-2.0 (see [LICENSE](LICENSE)).
