# Release and distribution

`hermiferro` ships through two channels from one pure-Rust codebase backed by `colmat 0.34.0`:

1. **crates.io (`hermiferro`):** Rust library crate and CLI (`cargo install hermiferro --locked`).
2. **GitHub Releases (`v*` tags):** Prebuilt stripped CLI and C ABI shared libraries (`libhermiferro.dylib`, `libhermiferro.so`, `hermiferro.dll`), `Artifacts.toml` (`lazy = true`), and `SHA256SUMS.txt`.

## Platform archives

Tagging a release (`git tag -a v0.1.1 -m "hermiferro v0.1.1" && git push origin v0.1.1`) triggers `.github/workflows/release.yml`, which builds and smoke-tests four targets:

- `aarch64-apple-darwin` (macOS arm64, `ffi,native-lapack`, system Accelerate, `@rpath/libhermiferro.dylib`)
- `x86_64-apple-darwin` (macOS x86_64, `ffi,native-lapack`, system Accelerate, `@rpath/libhermiferro.dylib`)
- `x86_64-unknown-linux-gnu` (Ubuntu 22.04 glibc, `ffi`, pure-Rust `colmat`, zero OpenBLAS dependency)
- `x86_64-pc-windows-msvc` (Windows x86_64, `ffi`, pure-Rust `colmat`, `.tar.gz` and `.zip`)

Verify downloaded archives against `SHA256SUMS.txt`:

```sh
shasum -a 256 -c SHA256SUMS.txt
```

## Local verification before tagging

```sh
make check FEATURES=ffi
make ffi-smoke FEATURES=ffi
make ffi-smoke FEATURES=ffi,native-lapack
PYTHONPATH=tools python3 -m unittest test_generate_artifacts_toml
cargo package --locked -j1
```
