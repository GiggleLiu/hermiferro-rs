# Release and distribution (`v0.1.0`)

`hermiferro` ships through two distribution channels from the same pure-Rust codebase backed by `colmat 0.34.0`:

1. **crates.io (`hermiferro`):** Rust library crate and CLI (`cargo install hermiferro --locked`).
2. **GitHub Releases (`v*` tags):** Prebuilt stripped CLI and C ABI shared libraries (`libhermiferro.dylib`, `libhermiferro.so`, `hermiferro.dll`) plus a ready-to-use Julia `Artifacts.toml` (`lazy = true`) consumed by `NCTSSoS.Hermiferro`.

## Platform archives and `Artifacts.toml`

Tagging a release (`git tag -a v0.1.0 -m "hermiferro v0.1.0" && git push origin v0.1.0`) runs `.github/workflows/release.yml`, which builds and smoke-tests all four targets:

- `aarch64-apple-darwin` (macOS arm64, `ffi,experimental-projection,native-lapack`, system Accelerate, `@rpath/libhermiferro.dylib`)
- `x86_64-apple-darwin` (macOS x86_64, `ffi,experimental-projection,native-lapack`, system Accelerate, `@rpath/libhermiferro.dylib`)
- `x86_64-unknown-linux-gnu` (Ubuntu 22.04 glibc, `ffi,experimental-projection`, pure-Rust `colmat`, zero OpenBLAS dependency)
- `x86_64-pc-windows-msvc` (Windows x86_64, `ffi,experimental-projection`, pure-Rust `colmat`, packaged as both `.tar.gz` for Julia `Pkg.Artifacts` and `.zip` for Windows CLI users)

The workflow invokes `tools/generate_artifacts_toml.py` across all four `.tar.gz` archives to compute exact `sha256` and `git-tree-sha1` hashes, attaches `Artifacts.toml` and `SHA256SUMS.txt` to the GitHub Release, and verifies CLI execution and C ABI smoke tests (`tools/test_ffi_library.py`) on native runners.

Verify `SHA256SUMS.txt` before extracting any manual download:

```sh
shasum -a 256 -c SHA256SUMS.txt
```

## Julia (`NCTSSoS.Hermiferro`) integration

`NCTSSoS.Hermiferro` inside [NCTSSoS.jl](https://github.com/QuantumSOS/NCTSSoS.jl) resolves `libhermiferro` in order:

1. Explicit `library_path` attribute or constructor keyword.
2. `ENV["HERMIFERRO_LIBRARY"]` (developer escape hatch for local `cargo build --release` builds).
3. Lazy `Artifacts.toml` entry (`hermiferro`, `lazy = true`), which automatically fetches the ~2.1 MiB release tarball from GitHub Releases on first solve.

## Local verification before tagging

```sh
make check-all
make ffi-smoke FEATURES=ffi
make ffi-smoke FEATURES=ffi,native-lapack
make docs FEATURES=ffi,experimental-projection,native-lapack
PYTHONPATH=tools python3 -m unittest test_collect_notices test_generate_artifacts_toml
cargo package --locked -j1
```

Dependency notice regeneration uses `tools/collect_notices.py` against `cargo metadata --locked --all-features --format-version 1`. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for upstream license details.
