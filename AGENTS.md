# Working on hermiferro-rs

Read `README.md` for engine selection and `docs/input-format.md` for matrix coordinates. The unified native pure-Rust HSD-IPM engine lives in `src/ipm/` and `src/general.rs`, with block-Schur KKT solvers in `src/structured_kkt.rs`, `src/block_kkt.rs`, `src/hermitian_kkt.rs`, and `src/schur.rs`. The Hermitian projection solver lives in `src/projection.rs` and `src/projection/`. The four-site NCTSSoS reproduction commands are in `benchmarks/hubbard/README.md`.

Run `make check` for the portable backend. Run `make check FEATURES=native-lapack` on a documented native target. `make docs` and `make package` verify the documentation and Cargo archive. Use one build job on this development machine. Do not run builds or numerical audits concurrently with benchmark timing.

Use one checkout per repository in this workspace. Keep experiments on Git branches, and preserve unfinished changes before switching branches. Do not create extra clones or worktrees for parallel tasks. Agents may review source concurrently, but coordinate edits and run builds and numerical work serially.

Keep original benchmark inputs, certificate checks and tolerances fixed during comparisons. Retain failures and bind evidence to the exact source and binaries. A passing internal solver status does not replace independent conic and polynomial verification. Experimental improvements need separate evidence before changing the default.

Package only the declared release contents. Keep solver license credentials, cloud credentials, reference clones, build caches and local benchmark results out of tracked source and source archives.
