# Security policy

## Supported versions

Security fixes apply to the latest `0.1.x` release on the `main` branch.

## Reporting a vulnerability

If you discover a memory-safety issue in the C ABI (`src/ffi.rs`), a panic across the FFI boundary, an unsafe deserialization bug, or any other security concern, please report it privately through GitHub Security Advisories on `GiggleLiu/hermiferro-rs` rather than opening a public issue.

Please include:

- A minimal reproducer (JSON input or C ABI call sequence) and build features used.
- Your OS, architecture, and Rust toolchain version.
- The observed failure (crash, sanitizers, or out-of-bounds access).

We aim to acknowledge reports within 7 days and coordinate a fix before public disclosure.
