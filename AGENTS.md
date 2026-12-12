# AGENTS.md

Read `README.md` and use the toolchain pinned in `rust-toolchain.toml`. Follow the sibling `tashkeel-rs` and `tahweel-rs` workspace conventions: the root package is `waraqa-cli`, the binary is `waraqa`, and reusable code lives in `crates/waraqa`.

Keep `unsafe_code = "forbid"`, synchronous bounded CPU inference suitable for blocking workers, pinned SHA-256 model artifacts, and `load_with_environment` compatibility with `tashkeel`'s pinned `ort` version. Never commit model weights or credentials.

Run `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, and `cargo test --workspace --locked` before handing off changes. Run opt-in real-model tests with `--ignored --test-threads=1` when ONNX Runtime and verified model files are available.
