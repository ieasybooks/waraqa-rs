# waraqa-rs

Fast, offline Arabic OCR for modern and classical (*turath*) printed books in pure Rust, powered by [Waraqa v1](https://huggingface.co/ieasybooks-org/waraqa) ONNX models on CPU.

- **Pure safe Rust (`unsafe_code = "forbid"`):** Zero OpenCV or Python dependencies. Dynamically loads CPU ONNX Runtime (API 31, `ort = "=2.0.0-rc.15"`).
- **Shared runtime ready:** Exposes `Waraqa::load_with_environment` so multi-model binaries like [arabi.tools](https://github.com/ieasybooks/arabi.tools) can share one ONNX Runtime `Environment` alongside [`tashkeel-rs`](https://github.com/ieasybooks/tashkeel-rs).
- **Pinned, SHA-256 verified models:** Uses Waraqa `v1` (`24.3 MB` FP16 weights or `14.4 MB` INT8) plus PP-OCRv5 DBNet line detection (`4.8 MB`) with Arabic RTL, two-page spread, multi-column, and 90°/270° auto-orientation support.

## Library usage

```rust
use std::path::Path;
use waraqa::{InferenceOptions, Model, Waraqa, models};

let model_dir = models::ensure(Model::V1, Path::new("/tmp/waraqa-cache"))?;
let mut ocr = Waraqa::load(Model::V1, &model_dir, &InferenceOptions::default())?;
let image = image::open("page.png")?;
let page = ocr.recognize_page(&image)?;
println!("{}", page.text());
```

## CLI usage

```sh
# Download and verify pinned v1 ONNX models
waraqa --download

# Read a scanned Arabic page image
waraqa page.png

# Read a single text line with the 14.4 MB INT8 model
waraqa --model v1-int8 --line line.png
```

Set `ORT_DYLIB_PATH` (or `--ort-library`) to your ONNX Runtime 1.31+ shared library, or place `libonnxruntime.so` / `libonnxruntime.dylib` / `onnxruntime.dll` beside the executable.

## Verification

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

Real-model tests are marked `#[ignore]` and run when `ORT_DYLIB_PATH` and `WARAQA_TEST_MODEL_DIR` are set:

```sh
cargo test --workspace --locked -- --ignored --test-threads=1
```

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Built on the Python [Waraqa](https://github.com/ieasybooks/waraqa) release and [Ketab OCR](https://github.com/iw4p/ketab-ocr) (Apache-2.0).
