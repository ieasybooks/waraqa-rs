# waraqa

Pure-Rust CPU inference library for [Waraqa v1](https://huggingface.co/ieasybooks-org/waraqa) Arabic OCR (`models/v1.onnx`, `models/v1-int8.onnx`, and `book/lines.onnx`).

## Usage

```rust
use std::path::Path;
use waraqa::{InferenceOptions, Model, Waraqa, models};

let model_dir = models::ensure(Model::V1, Path::new("/tmp/waraqa-cache"))?;
let mut ocr = Waraqa::load(Model::V1, &model_dir, &InferenceOptions::default())?;
let image = image::open("page.png")?;
let page = ocr.recognize_page(&image)?;
println!("{}", page.text());
```

See the [waraqa-rs repository](https://github.com/ieasybooks/waraqa-rs) for CLI usage, ONNX Runtime provisioning, and verification instructions.
