//! Fast, offline Arabic OCR for modern and classical (*turath*) printed books on CPU.
//!
//! Uses dynamically loaded ONNX Runtime (API 31) to run Waraqa v1 (`24.3 MB` FP16 weights
//! or `14.4 MB` INT8) together with PP-OCRv5 `DBNet` line detection (`4.8 MB`) and Arabic
//! RTL/spread/multi-column reading order.

mod bidi;
mod error;
mod inference;
pub mod models;
mod order;
mod preprocess;
mod runtime;
mod text_lines;

pub use error::{Error, Result};
pub use inference::{
    InferenceOptions, LineCrop, LineResult, PageProgress, PageResult, Recognition, Waraqa,
};
pub use models::{Model, ModelFile};
pub use order::Box2D;
pub use preprocess::into_grayscale;
