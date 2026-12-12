//! Fast, offline Arabic OCR for modern and classical (*turath*) printed books on CPU.
//!
//! Uses ONNX Runtime (API 31, dynamically loaded) to run Waraqa v1 (`24.3 MB` FP16 weights
//! or `14.4 MB` INT8) together with PP-OCRv5 `DBNet` line detection (`4.8 MB`) and Arabic
//! RTL/spread/multi-column reading order.

pub mod bidi;
mod error;
mod inference;
pub mod models;
pub mod order;
pub mod preprocess;
mod runtime;
pub mod text_lines;

pub use error::{Error, Result};
pub use inference::{InferenceOptions, LineResult, PageProgress, PageResult, Recognition, Waraqa};
pub use models::{LINES_FILE, Model, ModelFile, V1_INT8_READER_FILE, V1_READER_FILE};
pub use order::Box2D;
