//! Error types for the `waraqa` OCR library.

use thiserror::Error;

/// Result alias for `waraqa` operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned while loading models, validating options, or running OCR.
#[derive(Debug, Error)]
pub enum Error {
    /// Filesystem or I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Image decoding or encoding failure.
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    /// Missing, corrupt, or invalid pinned model files.
    #[error("model error: {0}")]
    Model(String),
    /// ONNX Runtime initialization, shape validation, or execution failure.
    #[error("inference error: {0}")]
    Inference(String),
    /// Invalid caller options or input arguments.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}
