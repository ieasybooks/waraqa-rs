//! Pinned Waraqa v1 ONNX model artifacts, SHA-256 verification, and atomic cache downloads.
//!
//! All functions in this module are synchronous and blocking. Async applications
//! should run them on a blocking worker or provision models ahead of time.

use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use sha2::{Digest, Sha256};

use crate::{Error, Result};

/// Supported Waraqa v1 reader model variants.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum Model {
    /// Default Waraqa v1 FP16-weight ONNX reader (`24.26 MB`, 0.000% CER delta vs FP32).
    #[default]
    V1,
    /// Optional Waraqa v1 per-tensor `QInt8` ONNX reader (`14.43 MB`, edge/single-thread).
    V1Int8,
}

impl Model {
    /// Stable model identifier used in cache directories, CLI flags, and configuration.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V1Int8 => "v1-int8",
        }
    }

    /// Filename of the reader ONNX checkpoint inside a verified model directory.
    pub const fn reader_filename(self) -> &'static str {
        reader_file(self).name
    }
}

impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Model {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "v1" => Ok(Self::V1),
            "v1-int8" => Ok(Self::V1Int8),
            _ => Err(Error::InvalidInput(format!(
                "unknown model {value:?}; expected v1 or v1-int8"
            ))),
        }
    }
}

/// A single pinned ONNX artifact belonging to a Waraqa release revision.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct ModelFile {
    /// Filename within the verified model directory.
    pub name: &'static str,
    /// Immutable HTTPS download URL pinned to an explicit Hugging Face tag.
    pub url: &'static str,
    /// Expected exact size in bytes.
    pub bytes: u64,
    /// Expected lowercase hex SHA-256 digest.
    pub sha256: &'static str,
}

/// Pinned PP-OCRv5 `DBNet` text-line detector (Apache-2.0, mirrored in `ieasybooks-org/waraqa@v1`).
pub const LINES_FILE: ModelFile = ModelFile {
    name: "lines.onnx",
    url: "https://huggingface.co/ieasybooks-org/waraqa/resolve/v1/book/lines.onnx",
    bytes: 4_826_590,
    sha256: "6e58ad7b36ebe196f8dfabc26bb5a47e2dde247d8aba0c084149a00ef67af85e",
};

/// Pinned Waraqa v1 FP16-weight reader (`models/v1.onnx`).
pub const V1_READER_FILE: ModelFile = ModelFile {
    name: "v1.onnx",
    url: "https://huggingface.co/ieasybooks-org/waraqa/resolve/v1/models/v1.onnx",
    bytes: 24_262_301,
    sha256: "4b365feb518204c465543c94174d839234c07d3f00444d1ed9b7d963ee3b65d5",
};

/// Pinned Waraqa v1 INT8 reader (`models/v1-int8.onnx`).
pub const V1_INT8_READER_FILE: ModelFile = ModelFile {
    name: "v1-int8.onnx",
    url: "https://huggingface.co/ieasybooks-org/waraqa/resolve/v1/models/v1-int8.onnx",
    bytes: 14_430_201,
    sha256: "37acb6288f5d557b0dbf16cbd864baa7aedd6cd10e630fbf8f4f2b5ce5b9f8a6",
};

const V1_FILES: &[ModelFile] = &[V1_READER_FILE, LINES_FILE];
const V1_INT8_FILES: &[ModelFile] = &[V1_INT8_READER_FILE, LINES_FILE];
const HEX: &[u8; 16] = b"0123456789abcdef";

/// Immutable model files required by a Waraqa model variant (reader + line detector).
pub const fn files(model: Model) -> &'static [ModelFile] {
    match model {
        Model::V1 => V1_FILES,
        Model::V1Int8 => V1_INT8_FILES,
    }
}

/// Reader-only artifact descriptor for a model variant.
pub const fn reader_file(model: Model) -> &'static ModelFile {
    match model {
        Model::V1 => &V1_READER_FILE,
        Model::V1Int8 => &V1_INT8_READER_FILE,
    }
}

/// Directory holding this pinned revision beneath a caller-selected cache root.
pub fn model_dir(model: Model, cache_root: &Path) -> PathBuf {
    cache_root.join("waraqa").join(model.as_str())
}

/// Verify both byte size and SHA-256 digest of every required model file (reader + line detector).
pub fn verify(model: Model, directory: &Path) -> Result<()> {
    for expected in files(model) {
        verify_file(&directory.join(expected.name), expected)?;
    }
    Ok(())
}

/// Verify only the reader ONNX checkpoint in `directory` (sufficient for line-only OCR).
pub fn verify_reader(model: Model, directory: &Path) -> Result<()> {
    let expected = reader_file(model);
    verify_file(&directory.join(expected.name), expected)
}

/// Return a verified cached model directory, downloading missing files atomically.
///
/// Corrupt existing files are reported without deleting user data. Downloads write
/// to a private staging directory and rename into place only after every digest passes.
#[cfg(feature = "download")]
pub fn ensure(model: Model, cache_root: &Path) -> Result<PathBuf> {
    use std::fs;
    use std::io::ErrorKind;
    use std::time::Duration;

    use reqwest::blocking::Client;

    let directory = model_dir(model, cache_root);
    if directory.exists() {
        verify(model, &directory)?;
        return Ok(directory);
    }
    let parent = directory
        .parent()
        .ok_or_else(|| Error::Model("invalid cache path".into()))?;
    fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".download-")
        .tempdir_in(parent)?;
    let client = Client::builder()
        .user_agent(concat!("waraqa-rs/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_mins(15))
        .build()
        .map_err(|error| Error::Model(error.to_string()))?;

    for expected in files(model) {
        download(&client, expected, &staging.path().join(expected.name))?;
    }
    match fs::rename(staging.path(), &directory) {
        Ok(()) => {
            let _ = staging.keep();
            Ok(directory)
        }
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty
            ) =>
        {
            verify(model, &directory)?;
            Ok(directory)
        }
        Err(error) => Err(error.into()),
    }
}

/// Verify a single model file against its expected byte count and SHA-256 digest.
pub fn verify_file(path: &Path, expected: &ModelFile) -> Result<()> {
    let mut file = File::open(path)
        .map_err(|error| Error::Model(format!("cannot open {}: {error}", path.display())))?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(Error::Model(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    if meta.len() != expected.bytes {
        return Err(Error::Model(format!(
            "{} has unexpected size {}; expected {} bytes. Use a fresh model directory",
            path.display(),
            meta.len(),
            expected.bytes
        )));
    }
    check_stream(
        &mut file,
        &mut std::io::sink(),
        expected,
        &path.display().to_string(),
    )
}

#[cfg(feature = "download")]
fn download(
    client: &reqwest::blocking::Client,
    expected: &ModelFile,
    destination: &Path,
) -> Result<()> {
    let mut response = client
        .get(expected.url)
        .send()
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|error| Error::Model(format!("failed to download {}: {error}", expected.url)))?;
    let mut file = File::create(destination)?;
    check_stream(&mut response, &mut file, expected, expected.name)?;
    file.flush()?;
    Ok(())
}

fn check_stream(
    reader: &mut impl Read,
    writer: &mut impl Write,
    expected: &ModelFile,
    label: &str,
) -> Result<()> {
    let mut digest = Sha256::new();
    let mut total = 0_u64;
    let mut buf = [0_u8; 16 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > expected.bytes {
            return Err(Error::Model(format!(
                "{label}: exceeded expected size of {} bytes",
                expected.bytes
            )));
        }
        digest.update(&buf[..n]);
        writer.write_all(&buf[..n])?;
    }
    if total != expected.bytes {
        return Err(Error::Model(format!(
            "{label}: unexpected size {total}; expected {} bytes",
            expected.bytes
        )));
    }
    let actual = hex_digest(&digest.finalize());
    if actual != expected.sha256 {
        return Err(Error::Model(format!(
            "{label}: SHA-256 mismatch: got {actual}, expected {}",
            expected.sha256
        )));
    }
    Ok(())
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_file_rejects_missing_wrong_size_and_hash_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.onnx");
        let expected = ModelFile {
            name: "sample.onnx",
            url: "https://example.invalid/sample.onnx",
            bytes: 5,
            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        };
        assert!(verify_file(&missing, &expected).is_err());

        let path = dir.path().join("sample.onnx");
        std::fs::write(&path, b"hello").unwrap();
        verify_file(&path, &expected).unwrap();

        let bad_hash = ModelFile {
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            ..expected
        };
        let err = verify_file(&path, &bad_hash).unwrap_err().to_string();
        assert!(err.contains("SHA-256 mismatch"), "{err}");
        assert_eq!(err.matches("model error:").count(), 1, "{err}");

        let bad_size = ModelFile {
            bytes: 6,
            ..expected
        };
        assert!(verify_file(&path, &bad_size).is_err());
    }

    #[test]
    fn verify_rejects_incomplete_directory() {
        let dir = tempfile::tempdir().unwrap();
        assert!(verify(Model::V1, dir.path()).is_err());
        assert!(verify_reader(Model::V1, dir.path()).is_err());
    }

    #[test]
    fn model_from_str_parses_known_variants_and_rejects_unknown() {
        assert_eq!("v1".parse::<Model>().unwrap(), Model::V1);
        assert_eq!("v1-int8".parse::<Model>().unwrap(), Model::V1Int8);
        assert!("v2".parse::<Model>().is_err());
    }

    #[cfg(feature = "download")]
    #[test]
    fn ensure_refuses_corrupt_existing_cache_without_deleting_files() {
        let cache = tempfile::tempdir().unwrap();
        let target = model_dir(Model::V1, cache.path());
        std::fs::create_dir_all(&target).unwrap();
        let corrupt = target.join(Model::V1.reader_filename());
        std::fs::write(&corrupt, b"corrupt").unwrap();
        assert!(ensure(Model::V1, cache.path()).is_err());
        assert_eq!(std::fs::read(&corrupt).unwrap(), b"corrupt");
    }

    #[test]
    fn check_stream_enforces_byte_limit() {
        let expected = ModelFile {
            name: "sample.onnx",
            url: "https://example.invalid/sample.onnx",
            bytes: 3,
            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        };
        let mut cursor = std::io::Cursor::new(b"hello".as_slice());
        let err = check_stream(&mut cursor, &mut std::io::sink(), &expected, "sample.onnx")
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeded expected size"), "{err}");
    }
}
