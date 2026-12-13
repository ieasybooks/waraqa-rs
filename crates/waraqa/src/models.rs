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
/// to a private staging directory and move into place only after every digest passes.
#[cfg(feature = "download")]
pub fn ensure(model: Model, cache_root: &Path) -> Result<PathBuf> {
    ensure_files(&model_dir(model, cache_root), files(model))
}

/// Return a verified cached model directory containing at least the reader ONNX checkpoint
/// (sufficient for line-only OCR), downloading the reader atomically if absent.
///
/// Corrupt existing files are reported without deleting user data.
#[cfg(feature = "download")]
pub fn ensure_reader(model: Model, cache_root: &Path) -> Result<PathBuf> {
    ensure_files(
        &model_dir(model, cache_root),
        std::slice::from_ref(reader_file(model)),
    )
}

#[cfg(feature = "download")]
fn ensure_files(directory: &Path, required: &[ModelFile]) -> Result<PathBuf> {
    use std::time::Duration;

    use reqwest::blocking::Client;

    let mut client: Option<Client> = None;
    ensure_files_with(directory, required, |expected, dest| {
        let http = if let Some(c) = client.as_ref() {
            c
        } else {
            let built = Client::builder()
                .user_agent(concat!("waraqa-rs/", env!("CARGO_PKG_VERSION")))
                .connect_timeout(Duration::from_secs(30))
                .timeout(Duration::from_mins(15))
                .build()
                .map_err(|error| Error::Model(error.to_string()))?;
            client.insert(built)
        };
        download(http, expected, dest)
    })
}

#[cfg(feature = "download")]
fn ensure_files_with<F>(directory: &Path, required: &[ModelFile], mut fetch: F) -> Result<PathBuf>
where
    F: FnMut(&ModelFile, &Path) -> Result<()>,
{
    use std::fs;
    use std::io::ErrorKind;

    match fs::metadata(directory) {
        Ok(meta) => {
            if !meta.is_dir() {
                return Err(Error::Model(format!(
                    "{} exists and is not a directory",
                    directory.display()
                )));
            }
            let mut missing = Vec::new();
            for expected in required {
                let target = directory.join(expected.name);
                match fs::symlink_metadata(&target) {
                    Ok(_) => verify_file(&target, expected)?,
                    Err(error) if error.kind() == ErrorKind::NotFound => missing.push(expected),
                    Err(error) => return Err(error.into()),
                }
            }
            if missing.is_empty() {
                return Ok(directory.to_path_buf());
            }
            let staging = tempfile::Builder::new()
                .prefix(".download-")
                .tempdir_in(directory)?;
            for expected in &missing {
                let staged = staging.path().join(expected.name);
                fetch(expected, &staged)?;
                verify_file(&staged, expected)?;
            }
            for expected in &missing {
                let staged = staging.path().join(expected.name);
                let dest = directory.join(expected.name);
                install_staged_file(&staged, &dest, expected)?;
            }
            for expected in required {
                verify_file(&directory.join(expected.name), expected)?;
            }
            Ok(directory.to_path_buf())
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {
            let parent = directory
                .parent()
                .ok_or_else(|| Error::Model("invalid cache path".into()))?;
            fs::create_dir_all(parent)?;
            let staging = tempfile::Builder::new()
                .prefix(".download-")
                .tempdir_in(parent)?;
            for expected in required {
                let staged = staging.path().join(expected.name);
                fetch(expected, &staged)?;
                verify_file(&staged, expected)?;
            }
            match fs::rename(staging.path(), directory) {
                Ok(()) => {
                    let _ = staging.keep();
                    Ok(directory.to_path_buf())
                }
                Err(rename_err)
                    if matches!(
                        rename_err.kind(),
                        ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty
                    ) =>
                {
                    // Another process created the directory concurrently; install any missing
                    // staged files without overwriting existing data.
                    for expected in required {
                        let dest = directory.join(expected.name);
                        match fs::symlink_metadata(&dest) {
                            Ok(_) => verify_file(&dest, expected)?,
                            Err(err) if err.kind() == ErrorKind::NotFound => {
                                install_staged_file(
                                    &staging.path().join(expected.name),
                                    &dest,
                                    expected,
                                )?;
                            }
                            Err(err) => return Err(err.into()),
                        }
                    }
                    Ok(directory.to_path_buf())
                }
                Err(rename_err) => Err(rename_err.into()),
            }
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(feature = "download")]
fn install_staged_file(staged: &Path, dest: &Path, expected: &ModelFile) -> Result<()> {
    use std::fs;
    use std::io::ErrorKind;

    match fs::hard_link(staged, dest) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => verify_file(dest, expected),
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::Unsupported | ErrorKind::CrossesDevices
            ) =>
        {
            publish_via_temp_noclobber(staged, dest, expected)
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(feature = "download")]
fn publish_via_temp_noclobber(staged: &Path, dest: &Path, expected: &ModelFile) -> Result<()> {
    use std::io::ErrorKind;

    let parent = dest
        .parent()
        .ok_or_else(|| Error::Model("invalid destination cache path".into()))?;
    let mut tmp = tempfile::Builder::new()
        .prefix(".install-")
        .tempfile_in(parent)?;
    {
        let mut src = File::open(staged)?;
        check_stream(&mut src, tmp.as_file_mut(), expected, expected.name)?;
        tmp.as_file_mut().flush()?;
    }
    match tmp.persist_noclobber(dest) {
        Ok(_) => Ok(()),
        Err(err) if err.error.kind() == ErrorKind::AlreadyExists => {
            drop(err.file);
            verify_file(dest, expected)
        }
        Err(err) => Err(err.error.into()),
    }
}

/// Verify a single model file against its expected byte count and SHA-256 digest.
pub fn verify_file(path: &Path, expected: &ModelFile) -> Result<()> {
    // Reject FIFOs, sockets, device nodes, and directories via stat(2) before calling
    // File::open, which would otherwise block indefinitely on an unread named pipe.
    let pre_meta = std::fs::metadata(path)
        .map_err(|error| Error::Model(format!("cannot open {}: {error}", path.display())))?;
    if !pre_meta.is_file() {
        return Err(Error::Model(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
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
        assert!(ensure_reader(Model::V1, cache.path()).is_err());
        assert_eq!(std::fs::read(&corrupt).unwrap(), b"corrupt");
    }

    #[cfg(feature = "download")]
    #[test]
    fn ensure_files_with_supports_reader_only_and_atomic_backfill_while_rejecting_corrupt() {
        let reader_bytes = b"reader-weights";
        let lines_bytes = b"detector-weights";
        let reader_spec = ModelFile {
            name: "v1.onnx",
            url: "https://example.invalid/v1.onnx",
            bytes: reader_bytes.len() as u64,
            sha256: "5e43de7432f1c323050260c1a0edf95f79eefa03133513a3bce92af4897dd092",
        };
        let lines_spec = ModelFile {
            name: "lines.onnx",
            url: "https://example.invalid/lines.onnx",
            bytes: lines_bytes.len() as u64,
            sha256: "57fe0bf687f0192504036615b8466c729517d9595f98e7de11a3a9ab3c879191",
        };
        assert_eq!(
            hex_digest(&Sha256::digest(reader_bytes)),
            reader_spec.sha256
        );
        assert_eq!(hex_digest(&Sha256::digest(lines_bytes)), lines_spec.sha256);

        let cache = tempfile::tempdir().unwrap();
        let target = model_dir(Model::V1, cache.path());

        // 1. Reader-only provisioning downloads only v1.onnx.
        let mut fetched: Vec<&'static str> = Vec::new();
        ensure_files_with(&target, &[reader_spec], |spec, dest| {
            fetched.push(spec.name);
            let payload: &[u8] = if spec.name == reader_spec.name {
                reader_bytes
            } else {
                lines_bytes
            };
            std::fs::write(dest, payload)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(fetched, vec!["v1.onnx"]);
        assert!(target.join("v1.onnx").is_file());
        assert!(!target.join("lines.onnx").exists());

        // Second reader-only call hits cache with zero downloads.
        fetched.clear();
        ensure_files_with(&target, &[reader_spec], |spec, _dest| {
            fetched.push(spec.name);
            Ok(())
        })
        .unwrap();
        assert_eq!(fetched, Vec::<&str>::new());

        // 2. Full ensure backfills ONLY the missing lines.onnx atomically.
        ensure_files_with(&target, &[reader_spec, lines_spec], |spec, dest| {
            fetched.push(spec.name);
            let payload: &[u8] = if spec.name == reader_spec.name {
                reader_bytes
            } else {
                lines_bytes
            };
            std::fs::write(dest, payload)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(fetched, vec!["lines.onnx"]);
        verify_file(&target.join("v1.onnx"), &reader_spec).unwrap();
        verify_file(&target.join("lines.onnx"), &lines_spec).unwrap();

        // 3. Corrupt existing file alongside a missing file aborts before any download.
        let bad_dir = cache.path().join("bad-cache").join("v1");
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::write(bad_dir.join("v1.onnx"), b"corrupt-reader").unwrap();
        fetched.clear();
        let err = ensure_files_with(&bad_dir, &[reader_spec, lines_spec], |spec, _dest| {
            fetched.push(spec.name);
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(err, Error::Model(_)));
        assert_eq!(fetched, Vec::<&str>::new());
        assert_eq!(
            std::fs::read(bad_dir.join("v1.onnx")).unwrap(),
            b"corrupt-reader"
        );

        // 4. Reader-only provisioning ignores an unrelated corrupt lines.onnx in the same cache dir.
        let corrupt_lines_dir = cache.path().join("corrupt-lines-cache").join("v1");
        std::fs::create_dir_all(&corrupt_lines_dir).unwrap();
        std::fs::write(corrupt_lines_dir.join("lines.onnx"), b"corrupt-detector").unwrap();
        fetched.clear();
        ensure_files_with(&corrupt_lines_dir, &[reader_spec], |spec, dest| {
            fetched.push(spec.name);
            std::fs::write(dest, reader_bytes)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(fetched, vec!["v1.onnx"]);
        verify_file(&corrupt_lines_dir.join("v1.onnx"), &reader_spec).unwrap();
        // Existing unrelated corrupt lines.onnx is left untouched.
        assert_eq!(
            std::fs::read(corrupt_lines_dir.join("lines.onnx")).unwrap(),
            b"corrupt-detector"
        );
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

    #[cfg(unix)]
    #[test]
    fn verify_file_rejects_fifo_and_directory_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let expected = ModelFile {
            name: "sample.onnx",
            url: "https://example.invalid/sample.onnx",
            bytes: 5,
            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        };

        // Directory is rejected before open.
        let dir_err = verify_file(dir.path(), &expected).unwrap_err().to_string();
        assert!(dir_err.contains("not a regular file"), "{dir_err}");

        // Named pipe (FIFO) and symlink to FIFO must return immediately without blocking open.
        let fifo = dir.path().join("pipe.onnx");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("invoke mkfifo");
        assert!(status.success(), "mkfifo failed: {status}");
        let fifo_err = verify_file(&fifo, &expected).unwrap_err().to_string();
        assert!(fifo_err.contains("not a regular file"), "{fifo_err}");

        let fifo_link = dir.path().join("link-to-pipe.onnx");
        std::os::unix::fs::symlink(&fifo, &fifo_link).unwrap();
        let link_err = verify_file(&fifo_link, &expected).unwrap_err().to_string();
        assert!(link_err.contains("not a regular file"), "{link_err}");

        // Symlink to a valid regular file still verifies cleanly.
        let real = dir.path().join("real.onnx");
        std::fs::write(&real, b"hello").unwrap();
        let good_link = dir.path().join("good-link.onnx");
        std::os::unix::fs::symlink(&real, &good_link).unwrap();
        verify_file(&good_link, &expected).unwrap();
    }

    #[cfg(feature = "download")]
    #[test]
    fn publish_via_temp_noclobber_is_atomic_and_never_exposes_partial_or_clobbers() {
        use std::sync::{Arc, Barrier};

        let dir = tempfile::tempdir().unwrap();
        let expected = ModelFile {
            name: "sample.onnx",
            url: "https://example.invalid/sample.onnx",
            bytes: 5,
            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
        };
        let staged = dir.path().join("staged.onnx");
        std::fs::write(&staged, b"hello").unwrap();
        let bogus_staged = dir.path().join("bogus.onnx");
        std::fs::write(&bogus_staged, b"xxxxx").unwrap();

        // 1. Concurrent publishers race on a fresh destination; none may fail or expose partial data.
        let race_dest = Arc::new(dir.path().join("race.onnx"));
        let staged_arc = Arc::new(staged.clone());
        let barrier = Arc::new(Barrier::new(9));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let s = Arc::clone(&staged_arc);
            let d = Arc::clone(&race_dest);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                publish_via_temp_noclobber(&s, &d, &expected).unwrap();
            }));
        }
        let obs_dest = Arc::clone(&race_dest);
        let obs_barrier = Arc::clone(&barrier);
        let observer = std::thread::spawn(move || {
            obs_barrier.wait();
            for _ in 0..500 {
                if let Ok(bytes) = std::fs::read(&*obs_dest) {
                    assert_eq!(bytes, b"hello", "observed incomplete destination file");
                }
            }
        });
        for handle in handles {
            handle.join().unwrap();
        }
        observer.join().unwrap();
        assert_eq!(std::fs::read(&*race_dest).unwrap(), b"hello");

        // 2. Existing corrupt destination fails verification and is never overwritten.
        let corrupt_dest = dir.path().join("corrupt.onnx");
        std::fs::write(&corrupt_dest, b"bad-data").unwrap();
        let err = publish_via_temp_noclobber(&staged, &corrupt_dest, &expected).unwrap_err();
        assert!(matches!(err, Error::Model(_)), "{err:?}");
        assert_eq!(std::fs::read(&corrupt_dest).unwrap(), b"bad-data");

        // 3. Corrupt staged file fails before publish and leaves no destination or temp files.
        let failed_dest = dir.path().join("failed.onnx");
        let err = publish_via_temp_noclobber(&bogus_staged, &failed_dest, &expected).unwrap_err();
        assert!(matches!(err, Error::Model(_)), "{err:?}");
        assert!(!failed_dest.exists());
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with(".install-"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
    }
}
