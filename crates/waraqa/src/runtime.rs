//! Dynamically loaded CPU ONNX Runtime session builder (`ort` API 31).
//!
//! Multi-model host binaries can initialize one shared [`ort::environment::Environment`]
//! and pass it to [`crate::Waraqa::load_with_environment`].

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::{Session, builder::GraphOptimizationLevel};

use crate::{Error, Result};

static RUNTIME: Mutex<Option<(PathBuf, Environment)>> = Mutex::new(None);

fn inference_error(error: impl std::fmt::Display) -> Error {
    Error::Inference(error.to_string())
}

pub(crate) fn environment(runtime_path: Option<&Path>) -> Result<Environment> {
    let library_name = format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let requested = runtime_path
        .map(Path::to_path_buf)
        .or_else(|| {
            std::env::var_os("ORT_DYLIB_PATH")
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            let executable = std::env::current_exe().ok()?;
            let adjacent = executable.parent()?.join(&library_name);
            adjacent.is_file().then_some(adjacent)
        });
    let requested = resolve_runtime_path(requested, &library_name)?;
    let mut loaded = RUNTIME
        .lock()
        .map_err(|_| inference_error("runtime initialization lock poisoned"))?;
    if let Some((previous, env)) = loaded.as_ref() {
        verify_loaded_identity(&requested, Some(previous))?;
        return Ok(env.clone());
    }
    let builder = ort::init_from(&requested).map_err(inference_error)?;
    let mapped = find_loaded_ort_library().or_else(|| find_loaded_library(&library_name));
    let identity = verify_loaded_identity(&requested, mapped.as_deref())?;
    let env = builder.build().map_err(inference_error)?;
    *loaded = Some((identity, env.clone()));
    Ok(env)
}

fn verify_loaded_identity(requested: &Path, mapped: Option<&Path>) -> Result<PathBuf> {
    if let Some(actual) = mapped {
        if requested.is_absolute() && actual != requested {
            return Err(inference_error(format!(
                "ONNX Runtime is already loaded from {}; cannot switch to {} in the same process",
                actual.display(),
                requested.display()
            )));
        }
        return Ok(actual.to_path_buf());
    }
    if requested.is_absolute() {
        return Ok(requested
            .canonicalize()
            .unwrap_or_else(|_| requested.to_path_buf()));
    }
    Ok(requested.to_path_buf())
}

fn find_in_ld_library_path(ld_library_path: Option<&OsStr>, library_name: &str) -> Option<PathBuf> {
    find_in_ld_library_path_from(ld_library_path, library_name, Path::new("."))
}

fn find_in_ld_library_path_from(
    ld_library_path: Option<&OsStr>,
    library_name: &str,
    cwd: &Path,
) -> Option<PathBuf> {
    let raw = ld_library_path?;
    if raw.is_empty() {
        return None;
    }
    for dir in std::env::split_paths(raw) {
        let search_dir = if dir.as_os_str().is_empty() {
            cwd
        } else {
            dir.as_path()
        };
        let candidate = search_dir.join(library_name);
        if candidate.is_file() {
            return Some(candidate.canonicalize().unwrap_or(candidate));
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn trim_ascii_start(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if first.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

#[cfg(target_os = "linux")]
fn proc_maps_pathname(line: &[u8]) -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let mut rest = line.strip_suffix(b"\r").unwrap_or(line);
    for _ in 0..5 {
        rest = trim_ascii_start(rest);
        let end = rest.iter().position(u8::is_ascii_whitespace)?;
        rest = &rest[end..];
    }
    let path = trim_ascii_start(rest);
    if path.is_empty() || path.starts_with(b"[") {
        return None;
    }
    let path = path.strip_suffix(b" (deleted)").unwrap_or(path);
    Some(PathBuf::from(OsString::from_vec(path.to_vec())))
}

#[cfg(target_os = "linux")]
fn find_loaded_library_in_proc_maps(maps: &[u8], library_name: &str) -> Option<PathBuf> {
    let versioned_prefix = format!("{library_name}.");
    for line in maps.split(|&b| b == b'\n') {
        let Some(path) = proc_maps_pathname(line) else {
            continue;
        };
        let Some(name) = path.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        if name == library_name || name.starts_with(&versioned_prefix) {
            return Some(path.canonicalize().unwrap_or(path));
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn find_mapping_for_addr_in_proc_maps(maps: &[u8], addr: usize) -> Option<PathBuf> {
    for line in maps.split(|&b| b == b'\n') {
        let trimmed = trim_ascii_start(line);
        let range_end = trimmed
            .iter()
            .position(u8::is_ascii_whitespace)
            .unwrap_or(trimmed.len());
        let Ok(range) = std::str::from_utf8(&trimmed[..range_end]) else {
            continue;
        };
        let Some((start_hex, end_hex)) = range.split_once('-') else {
            continue;
        };
        let Ok(start) = usize::from_str_radix(start_hex, 16) else {
            continue;
        };
        let Ok(end) = usize::from_str_radix(end_hex, 16) else {
            continue;
        };
        if start <= addr && addr < end {
            let path = proc_maps_pathname(line)?;
            return Some(path.canonicalize().unwrap_or(path));
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn find_loaded_ort_library() -> Option<PathBuf> {
    let maps = std::fs::read("/proc/self/maps").ok()?;
    let api = ort::api();
    let api_addr = std::ptr::from_ref(api) as usize;
    let fn_addr = api.GetErrorCode as usize;
    find_mapping_for_addr_in_proc_maps(&maps, api_addr)
        .or_else(|| find_mapping_for_addr_in_proc_maps(&maps, fn_addr))
}

#[cfg(not(target_os = "linux"))]
fn find_loaded_ort_library() -> Option<PathBuf> {
    None
}

#[cfg(target_os = "linux")]
fn find_loaded_library(library_name: &str) -> Option<PathBuf> {
    let maps = std::fs::read("/proc/self/maps").ok()?;
    find_loaded_library_in_proc_maps(&maps, library_name)
}

#[cfg(not(target_os = "linux"))]
fn find_loaded_library(_library_name: &str) -> Option<PathBuf> {
    None
}

fn resolve_runtime_path(requested: Option<PathBuf>, library_name: &str) -> Result<PathBuf> {
    if let Some(path) = requested {
        if path.as_os_str().is_empty() {
            return Err(Error::InvalidInput("runtime_path must not be empty".into()));
        }
        return path.canonicalize().map_err(|error| {
            inference_error(format!(
                "cannot resolve ONNX Runtime library {}: {error}",
                path.display()
            ))
        });
    }
    if cfg!(any(windows, target_os = "macos")) {
        return Err(inference_error(format!(
            "place {library_name} beside the executable, or supply an explicit path via load_with_runtime / ORT_DYLIB_PATH"
        )));
    }
    if let Some(found) =
        find_in_ld_library_path(std::env::var_os("LD_LIBRARY_PATH").as_deref(), library_name)
    {
        return Ok(found);
    }
    Ok(library_name.into())
}

pub(crate) fn build_session(
    environment: &Environment,
    path: &Path,
    threads: usize,
) -> Result<Session> {
    let cpu_device = environment
        .devices()
        .find(|device| matches!(device.ep(), Ok("CPUExecutionProvider")))
        .ok_or_else(|| {
            inference_error("ONNX Runtime does not expose its built-in CPUExecutionProvider device")
        })?;
    // The CPU arena would retain large temporary buffers across variable-size OCR batches.
    let cpu_provider = ort::ep::CPU::default()
        .with_arena_allocator(false)
        .build()
        .error_on_failure();
    Session::builder(environment)
        .map_err(inference_error)?
        .with_no_environment_execution_providers()
        .map_err(inference_error)?
        .with_devices([cpu_device], None)
        .map_err(inference_error)?
        .with_execution_providers([cpu_provider])
        .map_err(inference_error)?
        .with_independent_thread_pool()
        .map_err(inference_error)?
        .with_intra_threads(threads)
        .map_err(inference_error)?
        .with_inter_threads(1)
        .map_err(inference_error)?
        .with_parallel_execution(false)
        .map_err(inference_error)?
        .with_intra_op_spinning(false)
        .map_err(inference_error)?
        .with_inter_op_spinning(false)
        .map_err(inference_error)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(inference_error)?
        .commit_from_file(path)
        .map_err(inference_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ld_library_path_and_explicit_path_resolve_to_identical_canonical_identity() {
        let dir = tempfile::tempdir().unwrap();
        let real_dir = dir.path().join("lib dir");
        std::fs::create_dir_all(&real_dir).unwrap();

        #[cfg(unix)]
        let explicit_alias = {
            let real_lib = real_dir.join("libonnxruntime.so.1.31.0");
            std::fs::write(&real_lib, b"elf").unwrap();
            let link = real_dir.join("libonnxruntime.so");
            std::os::unix::fs::symlink(&real_lib, &link).unwrap();
            link
        };
        #[cfg(not(unix))]
        let explicit_alias = {
            let real_lib = real_dir.join("libonnxruntime.so");
            std::fs::write(&real_lib, b"dll").unwrap();
            // Compare two equivalent path spellings of the same file.
            real_dir.join(".").join("libonnxruntime.so")
        };

        let ld_value = std::env::join_paths([dir.path().join("missing"), real_dir]).unwrap();
        let via_ld = find_in_ld_library_path(Some(ld_value.as_os_str()), "libonnxruntime.so");
        let via_explicit = resolve_runtime_path(Some(explicit_alias), "libonnxruntime.so").unwrap();
        assert_eq!(via_ld, Some(via_explicit));
    }

    #[test]
    fn empty_ld_library_path_is_ignored_while_nonempty_empty_component_searches_cwd() {
        let dir = tempfile::tempdir().unwrap();
        let cwd_lib = dir.path().join("libonnxruntime.so");
        std::fs::write(&cwd_lib, b"elf").unwrap();
        let canon = cwd_lib.canonicalize().unwrap();

        assert_eq!(
            find_in_ld_library_path_from(Some(OsStr::new("")), "libonnxruntime.so", dir.path()),
            None
        );
        let nonempty_leading =
            std::env::join_paths([Path::new(""), Path::new("/no/such/dir")]).unwrap();
        assert_eq!(
            find_in_ld_library_path_from(
                Some(nonempty_leading.as_os_str()),
                "libonnxruntime.so",
                dir.path()
            ),
            Some(canon)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn proc_maps_resolves_versioned_symlink_and_paths_with_spaces() {
        let dir = tempfile::tempdir().unwrap();
        let real_dir = dir.path().join("lib dir");
        std::fs::create_dir_all(&real_dir).unwrap();
        let real_lib = real_dir.join("libonnxruntime.so.1.31.0");
        std::fs::write(&real_lib, b"elf").unwrap();
        let link = real_dir.join("libonnxruntime.so");
        std::os::unix::fs::symlink(&real_lib, &link).unwrap();

        let via_explicit = resolve_runtime_path(Some(link), "libonnxruntime.so").unwrap();
        let maps = format!(
            "7f0000000000-7f0000001000 rw-p 00000000 00:00 0 [heap]\n\
             7f0000100000-7f0000200000 r-xp 00000000 08:01 12345 {}\n",
            real_lib.display()
        );
        let via_maps = find_loaded_library_in_proc_maps(maps.as_bytes(), "libonnxruntime.so");
        assert_eq!(via_maps, Some(via_explicit));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn proc_maps_addr_lookup_resolves_custom_named_and_non_utf8_runtime_libraries() {
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let custom_lib = dir.path().join("host-ort.so");
        std::fs::write(&custom_lib, b"elf").unwrap();
        let expected = custom_lib.canonicalize().unwrap();

        let non_utf8_lib = dir.path().join(OsStr::from_bytes(b"host-\xff.so"));
        std::fs::write(&non_utf8_lib, b"elf").unwrap();
        let expected_non_utf8 = non_utf8_lib.canonicalize().unwrap();

        let mut maps = Vec::new();
        maps.extend_from_slice(b"7f0000000000-7f0000001000 rw-p 00000000 00:00 0 [heap]\n");
        maps.extend_from_slice(b"7f0000100000-7f0000200000 r-xp 00000000 08:01 12345 ");
        maps.extend_from_slice(custom_lib.as_os_str().as_bytes());
        maps.extend_from_slice(b"\n7f0000300000-7f0000400000 r-xp 00000000 08:01 12346 ");
        maps.extend_from_slice(non_utf8_lib.as_os_str().as_bytes());
        maps.push(b'\n');

        // Filename-based search misses `host-ort.so`, while address lookup finds both UTF-8 and non-UTF-8 paths.
        assert_eq!(
            find_loaded_library_in_proc_maps(&maps, "libonnxruntime.so"),
            None
        );
        assert_eq!(
            find_mapping_for_addr_in_proc_maps(&maps, 0x7f00_0010_0000),
            Some(expected.clone())
        );
        assert_eq!(
            find_mapping_for_addr_in_proc_maps(&maps, 0x7f00_001f_ffff),
            Some(expected)
        );
        assert_eq!(
            find_mapping_for_addr_in_proc_maps(&maps, 0x7f00_0035_0000),
            Some(expected_non_utf8)
        );
        // End address is exclusive, and anonymous mappings return None.
        assert_eq!(
            find_mapping_for_addr_in_proc_maps(&maps, 0x7f00_0020_0000),
            None
        );
        assert_eq!(
            find_mapping_for_addr_in_proc_maps(&maps, 0x7f00_0000_0100),
            None
        );

        // Even when an unrelated standard-named libonnxruntime.so is mapped earlier, address
        // lookup still identifies the active host-ort.so library accurately.
        let other_std = dir.path().join("libonnxruntime.so.1.32.0");
        std::fs::write(&other_std, b"elf").unwrap();
        let mut dual_maps = Vec::new();
        dual_maps.extend_from_slice(b"7f0000050000-7f0000090000 r-xp 00000000 08:01 12340 ");
        dual_maps.extend_from_slice(other_std.as_os_str().as_bytes());
        dual_maps.push(b'\n');
        dual_maps.extend_from_slice(&maps);
        assert_eq!(
            find_mapping_for_addr_in_proc_maps(&dual_maps, 0x7f00_0010_0040),
            Some(custom_lib.canonicalize().unwrap())
        );
    }

    #[test]
    fn verify_loaded_identity_rejects_mismatched_already_mapped_library() {
        let dir = tempfile::tempdir().unwrap();
        let lib_a = dir.path().join("libonnxruntime-a.so");
        let lib_b = dir.path().join("libonnxruntime-b.so");
        std::fs::write(&lib_a, b"a").unwrap();
        std::fs::write(&lib_b, b"b").unwrap();
        let canon_a = lib_a.canonicalize().unwrap();
        let canon_b = lib_b.canonicalize().unwrap();

        // Requesting library B when library A is already mapped must error instead of caching B.
        let err = verify_loaded_identity(&canon_b, Some(&canon_a))
            .unwrap_err()
            .to_string();
        assert!(err.contains("already loaded from"), "{err}");

        // Requesting the actually mapped library (or bare soname) returns the mapped identity.
        assert_eq!(
            verify_loaded_identity(&canon_a, Some(&canon_a)).unwrap(),
            canon_a
        );
        assert_eq!(
            verify_loaded_identity(Path::new("libonnxruntime.so"), Some(&canon_a)).unwrap(),
            canon_a
        );
        // Repeated default (relative soname) checks against the cached absolute identity also succeed.
        let cached =
            verify_loaded_identity(Path::new("libonnxruntime.so"), Some(&canon_a)).unwrap();
        assert_eq!(
            verify_loaded_identity(Path::new("libonnxruntime.so"), Some(&cached)).unwrap(),
            canon_a
        );
        // When platform cannot inspect mapped libraries, canonical requested path is returned.
        assert_eq!(verify_loaded_identity(&canon_b, None).unwrap(), canon_b);
    }
}
