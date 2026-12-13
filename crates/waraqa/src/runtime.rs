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

#[derive(Clone, Debug, PartialEq, Eq)]
struct RuntimeIdentity {
    path: PathBuf,
    #[cfg(unix)]
    file_id: Option<(u64, u64)>,
}

static RUNTIME: Mutex<Option<(RuntimeIdentity, Environment)>> = Mutex::new(None);

fn inference_error(error: impl std::fmt::Display) -> Error {
    Error::Inference(error.to_string())
}

#[cfg(unix)]
fn file_id_for_path(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.dev(), meta.ino()))
}

fn identity_from_path(path: &Path) -> RuntimeIdentity {
    let canonical = if path.is_absolute() {
        path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };
    RuntimeIdentity {
        #[cfg(unix)]
        file_id: if canonical.is_absolute() {
            file_id_for_path(&canonical)
        } else {
            None
        },
        path: canonical,
    }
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
    let identity = verify_loaded_identity(&requested, mapped.as_ref())?;
    let env = builder.build().map_err(inference_error)?;
    *loaded = Some((identity, env.clone()));
    Ok(env)
}

fn identities_match(actual: &RuntimeIdentity, requested: &Path) -> bool {
    #[cfg(unix)]
    if let Some(actual_id) = actual.file_id {
        return file_id_for_path(requested) == Some(actual_id);
    }
    actual.path == requested
}

fn verify_loaded_identity(
    requested: &Path,
    mapped: Option<&RuntimeIdentity>,
) -> Result<RuntimeIdentity> {
    if let Some(actual) = mapped {
        if requested.is_absolute() && !identities_match(actual, requested) {
            return Err(inference_error(format!(
                "ONNX Runtime is already loaded from {}; cannot switch to {} in the same process",
                actual.path.display(),
                requested.display()
            )));
        }
        return Ok(actual.clone());
    }
    Ok(identity_from_path(requested))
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
fn linux_makedev(major: u64, minor: u64) -> u64 {
    (minor & 0xff) | ((major & 0xfff) << 8) | ((minor & !0xff) << 12) | ((major & !0xfff) << 32)
}

#[cfg(target_os = "linux")]
struct ProcMapsEntry {
    start: usize,
    end: usize,
    file_id: (u64, u64),
    raw_path: Vec<u8>,
}

#[cfg(target_os = "linux")]
fn next_ascii_field<'a>(buf: &mut &'a [u8]) -> Option<&'a [u8]> {
    let trimmed = trim_ascii_start(buf);
    if trimmed.is_empty() {
        return None;
    }
    let end = trimmed
        .iter()
        .position(u8::is_ascii_whitespace)
        .unwrap_or(trimmed.len());
    *buf = &trimmed[end..];
    Some(&trimmed[..end])
}

#[cfg(target_os = "linux")]
fn parse_proc_maps_line(line: &[u8]) -> Option<ProcMapsEntry> {
    let mut rest = line.strip_suffix(b"\r").unwrap_or(line);
    let range = std::str::from_utf8(next_ascii_field(&mut rest)?).ok()?;
    let (start_hex, end_hex) = range.split_once('-')?;
    let start = usize::from_str_radix(start_hex, 16).ok()?;
    let end = usize::from_str_radix(end_hex, 16).ok()?;
    let _perms = next_ascii_field(&mut rest)?;
    let _offset = next_ascii_field(&mut rest)?;
    let dev_str = std::str::from_utf8(next_ascii_field(&mut rest)?).ok()?;
    let (major_hex, minor_hex) = dev_str.split_once(':')?;
    let major = u64::from_str_radix(major_hex, 16).ok()?;
    let minor = u64::from_str_radix(minor_hex, 16).ok()?;
    let inode: u64 = std::str::from_utf8(next_ascii_field(&mut rest)?)
        .ok()?
        .parse()
        .ok()?;
    if inode == 0 {
        return None;
    }
    let raw_path = trim_ascii_start(rest);
    if raw_path.is_empty() || raw_path.starts_with(b"[") {
        return None;
    }
    Some(ProcMapsEntry {
        start,
        end,
        file_id: (linux_makedev(major, minor), inode),
        raw_path: raw_path.to_vec(),
    })
}

#[cfg(target_os = "linux")]
fn proc_maps_identity(entry: ProcMapsEntry) -> RuntimeIdentity {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    RuntimeIdentity {
        path: PathBuf::from(OsString::from_vec(entry.raw_path)),
        file_id: Some(entry.file_id),
    }
}

#[cfg(target_os = "linux")]
fn find_loaded_library_in_proc_maps(maps: &[u8], library_name: &str) -> Option<RuntimeIdentity> {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let versioned_prefix = format!("{library_name}.");
    for line in maps.split(|&b| b == b'\n') {
        let Some(entry) = parse_proc_maps_line(line) else {
            continue;
        };
        let lookup_bytes = entry
            .raw_path
            .strip_suffix(b" (deleted)")
            .unwrap_or(&entry.raw_path);
        let lookup_path = PathBuf::from(OsString::from_vec(lookup_bytes.to_vec()));
        let Some(name) = lookup_path.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        if name == library_name || name.starts_with(&versioned_prefix) {
            return Some(proc_maps_identity(entry));
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn find_mapping_for_addr_in_proc_maps(maps: &[u8], addr: usize) -> Option<RuntimeIdentity> {
    for line in maps.split(|&b| b == b'\n') {
        let Some(entry) = parse_proc_maps_line(line) else {
            continue;
        };
        if entry.start <= addr && addr < entry.end {
            return Some(proc_maps_identity(entry));
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn find_loaded_ort_library() -> Option<RuntimeIdentity> {
    let maps = std::fs::read("/proc/self/maps").ok()?;
    let api = ort::api();
    let api_addr = std::ptr::from_ref(api) as usize;
    let fn_addr = api.GetErrorCode as usize;
    find_mapping_for_addr_in_proc_maps(&maps, api_addr)
        .or_else(|| find_mapping_for_addr_in_proc_maps(&maps, fn_addr))
}

#[cfg(not(target_os = "linux"))]
fn find_loaded_ort_library() -> Option<RuntimeIdentity> {
    None
}

#[cfg(target_os = "linux")]
fn find_loaded_library(library_name: &str) -> Option<RuntimeIdentity> {
    let maps = std::fs::read("/proc/self/maps").ok()?;
    find_loaded_library_in_proc_maps(&maps, library_name)
}

#[cfg(not(target_os = "linux"))]
fn find_loaded_library(_library_name: &str) -> Option<RuntimeIdentity> {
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
    fn format_linux_dev(dev: u64) -> String {
        let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
        let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
        format!("{major:02x}:{minor:02x}")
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

        let (dev, ino) = file_id_for_path(&real_lib).unwrap();
        let via_explicit = resolve_runtime_path(Some(link), "libonnxruntime.so").unwrap();
        let maps = format!(
            "7f0000000000-7f0000001000 rw-p 00000000 00:00 0 [heap]\n\
             7f0000100000-7f0000200000 r-xp 00000000 {} {ino} {}\n",
            format_linux_dev(dev),
            real_lib.display()
        );
        let via_maps =
            find_loaded_library_in_proc_maps(maps.as_bytes(), "libonnxruntime.so").unwrap();
        assert_eq!(via_maps.file_id, Some((dev, ino)));
        assert!(identities_match(&via_maps, &via_explicit));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn proc_maps_addr_lookup_resolves_custom_named_and_non_utf8_runtime_libraries() {
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let custom_lib = dir.path().join("host-ort.so");
        std::fs::write(&custom_lib, b"elf").unwrap();
        let (custom_dev, custom_ino) = file_id_for_path(&custom_lib).unwrap();

        let non_utf8_lib = dir.path().join(OsStr::from_bytes(b"host-\xff.so"));
        std::fs::write(&non_utf8_lib, b"elf").unwrap();
        let (non_utf8_dev, non_utf8_ino) = file_id_for_path(&non_utf8_lib).unwrap();

        let mut maps = Vec::new();
        maps.extend_from_slice(b"7f0000000000-7f0000001000 rw-p 00000000 00:00 0 [heap]\n");
        maps.extend_from_slice(
            format!(
                "7f0000100000-7f0000200000 r-xp 00000000 {} {custom_ino} ",
                format_linux_dev(custom_dev)
            )
            .as_bytes(),
        );
        maps.extend_from_slice(custom_lib.as_os_str().as_bytes());
        maps.extend_from_slice(
            format!(
                "\n7f0000300000-7f0000400000 r-xp 00000000 {} {non_utf8_ino} ",
                format_linux_dev(non_utf8_dev)
            )
            .as_bytes(),
        );
        maps.extend_from_slice(non_utf8_lib.as_os_str().as_bytes());
        maps.push(b'\n');

        // Filename-based search misses `host-ort.so`, while address lookup finds both UTF-8 and non-UTF-8 paths.
        assert_eq!(
            find_loaded_library_in_proc_maps(&maps, "libonnxruntime.so"),
            None
        );
        let found_start = find_mapping_for_addr_in_proc_maps(&maps, 0x7f00_0010_0000).unwrap();
        assert_eq!(found_start.file_id, Some((custom_dev, custom_ino)));
        assert!(identities_match(
            &found_start,
            &custom_lib.canonicalize().unwrap()
        ));
        let found_end = find_mapping_for_addr_in_proc_maps(&maps, 0x7f00_001f_ffff).unwrap();
        assert_eq!(found_end.file_id, Some((custom_dev, custom_ino)));
        let found_non_utf8 = find_mapping_for_addr_in_proc_maps(&maps, 0x7f00_0035_0000).unwrap();
        assert_eq!(found_non_utf8.file_id, Some((non_utf8_dev, non_utf8_ino)));
        assert!(identities_match(
            &found_non_utf8,
            &non_utf8_lib.canonicalize().unwrap()
        ));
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
        let (other_dev, other_ino) = file_id_for_path(&other_std).unwrap();
        let mut dual_maps = Vec::new();
        dual_maps.extend_from_slice(
            format!(
                "7f0000050000-7f0000090000 r-xp 00000000 {} {other_ino} ",
                format_linux_dev(other_dev)
            )
            .as_bytes(),
        );
        dual_maps.extend_from_slice(other_std.as_os_str().as_bytes());
        dual_maps.push(b'\n');
        dual_maps.extend_from_slice(&maps);
        let found_dual = find_mapping_for_addr_in_proc_maps(&dual_maps, 0x7f00_0010_0040).unwrap();
        assert_eq!(found_dual.file_id, Some((custom_dev, custom_ino)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn proc_maps_dev_inode_handles_replaced_files_deleted_suffix_and_newlines() {
        let dir = tempfile::tempdir().unwrap();
        let lib_a = dir.path().join("host-ort.so");
        let lib_b = dir.path().join("second-ort.so");
        std::fs::write(&lib_a, b"1.31").unwrap();
        std::fs::write(&lib_b, b"1.32").unwrap();
        let (dev_a, ino_a) = file_id_for_path(&lib_a).unwrap();

        // Simulate kernel mapping for lib_a after lib_a is replaced by a symlink to lib_b.
        let maps = format!(
            "7f0000100000-7f0000200000 r-xp 00000000 {} {ino_a} {} (deleted)\n",
            format_linux_dev(dev_a),
            lib_a.display()
        );
        let mapped = find_mapping_for_addr_in_proc_maps(maps.as_bytes(), 0x7f00_0010_0010).unwrap();
        let staging = dir.path().join("swap.so");
        std::os::unix::fs::symlink(&lib_b, &staging).unwrap();
        std::fs::rename(&staging, &lib_a).unwrap();

        let canon_b = lib_b.canonicalize().unwrap();
        let err = verify_loaded_identity(&canon_b, Some(&mapped))
            .unwrap_err()
            .to_string();
        assert!(err.contains("already loaded from"), "{err}");

        // Literal " (deleted)" suffix and newline-containing directory names match by dev+ino.
        let literal_deleted = dir.path().join("host.so (deleted)");
        std::fs::write(&literal_deleted, b"elf").unwrap();
        let (del_dev, del_ino) = file_id_for_path(&literal_deleted).unwrap();
        let del_maps = format!(
            "7f0000200000-7f0000300000 r-xp 00000000 {} {del_ino} {}\n",
            format_linux_dev(del_dev),
            literal_deleted.display()
        );
        let mapped_del =
            find_mapping_for_addr_in_proc_maps(del_maps.as_bytes(), 0x7f00_0020_0010).unwrap();
        verify_loaded_identity(&literal_deleted.canonicalize().unwrap(), Some(&mapped_del))
            .unwrap();

        let nl_dir = dir.path().join("one\ntwo");
        std::fs::create_dir(&nl_dir).unwrap();
        let nl_lib = nl_dir.join("host-ort.so");
        std::fs::write(&nl_lib, b"elf").unwrap();
        let (nl_dev, nl_ino) = file_id_for_path(&nl_lib).unwrap();
        let escaped_path = nl_lib.to_string_lossy().replace('\n', "\\012");
        let nl_maps = format!(
            "7f0000300000-7f0000400000 r-xp 00000000 {} {nl_ino} {escaped_path}\n",
            format_linux_dev(nl_dev)
        );
        let mapped_nl =
            find_mapping_for_addr_in_proc_maps(nl_maps.as_bytes(), 0x7f00_0030_0010).unwrap();
        verify_loaded_identity(&nl_lib.canonicalize().unwrap(), Some(&mapped_nl)).unwrap();
    }

    #[test]
    fn verify_loaded_identity_rejects_mismatched_and_replaced_libraries() {
        let dir = tempfile::tempdir().unwrap();
        let lib_a = dir.path().join("libonnxruntime-a.so");
        let lib_b = dir.path().join("libonnxruntime-b.so");
        std::fs::write(&lib_a, b"a").unwrap();
        std::fs::write(&lib_b, b"b").unwrap();
        let canon_a = lib_a.canonicalize().unwrap();
        let canon_b = lib_b.canonicalize().unwrap();
        let id_a = identity_from_path(&canon_a);
        let id_b = identity_from_path(&canon_b);

        // Requesting library B when library A is already mapped must error instead of caching B.
        let err = verify_loaded_identity(&canon_b, Some(&id_a))
            .unwrap_err()
            .to_string();
        assert!(err.contains("already loaded from"), "{err}");

        // Requesting the actually mapped library (or bare soname) returns the mapped identity.
        assert_eq!(verify_loaded_identity(&canon_a, Some(&id_a)).unwrap(), id_a);
        assert_eq!(
            verify_loaded_identity(Path::new("libonnxruntime.so"), Some(&id_a)).unwrap(),
            id_a
        );
        // Repeated default (relative soname) checks against the cached absolute identity also succeed.
        let cached = verify_loaded_identity(Path::new("libonnxruntime.so"), Some(&id_a)).unwrap();
        assert_eq!(
            verify_loaded_identity(Path::new("libonnxruntime.so"), Some(&cached)).unwrap(),
            id_a
        );
        // When platform cannot inspect mapped libraries, canonical requested identity is returned.
        assert_eq!(verify_loaded_identity(&canon_b, None).unwrap(), id_b);

        // Replacing the file at the cached path on Unix changes its inode and must be rejected.
        #[cfg(unix)]
        {
            let replacement = dir.path().join("replacement.so");
            std::fs::write(&replacement, b"new").unwrap();
            std::fs::rename(&replacement, &lib_a).unwrap();
            let err = verify_loaded_identity(&canon_a, Some(&cached))
                .unwrap_err()
                .to_string();
            assert!(err.contains("already loaded from"), "{err}");
        }
    }
}
