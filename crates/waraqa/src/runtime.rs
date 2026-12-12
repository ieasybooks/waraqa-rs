//! Dynamically loaded CPU ONNX Runtime session builder (`ort` API 31).
//!
//! Mirrors `tashkeel`'s runtime discovery and explicit `CPUExecutionProvider` selection so
//! multi-model host binaries can initialize one shared [`ort::environment::Environment`]
//! and pass it to both `tashkeel` and `waraqa` via [`crate::Waraqa::load_with_environment`].

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::{Session, builder::GraphOptimizationLevel};

use crate::{Error, InferenceOptions, Result};

static RUNTIME: Mutex<Option<(PathBuf, Environment)>> = Mutex::new(None);

fn failure(error: impl std::fmt::Display) -> Error {
    Error::Inference(error.to_string())
}

pub(crate) fn environment(options: &InferenceOptions) -> Result<Environment> {
    let library_name = format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let requested = options
        .runtime_path
        .clone()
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
        .map_err(|_| failure("runtime initialization lock poisoned"))?;
    if let Some((previous, env)) = loaded.as_ref() {
        if previous != &requested {
            return Err(failure(format!(
                "ONNX Runtime is already initialized from {}; cannot switch to {} in the same process",
                previous.display(),
                requested.display()
            )));
        }
        return Ok(env.clone());
    }
    let env = ort::init_from(&requested)
        .map_err(failure)?
        .build()
        .map_err(failure)?;
    *loaded = Some((requested, env.clone()));
    Ok(env)
}

fn resolve_runtime_path(requested: Option<PathBuf>, library_name: &str) -> Result<PathBuf> {
    if let Some(path) = requested {
        return path.canonicalize().map_err(|error| {
            failure(format!(
                "cannot resolve ONNX Runtime library {}: {error}",
                path.display()
            ))
        });
    }
    if cfg!(windows) {
        return Err(failure(
            "Windows requires onnxruntime.dll beside the executable, or an explicit library path through runtime_path / ORT_DYLIB_PATH",
        ));
    }
    if cfg!(target_os = "macos") {
        return Err(failure(
            "macOS requires libonnxruntime.dylib beside the executable, or an explicit library path through runtime_path / ORT_DYLIB_PATH",
        ));
    }
    Ok(library_name.into())
}

pub(crate) fn build_session(
    environment: &Environment,
    path: &Path,
    threads: usize,
) -> Result<Session> {
    let cpu = environment
        .devices()
        .find(|device| matches!(device.ep(), Ok("CPUExecutionProvider")))
        .ok_or_else(|| {
            failure("ONNX Runtime does not expose its built-in CPUExecutionProvider device")
        })?;
    Session::builder(environment)
        .map_err(failure)?
        .with_no_environment_execution_providers()
        .map_err(failure)?
        .with_devices([cpu], None)
        .map_err(failure)?
        .with_independent_thread_pool()
        .map_err(failure)?
        .with_intra_threads(threads)
        .map_err(failure)?
        .with_inter_threads(1)
        .map_err(failure)?
        .with_parallel_execution(false)
        .map_err(failure)?
        .with_intra_op_spinning(false)
        .map_err(failure)?
        .with_inter_op_spinning(false)
        .map_err(failure)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(failure)?
        .commit_from_file(path)
        .map_err(failure)
}

#[cfg(test)]
mod tests {
    use super::resolve_runtime_path;

    #[test]
    fn configured_runtime_paths_must_exist() {
        let dir = tempfile::tempdir().unwrap();
        assert!(resolve_runtime_path(Some(dir.path().join("missing.so")), "lib").is_err());
        let file = tempfile::NamedTempFile::new_in(dir.path()).unwrap();
        assert_eq!(
            resolve_runtime_path(Some(file.path().to_owned()), "lib").unwrap(),
            file.path().canonicalize().unwrap()
        );
    }
}
