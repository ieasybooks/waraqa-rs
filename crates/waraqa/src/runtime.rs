//! Dynamically loaded CPU ONNX Runtime session builder (`ort` API 31).
//!
//! Multi-model host binaries can initialize one shared [`ort::environment::Environment`]
//! and pass it to [`crate::Waraqa::load_with_environment`].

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
        if previous != &requested {
            return Err(inference_error(format!(
                "ONNX Runtime is already initialized from {}; cannot switch to {} in the same process",
                previous.display(),
                requested.display()
            )));
        }
        return Ok(env.clone());
    }
    let env = ort::init_from(&requested)
        .map_err(inference_error)?
        .build()
        .map_err(inference_error)?;
    *loaded = Some((requested, env.clone()));
    Ok(env)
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
