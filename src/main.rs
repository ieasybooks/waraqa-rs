//! Command-line interface for Waraqa Arabic OCR (`waraqa-cli`).

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, bail};
use waraqa::{InferenceOptions, Model, Waraqa, models};

#[allow(clippy::struct_excessive_bools)]
struct Args {
    inputs: Vec<PathBuf>,
    model: Model,
    model_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    runtime_path: Option<PathBuf>,
    threads: usize,
    line_mode: bool,
    json: bool,
    download_only: bool,
    no_auto_orient: bool,
}

fn default_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("waraqa")
}

fn usage() -> &'static str {
    "Usage: waraqa [OPTIONS] <IMAGE>...\n\n\
     Fast, offline Arabic OCR for modern and classical (turath) printed books on CPU.\n\n\
     Options:\n\
       --model <v1|v1-int8>     Model variant (default: v1)\n\
       --model-dir <DIR>        Directory containing verified ONNX files (skips downloads)\n\
       --cache-dir <DIR>        Model cache directory (default: OS cache dir/waraqa)\n\
       --ort-library <PATH>     Explicit path to libonnxruntime shared library\n\
       --threads <N>            CPU threads per ONNX session (default: 1)\n\
       --line                   Treat each input as a single text line instead of a full page\n\
       --json                   Emit structured JSON with line boxes and confidences\n\
       --no-auto-orient         Disable 90°/270° sideways page detection\n\
       --download               Download and verify pinned models, then exit\n\
       -h, --help               Show this help\n\
       -V, --version            Show version"
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> anyhow::Result<Option<Args>> {
    let mut args = Args {
        inputs: Vec::new(),
        model: Model::V1,
        model_dir: None,
        cache_dir: None,
        runtime_path: None,
        threads: 1,
        line_mode: false,
        json: false,
        download_only: false,
        no_auto_orient: false,
    };
    let mut it = iter.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("waraqa {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            "--model" => {
                let val = it
                    .next()
                    .context("--model requires a value (v1 or v1-int8)")?;
                args.model = val.parse().context("invalid --model")?;
            }
            "--model-dir" => {
                args.model_dir = Some(PathBuf::from(
                    it.next().context("--model-dir requires a path")?,
                ));
            }
            "--cache-dir" => {
                args.cache_dir = Some(PathBuf::from(
                    it.next().context("--cache-dir requires a path")?,
                ));
            }
            "--ort-library" => {
                args.runtime_path = Some(PathBuf::from(
                    it.next().context("--ort-library requires a path")?,
                ));
            }
            "--threads" => {
                let val = it.next().context("--threads requires a positive integer")?;
                args.threads = val.parse().context("invalid --threads")?;
            }
            "--line" => args.line_mode = true,
            "--json" => args.json = true,
            "--no-auto-orient" => args.no_auto_orient = true,
            "--download" => args.download_only = true,
            other if other.starts_with('-') => bail!("unknown flag: {other}\n\n{}", usage()),
            path => args.inputs.push(PathBuf::from(path)),
        }
    }
    if !args.download_only && args.inputs.is_empty() {
        bail!(
            "provide at least one image path (or --download)\n\n{}",
            usage()
        );
    }
    Ok(Some(args))
}

fn run() -> anyhow::Result<()> {
    let Some(args) = parse_args(env::args().skip(1))? else {
        return Ok(());
    };
    let model_dir = if let Some(dir) = args.model_dir {
        models::verify(args.model, &dir)
            .with_context(|| format!("verifying models in {}", dir.display()))?;
        dir
    } else {
        let cache = args.cache_dir.unwrap_or_else(default_cache_dir);
        models::ensure(args.model, &cache)
            .with_context(|| format!("ensuring {} models in {}", args.model, cache.display()))?
    };

    if args.download_only {
        println!("Verified {} models in {}", args.model, model_dir.display());
        return Ok(());
    }

    let options = InferenceOptions {
        threads: args.threads,
        runtime_path: args.runtime_path,
        load_line_detector: !args.line_mode,
        auto_orient: !args.no_auto_orient,
    };
    let mut ocr =
        Waraqa::load(args.model, &model_dir, options).context("loading Waraqa ONNX sessions")?;

    let multi = args.inputs.len() > 1;
    for path in &args.inputs {
        let img = image::open(path).with_context(|| format!("opening image {}", path.display()))?;
        if args.line_mode {
            let rec = ocr
                .recognize_line(&img, true, true)
                .with_context(|| format!("recognizing line {}", path.display()))?;
            if args.json {
                println!("{}", serde_json::to_string(&rec)?);
            } else if multi {
                println!("{}\t{}", path.display(), rec.text);
            } else {
                println!("{}", rec.text);
            }
        } else {
            let page = ocr
                .recognize_page(&img)
                .with_context(|| format!("recognizing page {}", path.display()))?;
            if args.json {
                println!("{}", serde_json::to_string(&page)?);
            } else {
                if multi {
                    println!("--- {} ---", path.display());
                }
                println!("{}", page.text());
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_flags() {
        let args = parse_args(
            [
                "--model",
                "v1-int8",
                "--threads",
                "2",
                "--line",
                "--json",
                "a.png",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap()
        .unwrap();
        assert_eq!(args.model, Model::V1Int8);
        assert_eq!(args.threads, 2);
        assert!(args.line_mode);
        assert!(args.json);
        assert_eq!(args.inputs, vec![PathBuf::from("a.png")]);
    }
}
