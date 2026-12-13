//! Command-line interface for Waraqa Arabic OCR (`waraqa-cli`).

use std::env;
use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, bail};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, metadata::Orientation};
use waraqa::{InferenceOptions, LineCrop, Model, Waraqa, models};

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Help,
    Version,
    Download {
        model: Model,
        cache_dir: Option<PathBuf>,
    },
    Run(RunArgs),
}

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Page { auto_orient: bool },
    Line,
}

#[derive(Debug, PartialEq, Eq)]
struct RunArgs {
    inputs: Vec<PathBuf>,
    model: Model,
    source: ModelSource,
    runtime_path: Option<PathBuf>,
    threads: usize,
    mode: Mode,
    json: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum ModelSource {
    LocalDir(PathBuf),
    Cache(Option<PathBuf>),
}

fn default_cache_root() -> PathBuf {
    dirs::cache_dir().unwrap_or_else(|| PathBuf::from("."))
}

fn usage() -> &'static str {
    "Usage: waraqa [OPTIONS] <IMAGE>...\n\n\
     Fast, offline Arabic OCR for modern and classical (turath) printed books on CPU.\n\n\
     Options:\n\
       --model <v1|v1-int8>     Model variant (default: v1)\n\
       --model-dir <DIR>        Directory containing verified ONNX files (skips downloads)\n\
       --cache-dir <DIR>        Model cache root (models live under <DIR>/waraqa/<model>)\n\
       --ort-library <PATH>     Explicit path to libonnxruntime shared library\n\
       --threads <N>            CPU threads per ONNX session (default: 1)\n\
       --line                   Treat each input as a single text line instead of a full page\n\
       --json                   Emit structured JSON with line boxes and confidences\n\
       --no-auto-orient         Disable 90°/270° sideways page detection\n\
       --download               Download and verify pinned models, then exit\n\
       -h, --help               Show this help\n\
       -V, --version            Show version"
}

fn next_path_arg(it: &mut impl Iterator<Item = OsString>, flag: &str) -> anyhow::Result<PathBuf> {
    it.next()
        .map(PathBuf::from)
        .with_context(|| format!("{flag} requires a path"))
}

fn next_utf8_arg(
    it: &mut impl Iterator<Item = OsString>,
    flag: &str,
    missing: &str,
) -> anyhow::Result<String> {
    let raw = it.next().with_context(|| missing.to_owned())?;
    raw.into_string()
        .map_err(|raw| anyhow::anyhow!("invalid {flag}: {}", raw.to_string_lossy()))
}

fn parse_args<I: IntoIterator<Item = OsString>>(iter: I) -> anyhow::Result<Action> {
    let mut inputs = Vec::new();
    let mut model = Model::V1;
    let mut model_dir: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut runtime_path: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;
    let mut line_mode = false;
    let mut json = false;
    let mut download_only = false;
    let mut auto_orient = true;
    let mut positional_only = false;

    let mut it = iter.into_iter();
    while let Some(arg) = it.next() {
        if positional_only {
            inputs.push(PathBuf::from(arg));
            continue;
        }
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(Action::Help),
            Some("-V" | "--version") => return Ok(Action::Version),
            Some("--") => positional_only = true,
            Some("--model") => {
                let val = next_utf8_arg(
                    &mut it,
                    "--model",
                    "--model requires a value (v1 or v1-int8)",
                )?;
                model = val.parse().context("invalid --model")?;
            }
            Some("--model-dir") => model_dir = Some(next_path_arg(&mut it, "--model-dir")?),
            Some("--cache-dir") => cache_dir = Some(next_path_arg(&mut it, "--cache-dir")?),
            Some("--ort-library") => runtime_path = Some(next_path_arg(&mut it, "--ort-library")?),
            Some("--threads") => {
                let val = next_utf8_arg(
                    &mut it,
                    "--threads",
                    "--threads requires a positive integer",
                )?;
                let parsed: usize = val.parse().context("invalid --threads")?;
                if parsed == 0 {
                    bail!("--threads must be at least 1");
                }
                threads = Some(parsed);
            }
            Some("--line") => line_mode = true,
            Some("--json") => json = true,
            Some("--no-auto-orient") => auto_orient = false,
            Some("--download") => download_only = true,
            Some(other) if other.starts_with('-') => bail!("unknown flag: {other}\n\n{}", usage()),
            None if arg.as_encoded_bytes().starts_with(b"-") => {
                bail!("unknown flag: {}\n\n{}", arg.to_string_lossy(), usage())
            }
            _ => inputs.push(PathBuf::from(arg)),
        }
    }

    if model_dir.is_some() && cache_dir.is_some() {
        bail!("--model-dir and --cache-dir cannot be used together");
    }
    if download_only {
        if model_dir.is_some() {
            bail!("--download cannot be used with --model-dir");
        }
        if !inputs.is_empty()
            || line_mode
            || json
            || !auto_orient
            || runtime_path.is_some()
            || threads.is_some()
        {
            bail!("--download cannot be combined with image paths or OCR options");
        }
        return Ok(Action::Download { model, cache_dir });
    }
    if inputs.is_empty() {
        bail!(
            "provide at least one image path (or --download)\n\n{}",
            usage()
        );
    }

    let source = match model_dir {
        Some(dir) => ModelSource::LocalDir(dir),
        None => ModelSource::Cache(cache_dir),
    };
    let mode = if line_mode {
        Mode::Line
    } else {
        Mode::Page { auto_orient }
    };
    Ok(Action::Run(RunArgs {
        inputs,
        model,
        source,
        runtime_path,
        threads: threads.unwrap_or_else(|| InferenceOptions::default().threads),
        mode,
        json,
    }))
}

const MAX_DECODE_SIDE: u32 = 65_536;
const MAX_DECODE_PIXELS: u64 = 64_000_000;
const MAX_DECODE_BYTES: u64 = 512 * 1024 * 1024;

fn orientation_requires_copy(orientation: Orientation) -> bool {
    matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    )
}

fn validate_decode_budget(
    path: &Path,
    width: u32,
    height: u32,
    total_bytes: u64,
    orientation: Orientation,
) -> anyhow::Result<()> {
    if width > MAX_DECODE_SIDE || height > MAX_DECODE_SIDE {
        bail!(
            "image {} dimensions {width}x{height} exceed maximum supported side length {MAX_DECODE_SIDE}",
            path.display()
        );
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_DECODE_PIXELS {
        bail!(
            "image {} pixel count {pixels} ({width}x{height}) exceeds maximum {MAX_DECODE_PIXELS}",
            path.display()
        );
    }
    if total_bytes > MAX_DECODE_BYTES {
        bail!(
            "image {} decoded buffer size {total_bytes} bytes ({width}x{height}) exceeds memory limit of {MAX_DECODE_BYTES} bytes",
            path.display()
        );
    }
    if orientation_requires_copy(orientation) {
        let peak_bytes = total_bytes.saturating_mul(2);
        if peak_bytes > MAX_DECODE_BYTES {
            bail!(
                "image {} EXIF orientation {orientation:?} requires {peak_bytes} bytes ({width}x{height}), exceeding memory limit of {MAX_DECODE_BYTES} bytes",
                path.display()
            );
        }
    }
    Ok(())
}

fn reserve_decoder_limits(
    path: &Path,
    decoder: &mut impl ImageDecoder,
    limits: &mut Limits,
) -> anyhow::Result<Orientation> {
    let (width, height) = decoder.dimensions();
    let total_bytes = decoder.total_bytes();
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    validate_decode_budget(path, width, height, total_bytes, orientation)?;
    limits
        .reserve(total_bytes)
        .with_context(|| format!("reserving decode buffer for {}", path.display()))?;
    decoder
        .set_limits(limits.clone())
        .with_context(|| format!("applying decode limits to {}", path.display()))?;
    Ok(orientation)
}

fn open_image_oriented(path: &Path) -> anyhow::Result<DynamicImage> {
    let mut reader = ImageReader::open(path)
        .with_context(|| format!("opening image {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("detecting format of image {}", path.display()))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_SIDE);
    limits.max_image_height = Some(MAX_DECODE_SIDE);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    reader.limits(limits.clone());
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("decoding image {}", path.display()))?;
    let orientation = reserve_decoder_limits(path, &mut decoder, &mut limits)?;
    let mut img = DynamicImage::from_decoder(decoder)
        .with_context(|| format!("reading pixels of {}", path.display()))?;
    img.apply_orientation(orientation);
    Ok(img)
}

fn is_broken_pipe(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<io::Error>()
            .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
            || cause
                .downcast_ref::<serde_json::Error>()
                .and_then(serde_json::Error::io_error_kind)
                == Some(io::ErrorKind::BrokenPipe)
    })
}

fn run(out: &mut impl Write) -> anyhow::Result<()> {
    let args = match parse_args(env::args_os().skip(1))? {
        Action::Help => {
            writeln!(out, "{}", usage())?;
            return Ok(());
        }
        Action::Version => {
            writeln!(out, "waraqa {}", env!("CARGO_PKG_VERSION"))?;
            return Ok(());
        }
        Action::Download { model, cache_dir } => {
            let cache = cache_dir.unwrap_or_else(default_cache_root);
            let model_dir = models::ensure(model, &cache)
                .with_context(|| format!("ensuring {model} models in {}", cache.display()))?;
            writeln!(out, "Verified {model} models in {}", model_dir.display())?;
            return Ok(());
        }
        Action::Run(args) => args,
    };

    let needs_lines = matches!(args.mode, Mode::Page { .. });
    let model_dir = match args.source {
        ModelSource::LocalDir(dir) => {
            if needs_lines {
                models::verify(args.model, &dir)
            } else {
                models::verify_reader(args.model, &dir)
            }
            .with_context(|| format!("verifying models in {}", dir.display()))?;
            dir
        }
        ModelSource::Cache(cache_dir) => {
            let cache = cache_dir.unwrap_or_else(default_cache_root);
            if needs_lines {
                models::ensure(args.model, &cache)
            } else {
                models::ensure_reader(args.model, &cache)
            }
            .with_context(|| format!("ensuring {} models in {}", args.model, cache.display()))?
        }
    };

    let options = InferenceOptions {
        threads: args.threads,
        load_line_detector: needs_lines,
        auto_orient: matches!(args.mode, Mode::Page { auto_orient: true }),
    };
    let mut ocr = match args.runtime_path.as_deref() {
        Some(runtime) => Waraqa::load_with_runtime(args.model, &model_dir, runtime, &options),
        None => Waraqa::load(args.model, &model_dir, &options),
    }
    .context("loading Waraqa ONNX sessions")?;

    let multi = args.inputs.len() > 1;
    for path in &args.inputs {
        let img = open_image_oriented(path)?;
        match args.mode {
            Mode::Line => {
                let rec = ocr
                    .recognize_line(&img, LineCrop::AutoSplit)
                    .with_context(|| format!("recognizing line {}", path.display()))?;
                if args.json {
                    serde_json::to_writer(&mut *out, &rec)?;
                    writeln!(out)?;
                } else if multi {
                    writeln!(out, "{}\t{}", path.display(), rec.text)?;
                } else {
                    writeln!(out, "{}", rec.text)?;
                }
            }
            Mode::Page { .. } => {
                let page = ocr
                    .recognize_page(&img)
                    .with_context(|| format!("recognizing page {}", path.display()))?;
                if args.json {
                    serde_json::to_writer(&mut *out, &page)?;
                    writeln!(out)?;
                } else {
                    if multi {
                        writeln!(out, "--- {} ---", path.display())?;
                    }
                    writeln!(out, "{}", page.text())?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn exit_for_result(result: anyhow::Result<()>, err_out: &mut impl Write) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) if is_broken_pipe(&err) => ExitCode::SUCCESS,
        Err(err) => {
            let _ = writeln!(err_out, "error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    exit_for_result(run(&mut stdout), &mut stderr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> anyhow::Result<Action> {
        parse_args(args.iter().map(OsString::from))
    }

    #[test]
    fn default_cache_root_does_not_double_waraqa_segment() {
        let dir = models::model_dir(Model::V1, &default_cache_root());
        let tail: Vec<_> = dir
            .components()
            .rev()
            .take(3)
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        assert_eq!(tail[0], "v1");
        assert_eq!(tail[1], "waraqa");
        assert_ne!(tail.get(2).map(String::as_str), Some("waraqa"));
    }

    #[test]
    fn parses_flags_and_rejects_invalid_combinations() {
        let Action::Run(run) = parse(&[
            "--model",
            "v1-int8",
            "--threads",
            "2",
            "--line",
            "--json",
            "--",
            "-dash.png",
        ])
        .unwrap() else {
            panic!("expected Run action");
        };
        assert_eq!(run.model, Model::V1Int8);
        assert_eq!(run.threads, 2);
        assert_eq!(run.mode, Mode::Line);
        assert!(run.json);
        assert_eq!(run.inputs, vec![PathBuf::from("-dash.png")]);

        assert_eq!(parse(&["--help"]).unwrap(), Action::Help);
        assert_eq!(parse(&["--version"]).unwrap(), Action::Version);
        assert!(matches!(
            parse(&["--download"]).unwrap(),
            Action::Download { .. }
        ));
        assert!(parse(&["--threads", "0", "a.png"]).is_err());
        assert!(parse(&["--model-dir", "/a", "--cache-dir", "/b", "a.png"]).is_err());
        assert!(parse(&["--download", "--model-dir", "/a"]).is_err());
        assert!(parse(&["--download", "page.png"]).is_err());
        assert!(parse(&["--download", "--line"]).is_err());
        assert!(parse(&["--download", "--threads", "2"]).is_err());
        assert!(parse(&[]).is_err());
    }

    fn jpeg_with_exif_orientation(img: &DynamicImage, orientation: u8) -> Vec<u8> {
        let mut raw = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut raw),
            image::ImageFormat::Jpeg,
        )
        .unwrap();
        assert_eq!(&raw[..2], &[0xFF, 0xD8]);
        let app1: [u8; 36] = [
            0xFF,
            0xE1,
            0x00,
            0x22, // length = 34
            b'E',
            b'x',
            b'i',
            b'f',
            0x00,
            0x00,
            b'I',
            b'I', // little-endian TIFF
            0x2A,
            0x00,
            0x08,
            0x00,
            0x00,
            0x00, // IFD0 offset = 8
            0x01,
            0x00, // 1 entry
            0x12,
            0x01, // tag 0x0112 = Orientation
            0x03,
            0x00, // type SHORT
            0x01,
            0x00,
            0x00,
            0x00, // count = 1
            orientation,
            0x00,
            0x00,
            0x00, // value
            0x00,
            0x00,
            0x00,
            0x00, // next IFD = 0
        ];
        let mut out = Vec::with_capacity(raw.len() + app1.len());
        out.extend_from_slice(&raw[..2]);
        out.extend_from_slice(&app1);
        out.extend_from_slice(&raw[2..]);
        out
    }

    #[test]
    fn open_image_oriented_applies_exif_orientations_2_3_and_6() {
        // 32x16 asymmetric image with a single dark 8x8 block in the top-left corner.
        let mut upright = image::GrayImage::from_pixel(32, 16, image::Luma([240]));
        for y in 0..8 {
            for x in 0..8 {
                upright.put_pixel(x, y, image::Luma([10]));
            }
        }
        let upright_dyn = DynamicImage::ImageLuma8(upright);
        let cases = [
            // Orientation 2 (horizontal flip): stored pixels are mirrored horizontally.
            (2_u8, upright_dyn.fliph()),
            // Orientation 3 (180°): stored pixels are rotated 180°.
            (3_u8, upright_dyn.rotate180()),
            // Orientation 6 (90° CW to view): stored pixels are rotated 270° CW (90° CCW).
            (6_u8, upright_dyn.rotate270()),
        ];
        let pid = std::process::id();
        for (orientation, stored) in cases {
            let path = std::env::temp_dir().join(format!("waraqa-exif-{pid}-{orientation}.jpg"));
            let bytes = jpeg_with_exif_orientation(&stored, orientation);
            std::fs::write(&path, bytes).unwrap();
            let decoded = open_image_oriented(&path);
            let _ = std::fs::remove_file(&path);
            let decoded = decoded.unwrap().to_luma8();
            assert_eq!(
                decoded.dimensions(),
                (32, 16),
                "orientation {orientation} dimensions"
            );
            assert!(
                decoded.get_pixel(3, 3)[0] < 40,
                "orientation {orientation}: top-left should be dark, got {}",
                decoded.get_pixel(3, 3)[0]
            );
            assert!(
                decoded.get_pixel(28, 12)[0] > 200,
                "orientation {orientation}: bottom-right should be light, got {}",
                decoded.get_pixel(28, 12)[0]
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn parse_args_preserves_non_utf8_unix_paths() {
        use std::os::unix::ffi::OsStringExt;

        let bad_dir = OsString::from_vec(b"/tmp/models_\xff".to_vec());
        let bad_ort = OsString::from_vec(b"/tmp/libort_\xfe.so".to_vec());
        let bad_img = OsString::from_vec(b"scan_\xff.png".to_vec());
        let bad_dash = OsString::from_vec(b"-scan_\xfe.png".to_vec());

        let Action::Run(run) = parse_args([
            OsString::from("--model-dir"),
            bad_dir.clone(),
            OsString::from("--ort-library"),
            bad_ort.clone(),
            bad_img.clone(),
            OsString::from("--"),
            bad_dash.clone(),
        ])
        .unwrap() else {
            panic!("expected Run action");
        };
        assert_eq!(run.source, ModelSource::LocalDir(PathBuf::from(bad_dir)));
        assert_eq!(run.runtime_path, Some(PathBuf::from(bad_ort)));
        assert_eq!(
            run.inputs,
            vec![PathBuf::from(bad_img), PathBuf::from(bad_dash)]
        );
    }

    struct FailingWriter(io::ErrorKind);

    impl Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(self.0, "simulated write failure"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::new(self.0, "simulated flush failure"))
        }
    }

    #[test]
    fn broken_pipe_and_stderr_write_errors_exit_cleanly_without_panicking() {
        let rec = waraqa::Recognition {
            text: "مرحبا".into(),
            visual: "ابحرم".into(),
            confidence: 0.99,
        };
        let mut bp = FailingWriter(io::ErrorKind::BrokenPipe);
        let json_bp_err: anyhow::Error = serde_json::to_writer(&mut bp, &rec).unwrap_err().into();
        assert!(is_broken_pipe(&json_bp_err));
        let mut err_buf = Vec::new();
        assert_eq!(
            exit_for_result(Err(json_bp_err), &mut err_buf),
            ExitCode::SUCCESS
        );
        assert_eq!(err_buf, Vec::<u8>::new());

        let io_bp_err: anyhow::Error = writeln!(&mut bp, "hello").unwrap_err().into();
        assert!(is_broken_pipe(&io_bp_err));
        assert_eq!(
            exit_for_result(Err(io_bp_err), &mut err_buf),
            ExitCode::SUCCESS
        );

        let mut other = FailingWriter(io::ErrorKind::PermissionDenied);
        let other_err: anyhow::Error = serde_json::to_writer(&mut other, &rec).unwrap_err().into();
        assert!(!is_broken_pipe(&other_err));
        // Even if stderr itself fails to write, exit_for_result must not panic.
        let mut failing_stderr = FailingWriter(io::ErrorKind::BrokenPipe);
        assert_eq!(
            exit_for_result(Err(other_err), &mut failing_stderr),
            ExitCode::FAILURE
        );
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn minimal_png_header(width: u32, height: u32, color_type: u8) -> Vec<u8> {
        let mut out = Vec::from([0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let mut ihdr = Vec::with_capacity(17);
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        out.extend_from_slice(&13_u32.to_be_bytes());
        out.extend_from_slice(&ihdr);
        out.extend_from_slice(&crc32(&ihdr).to_be_bytes());
        // Minimal IDAT chunk so `into_decoder()` parses IHDR and reaches `validate_decode_budget`.
        let idat = b"IDAT\x78\x01\x01\x00\x00\xff\xff\x00\x00\x00\x01";
        out.extend_from_slice(&((idat.len() - 4) as u32).to_be_bytes());
        out.extend_from_slice(idat);
        out.extend_from_slice(&crc32(idat).to_be_bytes());
        out.extend_from_slice(&0_u32.to_be_bytes());
        out.extend_from_slice(b"IEND");
        out.extend_from_slice(&crc32(b"IEND").to_be_bytes());
        out
    }

    #[test]
    fn open_image_oriented_rejects_oversized_png_before_pixel_allocation() {
        // 16,384 x 16,384 RGB PNG (768 MiB decoded) must fail cleanly without allocating pixels.
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("waraqa-oversized-{pid}.png"));
        std::fs::write(&path, minimal_png_header(16_384, 16_384, 2)).unwrap();
        let res = open_image_oriented(&path);
        let _ = std::fs::remove_file(&path);
        let err = format!("{:#}", res.unwrap_err());
        assert!(
            err.contains("exceeds maximum") || err.contains("memory limit"),
            "unexpected error: {err}"
        );

        // Byte budget also rejects 16-bit RGBA images whose pixel count is below 64M but > 512 MiB.
        assert!(
            validate_decode_budget(
                Path::new("big.png"),
                8_000,
                8_000,
                600 * 1024 * 1024,
                Orientation::NoTransforms,
            )
            .is_err()
        );
        assert!(
            validate_decode_budget(
                Path::new("wide.png"),
                70_000,
                1,
                70_000,
                Orientation::NoTransforms,
            )
            .is_err()
        );
        validate_decode_budget(
            Path::new("normal.png"),
            4_000,
            3_000,
            36_000_000,
            Orientation::NoTransforms,
        )
        .unwrap();
    }

    #[test]
    fn validate_decode_budget_accounts_for_full_copy_exif_rotations() {
        // 20,000 x 2,800 RGB16 = 336,000,000 bytes: fits alone or with in-place transforms,
        // but 90°/270° EXIF transforms allocate a second 336 MB buffer (672 MB > 512 MiB).
        for in_place in [
            Orientation::NoTransforms,
            Orientation::Rotate180,
            Orientation::FlipHorizontal,
            Orientation::FlipVertical,
        ] {
            validate_decode_budget(
                Path::new("wide16.png"),
                20_000,
                2_800,
                336_000_000,
                in_place,
            )
            .unwrap();
        }
        for allocating in [
            Orientation::Rotate90,
            Orientation::Rotate270,
            Orientation::Rotate90FlipH,
            Orientation::Rotate270FlipH,
        ] {
            let err = validate_decode_budget(
                Path::new("wide16.png"),
                20_000,
                2_800,
                336_000_000,
                allocating,
            )
            .unwrap_err();
            assert!(format!("{err:#}").contains("EXIF orientation"), "{err:#}");
        }
        // Boundary: exactly half of MAX_DECODE_BYTES passes Rotate90; +1 byte fails.
        validate_decode_budget(
            Path::new("half.png"),
            8_000,
            4_096,
            MAX_DECODE_BYTES / 2,
            Orientation::Rotate90,
        )
        .unwrap();
        assert!(
            validate_decode_budget(
                Path::new("over_half.png"),
                8_000,
                4_096,
                MAX_DECODE_BYTES / 2 + 1,
                Orientation::Rotate90,
            )
            .is_err()
        );
    }

    #[test]
    fn reserve_decoder_limits_deducts_output_bytes_before_applying_decoder_limits() {
        struct BudgetCheckingDecoder {
            dims: (u32, u32),
            color: image::ColorType,
            scratch_bytes: u64,
            seen_remaining_alloc: Option<u64>,
        }

        impl ImageDecoder for BudgetCheckingDecoder {
            fn dimensions(&self) -> (u32, u32) {
                self.dims
            }

            fn color_type(&self) -> image::ColorType {
                self.color
            }

            fn read_image(self, _buf: &mut [u8]) -> image::ImageResult<()> {
                Ok(())
            }

            fn read_image_boxed(self: Box<Self>, _buf: &mut [u8]) -> image::ImageResult<()> {
                Ok(())
            }

            fn set_limits(&mut self, mut limits: Limits) -> image::ImageResult<()> {
                self.seen_remaining_alloc = limits.max_alloc;
                limits.reserve(self.scratch_bytes)
            }
        }

        // Mirrors 7,500 x 7,000 RGBA16 (420 MB output + 420 MB deflate strip scratch > 512 MiB).
        let mut limits = Limits::default();
        limits.max_image_width = Some(MAX_DECODE_SIDE);
        limits.max_image_height = Some(MAX_DECODE_SIDE);
        limits.max_alloc = Some(MAX_DECODE_BYTES);
        let mut decoder = BudgetCheckingDecoder {
            dims: (7_500, 7_000),
            color: image::ColorType::Rgba16,
            scratch_bytes: 420_000_000,
            seen_remaining_alloc: None,
        };
        let err = reserve_decoder_limits(Path::new("page16.tiff"), &mut decoder, &mut limits)
            .unwrap_err();
        assert_eq!(
            decoder.seen_remaining_alloc,
            Some(MAX_DECODE_BYTES - 420_000_000)
        );
        assert!(
            format!("{err:#}").contains("applying decode limits"),
            "{err:#}"
        );
    }
}
