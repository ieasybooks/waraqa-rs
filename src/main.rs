//! Command-line interface for Waraqa Arabic OCR (`waraqa-cli`).

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, bail};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, metadata::Orientation};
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
/// Maximum encoded input size for decoders that read the full stream into a `Vec<u8>`
/// (`JpegDecoder::new`), leaving headroom for `Vec` growth and decoded pixel buffers within
/// `MAX_DECODE_BYTES`.
const MAX_BUFFERED_INPUT_BYTES: u64 = 128 * 1024 * 1024;
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];
/// Initial chunk buffer capacity used by `png` (`CHUNK_BUFFER_SIZE`), which doubles on growth.
const PNG_CHUNK_BUFFER_INIT: u64 = 128;
/// Maximum peak allocation allowed for PNG ancillary metadata chunks (including `png`'s
/// retained chunk buffer, parsed metadata clones, and `eXIf` metadata copies).
const MAX_PNG_METADATA_BYTES: u64 = 64 * 1024 * 1024;

struct PngMetadataBudget {
    retained_bytes: u64,
    decoder_alloc_limit: u64,
}

struct PngChunkSummary {
    ihdr_width: Option<u32>,
    max_chunk_len: u64,
    palette_bytes: u64,
    trns_bytes: u64,
    exif_bytes: u64,
    text_raw_bytes: u64,
    text_utf8_extra: u64,
}

fn scan_png_chunks<R: Read + Seek>(reader: &mut R, file_len: u64) -> Option<PngChunkSummary> {
    let mut sig = [0u8; 8];
    if reader.read_exact(&mut sig).is_err() || sig != PNG_SIGNATURE {
        return None;
    }

    let mut summary = PngChunkSummary {
        ihdr_width: None,
        max_chunk_len: 0,
        palette_bytes: 0,
        trns_bytes: 0,
        exif_bytes: 0,
        text_raw_bytes: 0,
        text_utf8_extra: 0,
    };
    let mut header = [0u8; 8];

    while reader.read_exact(&mut header).is_ok() {
        let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        if len > i32::MAX as u32 {
            break;
        }
        let chunk_type = [header[4], header[5], header[6], header[7]];
        if chunk_type == *b"IDAT" || chunk_type == *b"IEND" {
            break;
        }

        let Ok(pos) = reader.stream_position() else {
            break;
        };
        let len_u64 = u64::from(len);
        match &chunk_type {
            b"IHDR" if len == 13 && summary.ihdr_width.is_none() => {
                let mut w_bytes = [0u8; 4];
                if reader.read_exact(&mut w_bytes).is_ok() {
                    summary.ihdr_width = Some(u32::from_be_bytes(w_bytes).min(MAX_DECODE_SIDE));
                }
            }
            b"PLTE" if (3..=768).contains(&len) => {
                // `png` buffers valid `PLTE` chunks (3..=768 bytes) in `raw_bytes` (growing it
                // up to 1024 bytes) and retains a cloned `info.palette` copy.
                summary.max_chunk_len = summary.max_chunk_len.max(len_u64);
                summary.palette_bytes = summary.palette_bytes.max(len_u64);
            }
            b"tRNS" if (1..=256).contains(&len) => {
                // `png` buffers valid `tRNS` chunks (1..=256 bytes) in `raw_bytes` (growing it
                // up to 256 bytes) and retains a cloned `info.trns` copy.
                summary.max_chunk_len = summary.max_chunk_len.max(len_u64);
                summary.trns_bytes = summary.trns_bytes.max(len_u64);
            }
            b"eXIf" => {
                summary.max_chunk_len = summary.max_chunk_len.max(len_u64);
                summary.exif_bytes = summary.exif_bytes.max(len_u64);
            }
            b"tEXt" => {
                // `png` decodes Latin-1 `tEXt` bytes to UTF-8 `String` (up to 2x expansion)
                // while only reserving `len` against `png::Limits::bytes`.
                summary.max_chunk_len = summary.max_chunk_len.max(len_u64);
                summary.text_raw_bytes = summary.text_raw_bytes.saturating_add(len_u64.max(64));
                summary.text_utf8_extra = summary.text_utf8_extra.saturating_add(len_u64);
            }
            b"zTXt" | b"iTXt" => {
                // `zTXt`/`iTXt` keywords (<= 79 Latin-1 bytes) expand to UTF-8; payloads stay 1x.
                summary.max_chunk_len = summary.max_chunk_len.max(len_u64);
                summary.text_raw_bytes = summary.text_raw_bytes.saturating_add(len_u64.max(64));
                summary.text_utf8_extra = summary.text_utf8_extra.saturating_add(len_u64.min(80));
            }
            // `iCCP` chunks are skipped via `png::Decoder::set_ignore_iccp_chunk(true)` so they
            // never grow `raw_bytes`, decompress, or borrow budget from pixels or text chunks.
            _ => {}
        }

        let next = pos.saturating_add(len_u64).saturating_add(4);
        if (file_len > 0 && next > file_len) || reader.seek(io::SeekFrom::Start(next)).is_err() {
            break;
        }
    }

    Some(summary)
}

fn inspect_png_metadata<R: Read + Seek>(
    path: &Path,
    reader: &mut R,
    file_len: u64,
) -> anyhow::Result<PngMetadataBudget> {
    reader
        .seek(io::SeekFrom::Start(0))
        .with_context(|| format!("rewinding PNG {}", path.display()))?;
    let summary = scan_png_chunks(reader, file_len);
    reader
        .seek(io::SeekFrom::Start(0))
        .with_context(|| format!("rewinding PNG {}", path.display()))?;

    let Some(summary) = summary else {
        return Ok(PngMetadataBudget {
            retained_bytes: 0,
            decoder_alloc_limit: MAX_PNG_METADATA_BYTES,
        });
    };

    let mut raw_buf_cap = PNG_CHUNK_BUFFER_INIT;
    while raw_buf_cap < summary.max_chunk_len {
        raw_buf_cap = raw_buf_cap.saturating_mul(2);
    }
    // Exact upper bound for one RGBA16 output scanline reserved by `png::Reader::next_frame`.
    let scanline_headroom = u64::from(summary.ihdr_width.unwrap_or(MAX_DECODE_SIDE))
        .saturating_mul(8)
        .saturating_add(64);
    let png_charged_raw = raw_buf_cap.saturating_sub(PNG_CHUNK_BUFFER_INIT);
    let decoder_alloc_limit = png_charged_raw
        .saturating_add(summary.text_raw_bytes)
        .saturating_add(scanline_headroom);
    // Upper bound on all memory retained by `PngDecoder`: `png::Limits::bytes` charges plus
    // uncharged initial chunk buffer, Latin-1 -> UTF-8 expansion, `info.palette`, `info.trns`,
    // and `info.exif_metadata`.
    let retained_bytes = PNG_CHUNK_BUFFER_INIT
        .saturating_add(decoder_alloc_limit)
        .saturating_add(summary.text_utf8_extra)
        .saturating_add(summary.palette_bytes)
        .saturating_add(summary.trns_bytes)
        .saturating_add(summary.exif_bytes);
    // `PngDecoderIgnoringIccp::orientation()` borrows `info.exif_metadata` without cloning,
    // so peak metadata allocation occurs while `raw_bytes` doubles to `raw_buf_cap`.
    let metadata_peak = if raw_buf_cap > PNG_CHUNK_BUFFER_INIT {
        retained_bytes.saturating_add(raw_buf_cap / 2)
    } else {
        retained_bytes
    };
    if metadata_peak > MAX_PNG_METADATA_BYTES {
        bail!(
            "image {} PNG metadata peak allocation {metadata_peak} bytes exceeds metadata limit of {MAX_PNG_METADATA_BYTES} bytes",
            path.display()
        );
    }

    Ok(PngMetadataBudget {
        retained_bytes,
        decoder_alloc_limit,
    })
}

struct BoundedFile {
    file: fs::File,
    max_bytes: u64,
    pos: u64,
}

impl BoundedFile {
    fn open(path: &Path, max_bytes: u64) -> anyhow::Result<(Self, u64)> {
        let file =
            fs::File::open(path).with_context(|| format!("opening image {}", path.display()))?;
        let meta = file
            .metadata()
            .with_context(|| format!("inspecting image {}", path.display()))?;
        let file_len = meta.len();
        if meta.is_file() && file_len > max_bytes {
            bail!(
                "image {} encoded size {file_len} bytes exceeds memory limit of {max_bytes} bytes",
                path.display()
            );
        }
        Ok((
            Self {
                file,
                max_bytes,
                pos: 0,
            },
            file_len,
        ))
    }

    fn tighten_limit(&mut self, path: &Path, limit: u64, file_len: u64) -> anyhow::Result<()> {
        if file_len > limit {
            bail!(
                "image {} encoded size {file_len} bytes exceeds buffered input limit of {limit} bytes",
                path.display()
            );
        }
        self.max_bytes = self.max_bytes.min(limit);
        if self.pos > self.max_bytes {
            bail!(
                "image {} read offset {} exceeds buffered input limit of {} bytes",
                path.display(),
                self.pos,
                self.max_bytes
            );
        }
        Ok(())
    }
}

impl Read for BoundedFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let remaining = self.max_bytes.saturating_sub(self.pos);
        if remaining == 0 {
            let mut probe = [0u8; 1];
            if self.file.read(&mut probe)? > 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "encoded image size exceeds memory limit of {} bytes",
                        self.max_bytes
                    ),
                ));
            }
            return Ok(0);
        }
        let cap = usize::try_from(remaining)
            .unwrap_or(usize::MAX)
            .min(buf.len());
        let n = self.file.read(&mut buf[..cap])?;
        self.pos = self.pos.saturating_add(n as u64);
        Ok(n)
    }
}

impl Seek for BoundedFile {
    fn seek(&mut self, pos: io::SeekFrom) -> io::Result<u64> {
        let next = self.file.seek(pos)?;
        if next > self.max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "encoded image seek offset {next} exceeds memory limit of {} bytes",
                    self.max_bytes
                ),
            ));
        }
        self.pos = next;
        Ok(next)
    }
}

fn orientation_requires_copy(orientation: Orientation) -> bool {
    matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    )
}

fn read_u8_opt<R: Read>(reader: &mut R) -> Option<u8> {
    let mut b = [0u8; 1];
    reader.read_exact(&mut b).ok()?;
    Some(b[0])
}

fn read_u16_be_opt<R: Read>(reader: &mut R) -> Option<u16> {
    let mut b = [0u8; 2];
    reader.read_exact(&mut b).ok()?;
    Some(u16::from_be_bytes(b))
}

struct JpegFrameInfo {
    is_progressive: bool,
    width: u32,
    height: u32,
    components: Vec<(u8, u8)>,
}

struct JpegHeaderSummary {
    sof: Option<JpegFrameInfo>,
    first_sos_components: Option<u8>,
    retained_metadata_bytes: u64,
}

fn parse_jpeg_sof<R: Read>(reader: &mut R, is_progressive: bool) -> Option<JpegFrameInfo> {
    let length = read_u16_be_opt(reader)?;
    if length < 8 {
        return None;
    }
    let mut payload = vec![0u8; usize::from(length - 2)];
    reader.read_exact(&mut payload).ok()?;
    let height = u16::from_be_bytes([payload[1], payload[2]]);
    let width = u16::from_be_bytes([payload[3], payload[4]]);
    let num_components = payload[5];
    if num_components == 0
        || num_components > 4
        || payload.len() != 6 + 3 * usize::from(num_components)
    {
        return None;
    }
    let mut components = Vec::with_capacity(usize::from(num_components));
    for i in 0..usize::from(num_components) {
        let hv = payload[6 + 3 * i + 1];
        let h = hv >> 4;
        let v = hv & 0x0f;
        if h == 0 || v == 0 {
            return None;
        }
        components.push((h, v));
    }
    Some(JpegFrameInfo {
        is_progressive,
        width: u32::from(width),
        height: u32::from(height),
        components,
    })
}

fn scan_jpeg_headers<R: Read + Seek>(reader: &mut R) -> JpegHeaderSummary {
    const EXT_XMP_PREFIX: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";

    let mut summary = JpegHeaderSummary {
        sof: None,
        first_sos_components: None,
        retained_metadata_bytes: 0,
    };
    let mut soi = [0u8; 2];
    if reader.read_exact(&mut soi).is_err() || soi != [0xff, 0xd8] {
        return summary;
    }

    let mut last_byte = 0u8;

    while let Some(mut m) = read_u8_opt(reader) {
        // Mirror `zune-jpeg`'s marker scan: skip fill `0xFF` bytes and `0x00` stuffing.
        if (m == 0xff || m == 0x00) && last_byte == 0xff {
            while m == 0xff || m == 0x00 {
                last_byte = m;
                let Some(next) = read_u8_opt(reader) else {
                    last_byte = 0;
                    break;
                };
                m = next;
            }
        }
        if last_byte != 0xff {
            last_byte = m;
            continue;
        }
        last_byte = 0;

        match m {
            0x01 | 0xd0..=0xd8 => {}
            0xd9 => break,
            0xc0..=0xc2 => {
                if summary.sof.is_some() {
                    break;
                }
                let Some(frame) = parse_jpeg_sof(reader, m == 0xc2) else {
                    break;
                };
                summary.sof = Some(frame);
            }
            0xda => {
                let Some(length) = read_u16_be_opt(reader) else {
                    break;
                };
                if length < 3 {
                    break;
                }
                summary.first_sos_components = read_u8_opt(reader);
                break;
            }
            0xe1 | 0xe2 | 0xed => {
                // `zune-jpeg` copies and retains APP1 (EXIF/XMP/Extended XMP), APP2
                // (ICC_PROFILE/GainMap/MPF), and APP13 (IPTC) payloads throughout `decode_into`.
                let Some(length) = read_u16_be_opt(reader) else {
                    break;
                };
                if length < 2 {
                    break;
                }
                let payload_len = u64::from(length - 2);
                let mut skipped = 0u64;
                if m == 0xe1 && payload_len >= EXT_XMP_PREFIX.len() as u64 {
                    let mut prefix = [0u8; 35];
                    if reader.read_exact(&mut prefix).is_err() {
                        break;
                    }
                    skipped = 35;
                    let mult = if prefix == EXT_XMP_PREFIX { 2 } else { 1 };
                    summary.retained_metadata_bytes = summary
                        .retained_metadata_bytes
                        .saturating_add(payload_len.saturating_mul(mult));
                } else {
                    summary.retained_metadata_bytes =
                        summary.retained_metadata_bytes.saturating_add(payload_len);
                }
                let remaining = payload_len.saturating_sub(skipped);
                if remaining > 0
                    && reader
                        .seek(io::SeekFrom::Current(remaining as i64))
                        .is_err()
                {
                    break;
                }
            }
            _ => {
                let Some(length) = read_u16_be_opt(reader) else {
                    break;
                };
                if length < 2 {
                    break;
                }
                if reader
                    .seek(io::SeekFrom::Current(i64::from(length - 2)))
                    .is_err()
                {
                    break;
                }
            }
        }
    }

    summary
}

fn jpeg_scratch_bytes(frame: &JpegFrameInfo, first_sos_components: Option<u8>) -> u64 {
    if frame.width == 0 || frame.height == 0 {
        return 0;
    }

    let (mcu_x, mcu_y, is_interleaved, effective): (u64, u64, bool, Vec<(u64, u64)>) =
        if frame.components.len() == 1 {
            (
                u64::from(frame.width).div_ceil(8),
                u64::from(frame.height).div_ceil(8),
                false,
                vec![(1, 1)],
            )
        } else {
            let h_max = frame
                .components
                .iter()
                .map(|&(h, _)| u64::from(h))
                .max()
                .unwrap_or(1);
            let v_max = frame
                .components
                .iter()
                .map(|&(_, v)| u64::from(v))
                .max()
                .unwrap_or(1);
            (
                u64::from(frame.width).div_ceil(h_max * 8),
                u64::from(frame.height).div_ceil(v_max * 8),
                h_max != 1 || v_max != 1,
                frame
                    .components
                    .iter()
                    .map(|&(h, v)| (u64::from(h), u64::from(v)))
                    .collect(),
            )
        };

    // Single-MCU-row `raw_coeff` + upsampler scratch allocated by both baseline and progressive paths.
    let mut scratch = effective.iter().fold(0u64, |acc, &(h, v)| {
        acc.saturating_add(
            mcu_x
                .saturating_mul(h)
                .saturating_mul(v)
                .saturating_mul(128),
        )
    });
    if is_interleaved {
        let max_stride = effective
            .iter()
            .map(|&(h, _)| mcu_x.saturating_mul(h).saturating_mul(8))
            .max()
            .unwrap_or(0);
        scratch = scratch.saturating_add(max_stride.saturating_mul(16));
    }

    // Full-frame `Vec<i16>` coefficient planes allocated by `zune-jpeg` in
    // `decode_mcu_ycbcr_progressive` (SOF2) and `decode_mcu_ycbcr_baseline` when the first SOS
    // does not include all components.
    let needs_coeff_planes = frame.is_progressive
        || first_sos_components.is_some_and(|ns| usize::from(ns) != frame.components.len());
    if needs_coeff_planes {
        let plane_bytes = effective.iter().fold(0u64, |acc, &(h, v)| {
            let comp_bytes = mcu_x
                .saturating_mul(mcu_y)
                .saturating_mul(h)
                .saturating_mul(v)
                .saturating_mul(64)
                .saturating_mul(2);
            acc.saturating_add(comp_bytes)
        });
        scratch = scratch.saturating_add(plane_bytes);
    }

    scratch
}

/// Estimates `zune-jpeg`'s live working scratch allocations (MCU-row buffers plus full-frame
/// `i16` coefficient planes for progressive `SOF2` or separate-component sequential scans)
/// without buffering entropy-coded image data.
fn inspect_jpeg_decode_scratch<R: Read + Seek>(path: &Path, reader: &mut R) -> anyhow::Result<u64> {
    reader
        .seek(io::SeekFrom::Start(0))
        .with_context(|| format!("rewinding JPEG {}", path.display()))?;
    let summary = scan_jpeg_headers(reader);
    reader
        .seek(io::SeekFrom::Start(0))
        .with_context(|| format!("rewinding JPEG {}", path.display()))?;
    let frame_scratch = summary.sof.as_ref().map_or(0, |frame| {
        jpeg_scratch_bytes(frame, summary.first_sos_components)
    });
    Ok(frame_scratch.saturating_add(summary.retained_metadata_bytes))
}

#[derive(Clone, Copy)]
enum WebpBitstream {
    Unknown,
    Lossless,
    Lossy {
        has_alph: bool,
        alph_compressed: bool,
    },
}

impl WebpBitstream {
    fn mark_lossy(self) -> Self {
        match self {
            Self::Lossy { .. } => self,
            _ => Self::Lossy {
                has_alph: false,
                alph_compressed: false,
            },
        }
    }

    fn record_alph(self, alph_compressed: bool) -> Self {
        match self {
            Self::Lossy { has_alph: true, .. } => self,
            _ => Self::Lossy {
                has_alph: true,
                alph_compressed,
            },
        }
    }
}

/// Fixed overhead of the CLI's 8 KiB `BufReader` plus `image-webp`'s `LosslessDecoder` state.
const VP8L_DECODER_OVERHEAD: u64 = 12 * 1024;
/// Fixed overhead of the CLI's 8 KiB `BufReader` plus `image-webp`'s chunk index and decoder state.
const WEBP_READER_OVERHEAD: u64 = 10 * 1024;
const VP8L_CODE_LENGTH_CODES: usize = 19;
const VP8L_CODE_LENGTH_ORDER: [usize; VP8L_CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
const VP8L_ALPHABET_SIZES: [u16; 5] = [256 + 24, 256, 256, 256, 40];
const VP8L_MAX_TABLE_BITS: usize = 10;
const VP8L_MAX_CODE_LEN: usize = 15;
#[rustfmt::skip]
const VP8L_DISTANCE_MAP: [(i8, i8); 120] = [
    (0, 1),  (1, 0),  (1, 1),  (-1, 1), (0, 2),  (2, 0),  (1, 2),  (-1, 2),
    (2, 1),  (-2, 1), (2, 2),  (-2, 2), (0, 3),  (3, 0),  (1, 3),  (-1, 3),
    (3, 1),  (-3, 1), (2, 3),  (-2, 3), (3, 2),  (-3, 2), (0, 4),  (4, 0),
    (1, 4),  (-1, 4), (4, 1),  (-4, 1), (3, 3),  (-3, 3), (2, 4),  (-2, 4),
    (4, 2),  (-4, 2), (0, 5),  (3, 4),  (-3, 4), (4, 3),  (-4, 3), (5, 0),
    (1, 5),  (-1, 5), (5, 1),  (-5, 1), (2, 5),  (-2, 5), (5, 2),  (-5, 2),
    (4, 4),  (-4, 4), (3, 5),  (-3, 5), (5, 3),  (-5, 3), (0, 6),  (6, 0),
    (1, 6),  (-1, 6), (6, 1),  (-6, 1), (2, 6),  (-2, 6), (6, 2),  (-6, 2),
    (4, 5),  (-4, 5), (5, 4),  (-5, 4), (3, 6),  (-3, 6), (6, 3),  (-6, 3),
    (0, 7),  (7, 0),  (1, 7),  (-1, 7), (5, 5),  (-5, 5), (7, 1),  (-7, 1),
    (4, 6),  (-4, 6), (6, 4),  (-6, 4), (2, 7),  (-2, 7), (7, 2),  (-7, 2),
    (3, 7),  (-3, 7), (7, 3),  (-7, 3), (5, 6),  (-5, 6), (6, 5),  (-6, 5),
    (8, 0),  (4, 7),  (-4, 7), (7, 4),  (-7, 4), (8, 1),  (8, 2),  (6, 6),
    (-6, 6), (8, 3),  (5, 7),  (-5, 7), (7, 5),  (-7, 5), (8, 4),  (6, 7),
    (-6, 7), (7, 6),  (-7, 6), (8, 5),  (7, 7),  (-7, 7), (8, 6),  (8, 7),
];

/// Mirrors `image-webp`'s `HuffmanTreeInner` layout to size `Vec<[HuffmanTree; 5]>` accurately.
#[allow(dead_code)]
enum MirrorVp8lHuffmanTree {
    Single(u16),
    Tree {
        table_mask: u16,
        primary_table: Vec<u16>,
        secondary_table: Vec<u16>,
    },
}

const VP8L_HUFFMAN_GROUP_BYTES: u64 = (std::mem::size_of::<MirrorVp8lHuffmanTree>() * 5) as u64;

#[derive(Clone, Copy)]
struct WebpChunkSpan {
    offset: u64,
    len: u64,
}

struct Vp8lScratch {
    /// Retained transform tables (`self.transforms`) plus fixed decoder overhead.
    transforms: u64,
    /// Transient `decode_frame` peak (`color_cache` + entropy image + retained Huffman groups/tables).
    decode_peak: u64,
}

fn vp8l_subsample(size: u16, bits: u8) -> u16 {
    ((u32::from(size) + (1_u32 << bits) - 1) >> bits) as u16
}

fn vp8l_next_codeword(mut codeword: u16, table_size: u16) -> u16 {
    if codeword == table_size - 1 {
        return codeword;
    }
    let adv = (u16::BITS - 1) - (codeword ^ (table_size - 1)).leading_zeros();
    let bit = 1_u16 << adv;
    codeword &= bit - 1;
    codeword |= bit;
    codeword
}

struct Vp8lBitReader<'a, R> {
    reader: &'a mut R,
    remaining: u64,
    buf: [u8; 4096],
    pos: usize,
    len: usize,
    bits: u64,
    nbits: u8,
}

impl<'a, R: Read> Vp8lBitReader<'a, R> {
    fn new(reader: &'a mut R, remaining: u64) -> Self {
        Self {
            reader,
            remaining,
            buf: [0u8; 4096],
            pos: 0,
            len: 0,
            bits: 0,
            nbits: 0,
        }
    }

    fn refill_bytes(&mut self) -> bool {
        if self.pos < self.len {
            return true;
        }
        if self.remaining == 0 {
            return false;
        }
        let want =
            usize::try_from(self.remaining.min(self.buf.len() as u64)).unwrap_or(self.buf.len());
        let Ok(n) = self.reader.read(&mut self.buf[..want]) else {
            self.remaining = 0;
            return false;
        };
        if n == 0 {
            self.remaining = 0;
            return false;
        }
        self.pos = 0;
        self.len = n;
        self.remaining -= n as u64;
        true
    }

    fn fill(&mut self) {
        while self.nbits < 56 {
            if !self.refill_bytes() {
                break;
            }
            self.bits |= u64::from(self.buf[self.pos]) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
    }

    fn peek(&self, num: u8) -> u64 {
        self.bits & ((1_u64 << num) - 1)
    }

    fn consume(&mut self, num: u8) -> Option<()> {
        if self.nbits < num {
            return None;
        }
        self.bits >>= num;
        self.nbits -= num;
        Some(())
    }

    fn read_u32(&mut self, num: u8) -> Option<u32> {
        if self.nbits < num {
            self.fill();
        }
        let value = self.peek(num) as u32;
        self.consume(num)?;
        Some(value)
    }
}

enum Vp8lHuffmanTree {
    Single(u16),
    Tree {
        table_mask: u16,
        primary_table: Vec<u16>,
        secondary_table: Vec<u16>,
    },
}

impl Vp8lHuffmanTree {
    fn build_two(zero: u16, one: u16) -> Self {
        Self::Tree {
            table_mask: 1,
            primary_table: vec![(1 << 12) | zero, (1 << 12) | one],
            secondary_table: Vec::new(),
        }
    }

    fn is_single(&self) -> bool {
        matches!(self, Self::Single(_))
    }

    fn heap_bytes(&self) -> u64 {
        match self {
            Self::Single(_) => 0,
            Self::Tree {
                primary_table,
                secondary_table,
                ..
            } => ((primary_table.capacity() + secondary_table.capacity()) * 2) as u64,
        }
    }

    fn build_implicit(code_lengths: &[u16]) -> Option<Self> {
        let mut num_symbols = 0_usize;
        let mut histogram = [0_usize; VP8L_MAX_CODE_LEN + 1];
        for &length in code_lengths {
            let len_idx = usize::from(length);
            if len_idx > VP8L_MAX_CODE_LEN {
                return None;
            }
            histogram[len_idx] += 1;
            if length != 0 {
                num_symbols += 1;
            }
        }
        if num_symbols == 0 {
            return None;
        }
        if num_symbols == 1 {
            let sym = code_lengths.iter().position(|&x| x != 0)? as u16;
            return Some(Self::Single(sym));
        }

        let mut max_length = VP8L_MAX_CODE_LEN;
        while max_length > 1 && histogram[max_length] == 0 {
            max_length -= 1;
        }
        let mut offsets = [0_usize; VP8L_MAX_CODE_LEN + 1];
        let mut codespace_used = 0_usize;
        offsets[1] = histogram[0];
        for i in 1..max_length {
            offsets[i + 1] = offsets[i] + histogram[i];
            codespace_used = (codespace_used << 1) + histogram[i];
        }
        codespace_used = (codespace_used << 1) + histogram[max_length];
        if codespace_used != (1_usize << max_length) {
            return None;
        }

        let primary_bits = max_length.min(VP8L_MAX_TABLE_BITS);
        let primary_len = 1_usize << primary_bits;
        let primary_mask = (primary_len - 1) as u16;
        let mut primary_table = vec![0_u16; primary_len];
        let mut next_index = offsets;
        let mut sorted_symbols = vec![0_u16; code_lengths.len()];
        for (sym, &length) in code_lengths.iter().enumerate() {
            let slot = usize::from(length);
            sorted_symbols[next_index[slot]] = sym as u16;
            next_index[slot] += 1;
        }

        let mut codeword = 0_u16;
        let mut idx = histogram[0];
        for (length, &count) in histogram.iter().enumerate().take(primary_bits + 1).skip(1) {
            let table_end = 1_u16 << length;
            for _ in 0..count {
                let sym = sorted_symbols[idx];
                idx += 1;
                primary_table[usize::from(codeword)] = ((length as u16) << 12) | sym;
                codeword = vp8l_next_codeword(codeword, table_end);
            }
            if length < primary_bits {
                primary_table.copy_within(0..usize::from(table_end), usize::from(table_end));
            }
        }

        let mut secondary_table = Vec::new();
        if max_length > primary_bits {
            let mut subtable_start = 0_usize;
            let mut subtable_prefix = u16::MAX;
            for (length, &count) in histogram
                .iter()
                .enumerate()
                .take(max_length + 1)
                .skip(primary_bits + 1)
            {
                let subtable_size = 1_usize << (length - primary_bits);
                for _ in 0..count {
                    if codeword & primary_mask != subtable_prefix {
                        subtable_prefix = codeword & primary_mask;
                        subtable_start = secondary_table.len();
                        primary_table[usize::from(subtable_prefix)] =
                            ((length as u16) << 12) | subtable_start as u16;
                        secondary_table.resize(subtable_start + subtable_size, 0);
                    }
                    let sym = sorted_symbols[idx];
                    idx += 1;
                    secondary_table[subtable_start + usize::from(codeword >> primary_bits)] =
                        (sym << 4) | (length as u16);
                    codeword = vp8l_next_codeword(codeword, 1_u16 << length);
                }
                if length < max_length && codeword & primary_mask == subtable_prefix {
                    secondary_table.extend_from_within(subtable_start..);
                    primary_table[usize::from(subtable_prefix)] =
                        (((length + 1) as u16) << 12) | subtable_start as u16;
                }
            }
            if secondary_table.len() > 4096 {
                return None;
            }
        }

        Some(Self::Tree {
            table_mask: primary_mask,
            primary_table,
            secondary_table,
        })
    }

    fn read_symbol<R: Read>(&self, bits: &mut Vp8lBitReader<'_, R>) -> Option<u16> {
        match self {
            Self::Single(sym) => Some(*sym),
            Self::Tree {
                table_mask,
                primary_table,
                secondary_table,
            } => {
                let v = bits.bits as u16;
                let entry = primary_table[usize::from(v & *table_mask)];
                let len = entry >> 12;
                if usize::from(len) <= VP8L_MAX_TABLE_BITS {
                    bits.consume(len as u8)?;
                    return Some(entry & 0x0fff);
                }
                let mask = (1_u16 << (usize::from(len) - VP8L_MAX_TABLE_BITS)) - 1;
                let sec_idx =
                    usize::from(entry & 0x0fff) + usize::from((v >> VP8L_MAX_TABLE_BITS) & mask);
                let sec_entry = *secondary_table.get(sec_idx)?;
                bits.consume((sec_entry & 0x0f) as u8)?;
                Some(sec_entry >> 4)
            }
        }
    }
}

/// Computes exact `image-webp` `(retained_table_bytes, temp_build_bytes)` for `code_lengths`
/// without allocating or storing the tables. During `HuffmanTree::build_implicit`, `code_lengths`
/// (`2 * alpha`) and (for multi-symbol trees) `sorted_symbols` (`2 * alpha`) stay live alongside
/// the newly built lookup tables.
fn vp8l_huffman_tree_heap_bytes(code_lengths: &[u16]) -> Option<(u64, u64)> {
    let mut num_symbols = 0_usize;
    let mut histogram = [0_usize; VP8L_MAX_CODE_LEN + 1];
    for &length in code_lengths {
        let len_idx = usize::from(length);
        if len_idx > VP8L_MAX_CODE_LEN {
            return None;
        }
        histogram[len_idx] += 1;
        if length != 0 {
            num_symbols += 1;
        }
    }
    if num_symbols == 0 {
        return None;
    }
    let lengths_bytes = (code_lengths.len() * 2) as u64;
    if num_symbols == 1 {
        return Some((0, lengths_bytes));
    }

    let mut max_length = VP8L_MAX_CODE_LEN;
    while max_length > 1 && histogram[max_length] == 0 {
        max_length -= 1;
    }
    let mut codespace_used = 0_usize;
    for &count in &histogram[1..=max_length] {
        codespace_used = (codespace_used << 1) + count;
    }
    if codespace_used != (1_usize << max_length) {
        return None;
    }

    let primary_bits = max_length.min(VP8L_MAX_TABLE_BITS);
    let primary_len = 1_usize << primary_bits;
    let primary_mask = (primary_len - 1) as u16;
    let mut secondary_len = 0_usize;
    let mut secondary_cap = 0_usize;
    if max_length > primary_bits {
        let mut codeword = 0_u16;
        for (length, &count) in histogram.iter().enumerate().take(primary_bits + 1).skip(1) {
            let table_end = 1_u16 << length;
            for _ in 0..count {
                codeword = vp8l_next_codeword(codeword, table_end);
            }
        }
        let mut subtable_start = 0_usize;
        let mut subtable_prefix = u16::MAX;
        for (length, &count) in histogram
            .iter()
            .enumerate()
            .take(max_length + 1)
            .skip(primary_bits + 1)
        {
            let subtable_size = 1_usize << (length - primary_bits);
            for _ in 0..count {
                if codeword & primary_mask != subtable_prefix {
                    subtable_prefix = codeword & primary_mask;
                    subtable_start = secondary_len;
                    secondary_len = subtable_start + subtable_size;
                    if secondary_len > secondary_cap {
                        secondary_cap = (secondary_cap * 2).max(secondary_len).max(4);
                    }
                }
                codeword = vp8l_next_codeword(codeword, 1_u16 << length);
            }
            if length < max_length && codeword & primary_mask == subtable_prefix {
                secondary_len += secondary_len - subtable_start;
                if secondary_len > secondary_cap {
                    secondary_cap = (secondary_cap * 2).max(secondary_len).max(4);
                }
            }
        }
        if secondary_len > 4096 {
            return None;
        }
    }

    Some((
        ((primary_len + secondary_cap) * 2) as u64,
        lengths_bytes * 2,
    ))
}

fn vp8l_read_code_lengths<R: Read>(
    bits: &mut Vp8lBitReader<'_, R>,
    num_symbols: u16,
    out: &mut Vec<u16>,
) -> Option<()> {
    let mut cl_lengths = [0_u16; VP8L_CODE_LENGTH_CODES];
    let num_cl = 4 + bits.read_u32(4)? as usize;
    for slot in VP8L_CODE_LENGTH_ORDER.iter().take(num_cl) {
        cl_lengths[*slot] = bits.read_u32(3)? as u16;
    }
    let table = Vp8lHuffmanTree::build_implicit(&cl_lengths)?;

    let mut max_symbol = if bits.read_u32(1)? == 1 {
        let length_nbits = (2 + 2 * bits.read_u32(3)?) as u8;
        let max_minus_two = bits.read_u32(length_nbits)? as u16;
        if num_symbols < 2 || max_minus_two > num_symbols - 2 {
            return None;
        }
        2 + max_minus_two
    } else {
        num_symbols
    };

    out.clear();
    out.resize(usize::from(num_symbols), 0);
    let mut prev_len = 8_u16;
    let mut symbol = 0_u16;
    while symbol < num_symbols {
        if max_symbol == 0 {
            break;
        }
        max_symbol -= 1;
        bits.fill();
        let code_len = table.read_symbol(bits)?;
        if code_len < 16 {
            out[usize::from(symbol)] = code_len;
            symbol += 1;
            if code_len != 0 {
                prev_len = code_len;
            }
        } else {
            let (extra_bits, offset, fill_val) = match code_len {
                16 => (2_u8, 3_u16, prev_len),
                17 => (3, 3, 0),
                18 => (7, 11, 0),
                _ => return None,
            };
            let repeat = bits.read_u32(extra_bits)? as u16 + offset;
            if symbol.checked_add(repeat)? > num_symbols {
                return None;
            }
            for _ in 0..repeat {
                out[usize::from(symbol)] = fill_val;
                symbol += 1;
            }
        }
    }
    Some(())
}

fn vp8l_read_huffman_tree<R: Read>(
    bits: &mut Vp8lBitReader<'_, R>,
    alphabet_size: u16,
    scratch_lengths: &mut Vec<u16>,
) -> Option<(Vp8lHuffmanTree, u64)> {
    if bits.read_u32(1)? == 1 {
        let num_symbols = bits.read_u32(1)? + 1;
        let is_first_8bits = bits.read_u32(1)? as u8;
        let zero_symbol = bits.read_u32(1 + 7 * is_first_8bits)? as u16;
        if zero_symbol >= alphabet_size {
            return None;
        }
        if num_symbols == 1 {
            return Some((Vp8lHuffmanTree::Single(zero_symbol), 0));
        }
        let one_symbol = bits.read_u32(8)? as u16;
        if one_symbol >= alphabet_size {
            return None;
        }
        Some((Vp8lHuffmanTree::build_two(zero_symbol, one_symbol), 0))
    } else {
        vp8l_read_code_lengths(bits, alphabet_size, scratch_lengths)?;
        let tree = Vp8lHuffmanTree::build_implicit(scratch_lengths)?;
        let lengths_bytes = (scratch_lengths.len() * 2) as u64;
        let temp_build = if tree.is_single() {
            lengths_bytes
        } else {
            lengths_bytes * 2
        };
        Some((tree, temp_build))
    }
}

fn vp8l_measure_huffman_tree<R: Read>(
    bits: &mut Vp8lBitReader<'_, R>,
    alphabet_size: u16,
    scratch_lengths: &mut Vec<u16>,
) -> Option<(u64, u64)> {
    if bits.read_u32(1)? == 1 {
        let num_symbols = bits.read_u32(1)? + 1;
        let is_first_8bits = bits.read_u32(1)? as u8;
        let zero_symbol = bits.read_u32(1 + 7 * is_first_8bits)? as u16;
        if zero_symbol >= alphabet_size {
            return None;
        }
        if num_symbols == 1 {
            return Some((0, 0));
        }
        let one_symbol = bits.read_u32(8)? as u16;
        if one_symbol >= alphabet_size {
            return None;
        }
        Some((4, 0))
    } else {
        vp8l_read_code_lengths(bits, alphabet_size, scratch_lengths)?;
        vp8l_huffman_tree_heap_bytes(scratch_lengths)
    }
}

fn vp8l_copy_distance<R: Read>(bits: &mut Vp8lBitReader<'_, R>, prefix_code: u16) -> Option<usize> {
    if prefix_code < 4 {
        return Some(usize::from(prefix_code + 1));
    }
    let extra_bits = ((prefix_code - 2) >> 1) as u8;
    let offset = (2 + usize::from(prefix_code & 1)) << extra_bits;
    let extra = bits.read_u32(extra_bits)? as usize;
    Some(offset + extra + 1)
}

fn vp8l_plane_distance(width: u16, plane_code: usize) -> usize {
    if plane_code > 120 {
        plane_code - 120
    } else {
        let (xoff, yoff) = VP8L_DISTANCE_MAP[plane_code - 1];
        let dist = i32::from(xoff) + i32::from(yoff) * i32::from(width);
        dist.max(1) as usize
    }
}

fn vp8l_cc_insert(cache: &mut [[u8; 4]], cc_bits: u8, color: [u8; 4]) {
    let [r, g, b, a] = color;
    let packed = (u32::from(a) << 24) | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
    let idx = (0x1e35_a7bd_u32.wrapping_mul(packed)) >> (32 - u32::from(cc_bits));
    cache[idx as usize] = color;
}

/// Reads VP8L color-cache bits (`0` = absent, `1..=11` = cache bit count), or `None` on bitstream error.
fn vp8l_read_color_cache_bits<R: Read>(bits: &mut Vp8lBitReader<'_, R>) -> Option<u8> {
    if bits.read_u32(1)? == 1 {
        let val = bits.read_u32(4)? as u8;
        if !(1..=11).contains(&val) {
            return None;
        }
        Some(val)
    } else {
        Some(0)
    }
}

fn vp8l_read_sub_group<R: Read>(
    bits: &mut Vp8lBitReader<'_, R>,
    cc_bits: u8,
    scratch_lengths: &mut Vec<u16>,
) -> Option<(Vec<Vp8lHuffmanTree>, u64)> {
    let mut heap = 4_u64 * VP8L_HUFFMAN_GROUP_BYTES;
    let mut peak = heap;
    let mut trees = Vec::with_capacity(5);
    for (j, &base_alpha) in VP8L_ALPHABET_SIZES.iter().enumerate() {
        let alpha = if j == 0 && cc_bits > 0 {
            base_alpha + (1_u16 << cc_bits)
        } else {
            base_alpha
        };
        let (tree, temp_build) = vp8l_read_huffman_tree(bits, alpha, scratch_lengths)?;
        heap = heap.saturating_add(tree.heap_bytes());
        peak = peak.max(heap.saturating_add(temp_build));
        trees.push(tree);
    }
    Some((trees, peak))
}

/// Decodes a non-ARGB VP8L sub-image (`Predictor`, `Color`, `ColorIndexing`, or meta-Huffman
/// entropy image) to advance the bitstream and optionally compute the maximum meta-Huffman group.
/// Returns `(transient_scratch_bytes, max_meta_huff_code)` on success.
fn vp8l_decode_sub_image<R: Read>(
    bits: &mut Vp8lBitReader<'_, R>,
    width: u16,
    height: u16,
    collect_max_meta: bool,
    scratch_lengths: &mut Vec<u16>,
) -> Option<(u64, u16)> {
    let cc_bits = vp8l_read_color_cache_bits(bits)?;
    let cc_bytes = if cc_bits > 0 {
        (1_u64 << cc_bits) * 4
    } else {
        0
    };
    let mut color_cache = (cc_bits > 0).then(|| vec![[0_u8; 4]; 1_usize << cc_bits]);
    let (trees, trees_heap) = vp8l_read_sub_group(bits, cc_bits, scratch_lengths)?;
    let transient = cc_bytes.saturating_add(trees_heap);

    let num_values = usize::from(width) * usize::from(height);
    if trees[..4].iter().all(Vp8lHuffmanTree::is_single) {
        let green = trees[0].read_symbol(bits)?;
        if green < 256 {
            let red = trees[1].read_symbol(bits)? as u8;
            let _blue = trees[2].read_symbol(bits)?;
            let _alpha = trees[3].read_symbol(bits)?;
            let meta = if collect_max_meta && num_values > 0 {
                (u16::from(red) << 8) | green
            } else {
                0
            };
            return Some((transient, meta));
        }
    }

    let buf_bytes = num_values.checked_mul(4)?;
    if buf_bytes as u64 > MAX_DECODE_BYTES {
        return None;
    }
    let mut data = Vec::new();
    data.try_reserve_exact(buf_bytes).ok()?;
    data.resize(buf_bytes, 0_u8);

    let mut index = 0_usize;
    let mut max_meta = 0_u16;
    while index < num_values {
        bits.fill();
        let code = trees[0].read_symbol(bits)?;
        if code < 256 {
            let green = code as u8;
            let red = trees[1].read_symbol(bits)? as u8;
            let blue = trees[2].read_symbol(bits)? as u8;
            if bits.nbits < 15 {
                bits.fill();
            }
            let alpha = trees[3].read_symbol(bits)? as u8;
            let pixel = [red, green, blue, alpha];
            data[index * 4..index * 4 + 4].copy_from_slice(&pixel);
            if collect_max_meta {
                max_meta = max_meta.max((u16::from(red) << 8) | u16::from(green));
            }
            if let Some(cache) = color_cache.as_mut() {
                vp8l_cc_insert(cache, cc_bits, pixel);
            }
            index += 1;
        } else if code < 280 {
            let length = vp8l_copy_distance(bits, code - 256)?;
            if bits.nbits < 26 {
                bits.fill();
            }
            let dist_sym = trees[4].read_symbol(bits)?;
            let dist_code = vp8l_copy_distance(bits, dist_sym)?;
            let back_dist = vp8l_plane_distance(width, dist_code);
            if index < back_dist || num_values - index < length {
                return None;
            }
            for step in 0..length {
                let src = (index + step - back_dist) * 4;
                let out_pos = (index + step) * 4;
                let pixel = [data[src], data[src + 1], data[src + 2], data[src + 3]];
                data[out_pos..out_pos + 4].copy_from_slice(&pixel);
                if collect_max_meta {
                    max_meta = max_meta.max((u16::from(pixel[0]) << 8) | u16::from(pixel[1]));
                }
                if back_dist != 1
                    && let Some(cache) = color_cache.as_mut()
                {
                    vp8l_cc_insert(cache, cc_bits, pixel);
                }
            }
            index += length;
        } else {
            let cache = color_cache.as_ref()?;
            let pixel = *cache.get(usize::from(code - 280))?;
            data[index * 4..index * 4 + 4].copy_from_slice(&pixel);
            if collect_max_meta {
                max_meta = max_meta.max((u16::from(pixel[0]) << 8) | u16::from(pixel[1]));
            }
            index += 1;
        }
    }

    Some((transient, max_meta))
}

fn vp8l_walk_transforms<R: Read>(
    bits: &mut Vp8lBitReader<'_, R>,
    width: u16,
    height: u16,
    scratch_lengths: &mut Vec<u16>,
) -> (u16, u64, u64, bool) {
    let mut xsize = width;
    let mut transforms_bytes = 0_u64;
    let mut decode_peak = 0_u64;
    let mut seen = [false; 4];

    loop {
        let Some(has_transform) = bits.read_u32(1) else {
            return (xsize, transforms_bytes, decode_peak, false);
        };
        if has_transform == 0 {
            return (xsize, transforms_bytes, decode_peak, true);
        }
        let Some(kind) = bits.read_u32(2) else {
            return (xsize, transforms_bytes, decode_peak, false);
        };
        let kind_idx = kind as usize;
        if seen[kind_idx] {
            return (xsize, transforms_bytes, decode_peak, false);
        }
        seen[kind_idx] = true;

        match kind {
            0 | 1 => {
                let Some(raw_bits) = bits.read_u32(3) else {
                    return (xsize, transforms_bytes, decode_peak, false);
                };
                let size_bits = (raw_bits as u8) + 2;
                let bx = vp8l_subsample(xsize, size_bits);
                let by = vp8l_subsample(height, size_bits);
                let table_bytes = u64::from(bx)
                    .saturating_mul(u64::from(by))
                    .saturating_mul(4);
                transforms_bytes = transforms_bytes.saturating_add(table_bytes);
                if transforms_bytes > MAX_DECODE_BYTES {
                    return (xsize, transforms_bytes, decode_peak, false);
                }
                let Some((sub_peak, _)) =
                    vp8l_decode_sub_image(bits, bx, by, false, scratch_lengths)
                else {
                    return (xsize, transforms_bytes, decode_peak, false);
                };
                decode_peak = decode_peak.max(sub_peak);
            }
            2 => {}
            3 => {
                let Some(raw_size) = bits.read_u32(8) else {
                    return (xsize, transforms_bytes, decode_peak, false);
                };
                let color_table_size = (raw_size as u16) + 1;
                transforms_bytes = transforms_bytes.saturating_add(u64::from(color_table_size) * 4);
                let Some((sub_peak, _)) =
                    vp8l_decode_sub_image(bits, color_table_size, 1, false, scratch_lengths)
                else {
                    return (xsize, transforms_bytes, decode_peak, false);
                };
                decode_peak = decode_peak.max(sub_peak);
                let shift = match color_table_size {
                    0..=2 => 3_u8,
                    3..=4 => 2,
                    5..=16 => 1,
                    _ => 0,
                };
                xsize = vp8l_subsample(xsize, shift);
            }
            _ => unreachable!(),
        }
    }
}

fn vp8l_measure_main_huffman<R: Read>(
    bits: &mut Vp8lBitReader<'_, R>,
    xsize: u16,
    height: u16,
    transforms_bytes: u64,
    mut decode_peak: u64,
    scratch_lengths: &mut Vec<u16>,
) -> u64 {
    let Some(cc_bits) = vp8l_read_color_cache_bits(bits) else {
        return decode_peak;
    };
    let cc_bytes = if cc_bits > 0 {
        (1_u64 << cc_bits) * 4
    } else {
        0
    };
    decode_peak = decode_peak.max(cc_bytes);

    let (num_huff_groups, ent_u16_bytes) = match bits.read_u32(1) {
        Some(1) => {
            let Some(raw_hbits) = bits.read_u32(3) else {
                return decode_peak;
            };
            let hbits = (raw_hbits as u8) + 2;
            let hx = vp8l_subsample(xsize, hbits);
            let hy = vp8l_subsample(height, hbits);
            let blocks = u64::from(hx).saturating_mul(u64::from(hy));
            let ent_rgba = blocks.saturating_mul(4);
            let ent_u16 = blocks.saturating_mul(2);
            // `read_huffman_codes` holds `data` (4*blocks) and `entropy_image` (2*blocks)
            // simultaneously during `.collect::<Vec<u16>>()` (`mod.rs:295-304`).
            decode_peak =
                decode_peak.max(cc_bytes.saturating_add(ent_rgba).saturating_add(ent_u16));
            if transforms_bytes.saturating_add(decode_peak) > MAX_DECODE_BYTES {
                return decode_peak;
            }
            let Some((sub_peak, max_meta)) =
                vp8l_decode_sub_image(bits, hx, hy, true, scratch_lengths)
            else {
                return decode_peak;
            };
            decode_peak =
                decode_peak.max(cc_bytes.saturating_add(ent_rgba).saturating_add(sub_peak));
            (u32::from(max_meta) + 1, ent_u16)
        }
        Some(0) => (1_u32, 0_u64),
        _ => return decode_peak,
    };

    let retained_base = cc_bytes.saturating_add(ent_u16_bytes);
    let mut vec_cap = 0_u64;
    let mut huff_tables_bytes = 0_u64;
    for group_idx in 0..u64::from(num_huff_groups) {
        let cur_vec_bytes = vec_cap.saturating_mul(VP8L_HUFFMAN_GROUP_BYTES);
        for (j, &base_alpha) in VP8L_ALPHABET_SIZES.iter().enumerate() {
            let alpha = if j == 0 && cc_bits > 0 {
                base_alpha + (1_u16 << cc_bits)
            } else {
                base_alpha
            };
            let Some((tree_bytes, temp_build)) =
                vp8l_measure_huffman_tree(bits, alpha, scratch_lengths)
            else {
                let live = retained_base
                    .saturating_add(cur_vec_bytes)
                    .saturating_add(huff_tables_bytes);
                return decode_peak.max(live);
            };
            huff_tables_bytes = huff_tables_bytes.saturating_add(tree_bytes);
            let build_live = retained_base
                .saturating_add(cur_vec_bytes)
                .saturating_add(huff_tables_bytes)
                .saturating_add(temp_build);
            decode_peak = decode_peak.max(build_live);
        }
        if group_idx == vec_cap {
            let old_cap = vec_cap;
            vec_cap = if vec_cap == 0 { 4 } else { vec_cap * 2 };
            let realloc_live = retained_base
                .saturating_add(
                    old_cap
                        .saturating_add(vec_cap)
                        .saturating_mul(VP8L_HUFFMAN_GROUP_BYTES),
                )
                .saturating_add(huff_tables_bytes);
            decode_peak = decode_peak.max(realloc_live);
        }
        let live = retained_base
            .saturating_add(vec_cap.saturating_mul(VP8L_HUFFMAN_GROUP_BYTES))
            .saturating_add(huff_tables_bytes);
        decode_peak = decode_peak.max(live);
        if transforms_bytes.saturating_add(decode_peak) > MAX_DECODE_BYTES {
            break;
        }
    }
    decode_peak
}

/// Inspects a VP8L bitstream (still `VP8L` or compressed `ALPH`) through `read_transforms` and
/// `read_huffman_codes`, returning exact `image-webp` retained transform bytes and transient peak
/// bytes (including color cache, entropy image, and all retained Huffman groups/lookup tables).
fn inspect_vp8l_chunk<R: Read + Seek>(
    reader: &mut R,
    span: WebpChunkSpan,
    width: u32,
    height: u32,
) -> Vp8lScratch {
    let fallback = Vp8lScratch {
        transforms: VP8L_DECODER_OVERHEAD,
        decode_peak: 0,
    };
    let (Ok(w16), Ok(h16)) = (u16::try_from(width), u16::try_from(height)) else {
        return fallback;
    };
    if w16 == 0 || h16 == 0 || reader.seek(io::SeekFrom::Start(span.offset)).is_err() {
        return fallback;
    }

    let mut bits = Vp8lBitReader::new(reader, span.len);
    let mut scratch_lengths = Vec::new();
    let (xsize, transforms_bytes, mut decode_peak, completed) =
        vp8l_walk_transforms(&mut bits, w16, h16, &mut scratch_lengths);
    if completed {
        decode_peak = vp8l_measure_main_huffman(
            &mut bits,
            xsize,
            h16,
            transforms_bytes,
            decode_peak,
            &mut scratch_lengths,
        );
    }

    Vp8lScratch {
        transforms: VP8L_DECODER_OVERHEAD.saturating_add(transforms_bytes),
        decode_peak,
    }
}

struct WebpChunkSummary {
    canvas_w: u32,
    canvas_h: u32,
    is_animated: bool,
    has_alpha: bool,
    bitstream: WebpBitstream,
    vp8l_chunk: Option<WebpChunkSpan>,
    alph_vp8l_chunk: Option<WebpChunkSpan>,
    first_frame_dims: Option<(u32, u32)>,
    first_frame_bpp: u64,
    first_frame_bitstream: WebpBitstream,
    first_frame_vp8l_chunk: Option<WebpChunkSpan>,
    first_frame_alph_chunk: Option<WebpChunkSpan>,
    exif_bytes: u64,
}

fn scan_anmf_first_frame<R: Read + Seek>(
    reader: &mut R,
    anmf_pos: u64,
    anmf_size: u64,
    summary: &mut WebpChunkSummary,
) {
    let mut fhdr = [0u8; 16];
    if reader.read_exact(&mut fhdr).is_err() {
        return;
    }
    let fw = u32::from_le_bytes([fhdr[6], fhdr[7], fhdr[8], 0]) + 1;
    let fh = u32::from_le_bytes([fhdr[9], fhdr[10], fhdr[11], 0]) + 1;
    summary.first_frame_dims = Some((fw, fh));

    let end = anmf_pos.saturating_add(anmf_size);
    let mut sub_pos = anmf_pos.saturating_add(16);
    for _ in 0..2 {
        if sub_pos.saturating_add(8) > end || reader.seek(io::SeekFrom::Start(sub_pos)).is_err() {
            break;
        }
        let mut shdr = [0u8; 8];
        if reader.read_exact(&mut shdr).is_err() {
            break;
        }
        let fourcc = [shdr[0], shdr[1], shdr[2], shdr[3]];
        let sub_size = u64::from(u32::from_le_bytes([shdr[4], shdr[5], shdr[6], shdr[7]]));
        let body_pos = sub_pos.saturating_add(8);
        match &fourcc {
            b"VP8L" if sub_size >= 5 => {
                summary.first_frame_bitstream = WebpBitstream::Lossless;
                let mut lhdr = [0u8; 5];
                if reader.read_exact(&mut lhdr).is_ok() && lhdr[0] == 0x2f {
                    // `image-webp`'s `read_frame` always decodes animated `VP8L` frames directly
                    // into an RGBA `Vec<u8>` (`decoder.rs:810`).
                    summary.first_frame_bpp = 4;
                    summary.first_frame_vp8l_chunk = Some(WebpChunkSpan {
                        offset: body_pos.saturating_add(5),
                        len: sub_size - 5,
                    });
                }
            }
            b"ALPH" => {
                let compressed = sub_size >= 1
                    && read_u8_opt(reader).is_some_and(|info| (info & 0b0000_0011) == 1);
                if compressed && summary.first_frame_alph_chunk.is_none() {
                    summary.first_frame_alph_chunk = Some(WebpChunkSpan {
                        offset: body_pos.saturating_add(1),
                        len: sub_size - 1,
                    });
                }
                summary.first_frame_bitstream =
                    summary.first_frame_bitstream.record_alph(compressed);
                summary.first_frame_bpp = 4;
            }
            b"VP8 " => {
                summary.first_frame_bitstream = summary.first_frame_bitstream.mark_lossy();
                if !matches!(
                    summary.first_frame_bitstream,
                    WebpBitstream::Lossy { has_alph: true, .. }
                ) {
                    summary.first_frame_bpp = 3;
                }
            }
            _ => {}
        }
        sub_pos = body_pos.saturating_add(sub_size.saturating_add(sub_size & 1));
    }
}

fn scan_webp_chunks<R: Read + Seek>(reader: &mut R, file_len: u64) -> Option<WebpChunkSummary> {
    let mut riff = [0u8; 12];
    if reader.read_exact(&mut riff).is_err() || &riff[0..4] != b"RIFF" || &riff[8..12] != b"WEBP" {
        return None;
    }

    let mut summary = WebpChunkSummary {
        canvas_w: 0,
        canvas_h: 0,
        is_animated: false,
        has_alpha: false,
        bitstream: WebpBitstream::Unknown,
        vp8l_chunk: None,
        alph_vp8l_chunk: None,
        first_frame_dims: None,
        first_frame_bpp: 4,
        first_frame_bitstream: WebpBitstream::Unknown,
        first_frame_vp8l_chunk: None,
        first_frame_alph_chunk: None,
        exif_bytes: 0,
    };
    let mut header = [0u8; 8];

    while reader.read_exact(&mut header).is_ok() {
        let fourcc = [header[0], header[1], header[2], header[3]];
        let size = u64::from(u32::from_le_bytes([
            header[4], header[5], header[6], header[7],
        ]));
        let Ok(pos) = reader.stream_position() else {
            break;
        };
        let next = pos.saturating_add(size.saturating_add(size & 1));

        match &fourcc {
            b"VP8X" if size >= 10 => {
                let mut body = [0u8; 10];
                if reader.read_exact(&mut body).is_ok() {
                    summary.is_animated = (body[0] & 0x02) != 0;
                    summary.has_alpha = (body[0] & 0x10) != 0;
                    summary.canvas_w = u32::from_le_bytes([body[4], body[5], body[6], 0]) + 1;
                    summary.canvas_h = u32::from_le_bytes([body[7], body[8], body[9], 0]) + 1;
                }
            }
            b"ANMF" if size >= 24 && summary.first_frame_dims.is_none() => {
                scan_anmf_first_frame(reader, pos, size, &mut summary);
            }
            b"VP8L" if size >= 5 => {
                summary.bitstream = WebpBitstream::Lossless;
                let mut hdr = [0u8; 5];
                if reader.read_exact(&mut hdr).is_ok() && hdr[0] == 0x2f {
                    let bits = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]);
                    if summary.canvas_w == 0 || summary.canvas_h == 0 {
                        summary.canvas_w = (bits & 0x3fff) + 1;
                        summary.canvas_h = ((bits >> 14) & 0x3fff) + 1;
                    }
                    if (bits & (1 << 28)) != 0 {
                        summary.has_alpha = true;
                    }
                    if summary.vp8l_chunk.is_none() {
                        summary.vp8l_chunk = Some(WebpChunkSpan {
                            offset: pos.saturating_add(5),
                            len: size - 5,
                        });
                    }
                }
            }
            b"VP8 " if size >= 10 => {
                summary.bitstream = summary.bitstream.mark_lossy();
                let mut hdr = [0u8; 10];
                if reader.read_exact(&mut hdr).is_ok()
                    && hdr[3..6] == [0x9d, 0x01, 0x2a]
                    && (summary.canvas_w == 0 || summary.canvas_h == 0)
                {
                    summary.canvas_w = u32::from(u16::from_le_bytes([hdr[6], hdr[7]]) & 0x3fff);
                    summary.canvas_h = u32::from(u16::from_le_bytes([hdr[8], hdr[9]]) & 0x3fff);
                }
            }
            b"ALPH" => {
                let compressed =
                    size >= 1 && read_u8_opt(reader).is_some_and(|info| (info & 0b0000_0011) == 1);
                if compressed && summary.alph_vp8l_chunk.is_none() {
                    summary.alph_vp8l_chunk = Some(WebpChunkSpan {
                        offset: pos.saturating_add(1),
                        len: size - 1,
                    });
                }
                summary.bitstream = summary.bitstream.record_alph(compressed);
                summary.has_alpha = true;
            }
            b"EXIF" => {
                summary.exif_bytes = summary.exif_bytes.max(size);
            }
            _ => {}
        }

        if (file_len > 0 && next > file_len) || reader.seek(io::SeekFrom::Start(next)).is_err() {
            break;
        }
    }

    Some(summary)
}

fn webp_lossy_yuv_bytes(width: u32, height: u32) -> u64 {
    let mb_w = u64::from(width.div_ceil(16));
    let mb_h = u64::from(height.div_ceil(16));
    let yuv_planes = mb_w.saturating_mul(mb_h).saturating_mul(384);
    let lossy_borders = u64::from(width)
        .saturating_add(mb_w.saturating_mul(48))
        .saturating_add(8 * 1024);
    yuv_planes.saturating_add(lossy_borders)
}

fn webp_bitstream_scratch<R: Read + Seek>(
    reader: &mut R,
    width: u32,
    height: u32,
    has_alpha: bool,
    bitstream: WebpBitstream,
    vp8l_chunk: Option<WebpChunkSpan>,
    alph_vp8l_chunk: Option<WebpChunkSpan>,
) -> u64 {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    match bitstream {
        WebpBitstream::Lossless => {
            let vp8l = vp8l_chunk.map_or(
                Vp8lScratch {
                    transforms: VP8L_DECODER_OVERHEAD,
                    decode_peak: 0,
                },
                |span| inspect_vp8l_chunk(reader, span, width, height),
            );
            let rgb_temp = if has_alpha {
                0
            } else {
                pixels.saturating_mul(4)
            };
            rgb_temp
                .saturating_add(vp8l.transforms)
                .saturating_add(vp8l.decode_peak)
        }
        WebpBitstream::Lossy {
            has_alph,
            alph_compressed,
        } => {
            // `image-webp` allocates Y/U/V on a 16x16 macroblock grid (`lossy/mod.rs:539-555`:
            // 256 + 64 + 64 = 384 bytes per macroblock) plus per-row borders, live alongside the
            // output buffer. For still `VP8 + ALPH`, `frame` stays live while `read_alpha_chunk`
            // allocates the 1x alpha plane (and, when compressed, its 4x RGBA temp and
            // `LosslessDecoder` scratch, `decoder.rs:699-716`, `extended.rs:285-296`).
            let yuv_bytes = webp_lossy_yuv_bytes(width, height);
            let alph_bytes = if !has_alph {
                0
            } else if alph_compressed {
                let vp8l = alph_vp8l_chunk.map_or(
                    Vp8lScratch {
                        transforms: VP8L_DECODER_OVERHEAD,
                        decode_peak: 0,
                    },
                    |span| inspect_vp8l_chunk(reader, span, width, height),
                );
                pixels
                    .saturating_mul(4)
                    .saturating_add(vp8l.transforms)
                    .saturating_add(pixels.max(vp8l.decode_peak))
            } else {
                pixels
            };
            yuv_bytes.saturating_add(alph_bytes)
        }
        WebpBitstream::Unknown => 0,
    }
}

/// Computes the peak non-output heap usage across the sequential stages of `image-webp`'s
/// animated first-frame `read_frame()` (`decoder.rs:794-898`): codec decode runs before the
/// animation canvas is allocated and releases codec scratch once the decoded frame is produced.
fn webp_animated_first_frame_scratch<R: Read + Seek>(
    reader: &mut R,
    summary: &WebpChunkSummary,
    canvas_pixels: u64,
) -> u64 {
    let canvas_rgba = canvas_pixels.saturating_mul(4);
    let (fw, fh) = summary
        .first_frame_dims
        .unwrap_or((summary.canvas_w, summary.canvas_h));
    let frame_pixels = u64::from(fw).saturating_mul(u64::from(fh));
    let frame_buf = frame_pixels.saturating_mul(summary.first_frame_bpp);
    let composite_stage = canvas_rgba
        .saturating_add(frame_buf)
        .saturating_add(WEBP_READER_OVERHEAD);
    if canvas_pixels > MAX_DECODE_PIXELS || frame_pixels > MAX_DECODE_PIXELS {
        return composite_stage;
    }

    let decode_stage = match summary.first_frame_bitstream {
        WebpBitstream::Lossless => {
            let vp8l = summary.first_frame_vp8l_chunk.map_or(
                Vp8lScratch {
                    transforms: VP8L_DECODER_OVERHEAD,
                    decode_peak: 0,
                },
                |span| inspect_vp8l_chunk(reader, span, fw, fh),
            );
            frame_buf
                .saturating_add(vp8l.transforms)
                .saturating_add(vp8l.decode_peak)
        }
        WebpBitstream::Lossy {
            has_alph,
            alph_compressed,
        } => {
            let yuv_bytes = webp_lossy_yuv_bytes(fw, fh);
            if has_alph {
                // `read_alpha_chunk` completes and drops its 4x RGBA temporary and VP8L decoder
                // before `Vp8Decoder::decode_frame` runs (`decoder.rs:822-857`).
                let alpha_stage = if alph_compressed {
                    let vp8l = summary.first_frame_alph_chunk.map_or(
                        Vp8lScratch {
                            transforms: VP8L_DECODER_OVERHEAD,
                            decode_peak: 0,
                        },
                        |span| inspect_vp8l_chunk(reader, span, fw, fh),
                    );
                    frame_pixels
                        .saturating_mul(4)
                        .saturating_add(vp8l.transforms)
                        .saturating_add(frame_pixels.max(vp8l.decode_peak))
                } else {
                    frame_pixels.saturating_add(WEBP_READER_OVERHEAD)
                };
                let color_stage = frame_pixels
                    .saturating_add(yuv_bytes)
                    .saturating_add(frame_buf)
                    .saturating_add(WEBP_READER_OVERHEAD);
                alpha_stage.max(color_stage)
            } else {
                frame_buf
                    .saturating_add(yuv_bytes)
                    .saturating_add(WEBP_READER_OVERHEAD)
            }
        }
        WebpBitstream::Unknown => frame_buf.saturating_add(WEBP_READER_OVERHEAD),
    };
    decode_stage.max(composite_stage)
}

/// Estimates `image-webp`'s internal frame, canvas, and scratch buffers (and caps unbudgeted
/// WebP EXIF metadata allocations before `WebPDecoder::orientation()`).
fn inspect_webp_decode_scratch<R: Read + Seek>(
    path: &Path,
    reader: &mut R,
    file_len: u64,
) -> anyhow::Result<u64> {
    reader
        .seek(io::SeekFrom::Start(0))
        .with_context(|| format!("rewinding WebP {}", path.display()))?;
    let summary = scan_webp_chunks(reader, file_len);

    let Some(summary) = summary else {
        reader
            .seek(io::SeekFrom::Start(0))
            .with_context(|| format!("rewinding WebP {}", path.display()))?;
        return Ok(0);
    };
    if summary.exif_bytes > MAX_PNG_METADATA_BYTES {
        bail!(
            "image {} WebP EXIF metadata size {} bytes exceeds metadata limit of {MAX_PNG_METADATA_BYTES} bytes",
            path.display(),
            summary.exif_bytes
        );
    }

    let canvas_pixels = u64::from(summary.canvas_w).saturating_mul(u64::from(summary.canvas_h));
    let scratch = if summary.is_animated {
        webp_animated_first_frame_scratch(reader, &summary, canvas_pixels)
    } else if canvas_pixels <= MAX_DECODE_PIXELS {
        webp_bitstream_scratch(
            reader,
            summary.canvas_w,
            summary.canvas_h,
            summary.has_alpha,
            summary.bitstream,
            summary.vp8l_chunk,
            summary.alph_vp8l_chunk,
        )
    } else {
        0
    };

    reader
        .seek(io::SeekFrom::Start(0))
        .with_context(|| format!("rewinding WebP {}", path.display()))?;
    Ok(scratch)
}

fn validate_decode_budget(
    path: &Path,
    width: u32,
    height: u32,
    total_bytes: u64,
    orientation: Orientation,
    retained_input_bytes: u64,
    decoder_scratch_bytes: u64,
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
    let decode_peak = total_bytes
        .saturating_add(retained_input_bytes)
        .saturating_add(decoder_scratch_bytes);
    if decode_peak > MAX_DECODE_BYTES {
        bail!(
            "image {} decode peak {decode_peak} bytes ({total_bytes} output + {retained_input_bytes} retained + {decoder_scratch_bytes} decoder scratch, {width}x{height}) exceeds memory limit of {MAX_DECODE_BYTES} bytes",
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
    retained_input_bytes: u64,
    decoder_scratch_bytes: u64,
) -> anyhow::Result<Orientation> {
    let (width, height) = decoder.dimensions();
    let total_bytes = decoder.total_bytes();
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    validate_decode_budget(
        path,
        width,
        height,
        total_bytes,
        orientation,
        retained_input_bytes,
        decoder_scratch_bytes,
    )?;
    limits
        .reserve(total_bytes.saturating_add(decoder_scratch_bytes))
        .with_context(|| format!("reserving decode buffer for {}", path.display()))?;
    decoder
        .set_limits(limits.clone())
        .with_context(|| format!("applying decode limits to {}", path.display()))?;
    Ok(orientation)
}

fn png_error_to_image(err: png::DecodingError) -> image::ImageError {
    match err {
        png::DecodingError::IoError(io_err) => image::ImageError::IoError(io_err),
        err @ png::DecodingError::Format(_) => image::ImageError::Decoding(
            image::error::DecodingError::new(ImageFormat::Png.into(), err),
        ),
        err @ png::DecodingError::Parameter(_) => {
            image::ImageError::Parameter(image::error::ParameterError::from_kind(
                image::error::ParameterErrorKind::Generic(err.to_string()),
            ))
        }
        png::DecodingError::LimitsExceeded => image::ImageError::Limits(
            image::error::LimitError::from_kind(image::error::LimitErrorKind::InsufficientMemory),
        ),
    }
}

/// PNG decoder backed directly by `png::Decoder` with `set_ignore_iccp_chunk(true)` so unused
/// ICC profiles never consume `png::Limits::bytes` or depend on chunk ordering.
struct PngDecoderIgnoringIccp<R: io::BufRead + io::Seek> {
    color_type: image::ColorType,
    reader: png::Reader<R>,
}

impl<R: io::BufRead + io::Seek> PngDecoderIgnoringIccp<R> {
    fn with_limits(r: R, limits: &Limits) -> image::ImageResult<Self> {
        let max_bytes = usize::try_from(limits.max_alloc.unwrap_or(u64::MAX)).unwrap_or(usize::MAX);
        let mut decoder = png::Decoder::new_with_limits(r, png::Limits { bytes: max_bytes });
        decoder.set_ignore_text_chunk(false);
        decoder.set_ignore_iccp_chunk(true);

        let info = decoder.read_header_info().map_err(png_error_to_image)?;
        limits.check_dimensions(info.width, info.height)?;

        decoder.set_transformations(png::Transformations::EXPAND);
        let reader = decoder.read_info().map_err(png_error_to_image)?;
        let (png_color, bits) = reader.output_color_type();
        let color_type = match (png_color, bits) {
            (png::ColorType::Grayscale, png::BitDepth::Eight) => image::ColorType::L8,
            (png::ColorType::Grayscale, png::BitDepth::Sixteen) => image::ColorType::L16,
            (png::ColorType::GrayscaleAlpha, png::BitDepth::Eight) => image::ColorType::La8,
            (png::ColorType::GrayscaleAlpha, png::BitDepth::Sixteen) => image::ColorType::La16,
            (png::ColorType::Rgb, png::BitDepth::Eight) => image::ColorType::Rgb8,
            (png::ColorType::Rgb, png::BitDepth::Sixteen) => image::ColorType::Rgb16,
            (png::ColorType::Rgba, png::BitDepth::Eight) => image::ColorType::Rgba8,
            (png::ColorType::Rgba, png::BitDepth::Sixteen) => image::ColorType::Rgba16,
            _ => {
                return Err(image::ImageError::Unsupported(
                    image::error::UnsupportedError::from_format_and_kind(
                        ImageFormat::Png.into(),
                        image::error::UnsupportedErrorKind::Color(
                            image::ExtendedColorType::Unknown(bits as u8),
                        ),
                    ),
                ));
            }
        };

        Ok(Self { color_type, reader })
    }
}

impl<R: io::BufRead + io::Seek> ImageDecoder for PngDecoderIgnoringIccp<R> {
    fn dimensions(&self) -> (u32, u32) {
        self.reader.info().size()
    }

    fn color_type(&self) -> image::ColorType {
        self.color_type
    }

    fn icc_profile(&mut self) -> image::ImageResult<Option<Vec<u8>>> {
        Ok(self
            .reader
            .info()
            .icc_profile
            .as_deref()
            .map(ToOwned::to_owned))
    }

    fn exif_metadata(&mut self) -> image::ImageResult<Option<Vec<u8>>> {
        Ok(self
            .reader
            .info()
            .exif_metadata
            .as_deref()
            .map(ToOwned::to_owned))
    }

    fn orientation(&mut self) -> image::ImageResult<Orientation> {
        Ok(self
            .reader
            .info()
            .exif_metadata
            .as_deref()
            .and_then(Orientation::from_exif_chunk)
            .unwrap_or(Orientation::NoTransforms))
    }

    fn read_image(mut self, buf: &mut [u8]) -> image::ImageResult<()> {
        assert_eq!(u64::try_from(buf.len()), Ok(self.total_bytes()));
        self.reader.next_frame(buf).map_err(png_error_to_image)?;
        let bpc = self.color_type().bytes_per_pixel() / self.color_type().channel_count();
        if bpc == 2 {
            for chunk in buf.as_chunks_mut::<2>().0 {
                *chunk = u16::from_be_bytes(*chunk).to_ne_bytes();
            }
        }
        Ok(())
    }

    fn read_image_boxed(self: Box<Self>, buf: &mut [u8]) -> image::ImageResult<()> {
        (*self).read_image(buf)
    }

    fn set_limits(&mut self, limits: Limits) -> image::ImageResult<()> {
        let (width, height) = self.dimensions();
        limits.check_dimensions(width, height)?;
        Ok(())
    }
}

fn open_png_decoder<R: io::BufRead + io::Seek>(
    path: &Path,
    mut buf_reader: R,
    file_len: u64,
    limits: &mut Limits,
) -> anyhow::Result<(PngDecoderIgnoringIccp<R>, PngMetadataBudget)> {
    let png_budget = inspect_png_metadata(path, &mut buf_reader, file_len)?;
    let mut png_limits = limits.clone();
    png_limits.max_alloc = Some(png_budget.decoder_alloc_limit);
    limits
        .reserve(png_budget.retained_bytes)
        .with_context(|| format!("reserving PNG metadata buffer for {}", path.display()))?;
    let decoder = PngDecoderIgnoringIccp::with_limits(buf_reader, &png_limits)
        .with_context(|| format!("decoding image {}", path.display()))?;
    Ok((decoder, png_budget))
}

fn decode_oriented_image(
    path: &Path,
    mut decoder: impl ImageDecoder,
    limits: &mut Limits,
    retained_input_bytes: u64,
    decoder_scratch_bytes: u64,
) -> anyhow::Result<DynamicImage> {
    let orientation = reserve_decoder_limits(
        path,
        &mut decoder,
        limits,
        retained_input_bytes,
        decoder_scratch_bytes,
    )?;
    let mut img = DynamicImage::from_decoder(decoder)
        .with_context(|| format!("reading pixels of {}", path.display()))?;
    img.apply_orientation(orientation);
    Ok(img)
}

fn open_non_png_oriented(
    path: &Path,
    mut reader: ImageReader<io::BufReader<BoundedFile>>,
    file_len: u64,
    mut limits: Limits,
) -> anyhow::Result<DynamicImage> {
    let mut reader_limits = limits.clone();
    let (retained_input_bytes, decoder_scratch_bytes) = match reader.format() {
        Some(ImageFormat::Jpeg) => {
            let mut buf_reader = reader.into_inner();
            buf_reader
                .get_mut()
                .tighten_limit(path, MAX_BUFFERED_INPUT_BYTES, file_len)?;
            let scratch = inspect_jpeg_decode_scratch(path, &mut buf_reader)?;
            reader = ImageReader::with_format(buf_reader, ImageFormat::Jpeg);
            limits.reserve(file_len).with_context(|| {
                format!("reserving encoded input buffer for {}", path.display())
            })?;
            reader_limits = limits.clone();
            (file_len, scratch)
        }
        Some(ImageFormat::WebP) => {
            let mut buf_reader = reader.into_inner();
            let scratch = inspect_webp_decode_scratch(path, &mut buf_reader, file_len)?;
            reader = ImageReader::with_format(buf_reader, ImageFormat::WebP);
            (0, scratch)
        }
        _ => (0, 0),
    };
    reader.limits(reader_limits);
    let decoder = reader
        .into_decoder()
        .with_context(|| format!("decoding image {}", path.display()))?;
    decode_oriented_image(
        path,
        decoder,
        &mut limits,
        retained_input_bytes,
        decoder_scratch_bytes,
    )
}

#[cfg(test)]
fn open_image_oriented(path: &Path) -> anyhow::Result<DynamicImage> {
    let (bounded, file_len) = BoundedFile::open(path, MAX_DECODE_BYTES)?;
    let mut reader = ImageReader::new(io::BufReader::new(bounded));
    if let Ok(ext_format) = ImageFormat::from_path(path) {
        reader.set_format(ext_format);
    }
    let reader = reader
        .with_guessed_format()
        .with_context(|| format!("detecting format of image {}", path.display()))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_SIDE);
    limits.max_image_height = Some(MAX_DECODE_SIDE);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    if reader.format() == Some(ImageFormat::Png) {
        let buf_reader = reader.into_inner();
        let (decoder, png_budget) = open_png_decoder(path, buf_reader, file_len, &mut limits)?;
        return decode_oriented_image(path, decoder, &mut limits, png_budget.retained_bytes, 0);
    }
    open_non_png_oriented(path, reader, file_len, limits)
}

fn png_row_to_gray(
    color_type: image::ColorType,
    width: u32,
    raw_be: &[u8],
    out_pixels: &mut Vec<u8>,
) -> anyhow::Result<()> {
    match color_type {
        image::ColorType::L8 => {
            out_pixels.extend_from_slice(raw_be);
        }
        image::ColorType::La8 => {
            let buf =
                image::ImageBuffer::<image::LumaA<u8>, _>::from_raw(width, 1, raw_be.to_vec())
                    .context("invalid LA8 PNG row length")?;
            out_pixels.extend_from_slice(
                &waraqa::into_grayscale(DynamicImage::ImageLumaA8(buf)).into_raw(),
            );
        }
        image::ColorType::Rgb8 => {
            let buf = image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(width, 1, raw_be.to_vec())
                .context("invalid RGB8 PNG row length")?;
            out_pixels.extend_from_slice(
                &waraqa::into_grayscale(DynamicImage::ImageRgb8(buf)).into_raw(),
            );
        }
        image::ColorType::Rgba8 => {
            let buf = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(width, 1, raw_be.to_vec())
                .context("invalid RGBA8 PNG row length")?;
            out_pixels.extend_from_slice(
                &waraqa::into_grayscale(DynamicImage::ImageRgba8(buf)).into_raw(),
            );
        }
        image::ColorType::L16
        | image::ColorType::La16
        | image::ColorType::Rgb16
        | image::ColorType::Rgba16 => {
            let samples: Vec<u16> = raw_be
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| u16::from_be_bytes(pair))
                .collect();
            let row_img = match color_type {
                image::ColorType::L16 => DynamicImage::ImageLuma16(
                    image::ImageBuffer::<image::Luma<u16>, _>::from_raw(width, 1, samples)
                        .context("invalid L16 PNG row length")?,
                ),
                image::ColorType::La16 => DynamicImage::ImageLumaA16(
                    image::ImageBuffer::<image::LumaA<u16>, _>::from_raw(width, 1, samples)
                        .context("invalid LA16 PNG row length")?,
                ),
                image::ColorType::Rgb16 => DynamicImage::ImageRgb16(
                    image::ImageBuffer::<image::Rgb<u16>, _>::from_raw(width, 1, samples)
                        .context("invalid RGB16 PNG row length")?,
                ),
                image::ColorType::Rgba16 => DynamicImage::ImageRgba16(
                    image::ImageBuffer::<image::Rgba<u16>, _>::from_raw(width, 1, samples)
                        .context("invalid RGBA16 PNG row length")?,
                ),
                _ => unreachable!(),
            };
            out_pixels.extend_from_slice(&waraqa::into_grayscale(row_img).into_raw());
        }
        other => bail!("unsupported expanded PNG color type {other:?}"),
    }
    Ok(())
}

fn decode_png_rows_to_gray<R: io::BufRead + io::Seek>(
    path: &Path,
    mut decoder: PngDecoderIgnoringIccp<R>,
    orientation: Orientation,
) -> anyhow::Result<image::GrayImage> {
    let (width, height) = decoder.dimensions();
    let color_type = decoder.color_type();
    let interlaced = decoder.reader.info().interlaced;
    let total_pixels = u64::from(width).saturating_mul(u64::from(height));
    let pixel_count = usize::try_from(total_pixels)
        .with_context(|| format!("grayscale buffer size overflow for {}", path.display()))?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(pixel_count)
        .with_context(|| format!("allocating grayscale buffer for {}", path.display()))?;

    if interlaced {
        pixels.resize(pixel_count, 0);
        let bpp = usize::from(color_type.bytes_per_pixel());
        let width_usize = usize::try_from(width)
            .with_context(|| format!("PNG width overflow for {}", path.display()))?;
        let mut gray_row = Vec::new();
        gray_row
            .try_reserve_exact(width_usize)
            .with_context(|| format!("allocating grayscale row buffer for {}", path.display()))?;
        let mut pixels_written = 0_u64;
        while let Some(row) = decoder
            .reader
            .next_interlaced_row()
            .map_err(png_error_to_image)
            .with_context(|| format!("reading pixels of {}", path.display()))?
        {
            let png::InterlaceInfo::Adam7(adam7) = row.interlace() else {
                bail!(
                    "unexpected non-interlaced row in interlaced PNG {}",
                    path.display()
                );
            };
            let data = row.data();
            if bpp == 0 || !data.len().is_multiple_of(bpp) {
                bail!("invalid Adam7 PNG row length in {}", path.display());
            }
            let samples = u32::try_from(data.len() / bpp)
                .with_context(|| format!("Adam7 row width overflow in {}", path.display()))?;
            if samples == 0 {
                continue;
            }
            gray_row.clear();
            png_row_to_gray(color_type, samples, data, &mut gray_row)?;
            png::expand_interlaced_row(&mut pixels, width_usize, &gray_row, adam7, 8);
            pixels_written = pixels_written.saturating_add(u64::from(samples));
        }
        if pixels_written != total_pixels {
            bail!(
                "incomplete interlaced PNG image {}: read {pixels_written}/{total_pixels} pixels",
                path.display()
            );
        }
    } else {
        let line_len = decoder.reader.output_line_size(width).ok_or_else(|| {
            anyhow::anyhow!("PNG scanline length overflow for {}", path.display())
        })?;
        let mut row_buf = Vec::new();
        row_buf
            .try_reserve_exact(line_len)
            .with_context(|| format!("allocating PNG row buffer for {}", path.display()))?;
        row_buf.resize(line_len, 0);

        let mut rows_read = 0_u32;
        while let Some(interlace) = decoder
            .reader
            .read_row(&mut row_buf)
            .map_err(png_error_to_image)
            .with_context(|| format!("reading pixels of {}", path.display()))?
        {
            if !matches!(interlace, png::InterlaceInfo::Null(_)) {
                bail!(
                    "unexpected interlaced row in non-interlaced PNG {}",
                    path.display()
                );
            }
            if rows_read >= height {
                bail!("unexpected extra PNG rows in {}", path.display());
            }
            png_row_to_gray(color_type, width, &row_buf, &mut pixels)?;
            rows_read += 1;
        }
        if rows_read != height || pixels.len() != pixel_count {
            bail!(
                "incomplete PNG image {}: read {rows_read}/{height} rows",
                path.display()
            );
        }
    }
    drop(decoder);
    let mut gray = DynamicImage::ImageLuma8(
        image::GrayImage::from_raw(width, height, pixels)
            .with_context(|| format!("building grayscale image for {}", path.display()))?,
    );
    gray.apply_orientation(orientation);
    Ok(gray.into_luma8())
}

fn open_image_grayscale(path: &Path) -> anyhow::Result<image::GrayImage> {
    let (bounded, file_len) = BoundedFile::open(path, MAX_DECODE_BYTES)?;
    let mut reader = ImageReader::new(io::BufReader::new(bounded));
    if let Ok(ext_format) = ImageFormat::from_path(path) {
        reader.set_format(ext_format);
    }
    let reader = reader
        .with_guessed_format()
        .with_context(|| format!("detecting format of image {}", path.display()))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_SIDE);
    limits.max_image_height = Some(MAX_DECODE_SIDE);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    if reader.format() == Some(ImageFormat::Png) {
        let buf_reader = reader.into_inner();
        let (mut decoder, png_budget) = open_png_decoder(path, buf_reader, file_len, &mut limits)?;
        let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
        let (width, height) = decoder.dimensions();
        let total_bytes = decoder.total_bytes();
        // Keep all dimension, pixel, nominal expanded-byte, and metadata limits, while
        // charging full-copy EXIF rotation against the streamed grayscale image (decoder
        // and row buffer are dropped before rotating grayscale).
        validate_decode_budget(
            path,
            width,
            height,
            total_bytes,
            Orientation::NoTransforms,
            png_budget.retained_bytes,
            0,
        )?;
        let gray_bytes = u64::from(width).saturating_mul(u64::from(height));
        validate_decode_budget(path, width, height, gray_bytes, orientation, 0, 0)?;
        limits
            .reserve(total_bytes)
            .with_context(|| format!("reserving decode buffer for {}", path.display()))?;
        decoder
            .set_limits(limits.clone())
            .with_context(|| format!("applying decode limits to {}", path.display()))?;
        return decode_png_rows_to_gray(path, decoder, orientation);
    }
    Ok(waraqa::into_grayscale(open_non_png_oriented(
        path, reader, file_len, limits,
    )?))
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
        // Stream non-interlaced static PNG rows directly to grayscale (and drop other color
        // buffers immediately after conversion) so multi-page high-depth batches stay bounded.
        let img = DynamicImage::ImageLuma8(open_image_grayscale(path)?);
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
                0,
                0,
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
                0,
                0,
            )
            .is_err()
        );
        validate_decode_budget(
            Path::new("normal.png"),
            4_000,
            3_000,
            36_000_000,
            Orientation::NoTransforms,
            0,
            0,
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
                0,
                0,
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
                0,
                0,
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
            0,
            0,
        )
        .unwrap();
        assert!(
            validate_decode_budget(
                Path::new("over_half.png"),
                8_000,
                4_096,
                MAX_DECODE_BYTES / 2 + 1,
                Orientation::Rotate90,
                0,
                0,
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
        let err = reserve_decoder_limits(Path::new("page16.tiff"), &mut decoder, &mut limits, 0, 0)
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

    #[test]
    fn open_image_oriented_bounds_encoded_jpeg_and_accounts_for_retained_input() {
        let dir = std::env::temp_dir().join(format!("waraqa-jpeg-bound-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        // 1. Valid JPEG header padded past MAX_BUFFERED_INPUT_BYTES (130 MiB sparse) is rejected
        //    before JpegDecoder buffers the stream.
        let padded_jpg = dir.join("padded.jpg");
        {
            let mut f = fs::File::create(&padded_jpg).unwrap();
            f.write_all(&[0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]).unwrap();
            f.set_len(MAX_BUFFERED_INPUT_BYTES + 4096).unwrap();
        }
        let err = open_image_oriented(&padded_jpg).unwrap_err();
        assert!(
            format!("{err:#}").contains("buffered input limit"),
            "{err:#}"
        );

        // 2. File exceeding MAX_DECODE_BYTES (544 MiB sparse) is rejected immediately on open.
        let huge_jpg = dir.join("huge.jpg");
        {
            let mut f = fs::File::create(&huge_jpg).unwrap();
            f.write_all(&[0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]).unwrap();
            f.set_len(544 * 1024 * 1024).unwrap();
        }
        let err_huge = open_image_oriented(&huge_jpg).unwrap_err();
        assert!(
            format!("{err_huge:#}").contains("memory limit"),
            "{err_huge:#}"
        );

        // 3. Retained buffered input bytes are counted alongside decoded output bytes.
        validate_decode_budget(
            Path::new("combo.jpg"),
            10_000,
            6_000,
            400 * 1024 * 1024,
            Orientation::NoTransforms,
            100 * 1024 * 1024,
            0,
        )
        .unwrap();
        assert!(
            validate_decode_budget(
                Path::new("combo_over.jpg"),
                10_000,
                6_000,
                420 * 1024 * 1024,
                Orientation::NoTransforms,
                100 * 1024 * 1024,
                0,
            )
            .is_err()
        );

        // 4. BoundedFile caps reads even if a file grows beyond max_bytes after open.
        let growing = dir.join("growing.bin");
        fs::write(&growing, b"12345").unwrap();
        let (mut bf, _) = BoundedFile::open(&growing, 8).unwrap();
        fs::write(&growing, b"1234567890").unwrap();
        let mut sink = Vec::new();
        let read_err = bf.read_to_end(&mut sink).unwrap_err();
        assert_eq!(read_err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(sink.len(), 8);

        let _ = fs::remove_dir_all(&dir);
    }

    fn png_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff_u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn write_png_chunk(out: &mut impl Write, kind: [u8; 4], body: &[u8]) {
        out.write_all(&(body.len() as u32).to_be_bytes()).unwrap();
        out.write_all(&kind).unwrap();
        out.write_all(body).unwrap();
        let mut crc_input = Vec::with_capacity(4 + body.len());
        crc_input.extend_from_slice(&kind);
        crc_input.extend_from_slice(body);
        out.write_all(&png_crc32(&crc_input).to_be_bytes()).unwrap();
    }

    #[test]
    fn open_image_oriented_bounds_png_metadata_and_preserves_orientation() {
        let dir = std::env::temp_dir().join(format!("waraqa-png-meta-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        // Build a valid 24x32 grayscale PNG base with `image`, then splice in a 1 MiB eXIf
        // chunk declaring EXIF orientation 6 (Rotate90 -> 32x24).
        let base_png = dir.join("base.png");
        image::GrayImage::from_pixel(24, 32, image::Luma([200]))
            .save(&base_png)
            .unwrap();
        let base_bytes = fs::read(&base_png).unwrap();
        // PNG signature (8) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25) = 33 bytes.
        assert_eq!(&base_bytes[..8], &PNG_SIGNATURE);
        assert_eq!(&base_bytes[12..16], b"IHDR");

        let one_mib_exif = dir.join("orient-1mib.png");
        {
            let size = 1024 * 1024;
            let mut exif = vec![0u8; size];
            // Little-endian TIFF header with IFD0 containing Orientation = 6.
            exif[..8].copy_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
            exif[8..10].copy_from_slice(&1u16.to_le_bytes());
            exif[10..12].copy_from_slice(&0x0112u16.to_le_bytes());
            exif[12..14].copy_from_slice(&3u16.to_le_bytes());
            exif[14..18].copy_from_slice(&1u32.to_le_bytes());
            exif[18..22].copy_from_slice(&6u32.to_le_bytes());
            let mut f = fs::File::create(&one_mib_exif).unwrap();
            f.write_all(&base_bytes[..33]).unwrap();
            write_png_chunk(&mut f, *b"eXIf", &exif);
            f.write_all(&base_bytes[33..]).unwrap();
        }
        let oriented = open_image_oriented(&one_mib_exif).unwrap();
        assert_eq!((oriented.width(), oriented.height()), (32, 24));

        // Sparse PNGs declaring 180 MiB and 224 MiB eXIf chunks must be rejected before decoding.
        for mib in [180u64, 224u64] {
            let huge_exif = dir.join(format!("orient-{mib}mib.png"));
            let exif_len = (mib << 20) as u32;
            {
                let mut f = fs::File::create(&huge_exif).unwrap();
                f.write_all(&base_bytes[..33]).unwrap();
                f.write_all(&exif_len.to_be_bytes()).unwrap();
                f.write_all(b"eXIf").unwrap();
                f.seek(io::SeekFrom::Current(i64::from(exif_len) + 4))
                    .unwrap();
                f.write_all(&base_bytes[33..]).unwrap();
            }
            let err = open_image_oriented(&huge_exif).unwrap_err();
            assert!(
                format!("{err:#}").contains("PNG metadata peak allocation"),
                "{mib} MiB: {err:#}"
            );
        }

        // A 15 MiB eXIf chunk fits the 64 MiB metadata peak (16 MiB raw + 2 * 15 MiB = 46 MiB)
        // and reports 31 MiB retained so pixel decode budgets deduct it.
        let moderate_exif = dir.join("orient-15mib.png");
        let exif_15 = 15 * 1024 * 1024u32;
        {
            let mut f = fs::File::create(&moderate_exif).unwrap();
            f.write_all(&base_bytes[..33]).unwrap();
            f.write_all(&exif_15.to_be_bytes()).unwrap();
            f.write_all(b"eXIf").unwrap();
            f.seek(io::SeekFrom::Current(i64::from(exif_15) + 4))
                .unwrap();
            f.write_all(&base_bytes[33..]).unwrap();
        }
        let mut f = fs::File::open(&moderate_exif).unwrap();
        let file_len = f.metadata().unwrap().len();
        let budget = inspect_png_metadata(&moderate_exif, &mut f, file_len).unwrap();
        assert_eq!(budget.retained_bytes, (16 + 15) * 1024 * 1024 + 24 * 8 + 64);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspect_png_metadata_accounts_for_latin1_expansion_and_tight_icc_cap() {
        let dir = std::env::temp_dir().join(format!("waraqa-png-text-icc-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let base_png = dir.join("base.png");
        image::GrayImage::from_pixel(24, 32, image::Luma([200]))
            .save(&base_png)
            .unwrap();
        let base_bytes = fs::read(&base_png).unwrap();

        // Four 4 MiB Latin-1 `tEXt` chunks account for worst-case 2x UTF-8 expansion (32 MiB)
        // plus 4 MiB chunk buffer = 36 MiB retained, rejecting an 8000x8000 RGBA16 image (512 MB).
        let text_png = dir.join("latin1-text.png");
        let chunk_4mib = 4 * 1024 * 1024u32;
        {
            let mut f = fs::File::create(&text_png).unwrap();
            f.write_all(&base_bytes[..33]).unwrap();
            for _ in 0..4 {
                f.write_all(&chunk_4mib.to_be_bytes()).unwrap();
                f.write_all(b"tEXt").unwrap();
                f.seek(io::SeekFrom::Current(i64::from(chunk_4mib) + 4))
                    .unwrap();
            }
            f.write_all(&base_bytes[33..]).unwrap();
        }
        let mut f = fs::File::open(&text_png).unwrap();
        let text_len = f.metadata().unwrap().len();
        let text_budget = inspect_png_metadata(&text_png, &mut f, text_len).unwrap();
        assert_eq!(
            text_budget.retained_bytes,
            (4 + 16 + 16) * 1024 * 1024 + 24 * 8 + 64
        );
        assert!(
            validate_decode_budget(
                &text_png,
                8_000,
                8_000,
                512_000_000,
                Orientation::NoTransforms,
                text_budget.retained_bytes,
                0,
            )
            .is_err()
        );

        // Unused `iCCP` chunks are skipped by `PngDecoderIgnoringIccp` and reserve 0 bytes.
        let icc_png = dir.join("icc-24x32.png");
        let icc_compressed = 18 * 1024u32;
        {
            let mut f = fs::File::create(&icc_png).unwrap();
            f.write_all(&base_bytes[..33]).unwrap();
            f.write_all(&icc_compressed.to_be_bytes()).unwrap();
            f.write_all(b"iCCP").unwrap();
            f.seek(io::SeekFrom::Current(i64::from(icc_compressed) + 4))
                .unwrap();
            f.write_all(&base_bytes[33..]).unwrap();
        }
        let mut f = fs::File::open(&icc_png).unwrap();
        let icc_len = f.metadata().unwrap().len();
        let icc_budget = inspect_png_metadata(&icc_png, &mut f, icc_len).unwrap();
        assert_eq!(icc_budget.decoder_alloc_limit, 24 * 8 + 64);
        assert_eq!(icc_budget.retained_bytes, 128 + 24 * 8 + 64);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn png_decoder_ignores_iccp_regardless_of_chunk_order_and_preserves_orientation() {
        let dir =
            std::env::temp_dir().join(format!("waraqa-png-iccp-order-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let base_png = dir.join("base.png");
        image::GrayImage::from_pixel(40, 32, image::Luma([210]))
            .save(&base_png)
            .unwrap();
        let base_bytes = fs::read(&base_png).unwrap();

        // Build a valid `iCCP` chunk (512 KiB stored zlib profile), a 1 MiB `tEXt` chunk,
        // and an `eXIf` chunk declaring orientation 6 (Rotate90 -> 32x40).
        let mut iccp_body = Vec::from(&b"ICC Profile\0\0"[..]);
        iccp_body.extend_from_slice(&zlib_stored(&vec![0x42u8; 512 * 1024]));
        let mut iccp_chunk = Vec::new();
        write_png_chunk(&mut iccp_chunk, *b"iCCP", &iccp_body);

        let mut text_body = Vec::from(&b"Description\0"[..]);
        text_body.resize(1024 * 1024, b'a');
        let mut text_chunk = Vec::new();
        write_png_chunk(&mut text_chunk, *b"tEXt", &text_body);

        let mut exif = [0u8; 26];
        exif[..8].copy_from_slice(&[b'I', b'I', 42, 0, 8, 0, 0, 0]);
        exif[8..10].copy_from_slice(&1u16.to_le_bytes());
        exif[10..12].copy_from_slice(&0x0112u16.to_le_bytes());
        exif[12..14].copy_from_slice(&3u16.to_le_bytes());
        exif[14..18].copy_from_slice(&1u32.to_le_bytes());
        exif[18..22].copy_from_slice(&6u32.to_le_bytes());
        let mut exif_chunk = Vec::new();
        write_png_chunk(&mut exif_chunk, *b"eXIf", &exif);

        let mut budgets = Vec::new();
        for (name, first, second) in [
            ("icc-then-text.png", &iccp_chunk, &text_chunk),
            ("text-then-icc.png", &text_chunk, &iccp_chunk),
        ] {
            let path = dir.join(name);
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&base_bytes[..33]);
            bytes.extend_from_slice(first);
            bytes.extend_from_slice(second);
            bytes.extend_from_slice(&exif_chunk);
            bytes.extend_from_slice(&base_bytes[33..]);
            fs::write(&path, &bytes).unwrap();

            let mut limits = Limits::default();
            limits.max_image_width = Some(MAX_DECODE_SIDE);
            limits.max_image_height = Some(MAX_DECODE_SIDE);
            limits.max_alloc = Some(MAX_DECODE_BYTES);
            let (mut decoder, budget) = open_png_decoder(
                &path,
                io::Cursor::new(&bytes),
                bytes.len() as u64,
                &mut limits,
            )
            .unwrap();
            assert_eq!(decoder.icc_profile().unwrap(), None);
            assert_eq!(decoder.orientation().unwrap(), Orientation::Rotate90);
            budgets.push((budget.decoder_alloc_limit, budget.retained_bytes));

            let img = open_image_oriented(&path).unwrap();
            assert_eq!((img.width(), img.height()), (32, 40));
        }
        assert_eq!(budgets[0], budgets[1]);

        // Truncated `iCCP` chunks still fail cleanly with unexpected EOF while skipping.
        let truncated_path = dir.join("truncated-iccp.png");
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&base_bytes[..33]);
        truncated.extend_from_slice(&1449u32.to_be_bytes());
        truncated.extend_from_slice(b"iCCP");
        truncated.extend_from_slice(&[0u8; 20]);
        fs::write(&truncated_path, &truncated).unwrap();
        let err = open_image_oriented(&truncated_path).unwrap_err();
        assert!(
            format!("{err:#}").contains("unexpected end of file"),
            "{err:#}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len() + 16);
        out.extend_from_slice(&[0x78, 0x01]);
        let mut chunks = raw.chunks(65_535).peekable();
        if chunks.peek().is_none() {
            out.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
        } else {
            while let Some(chunk) = chunks.next() {
                let is_final = u8::from(chunks.peek().is_none());
                let len = chunk.len() as u16;
                out.push(is_final);
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&(!len).to_le_bytes());
                out.extend_from_slice(chunk);
            }
        }
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        out.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        out
    }

    fn build_indexed_png(
        width: u32,
        height: u32,
        palette: &[u8],
        trns: Option<&[u8]>,
        index_value: u8,
    ) -> Vec<u8> {
        let mut out = Vec::from(PNG_SIGNATURE);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 3, 0, 0, 0]);
        write_png_chunk(&mut out, *b"IHDR", &ihdr);
        write_png_chunk(&mut out, *b"PLTE", palette);
        if let Some(trns_bytes) = trns {
            write_png_chunk(&mut out, *b"tRNS", trns_bytes);
        }
        let mut raw_rows = Vec::with_capacity((width as usize + 1) * height as usize);
        for _ in 0..height {
            raw_rows.push(0); // filter type None
            raw_rows.resize(raw_rows.len() + width as usize, index_value);
        }
        write_png_chunk(&mut out, *b"IDAT", &zlib_stored(&raw_rows));
        write_png_chunk(&mut out, *b"IEND", &[]);
        out
    }

    #[test]
    fn open_image_oriented_decodes_narrow_indexed_png_with_plte_and_trns() {
        let dir = std::env::temp_dir().join(format!("waraqa-png-palette-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let mut palette = Vec::with_capacity(256 * 3);
        for i in 0..=255u8 {
            palette.extend_from_slice(&[i, 255 - i, i / 2]);
        }
        let trns: Vec<u8> = (0..=255u8).collect();

        for width in [16u32, 64u32] {
            let opaque_path = dir.join(format!("palette-{width}.png"));
            let opaque_bytes = build_indexed_png(width, 16, &palette, None, 42);
            fs::write(&opaque_path, &opaque_bytes).unwrap();
            let budget = inspect_png_metadata(
                &opaque_path,
                &mut io::Cursor::new(&opaque_bytes),
                opaque_bytes.len() as u64,
            )
            .unwrap();
            // 768-byte PLTE grows `raw_bytes` from 128 -> 1024 (+896 charged) and retains 768 bytes.
            let expected_limit = 896 + u64::from(width) * 8 + 64;
            assert_eq!(budget.decoder_alloc_limit, expected_limit);
            assert_eq!(budget.retained_bytes, 128 + expected_limit + 768);
            let decoded = open_image_oriented(&opaque_path).unwrap();
            assert_eq!((decoded.width(), decoded.height()), (width, 16));
            assert_eq!(decoded.color(), image::ColorType::Rgb8);
            assert_eq!(decoded.as_rgb8().unwrap().get_pixel(0, 0).0, [42, 213, 21]);

            let alpha_path = dir.join(format!("palette-a-{width}.png"));
            let alpha_bytes = build_indexed_png(width, 16, &palette, Some(&trns), 42);
            fs::write(&alpha_path, &alpha_bytes).unwrap();
            let alpha_budget = inspect_png_metadata(
                &alpha_path,
                &mut io::Cursor::new(&alpha_bytes),
                alpha_bytes.len() as u64,
            )
            .unwrap();
            assert_eq!(alpha_budget.decoder_alloc_limit, expected_limit);
            assert_eq!(
                alpha_budget.retained_bytes,
                128 + expected_limit + 768 + 256
            );
            let decoded_alpha = open_image_oriented(&alpha_path).unwrap();
            assert_eq!((decoded_alpha.width(), decoded_alpha.height()), (width, 16));
            assert_eq!(decoded_alpha.color(), image::ColorType::Rgba8);
            assert_eq!(
                decoded_alpha.as_rgba8().unwrap().get_pixel(0, 0).0,
                [42, 213, 21, 42]
            );
        }

        // A small 3-byte PLTE paired with a 256-byte tRNS still reserves tRNS buffer growth (+128).
        let trns_grow_bytes = build_indexed_png(16, 4, &[10, 20, 30], Some(&trns), 0);
        let trns_grow_budget = inspect_png_metadata(
            Path::new("trns-grow.png"),
            &mut io::Cursor::new(&trns_grow_bytes),
            trns_grow_bytes.len() as u64,
        )
        .unwrap();
        assert_eq!(trns_grow_budget.decoder_alloc_limit, 128 + 16 * 8 + 64);
        assert_eq!(
            trns_grow_budget.retained_bytes,
            128 + trns_grow_budget.decoder_alloc_limit + 3 + 256
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn minimal_jpeg_headers(
        sof_marker: u8,
        width: u16,
        height: u16,
        sampling: &[(u8, u8)],
        sos_components: u8,
    ) -> Vec<u8> {
        let mut out = vec![0xff, 0xd8];
        // Minimal 8-bit quantization table 0 so `zune-jpeg` can parse headers.
        out.extend_from_slice(&[0xff, 0xdb, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        // SOF0 / SOF2 frame header.
        let frame_header_len = (8 + 3 * sampling.len()) as u16;
        out.extend_from_slice(&[0xff, sof_marker]);
        out.extend_from_slice(&frame_header_len.to_be_bytes());
        out.push(8);
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.push(sampling.len() as u8);
        for (i, &(h, v)) in sampling.iter().enumerate() {
            out.push((i + 1) as u8);
            out.push((h << 4) | v);
            out.push(0);
        }
        // Minimal SOS header declaring `sos_components` in the first scan.
        let scan_header_len = (6 + 2 * usize::from(sos_components)) as u16;
        out.extend_from_slice(&[0xff, 0xda]);
        out.extend_from_slice(&scan_header_len.to_be_bytes());
        out.push(sos_components);
        for i in 0..sos_components {
            out.push(i + 1);
            out.push(0x00);
        }
        out.extend_from_slice(&[0x00, 0x3f, 0x00]);
        out.extend_from_slice(&[0xff, 0xd9]);
        out
    }

    #[test]
    fn inspect_jpeg_decode_scratch_accounts_for_progressive_and_separate_scans() {
        let dir = std::env::temp_dir().join(format!("waraqa-jpeg-scratch-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        // 8000x8000 4:4:4 progressive CMYK: 4 * 1000 * 1000 * 128 = 512,000,000 coefficient bytes.
        let cmyk_prog = minimal_jpeg_headers(0xc2, 8_000, 8_000, &[(1, 1); 4], 1);
        let cmyk_prog_scratch = inspect_jpeg_decode_scratch(
            Path::new("cmyk-prog.jpg"),
            &mut io::Cursor::new(&cmyk_prog),
        )
        .unwrap();
        assert_eq!(cmyk_prog_scratch, 512_000_000 + 512_000);
        let cmyk_prog_path = dir.join("cmyk-prog.jpg");
        fs::write(&cmyk_prog_path, &cmyk_prog).unwrap();
        let err = open_image_oriented(&cmyk_prog_path).unwrap_err();
        assert!(format!("{err:#}").contains("decoder scratch"), "{err:#}");

        // 8000x8000 4:4:4 progressive RGB: 3 * 128M = 384M scratch + 192M output > 512 MiB.
        let rgb_prog = minimal_jpeg_headers(0xc2, 8_000, 8_000, &[(1, 1); 3], 1);
        let rgb_prog_scratch =
            inspect_jpeg_decode_scratch(Path::new("rgb-prog.jpg"), &mut io::Cursor::new(&rgb_prog))
                .unwrap();
        assert_eq!(rgb_prog_scratch, 384_000_000 + 384_000);
        let rgb_prog_path = dir.join("rgb-prog.jpg");
        fs::write(&rgb_prog_path, &rgb_prog).unwrap();
        let err = open_image_oriented(&rgb_prog_path).unwrap_err();
        assert!(format!("{err:#}").contains("decoder scratch"), "{err:#}");

        // 8000x8000 4:4:4 separate-component sequential CMYK (SOF0 with SOS ns=1 < 4) also
        // allocates full-frame i16 coefficient planes in `zune-jpeg` and must be rejected.
        let cmyk_separate = minimal_jpeg_headers(0xc0, 8_000, 8_000, &[(1, 1); 4], 1);
        let cmyk_separate_scratch = inspect_jpeg_decode_scratch(
            Path::new("cmyk-sep.jpg"),
            &mut io::Cursor::new(&cmyk_separate),
        )
        .unwrap();
        assert_eq!(cmyk_separate_scratch, 512_000_000 + 512_000);
        let cmyk_sep_path = dir.join("cmyk-sep.jpg");
        fs::write(&cmyk_sep_path, &cmyk_separate).unwrap();
        let err = open_image_oriented(&cmyk_sep_path).unwrap_err();
        assert!(format!("{err:#}").contains("decoder scratch"), "{err:#}");

        // Interleaved sequential CMYK & RGB (SOF0 with all components in first SOS) only allocate
        // one MCU row of scratch and stay well within the 512 MiB decode budget.
        let cmyk_interleaved = minimal_jpeg_headers(0xc0, 8_000, 8_000, &[(1, 1); 4], 4);
        let cmyk_interleaved_scratch = inspect_jpeg_decode_scratch(
            Path::new("cmyk-seq.jpg"),
            &mut io::Cursor::new(&cmyk_interleaved),
        )
        .unwrap();
        assert_eq!(cmyk_interleaved_scratch, 512_000);
        validate_decode_budget(
            Path::new("cmyk-seq.jpg"),
            8_000,
            8_000,
            192_000_000,
            Orientation::NoTransforms,
            3_000_350,
            cmyk_interleaved_scratch,
        )
        .unwrap();

        // 4:2:0 subsampled progressive 2000x3000 RGB accounts for sampling factors and fits easily.
        let small_prog = minimal_jpeg_headers(0xc2, 2_000, 3_000, &[(2, 2), (1, 1), (1, 1)], 1);
        let small_prog_scratch = inspect_jpeg_decode_scratch(
            Path::new("small-prog.jpg"),
            &mut io::Cursor::new(&small_prog),
        )
        .unwrap();
        // mcu_x = ceil(2000/16) = 125, mcu_y = ceil(3000/16) = 188
        // planes = 125 * 188 * (4 + 1 + 1) * 128 = 18,048,000
        // row_scratch = 125 * 6 * 128 + (125 * 2 * 8) * 16 = 96,000 + 32,000 = 128,000
        assert_eq!(small_prog_scratch, 18_048_000 + 128_000);
        validate_decode_budget(
            Path::new("small-prog.jpg"),
            2_000,
            3_000,
            18_000_000,
            Orientation::NoTransforms,
            1_000_000,
            small_prog_scratch,
        )
        .unwrap();

        // 7552x7552 progressive 4:4:4 RGB fits alone (171 MB output + 342 MB planes < 512 MiB),
        // but adding a 15 MiB APP2 ICC profile pushes peak over 512 MiB when retained APP2 copies
        // in `zune-jpeg` are accounted for.
        let mut prog_icc = vec![0xff, 0xd8];
        let mut remaining_icc = 15 * 1024 * 1024usize;
        while remaining_icc > 0 {
            let chunk = remaining_icc.min(60_000);
            let seg_len = (chunk + 16) as u16;
            prog_icc.extend_from_slice(&[0xff, 0xe2]);
            prog_icc.extend_from_slice(&seg_len.to_be_bytes());
            prog_icc.extend_from_slice(b"ICC_PROFILE\0\x01\xff");
            prog_icc.resize(prog_icc.len() + chunk, 0);
            remaining_icc -= chunk;
        }
        prog_icc.extend_from_slice(&minimal_jpeg_headers(0xc2, 7_552, 7_552, &[(1, 1); 3], 1)[2..]);
        let prog_icc_scratch = inspect_jpeg_decode_scratch(
            Path::new("prog-icc1-7552.jpg"),
            &mut io::Cursor::new(&prog_icc),
        )
        .unwrap();
        assert!(prog_icc_scratch > 342_196_224 + 15 * 1024 * 1024);
        assert!(
            validate_decode_budget(
                Path::new("prog-icc1-7552.jpg"),
                7_552,
                7_552,
                171_098_112,
                Orientation::NoTransforms,
                prog_icc.len() as u64,
                prog_icc_scratch,
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn push_riff_chunk(out: &mut Vec<u8>, fourcc: [u8; 4], body: &[u8]) {
        out.extend_from_slice(&fourcc);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
    }

    fn wrap_webp(chunks: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + chunks.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((4 + chunks.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WEBP");
        out.extend_from_slice(chunks);
        out
    }

    #[test]
    fn inspect_webp_decode_scratch_accounts_for_animated_canvas_still_vp8l_and_exif() {
        let make_vp8x = |flags: u8, w: u32, h: u32| -> [u8; 10] {
            let wm1 = (w - 1).to_le_bytes();
            let hm1 = (h - 1).to_le_bytes();
            [
                flags, 0, 0, 0, wm1[0], wm1[1], wm1[2], hm1[0], hm1[1], hm1[2],
            ]
        };

        // Animated 8000x8000 VP8L WebP: 256M canvas + 256M frame = 512M scratch (+ 192M RGB8 > 512 MiB).
        let mut chunks = Vec::new();
        push_riff_chunk(&mut chunks, *b"VP8X", &make_vp8x(0x02, 8_000, 8_000));
        let mut anmf = vec![0u8; 24];
        let wm1 = 7_999u32.to_le_bytes();
        let hm1 = 7_999u32.to_le_bytes();
        anmf[6..9].copy_from_slice(&wm1[..3]);
        anmf[9..12].copy_from_slice(&hm1[..3]);
        anmf[16..20].copy_from_slice(b"VP8L");
        push_riff_chunk(&mut chunks, *b"ANMF", &anmf);
        let anim_8000 = wrap_webp(&chunks);
        let anim_scratch = inspect_webp_decode_scratch(
            Path::new("animation-8000.webp"),
            &mut io::Cursor::new(&anim_8000),
            anim_8000.len() as u64,
        )
        .unwrap();
        assert_eq!(anim_scratch, 512_000_000 + WEBP_READER_OVERHEAD);
        assert!(
            validate_decode_budget(
                Path::new("animation-8000.webp"),
                8_000,
                8_000,
                192_000_000,
                Orientation::NoTransforms,
                0,
                anim_scratch,
            )
            .is_err()
        );

        // Still non-alpha 8000x8000 VP8L (no transforms/meta-Huffman) allocates a 256M RGBA buffer + 192M RGB8 <= 512 MiB.
        let mut still_chunks = Vec::new();
        let bits = 0x1f3f_u32 | (0x1f3f_u32 << 14);
        let mut vp8l = [0u8; 6];
        vp8l[0] = 0x2f;
        vp8l[1..5].copy_from_slice(&bits.to_le_bytes());
        push_riff_chunk(&mut still_chunks, *b"VP8L", &vp8l);
        let still_8000 = wrap_webp(&still_chunks);
        let still_scratch = inspect_webp_decode_scratch(
            Path::new("still-8000.webp"),
            &mut io::Cursor::new(&still_8000),
            still_8000.len() as u64,
        )
        .unwrap();
        assert_eq!(still_scratch, 256_000_000 + VP8L_DECODER_OVERHEAD);
        validate_decode_budget(
            Path::new("still-8000.webp"),
            8_000,
            8_000,
            192_000_000,
            Orientation::NoTransforms,
            0,
            still_scratch,
        )
        .unwrap();

        // Animated 360x360 fits easily.
        let mut small_chunks = Vec::new();
        push_riff_chunk(&mut small_chunks, *b"VP8X", &make_vp8x(0x02, 360, 360));
        let mut small_anmf = vec![0u8; 24];
        let s359 = 359u32.to_le_bytes();
        small_anmf[6..9].copy_from_slice(&s359[..3]);
        small_anmf[9..12].copy_from_slice(&s359[..3]);
        small_anmf[16..20].copy_from_slice(b"VP8L");
        push_riff_chunk(&mut small_chunks, *b"ANMF", &small_anmf);
        let anim_360 = wrap_webp(&small_chunks);
        let small_scratch = inspect_webp_decode_scratch(
            Path::new("animation-360.webp"),
            &mut io::Cursor::new(&anim_360),
            anim_360.len() as u64,
        )
        .unwrap();
        assert_eq!(small_scratch, 360 * 360 * 8 + WEBP_READER_OVERHEAD);

        // Oversized EXIF chunk (> 64 MiB) is rejected before `WebPDecoder::orientation()`.
        let mut huge_exif = Vec::new();
        huge_exif.extend_from_slice(b"RIFF");
        huge_exif.extend_from_slice(&(100u32 << 20).to_le_bytes());
        huge_exif.extend_from_slice(b"WEBP");
        huge_exif.extend_from_slice(b"EXIF");
        huge_exif.extend_from_slice(&(80u32 << 20).to_le_bytes());
        let err = inspect_webp_decode_scratch(
            Path::new("huge-exif.webp"),
            &mut io::Cursor::new(&huge_exif),
            0,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("WebP EXIF metadata"), "{err:#}");
    }

    fn build_lossy_webp(w: u32, h: u32, alph_info: Option<u8>, alph_first: bool) -> Vec<u8> {
        let mut chunks = Vec::new();
        let wb = ((w as u16) & 0x3fff).to_le_bytes();
        let hb = ((h as u16) & 0x3fff).to_le_bytes();
        let vp8 = [
            0x00, 0x00, 0x00, 0x9d, 0x01, 0x2a, wb[0], wb[1], hb[0], hb[1],
        ];
        if let Some(info) = alph_info {
            let wm1 = (w - 1).to_le_bytes();
            let hm1 = (h - 1).to_le_bytes();
            let vp8x = [
                0x10, 0, 0, 0, wm1[0], wm1[1], wm1[2], hm1[0], hm1[1], hm1[2],
            ];
            push_riff_chunk(&mut chunks, *b"VP8X", &vp8x);
            if alph_first {
                push_riff_chunk(&mut chunks, *b"ALPH", &[info, 0x00]);
                push_riff_chunk(&mut chunks, *b"VP8 ", &vp8);
            } else {
                push_riff_chunk(&mut chunks, *b"VP8 ", &vp8);
                push_riff_chunk(&mut chunks, *b"ALPH", &[info, 0x00]);
            }
        } else {
            push_riff_chunk(&mut chunks, *b"VP8 ", &vp8);
        }
        wrap_webp(&chunks)
    }

    fn build_lossy_webp_with_alph_bytes(w: u32, h: u32, alph_payload: &[u8]) -> Vec<u8> {
        let mut chunks = Vec::new();
        let wb = u16::try_from(w).unwrap().to_le_bytes();
        let hb = u16::try_from(h).unwrap().to_le_bytes();
        let vp8 = [
            0x00, 0x00, 0x00, 0x9d, 0x01, 0x2a, wb[0], wb[1], hb[0], hb[1],
        ];
        let wm1 = (w - 1).to_le_bytes();
        let hm1 = (h - 1).to_le_bytes();
        let vp8x = [
            0x10, 0, 0, 0, wm1[0], wm1[1], wm1[2], hm1[0], hm1[1], hm1[2],
        ];
        push_riff_chunk(&mut chunks, *b"VP8X", &vp8x);
        push_riff_chunk(&mut chunks, *b"ALPH", alph_payload);
        push_riff_chunk(&mut chunks, *b"VP8 ", &vp8);
        wrap_webp(&chunks)
    }

    #[test]
    fn inspect_webp_decode_scratch_accounts_for_compressed_lossy_alpha() {
        // 8000x8000 lossy WebP with lossless-compressed ALPH (compression=1):
        // 96M macroblock YUV + borders + 256M temp RGBA + 64M alpha plane + VP8L overhead > 672M > 512 MiB.
        for alph_first in [true, false] {
            let webp = build_lossy_webp(8_000, 8_000, Some(0x01), alph_first);
            let scratch = inspect_webp_decode_scratch(
                Path::new("lossy-alpha-8000.webp"),
                &mut io::Cursor::new(&webp),
                webp.len() as u64,
            )
            .unwrap();
            assert!(scratch > 416_000_000, "scratch={scratch}");
            let err = validate_decode_budget(
                Path::new("lossy-alpha-8000.webp"),
                8_000,
                8_000,
                256_000_000,
                Orientation::NoTransforms,
                0,
                scratch,
            )
            .unwrap_err();
            assert!(
                format!("{err:#}").contains("exceeds memory limit"),
                "{err:#}"
            );
        }

        // Uncompressed ALPH (compression=0) only holds the 1x alpha plane (~160M scratch + 256M <= 512 MiB).
        let raw_alph = build_lossy_webp(8_000, 8_000, Some(0x00), true);
        let raw_scratch = inspect_webp_decode_scratch(
            Path::new("lossy-raw-alpha-8000.webp"),
            &mut io::Cursor::new(&raw_alph),
            raw_alph.len() as u64,
        )
        .unwrap();
        assert!((160_000_000..161_000_000).contains(&raw_scratch));
        validate_decode_budget(
            Path::new("lossy-raw-alpha-8000.webp"),
            8_000,
            8_000,
            256_000_000,
            Orientation::NoTransforms,
            0,
            raw_scratch,
        )
        .unwrap();

        // Opaque 8000x8000 lossy WebP (no ALPH) stays at ~96M scratch + 192M output <= 512 MiB.
        let opaque = build_lossy_webp(8_000, 8_000, None, true);
        let opaque_scratch = inspect_webp_decode_scratch(
            Path::new("lossy-8000.webp"),
            &mut io::Cursor::new(&opaque),
            opaque.len() as u64,
        )
        .unwrap();
        assert!((96_000_000..97_000_000).contains(&opaque_scratch));
        validate_decode_budget(
            Path::new("lossy-8000.webp"),
            8_000,
            8_000,
            192_000_000,
            Orientation::NoTransforms,
            0,
            opaque_scratch,
        )
        .unwrap();

        // Small 360x360 lossy WebP with compressed ALPH passes easily.
        let small = build_lossy_webp(360, 360, Some(0x05), true);
        let small_scratch = inspect_webp_decode_scratch(
            Path::new("lossy-alpha-360.webp"),
            &mut io::Cursor::new(&small),
            small.len() as u64,
        )
        .unwrap();
        validate_decode_budget(
            Path::new("lossy-alpha-360.webp"),
            360,
            360,
            360 * 360 * 4,
            Orientation::NoTransforms,
            0,
            small_scratch,
        )
        .unwrap();
    }

    struct TestBitWriter {
        bytes: Vec<u8>,
        acc: u64,
        nbits: u8,
    }

    impl TestBitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                acc: 0,
                nbits: 0,
            }
        }

        fn push(&mut self, value: u32, count: u8) {
            self.acc |= u64::from(value) << self.nbits;
            self.nbits += count;
            while self.nbits >= 8 {
                self.bytes.push((self.acc & 0xff) as u8);
                self.acc >>= 8;
                self.nbits -= 8;
            }
        }

        fn push_single_tree(&mut self, sym: u16) {
            self.push(1, 1); // simple
            self.push(0, 1); // 1 symbol
            if sym <= 1 {
                self.push(0, 1);
                self.push(u32::from(sym), 1);
            } else {
                self.push(1, 1);
                self.push(u32::from(sym), 8);
            }
        }

        /// Writes a normal Huffman tree assigning length 8 to symbols `0..256` (256-entry primary table).
        fn push_flat_8bit_tree(&mut self) {
            self.push(0, 1); // normal
            // num_code_lengths = 4 + 15 = 19, giving code length 1 to symbol 8 and symbol 16.
            self.push(15, 4);
            for &sym in &VP8L_CODE_LENGTH_ORDER {
                let len = u32::from(sym == 8 || sym == 16);
                self.push(len, 3);
            }
            self.push(1, 1); // use_max_symbol = 1 (stop after 44 tokens = 256 symbols)
            self.push(2, 3); // length_nbits = 2 + 2*2 = 6
            self.push(42, 6); // max_minus_two = 42 -> max_symbol = 44 tokens
            // Symbol 8 has code 0 (1 bit), symbol 16 (repeat prev 3..=6) has code 1 (1 bit).
            // Emit 1 explicit 8, then 42 * 6 = 252 repeats, then 3 repeats = 256 symbols total.
            self.push(0, 1); // sym 8 -> len[0] = 8
            for _ in 0..42 {
                self.push(1, 1); // sym 16
                self.push(3, 2); // repeat 6
            }
            self.push(1, 1); // sym 16
            self.push(0, 2); // repeat 3 -> 1 + 252 + 3 = 256
        }

        fn push_constant_subimage(&mut self, red: u8, green: u8) {
            self.push(0, 1); // no color cache
            self.push_single_tree(u16::from(green));
            self.push_single_tree(u16::from(red));
            self.push_single_tree(0);
            self.push_single_tree(0);
            self.push_single_tree(0);
        }

        fn finish(mut self) -> Vec<u8> {
            if self.nbits > 0 {
                self.bytes.push((self.acc & 0xff) as u8);
            }
            self.bytes
        }
    }

    #[test]
    fn inspect_webp_decode_scratch_accounts_for_macroblock_yuv_and_vp8l_transforms() {
        // Near-boundary macroblock padding checks with a zero-transform ALPH stream:
        // 3201x15973 (unaligned), 7168x7133, and 7008x7296 exceed 512 MiB while 7200x7100 passes.
        for (w, h, should_pass) in [
            (3_201_u32, 15_973_u32, false),
            (7_168_u32, 7_133_u32, false),
            (7_200_u32, 7_100_u32, true),
            (7_008_u32, 7_296_u32, false),
        ] {
            let webp = build_lossy_webp_with_alph_bytes(w, h, &[0x01, 0x00, 0x00]);
            let scratch = inspect_webp_decode_scratch(
                Path::new("boundary.webp"),
                &mut io::Cursor::new(&webp),
                webp.len() as u64,
            )
            .unwrap();
            let res = validate_decode_budget(
                Path::new("boundary.webp"),
                w,
                h,
                u64::from(w) * u64::from(h) * 4,
                Orientation::NoTransforms,
                0,
                scratch,
            );
            assert_eq!(res.is_ok(), should_pass, "{w}x{h}: {res:?}");
        }

        // Complete Predictor(64x64) transform adds exactly its own table (110*114*4) without false unseen transforms.
        let mut solid_bw = TestBitWriter::new();
        solid_bw.push(0, 1); // no transforms
        solid_bw.push(0, 1); // no color cache
        solid_bw.push(0, 1); // no meta-huffman
        solid_bw.push_constant_subimage(0, 0);
        let mut solid_alph = vec![0x01];
        solid_alph.extend_from_slice(&solid_bw.finish());

        let mut pred_bw = TestBitWriter::new();
        pred_bw.push(1, 1); // has_transform
        pred_bw.push(0, 2); // Predictor
        pred_bw.push(4, 3); // size_bits = 6 (64x64)
        pred_bw.push_constant_subimage(0, 0);
        pred_bw.push(0, 1); // end of transforms
        pred_bw.push(0, 1); // no color cache
        pred_bw.push(0, 1); // no meta-huffman
        pred_bw.push_constant_subimage(0, 0);
        let mut pred_alph = vec![0x01];
        pred_alph.extend_from_slice(&pred_bw.finish());

        let solid = build_lossy_webp_with_alph_bytes(7_008, 7_296, &solid_alph);
        let radial = build_lossy_webp_with_alph_bytes(7_008, 7_296, &pred_alph);
        let solid_s = inspect_webp_decode_scratch(
            Path::new("solid.webp"),
            &mut io::Cursor::new(&solid),
            solid.len() as u64,
        )
        .unwrap();
        let radial_s = inspect_webp_decode_scratch(
            Path::new("radial.webp"),
            &mut io::Cursor::new(&radial),
            radial.len() as u64,
        )
        .unwrap();
        assert_eq!(radial_s - solid_s, 110 * 114 * 4);
    }

    #[test]
    fn inspect_webp_decode_scratch_bounds_chained_vp8l_transforms_and_meta_huffman() {
        // 1. Chained Predictor(128) + Color(4) at 7200x7100 exceeds 512 MiB, while Predictor(128)
        //    alone and ColorIndexing(1) alone stay within 512 MiB (no false unseen-transform penalty).
        let build_alph = |transforms: &[(u32, u32)]| -> Vec<u8> {
            let mut bw = TestBitWriter::new();
            for &(kind, param) in transforms {
                bw.push(1, 1);
                bw.push(kind, 2);
                match kind {
                    0 | 1 => {
                        bw.push(param, 3); // size_bits - 2
                        bw.push_constant_subimage(0, 0);
                    }
                    3 => {
                        bw.push(param, 8); // color_table_size - 1
                        bw.push_constant_subimage(0, 0);
                    }
                    _ => {}
                }
            }
            bw.push(0, 1); // end of transforms
            bw.push(0, 1); // no color cache
            bw.push(0, 1); // no meta-huffman
            for _ in 0..5 {
                bw.push_single_tree(0);
            }
            let mut out = vec![0x01];
            out.extend_from_slice(&bw.finish());
            out
        };

        let pred_only = build_lossy_webp_with_alph_bytes(7_200, 7_100, &build_alph(&[(0, 5)]));
        let pred_color32 =
            build_lossy_webp_with_alph_bytes(7_200, 7_100, &build_alph(&[(0, 5), (1, 3)]));
        let pred_color4 =
            build_lossy_webp_with_alph_bytes(7_200, 7_100, &build_alph(&[(0, 5), (1, 0)]));
        let ci_only = build_lossy_webp_with_alph_bytes(7_200, 7_100, &build_alph(&[(3, 0)]));

        for (name, data, expect_ok) in [
            ("predictor-128.webp", &pred_only, true),
            ("predictor-128-color-32.webp", &pred_color32, false),
            ("predictor-128-color-4.webp", &pred_color4, false),
            ("constant-7200x7100.webp", &ci_only, true),
        ] {
            let scratch = inspect_webp_decode_scratch(
                Path::new(name),
                &mut io::Cursor::new(data),
                data.len() as u64,
            )
            .unwrap();
            let res = validate_decode_budget(
                Path::new(name),
                7_200,
                7_100,
                7_200 * 7_100 * 4,
                Orientation::NoTransforms,
                0,
                scratch,
            );
            assert_eq!(
                res.is_ok(),
                expect_ok,
                "{name}: scratch={scratch} res={res:?}"
            );
        }
    }

    #[test]
    fn inspect_webp_decode_scratch_bounds_vp8l_meta_huffman_groups_and_tables() {
        // 1. Still 8000x8000 RGB VP8L with 1 Huffman group fits (~449.5 MB), while 65,536 groups
        //    with three 256-entry primary tables exceed 512 MiB (~567.5 MB) and are rejected.
        let build_still_vp8l = |w: u32, h: u32, groups: u32| -> Vec<u8> {
            let mut bw = TestBitWriter::new();
            bw.push(0, 1); // no transforms
            bw.push(0, 1); // no color cache
            bw.push(1, 1); // use_meta = 1
            bw.push(2, 3); // hbits = 4 (16x16 blocks)
            let max_code = (groups - 1) as u16;
            bw.push_constant_subimage((max_code >> 8) as u8, (max_code & 0xff) as u8);
            for _ in 0..groups {
                bw.push_flat_8bit_tree(); // GREEN (512 B)
                bw.push_flat_8bit_tree(); // RED (512 B)
                bw.push_flat_8bit_tree(); // BLUE (512 B)
                bw.push_single_tree(255); // ALPHA (0 B)
                bw.push_single_tree(0); // DIST (0 B)
            }
            let dims = (w - 1) | ((h - 1) << 14); // RGB (alpha_used = 0)
            let mut payload = vec![0x2f];
            payload.extend_from_slice(&dims.to_le_bytes());
            payload.extend_from_slice(&bw.finish());
            let mut chunks = Vec::new();
            push_riff_chunk(&mut chunks, *b"VP8L", &payload);
            wrap_webp(&chunks)
        };

        let one_group = build_still_vp8l(8_000, 8_000, 1);
        let one_scratch = inspect_webp_decode_scratch(
            Path::new("chart-8000-1.webp"),
            &mut io::Cursor::new(&one_group),
            one_group.len() as u64,
        )
        .unwrap();
        validate_decode_budget(
            Path::new("chart-8000-1.webp"),
            8_000,
            8_000,
            8_000 * 8_000 * 3,
            Orientation::NoTransforms,
            0,
            one_scratch,
        )
        .unwrap();

        let many_groups = build_still_vp8l(8_000, 8_000, 65_536);
        let many_scratch = inspect_webp_decode_scratch(
            Path::new("chart-8000-65536.webp"),
            &mut io::Cursor::new(&many_groups),
            many_groups.len() as u64,
        )
        .unwrap();
        let many_total = 8_000_u64 * 8_000 * 3 + many_scratch;
        assert!(many_total > 567_000_000, "many_total={many_total}");
        assert!(
            validate_decode_budget(
                Path::new("chart-8000-65536.webp"),
                8_000,
                8_000,
                8_000 * 8_000 * 3,
                Orientation::NoTransforms,
                0,
                many_scratch,
            )
            .is_err()
        );
    }

    #[test]
    fn inspect_webp_decode_scratch_bounds_alph_meta_huffman_and_secondary_tables() {
        // 3. Compressed ALPH with chained Predictor + Color + 4,096 Huffman groups beats the
        //    1x green-plane floor by > 6 MiB and tracks group + lookup-table growth accurately.
        let build_alph_groups = |groups: u32| -> Vec<u8> {
            let mut bw = TestBitWriter::new();
            bw.push(1, 1);
            bw.push(0, 2); // Predictor
            bw.push(2, 3); // size_bits = 4
            bw.push_constant_subimage(0, 0);
            bw.push(1, 1);
            bw.push(1, 2); // Color
            bw.push(2, 3); // size_bits = 4
            bw.push_constant_subimage(0, 0);
            bw.push(0, 1); // end of transforms
            bw.push(0, 1); // no color cache
            bw.push(1, 1); // use_meta = 1
            bw.push(2, 3); // hbits = 4
            let max_code = (groups - 1) as u16;
            bw.push_constant_subimage((max_code >> 8) as u8, (max_code & 0xff) as u8);
            for _ in 0..groups {
                bw.push_flat_8bit_tree();
                bw.push_flat_8bit_tree();
                bw.push_flat_8bit_tree();
                bw.push_single_tree(255);
                bw.push_single_tree(0);
            }
            let mut alph = vec![0x01];
            alph.extend_from_slice(&bw.finish());
            build_lossy_webp_with_alph_bytes(1_024, 1_024, &alph)
        };
        let alph_1 = build_alph_groups(1);
        let alph_4096 = build_alph_groups(4_096);
        let s1 = inspect_webp_decode_scratch(
            Path::new("alpha-chain-1.webp"),
            &mut io::Cursor::new(&alph_1),
            alph_1.len() as u64,
        )
        .unwrap();
        let s4096 = inspect_webp_decode_scratch(
            Path::new("alpha-chain-4096.webp"),
            &mut io::Cursor::new(&alph_4096),
            alph_4096.len() as u64,
        )
        .unwrap();
        assert!(s4096 > s1 + 6_000_000, "s1={s1} s4096={s4096}");

        // 4. Secondary lookup tables (code lengths > 10 up to 15) are counted identically to
        //    `image-webp`'s `HuffmanTree::build_implicit`.
        let mut long_lengths = vec![0_u16; 256];
        for (idx, slot) in long_lengths.iter_mut().take(15).enumerate() {
            *slot = (idx + 1) as u16;
        }
        long_lengths[15] = 15; // 1/2 + 1/4 + ... + 1/32768 + 1/32768 = 1.0
        let built = Vp8lHuffmanTree::build_implicit(&long_lengths).unwrap();
        let (measured, temp_build) = vp8l_huffman_tree_heap_bytes(&long_lengths).unwrap();
        assert_eq!(measured, built.heap_bytes());
        assert_eq!(temp_build, (long_lengths.len() * 4) as u64);
        assert!(measured > (1 << VP8L_MAX_TABLE_BITS) * 2);
    }

    #[test]
    fn inspect_webp_decode_scratch_accounts_for_huffman_build_scratch_with_11bit_color_cache() {
        // An 11-bit color cache expands the green alphabet to 280 + 2048 = 2328 symbols, so
        // `build_implicit` holds `code_lengths` (4,656 B) + `sorted_symbols` (4,656 B) = 9,312 B
        // temporarily alongside the newly built lookup tables and the 8 KiB `BufReader`.
        let build_cc_vp8l = |cc_bits: u8, groups: u32| -> Vec<u8> {
            let mut bw = TestBitWriter::new();
            bw.push(0, 1); // no transforms
            if cc_bits > 0 {
                bw.push(1, 1);
                bw.push(u32::from(cc_bits), 4);
            } else {
                bw.push(0, 1);
            }
            bw.push(1, 1); // use_meta = 1
            bw.push(2, 3); // hbits = 4 (16x16 blocks -> 256 blocks for 256x256)
            let max_code = (groups - 1) as u16;
            bw.push_constant_subimage((max_code >> 8) as u8, (max_code & 0xff) as u8);
            for _ in 0..groups {
                bw.push_flat_8bit_tree(); // GREEN (implicit, alpha = 280 + 2^cc_bits)
                bw.push_single_tree(0);
                bw.push_single_tree(0);
                bw.push_single_tree(255);
                bw.push_single_tree(0);
            }
            let dims = (256_u32 - 1) | ((256_u32 - 1) << 14); // RGB (alpha_used = 0)
            let mut payload = vec![0x2f];
            payload.extend_from_slice(&dims.to_le_bytes());
            payload.extend_from_slice(&bw.finish());
            let mut chunks = Vec::new();
            push_riff_chunk(&mut chunks, *b"VP8L", &payload);
            wrap_webp(&chunks)
        };

        let no_cc = build_cc_vp8l(0, 4);
        let cc11 = build_cc_vp8l(11, 4);
        let s_no_cc = inspect_webp_decode_scratch(
            Path::new("green-0-0004.webp"),
            &mut io::Cursor::new(&no_cc),
            no_cc.len() as u64,
        )
        .unwrap();
        let s_cc11 = inspect_webp_decode_scratch(
            Path::new("green-11-0004.webp"),
            &mut io::Cursor::new(&cc11),
            cc11.len() as u64,
        )
        .unwrap();
        // Color cache (8,192 B) plus the extra 2,048-symbol `code_lengths + sorted_symbols`
        // construction vectors (8,192 B) must both be reflected in the peak.
        assert!(
            s_cc11 >= s_no_cc + 16_384,
            "s_no_cc={s_no_cc} s_cc11={s_cc11}"
        );

        // Predictor-only 7200x7100 control (no color cache) must stay within 512 MiB.
        let mut pred_bw = TestBitWriter::new();
        pred_bw.push(1, 1);
        pred_bw.push(0, 2); // Predictor
        pred_bw.push(5, 3); // size_bits = 7 (128x128 blocks)
        pred_bw.push_constant_subimage(0, 0);
        pred_bw.push(0, 1); // end of transforms
        pred_bw.push(0, 1); // no color cache
        pred_bw.push(0, 1); // 1 Huffman group
        pred_bw.push_flat_8bit_tree();
        for sym in [0_u16, 0, 255, 0] {
            pred_bw.push_single_tree(sym);
        }
        let dims_pred = (7_200_u32 - 1) | ((7_100_u32 - 1) << 14);
        let mut pred_payload = vec![0x2f];
        pred_payload.extend_from_slice(&dims_pred.to_le_bytes());
        pred_payload.extend_from_slice(&pred_bw.finish());
        let mut pred_chunks = Vec::new();
        push_riff_chunk(&mut pred_chunks, *b"VP8L", &pred_payload);
        let pred_webp = wrap_webp(&pred_chunks);
        let s_pred = inspect_webp_decode_scratch(
            Path::new("predictor-128.webp"),
            &mut io::Cursor::new(&pred_webp),
            pred_webp.len() as u64,
        )
        .unwrap();
        validate_decode_budget(
            Path::new("predictor-128.webp"),
            7_200,
            7_100,
            7_200 * 7_100 * 3,
            Orientation::NoTransforms,
            0,
            s_pred,
        )
        .unwrap();
    }

    #[test]
    fn inspect_webp_decode_scratch_uses_stage_maximum_for_animated_first_frame() {
        let build_animated = |w: u32, h: u32, has_alpha: bool, sub_chunks: &[([u8; 4], &[u8])]| {
            let mut vp8x = [0_u8; 10];
            vp8x[0] = 0x02 | if has_alpha { 0x10 } else { 0x00 };
            let wm1 = (w - 1).to_le_bytes();
            let hm1 = (h - 1).to_le_bytes();
            vp8x[4..7].copy_from_slice(&wm1[..3]);
            vp8x[7..10].copy_from_slice(&hm1[..3]);
            let mut anmf = vec![0_u8; 16];
            anmf[6..9].copy_from_slice(&wm1[..3]);
            anmf[9..12].copy_from_slice(&hm1[..3]);
            for &(fourcc, payload) in sub_chunks {
                push_riff_chunk(&mut anmf, fourcc, payload);
            }
            let mut chunks = Vec::new();
            push_riff_chunk(&mut chunks, *b"VP8X", &vp8x);
            push_riff_chunk(&mut chunks, *b"ANMF", &anmf);
            wrap_webp(&chunks)
        };
        let mut bw = TestBitWriter::new();
        bw.push(0, 1);
        bw.push(0, 1);
        bw.push(0, 1);
        for sym in [0_u16, 0, 0, 255, 0] {
            bw.push_single_tree(sym);
        }
        let simple_bits = bw.finish();
        let mut compressed_alph = vec![0x01];
        compressed_alph.extend_from_slice(&simple_bits);
        let dummy_vp8 = [0_u8; 16];
        let dims = (7_552_u32 - 1) | ((5_924_u32 - 1) << 14) | (1 << 28);
        let mut vp8l_7552 = vec![0x2f];
        vp8l_7552.extend_from_slice(&dims.to_le_bytes());
        vp8l_7552.extend_from_slice(&simple_bits);

        let cases = [
            (
                "bars-5600.webp",
                5_600_u32,
                5_600_u32,
                5_600_u64 * 5_600 * 4,
                build_animated(
                    5_600,
                    5_600,
                    true,
                    &[(*b"ALPH", &compressed_alph), (*b"VP8 ", &dummy_vp8)],
                ),
                true,
            ),
            (
                "solid-vp8-opaque-7000.webp",
                7_000,
                7_000,
                7_000 * 7_000 * 3,
                build_animated(7_000, 7_000, false, &[(*b"VP8 ", &dummy_vp8)]),
                true,
            ),
            (
                "solid-vp8l-alpha-7552.webp",
                7_552,
                5_924,
                7_552 * 5_924 * 4,
                build_animated(7_552, 5_924, true, &[(*b"VP8L", &vp8l_7552)]),
                true,
            ),
            (
                "anim-8000.webp",
                8_000,
                8_000,
                8_000 * 8_000 * 4,
                build_animated(8_000, 8_000, true, &[(*b"VP8 ", &dummy_vp8)]),
                false,
            ),
        ];
        for (name, w, h, total_bytes, data, expect_ok) in cases {
            let scratch = inspect_webp_decode_scratch(
                Path::new(name),
                &mut io::Cursor::new(&data),
                data.len() as u64,
            )
            .unwrap();
            let res = validate_decode_budget(
                Path::new(name),
                w,
                h,
                total_bytes,
                Orientation::NoTransforms,
                0,
                scratch,
            );
            assert_eq!(
                res.is_ok(),
                expect_ok,
                "{name}: scratch={scratch} res={res:?}"
            );
        }
    }

    #[test]
    fn png_metadata_budget_does_not_charge_obsolete_exif_clone() {
        fn png_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
            let mut out = Vec::with_capacity(12 + data.len());
            out.extend_from_slice(&(u32::try_from(data.len()).unwrap()).to_be_bytes());
            out.extend_from_slice(&kind);
            out.extend_from_slice(data);
            // CRC32 over kind + data
            let mut crc = 0xffff_ffff_u32;
            for &b in kind.iter().chain(data.iter()) {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = (crc >> 1) ^ (0xedb8_8320 & (0_u32.wrapping_sub(crc & 1)));
                }
            }
            out.extend_from_slice(&(!crc).to_be_bytes());
            out
        }

        // Encode a small 40x32 RGB8 PNG, then inject a 13 MiB eXIf (Rotate90) + 12 MiB tEXt chunk.
        let mut base = Vec::new();
        let src = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            40,
            32,
            image::Rgb([10, 20, 30]),
        ));
        src.write_to(&mut io::Cursor::new(&mut base), ImageFormat::Png)
            .unwrap();
        let idat_pos = base.windows(4).position(|w| w == b"IDAT").unwrap() - 4;

        let exif_len = 13 * 1024 * 1024;
        let mut exif = Vec::with_capacity(exif_len);
        exif.extend_from_slice(b"II");
        exif.extend_from_slice(&42_u16.to_le_bytes());
        exif.extend_from_slice(&8_u32.to_le_bytes());
        exif.extend_from_slice(&2_u16.to_le_bytes());
        // Tag 274 (Orientation) = 6 (Rotate90)
        exif.extend_from_slice(&274_u16.to_le_bytes());
        exif.extend_from_slice(&3_u16.to_le_bytes());
        exif.extend_from_slice(&1_u32.to_le_bytes());
        exif.extend_from_slice(&6_u32.to_le_bytes());
        // Tag 34665 (ExifIFDPointer) -> offset 38
        exif.extend_from_slice(&34665_u16.to_le_bytes());
        exif.extend_from_slice(&4_u16.to_le_bytes());
        exif.extend_from_slice(&1_u32.to_le_bytes());
        exif.extend_from_slice(&38_u32.to_le_bytes());
        exif.extend_from_slice(&0_u32.to_le_bytes());
        exif.extend_from_slice(&1_u16.to_le_bytes());
        exif.extend_from_slice(&37500_u16.to_le_bytes());
        exif.extend_from_slice(&7_u16.to_le_bytes());
        exif.extend_from_slice(&(u32::try_from(exif_len - 56).unwrap()).to_le_bytes());
        exif.extend_from_slice(&56_u32.to_le_bytes());
        exif.extend_from_slice(&0_u32.to_le_bytes());
        assert_eq!(exif.len(), 56);
        exif.resize(exif_len, b'A');

        let text_len = 12 * 1024 * 1024;
        let mut text = b"Description\0".to_vec();
        text.resize(text_len, b'x');

        let mut png_bytes = Vec::with_capacity(base.len() + exif_len + text_len + 64);
        png_bytes.extend_from_slice(&base[..idat_pos]);
        png_bytes.extend_from_slice(&png_chunk(*b"eXIf", &exif));
        png_bytes.extend_from_slice(&png_chunk(*b"tEXt", &text));
        png_bytes.extend_from_slice(&base[idat_pos..]);

        let dir = std::env::temp_dir().join(format!(
            "waraqa-exif-peak-{}-{:x}",
            std::process::id(),
            png_bytes.len()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("exif-text.png");
        fs::write(&path, &png_bytes).unwrap();
        let img = open_image_oriented(&path).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!((img.width(), img.height()), (32, 40));
    }

    #[test]
    fn open_image_grayscale_matches_full_decode_across_all_png_color_types() {
        let dir = std::env::temp_dir().join(format!(
            "waraqa-png-rows-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let cases: Vec<(&str, DynamicImage)> = vec![
            (
                "l8.png",
                DynamicImage::ImageLuma8(image::GrayImage::from_fn(17, 9, |x, y| {
                    image::Luma([((x * 13 + y * 29) & 0xff) as u8])
                })),
            ),
            (
                "l16.png",
                DynamicImage::ImageLuma16(image::ImageBuffer::from_fn(17, 9, |x, y| {
                    image::Luma([((x * 3_571 + y * 7_919) & 0xffff) as u16])
                })),
            ),
            (
                "la8.png",
                DynamicImage::ImageLumaA8(image::GrayAlphaImage::from_fn(17, 9, |x, y| {
                    image::LumaA([
                        ((x * 17 + y * 31) & 0xff) as u8,
                        ((x * 41 + y * 11) & 0xff) as u8,
                    ])
                })),
            ),
            (
                "la16.png",
                DynamicImage::ImageLumaA16(image::ImageBuffer::from_fn(17, 9, |x, y| {
                    image::LumaA([
                        ((x * 2_053 + y * 4_099) & 0xffff) as u16,
                        ((x * 6_133 + y * 1_021) & 0xffff) as u16,
                    ])
                })),
            ),
            (
                "rgb8.png",
                DynamicImage::ImageRgb8(image::RgbImage::from_fn(17, 9, |x, y| {
                    image::Rgb([
                        ((x * 13 + y * 7) & 0xff) as u8,
                        ((x * 23 + y * 19) & 0xff) as u8,
                        ((x * 37 + y * 43) & 0xff) as u8,
                    ])
                })),
            ),
            (
                "rgb16.png",
                DynamicImage::ImageRgb16(image::ImageBuffer::from_fn(17, 9, |x, y| {
                    image::Rgb([
                        ((x * 3_001 + y * 1_237) & 0xffff) as u16,
                        ((x * 4_567 + y * 2_341) & 0xffff) as u16,
                        ((x * 5_689 + y * 3_457) & 0xffff) as u16,
                    ])
                })),
            ),
            (
                "rgba8.png",
                DynamicImage::ImageRgba8(image::RgbaImage::from_fn(17, 9, |x, y| {
                    image::Rgba([
                        ((x * 13 + y * 7) & 0xff) as u8,
                        ((x * 23 + y * 19) & 0xff) as u8,
                        ((x * 37 + y * 43) & 0xff) as u8,
                        ((x * 53 + y * 29) & 0xff) as u8,
                    ])
                })),
            ),
            (
                "rgba16.png",
                DynamicImage::ImageRgba16(image::ImageBuffer::from_fn(17, 9, |x, y| {
                    image::Rgba([
                        ((x * 3_001 + y * 1_237) & 0xffff) as u16,
                        ((x * 4_567 + y * 2_341) & 0xffff) as u16,
                        ((x * 5_689 + y * 3_457) & 0xffff) as u16,
                        ((x * 7_001 + y * 5_003) & 0xffff) as u16,
                    ])
                })),
            ),
        ];

        for (name, img) in cases {
            let path = dir.join(name);
            img.save_with_format(&path, ImageFormat::Png).unwrap();
            let streamed = open_image_grayscale(&path).unwrap();
            let expected = waraqa::into_grayscale(open_image_oriented(&path).unwrap());
            assert_eq!(streamed.dimensions(), expected.dimensions(), "{name}");
            assert_eq!(streamed.as_raw(), expected.as_raw(), "{name}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_image_grayscale_handles_indexed_subbyte_exif_and_truncated_png() {
        let dir = std::env::temp_dir().join(format!(
            "waraqa-png-edges-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        // Indexed PNG with PLTE + tRNS.
        let mut palette = Vec::with_capacity(256 * 3);
        for i in 0..=255u8 {
            palette.extend_from_slice(&[i, 255 - i, i / 2]);
        }
        let trns: Vec<u8> = (0..=255u8).collect();
        let indexed_path = dir.join("indexed-trns.png");
        fs::write(
            &indexed_path,
            build_indexed_png(19, 11, &palette, Some(&trns), 73),
        )
        .unwrap();
        let streamed_idx = open_image_grayscale(&indexed_path).unwrap();
        let expected_idx = waraqa::into_grayscale(open_image_oriented(&indexed_path).unwrap());
        assert_eq!(streamed_idx.dimensions(), expected_idx.dimensions());
        assert_eq!(streamed_idx.as_raw(), expected_idx.as_raw());

        // 1-bit grayscale PNG expanded via `Transformations::EXPAND`.
        let subbyte_path = dir.join("l1.png");
        {
            let mut buf = Vec::new();
            let mut enc = png::Encoder::new(&mut buf, 13, 7);
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::One);
            let mut writer = enc.write_header().unwrap();
            let rows: Vec<u8> = (0..7u8)
                .flat_map(|y| [0b1010_0101 ^ y, 0b1101_0000])
                .collect();
            writer.write_image_data(&rows).unwrap();
            drop(writer);
            fs::write(&subbyte_path, &buf).unwrap();
        }
        let streamed_l1 = open_image_grayscale(&subbyte_path).unwrap();
        let expected_l1 = waraqa::into_grayscale(open_image_oriented(&subbyte_path).unwrap());
        assert_eq!(streamed_l1.dimensions(), expected_l1.dimensions());
        assert_eq!(streamed_l1.as_raw(), expected_l1.as_raw());

        // EXIF Rotate90 RGBA16 PNG.
        let base_img = DynamicImage::ImageRgba16(image::ImageBuffer::from_fn(15, 7, |x, y| {
            image::Rgba([
                ((x * 2_000 + y * 500) & 0xffff) as u16,
                ((x * 3_000 + y * 700) & 0xffff) as u16,
                ((x * 4_000 + y * 900) & 0xffff) as u16,
                ((x * 5_000 + y * 1_100) & 0xffff) as u16,
            ])
        }));
        let mut base_png = Vec::new();
        base_img
            .write_to(&mut io::Cursor::new(&mut base_png), ImageFormat::Png)
            .unwrap();
        let idat_pos = base_png.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
        let mut exif = Vec::new();
        exif.extend_from_slice(b"II");
        exif.extend_from_slice(&42_u16.to_le_bytes());
        exif.extend_from_slice(&8_u32.to_le_bytes());
        exif.extend_from_slice(&1_u16.to_le_bytes());
        exif.extend_from_slice(&274_u16.to_le_bytes());
        exif.extend_from_slice(&3_u16.to_le_bytes());
        exif.extend_from_slice(&1_u32.to_le_bytes());
        exif.extend_from_slice(&6_u16.to_le_bytes());
        exif.extend_from_slice(&0_u16.to_le_bytes());
        exif.extend_from_slice(&0_u32.to_le_bytes());
        let mut rotated_png = Vec::new();
        rotated_png.extend_from_slice(&base_png[..idat_pos]);
        write_png_chunk(&mut rotated_png, *b"eXIf", &exif);
        rotated_png.extend_from_slice(&base_png[idat_pos..]);
        let rotated_path = dir.join("rgba16-rot90.png");
        fs::write(&rotated_path, &rotated_png).unwrap();
        let streamed_rot = open_image_grayscale(&rotated_path).unwrap();
        let expected_rot = waraqa::into_grayscale(open_image_oriented(&rotated_path).unwrap());
        assert_eq!(streamed_rot.dimensions(), (7, 15));
        assert_eq!(streamed_rot.as_raw(), expected_rot.as_raw());

        // Truncated PNG fails cleanly instead of returning a partial image.
        let truncated_path = dir.join("truncated.png");
        fs::write(&truncated_path, &base_png[..base_png.len() - 20]).unwrap();
        assert!(open_image_grayscale(&truncated_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_image_grayscale_budgets_exif_rotation_against_grayscale_not_full_color() {
        // 6000x5800 RGBA16 has nominal expanded size 278.4 MB (< 512 MiB), so a full-color
        // Rotate90 copy would be 556.8 MB (> 512 MiB), whereas rotating the streamed grayscale
        // image only takes 69.6 MB total.
        let (w, h) = (6000_u32, 5800_u32);
        let mut raw_png = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut raw_png, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Sixteen);
            enc.set_compression(png::Compression::Fast);
            let mut writer = enc.write_header().unwrap();
            let mut stream = writer.stream_writer().unwrap();
            let row = vec![0xff_u8; (w as usize) * 8];
            for _ in 0..h {
                stream.write_all(&row).unwrap();
            }
            stream.finish().unwrap();
        }
        let idat_pos = raw_png.windows(4).position(|win| win == b"IDAT").unwrap() - 4;
        let mut exif = Vec::new();
        exif.extend_from_slice(b"II");
        exif.extend_from_slice(&42_u16.to_le_bytes());
        exif.extend_from_slice(&8_u32.to_le_bytes());
        exif.extend_from_slice(&1_u16.to_le_bytes());
        exif.extend_from_slice(&274_u16.to_le_bytes());
        exif.extend_from_slice(&3_u16.to_le_bytes());
        exif.extend_from_slice(&1_u32.to_le_bytes());
        exif.extend_from_slice(&6_u16.to_le_bytes());
        exif.extend_from_slice(&0_u16.to_le_bytes());
        exif.extend_from_slice(&0_u32.to_le_bytes());
        let mut png_bytes = Vec::with_capacity(raw_png.len() + exif.len() + 16);
        png_bytes.extend_from_slice(&raw_png[..idat_pos]);
        write_png_chunk(&mut png_bytes, *b"eXIf", &exif);
        png_bytes.extend_from_slice(&raw_png[idat_pos..]);

        let dir = std::env::temp_dir().join(format!(
            "waraqa-png-rot-budget-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rgba16-rot90-large.png");
        fs::write(&path, &png_bytes).unwrap();

        // Full-color oriented decode still rejects 2 * 278.4 MB > 512 MiB.
        assert!(open_image_oriented(&path).is_err());
        // Streamed grayscale decode succeeds and rotates to (5800, 6000).
        let gray = open_image_grayscale(&path).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(gray.dimensions(), (h, w));
        assert_eq!(gray.get_pixel(0, 0).0, [255]);
    }

    #[test]
    fn open_image_grayscale_streams_adam7_and_apng_matching_full_decode() {
        const PASSES: [(usize, usize, usize, usize); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        let (w, h) = (19_u32, 13_u32);
        let mut rgba16_pixels = Vec::with_capacity((w * h * 8) as usize);
        for y in 0..h {
            for x in 0..w {
                for ch in [
                    ((x * 2_903 + y * 1_117) & 0xffff) as u16,
                    ((x * 4_111 + y * 2_221) & 0xffff) as u16,
                    ((x * 5_309 + y * 3_313) & 0xffff) as u16,
                    ((x * 6_701 + y * 4_409) & 0xffff) as u16,
                ] {
                    rgba16_pixels.extend_from_slice(&ch.to_be_bytes());
                }
            }
        }
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[16, 6, 0, 0, 1]);

        let mut adam7_raw = Vec::new();
        for (x0, y0, dx, dy) in PASSES {
            for y in (y0..h as usize).step_by(dy) {
                if x0 >= w as usize {
                    continue;
                }
                adam7_raw.push(0);
                for x in (x0..w as usize).step_by(dx) {
                    let off = (y * w as usize + x) * 8;
                    adam7_raw.extend_from_slice(&rgba16_pixels[off..off + 8]);
                }
            }
        }
        let adam7_idat = zlib_stored(&adam7_raw);
        let dir = std::env::temp_dir().join(format!("waraqa-adam7-apng-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();

        let mut static_interlaced = b"\x89PNG\r\n\x1a\n".to_vec();
        write_png_chunk(&mut static_interlaced, *b"IHDR", &ihdr);
        write_png_chunk(&mut static_interlaced, *b"IDAT", &adam7_idat);
        write_png_chunk(&mut static_interlaced, *b"IEND", &[]);

        let mut apng_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut apng_bytes, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Sixteen);
            enc.set_animated(2, 0).unwrap();
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&rgba16_pixels).unwrap();
            writer
                .write_image_data(&vec![0u8; rgba16_pixels.len()])
                .unwrap();
        }

        let make_fctl = |seq: u32, fw: u32, fh: u32| -> Vec<u8> {
            let mut b = Vec::with_capacity(26);
            b.extend_from_slice(&seq.to_be_bytes());
            b.extend_from_slice(&fw.to_be_bytes());
            b.extend_from_slice(&fh.to_be_bytes());
            b.extend_from_slice(&0_u64.to_be_bytes());
            b.extend_from_slice(&[0, 1, 0, 4, 0, 0]);
            b
        };
        let mut fdat = 2_u32.to_be_bytes().to_vec();
        fdat.extend_from_slice(&zlib_stored(&[0u8; 9]));
        let mut interlaced_apng = b"\x89PNG\r\n\x1a\n".to_vec();
        write_png_chunk(&mut interlaced_apng, *b"IHDR", &ihdr);
        write_png_chunk(&mut interlaced_apng, *b"acTL", &[0, 0, 0, 2, 0, 0, 0, 0]);
        write_png_chunk(&mut interlaced_apng, *b"fcTL", &make_fctl(0, w, h));
        write_png_chunk(&mut interlaced_apng, *b"IDAT", &adam7_idat);
        write_png_chunk(&mut interlaced_apng, *b"fcTL", &make_fctl(1, 1, 1));
        write_png_chunk(&mut interlaced_apng, *b"fdAT", &fdat);
        write_png_chunk(&mut interlaced_apng, *b"IEND", &[]);

        let mut baseline: Option<Vec<u8>> = None;
        for (name, bytes) in [
            ("rgba16-adam7.png", static_interlaced),
            ("rgba16-apng.png", apng_bytes),
            ("rgba16-adam7-apng.png", interlaced_apng),
        ] {
            let path = dir.join(name);
            fs::write(&path, &bytes).unwrap();
            let got = open_image_grayscale(&path).unwrap();
            let exp = waraqa::into_grayscale(open_image_oriented(&path).unwrap());
            assert_eq!(got.dimensions(), exp.dimensions(), "{name}");
            assert_eq!(got.as_raw(), exp.as_raw(), "{name}");
            if let Some(ref base) = baseline {
                assert_eq!(got.as_raw(), base, "{name}");
            } else {
                baseline = Some(got.into_raw());
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
