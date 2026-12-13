//! Synchronous CPU OCR inference for Arabic text lines and full book pages.

use std::borrow::Cow;
use std::ops::ControlFlow;
use std::path::Path;

use image::{DynamicImage, GrayImage};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::bidi::logical_from_visual;
use crate::error::{Error, Result};
use crate::models::{LINES_FILE, Model};
use crate::order::{Box2D, median_sorted, order_lines};
use crate::preprocess::{
    MIN_LINE_WIDTH, line_crop, normalize_contrast_owned, prepare_line_crops_owned, scale_to_height,
    to_gray, to_gray_cow, validate_image_dimensions,
};
use crate::runtime;
use crate::text_lines::LineDetector;

const DEFAULT_LINE_HEIGHT: usize = 64;
const MAX_LINE_HEIGHT: usize = 1_024;
const DEFAULT_WIDTH_STRIDE: usize = 4;
const MAX_WIDTH_STRIDE: usize = 64;
const DEFAULT_MAX_WIDTH: usize = 512 * DEFAULT_WIDTH_STRIDE;
const MAX_READER_WIDTH: usize = 16_384;
/// Maximum padded f32 elements allowed for a single reader line (`padded_width * line_height`).
const MAX_SINGLE_LINE_ELEMENTS: usize = 4 * 1024 * 1024;
/// Maximum lines fed into one ONNX reader batch (bounds CNN/attention activation memory).
const MAX_BATCH_LINES: usize = 16;
/// Maximum padded f32 elements (`batch * padded_width * line_height`) per reader batch (~2 MiB input).
const MAX_BATCH_ELEMENTS: usize = 512 * 1024;
/// Maximum preprocessed lines retained in RAM before flushing through the reader.
const MAX_STAGED_LINES: usize = 64;
/// Maximum preprocessed f32 elements retained in RAM before flushing (~8 MiB).
const MAX_STAGED_ELEMENTS: usize = 4 * MAX_BATCH_ELEMENTS;
const PAD_RIGHT: usize = 16;

/// Configuration options for a [`Waraqa`] CPU session.
#[derive(Clone, Debug)]
pub struct InferenceOptions {
    /// CPU intra-op threads per session (must be `>= 1`; default `1`).
    pub threads: usize,
    /// Load the `DBNet` text-line detector (`lines.onnx`) required for full-page OCR.
    pub load_line_detector: bool,
    /// Detect and correct 90°/270° sideways pages during full-page OCR.
    pub auto_orient: bool,
}

impl Default for InferenceOptions {
    fn default() -> Self {
        Self {
            threads: 1,
            load_line_detector: true,
            auto_orient: true,
        }
    }
}

impl InferenceOptions {
    fn validate(&self) -> Result<()> {
        if self.threads == 0 || i32::try_from(self.threads).is_err() {
            return Err(Error::InvalidInput(
                "threads must be between 1 and 2147483647".into(),
            ));
        }
        Ok(())
    }
}

/// How [`Waraqa::recognize_line`] and [`Waraqa::recognize_lines`] crop input line images.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LineCrop {
    /// Keep the input crop as-is with gentle contrast normalization only.
    None,
    /// Auto-crop margins around the main text line without splitting into multiple lines.
    Single,
    /// Auto-crop margins and split short multi-line snippets into individual lines.
    #[default]
    AutoSplit,
}

/// Output of reading a single text line (or cropped snippet).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Recognition {
    /// Text in logical Unicode reading order.
    pub text: String,
    /// Left-to-right visual string decoded from CTC before `BiDi` reconstruction.
    pub visual: String,
    /// Mean peak CTC probability across decoded characters (`0.0` when empty).
    pub confidence: f32,
}

/// One detected and recognized text line on a page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineResult {
    /// Axis-aligned bounding box in oriented page pixels.
    pub bounds: Box2D,
    /// Logical Arabic/Unicode text.
    pub text: String,
    /// Visual left-to-right string.
    pub visual: String,
    /// Mean peak CTC confidence.
    pub confidence: f32,
}

/// Full-page OCR output in Arabic RTL reading order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageResult {
    /// Oriented page width in pixels.
    pub width: u32,
    /// Oriented page height in pixels.
    pub height: u32,
    /// Counter-clockwise rotation applied by auto-orientation (`0`, `90`, or `270`).
    pub rotation: u16,
    /// Recognized lines ordered in Arabic RTL reading order.
    pub lines: Vec<LineResult>,
}

impl PageResult {
    /// Join all non-empty lines in reading order with newlines.
    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(|l| l.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Progress emitted after each recognized page during multi-page OCR.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PageProgress {
    /// Number of pages completed so far.
    pub completed: usize,
    /// Total number of pages in this batch.
    pub total: usize,
}

/// Reusable, synchronous CPU OCR engine holding the Waraqa reader and optional `DBNet` detector.
pub struct Waraqa {
    reader: Session,
    lines: Option<LineDetector>,
    alphabet: Vec<String>,
    line_height: usize,
    max_width: usize,
    width_stride: usize,
    version: String,
    auto_orient: bool,
}

impl Waraqa {
    /// Load local ONNX files from `model_dir` without downloading, discovering ONNX Runtime
    /// from `ORT_DYLIB_PATH`, beside the executable, or the platform loader.
    pub fn load(model: Model, model_dir: &Path, options: &InferenceOptions) -> Result<Self> {
        options.validate()?;
        let env = runtime::environment(None)?;
        Self::load_inner(model, model_dir, options, &env)
    }

    /// Load local ONNX files from `model_dir` using an explicit ONNX Runtime shared library path.
    pub fn load_with_runtime(
        model: Model,
        model_dir: &Path,
        runtime_path: &Path,
        options: &InferenceOptions,
    ) -> Result<Self> {
        options.validate()?;
        let env = runtime::environment(Some(runtime_path))?;
        Self::load_inner(model, model_dir, options, &env)
    }

    /// Load local ONNX files using an existing process-wide [`ort::environment::Environment`].
    ///
    /// Use this when the host process also loads other `ort` crates (such as `tashkeel`).
    pub fn load_with_environment(
        model: Model,
        model_dir: &Path,
        options: &InferenceOptions,
        environment: &Environment,
    ) -> Result<Self> {
        options.validate()?;
        Self::load_inner(model, model_dir, options, environment)
    }

    fn load_inner(
        model: Model,
        model_dir: &Path,
        options: &InferenceOptions,
        environment: &Environment,
    ) -> Result<Self> {
        let reader_path = model_dir.join(model.reader_filename());
        if !reader_path.is_file() {
            return Err(Error::Model(format!(
                "missing reader model file {}",
                reader_path.display()
            )));
        }
        let reader = runtime::build_session(environment, &reader_path, options.threads)?;

        let meta = reader
            .metadata()
            .map_err(|e| Error::Inference(format!("reading model metadata: {e}")))?;
        let alphabet_json = meta
            .custom("alphabet")
            .ok_or_else(|| Error::Model("reader model metadata lacks 'alphabet'".into()))?;
        let alphabet: Vec<String> = serde_json::from_str(&alphabet_json)
            .map_err(|e| Error::Model(format!("invalid 'alphabet' metadata: {e}")))?;
        if alphabet.is_empty() {
            return Err(Error::Model("reader model alphabet is empty".into()));
        }
        let version = meta
            .custom("version")
            .unwrap_or_else(|| model.as_str().to_owned());
        let (line_height, max_width, width_stride) = parse_reader_dimensions(
            meta.custom("line_height"),
            meta.custom("max_width"),
            meta.custom("width_stride"),
        )?;
        drop(meta);

        let lines = if options.load_line_detector {
            Some(LineDetector::load(
                environment,
                &model_dir.join(LINES_FILE.name),
                options.threads,
            )?)
        } else {
            None
        };

        Ok(Self {
            reader,
            lines,
            alphabet,
            line_height,
            max_width,
            width_stride,
            version,
            auto_orient: options.auto_orient,
        })
    }

    /// Model version tag embedded in the loaded ONNX reader checkpoint (e.g. `"v1"`).
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Trained input line height in pixels (typically `64`).
    pub const fn line_height(&self) -> usize {
        self.line_height
    }

    /// Read a single text-line image (or short multi-line snippet).
    pub fn recognize_line(&mut self, image: &DynamicImage, crop: LineCrop) -> Result<Recognition> {
        let mut results = self.recognize_lines(std::slice::from_ref(image), crop)?;
        Ok(results.pop().unwrap_or_default())
    }

    /// Read a batch of text-line images with width-sorted dynamic batching.
    pub fn recognize_lines(
        &mut self,
        images: &[DynamicImage],
        crop: LineCrop,
    ) -> Result<Vec<Recognition>> {
        let mut accumulators = vec![LineAccumulator::default(); images.len()];
        let mut staging = LineChunkStaging::default();

        for (image_idx, image) in images.iter().enumerate() {
            validate_image_dimensions(image.width(), image.height())?;
            if image.width() == 0 || image.height() == 0 {
                continue;
            }
            let gray = to_gray(image);
            match crop {
                LineCrop::None => self.stage_line_crop(
                    image_idx,
                    &normalize_contrast_owned(gray),
                    &mut staging,
                    &mut accumulators,
                )?,
                LineCrop::Single => {
                    for c in prepare_line_crops_owned(gray, false).finish_single() {
                        self.stage_line_crop(image_idx, &c, &mut staging, &mut accumulators)?;
                    }
                }
                LineCrop::AutoSplit => {
                    let prepared = prepare_line_crops_owned(gray, self.lines.is_some());
                    let detected = match (self.lines.as_mut(), prepared.detection_image()) {
                        (Some(detector), Some(img)) => Some(detector.detect(img)?),
                        _ => None,
                    };
                    prepared.for_each_split_crop(detected.as_deref(), |c| {
                        self.stage_line_crop(image_idx, &c, &mut staging, &mut accumulators)
                    })?;
                }
            }
        }

        if !staging.inputs.is_empty() {
            self.flush_line_chunk(&mut staging, &mut accumulators)?;
        }
        Ok(accumulators
            .into_iter()
            .map(LineAccumulator::finish)
            .collect())
    }

    fn stage_line_crop(
        &mut self,
        image_idx: usize,
        crop_img: &GrayImage,
        staging: &mut LineChunkStaging,
        accumulators: &mut [LineAccumulator],
    ) -> Result<()> {
        let scaled = scale_to_height(crop_img, self.line_height, self.max_width);
        staging.elements = staging.elements.saturating_add(scaled.1.len());
        staging.inputs.push(scaled);
        staging.owners.push(image_idx);
        if staging.inputs.len() >= MAX_STAGED_LINES || staging.elements >= MAX_STAGED_ELEMENTS {
            self.flush_line_chunk(staging, accumulators)?;
        }
        Ok(())
    }

    fn flush_line_chunk(
        &mut self,
        staging: &mut LineChunkStaging,
        accumulators: &mut [LineAccumulator],
    ) -> Result<()> {
        let decoded = self.recognize_preprocessed(&staging.inputs)?;
        for (owner, rec) in staging.owners.drain(..).zip(decoded) {
            accumulators[owner].push(rec);
        }
        staging.inputs.clear();
        staging.elements = 0;
        Ok(())
    }

    /// Detect lines, resolve Arabic RTL reading order (including spreads & multi-column),
    /// and recognize an entire scanned page.
    pub fn recognize_page(&mut self, image: &DynamicImage) -> Result<PageResult> {
        validate_image_dimensions(image.width(), image.height())?;
        let gray = to_gray_cow(image);
        let (oriented, boxes, rotation) = if self.auto_orient {
            self.auto_orient_page(gray)?
        } else {
            let boxes = self.detect_page_lines(&gray)?;
            (gray, boxes, 0_u16)
        };

        let (w, h) = oriented.dimensions();
        if boxes.is_empty() {
            return Ok(PageResult {
                width: w,
                height: h,
                rotation,
                lines: Vec::new(),
            });
        }

        let order = order_lines(&boxes, w as f32, h as f32);
        let reads = self.recognize_boxes_chunked(&oriented, &boxes, &order)?;

        let lines = order
            .into_iter()
            .zip(reads)
            .map(|(idx, rec)| LineResult {
                bounds: boxes[idx],
                text: rec.text,
                visual: rec.visual,
                confidence: rec.confidence,
            })
            .collect();

        Ok(PageResult {
            width: w,
            height: h,
            rotation,
            lines,
        })
    }

    /// Recognize a sequence of pages, invoking `progress` after each page and stopping early
    /// if the callback returns [`ControlFlow::Break`].
    pub fn recognize_pages_with_progress(
        &mut self,
        pages: &[DynamicImage],
        mut progress: impl FnMut(PageProgress) -> ControlFlow<()>,
    ) -> Result<Vec<PageResult>> {
        let total = pages.len();
        let mut results = Vec::with_capacity(total);
        for (idx, page) in pages.iter().enumerate() {
            results.push(self.recognize_page(page)?);
            if progress(PageProgress {
                completed: idx + 1,
                total,
            })
            .is_break()
            {
                break;
            }
        }
        Ok(results)
    }

    fn detect_page_lines(&mut self, gray: &GrayImage) -> Result<Vec<Box2D>> {
        let Some(detector) = self.lines.as_mut() else {
            return Err(Error::InvalidInput(
                "full-page OCR requires load_line_detector = true (lines.onnx)".into(),
            ));
        };
        detector.detect(gray)
    }

    fn recognize_boxes_chunked(
        &mut self,
        img: &GrayImage,
        all_boxes: &[Box2D],
        indices: &[usize],
    ) -> Result<Vec<Recognition>> {
        let mut out = Vec::with_capacity(indices.len());
        let mut staged: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut staged_elements = 0_usize;

        for &idx in indices {
            let crop = line_crop(img, all_boxes[idx], all_boxes);
            let norm = normalize_contrast_owned(crop);
            let scaled = scale_to_height(&norm, self.line_height, self.max_width);
            staged_elements = staged_elements.saturating_add(scaled.1.len());
            staged.push(scaled);
            if staged.len() >= MAX_STAGED_LINES || staged_elements >= MAX_STAGED_ELEMENTS {
                out.extend(self.recognize_preprocessed(&staged)?);
                staged.clear();
                staged_elements = 0;
            }
        }
        if !staged.is_empty() {
            out.extend(self.recognize_preprocessed(&staged)?);
        }
        Ok(out)
    }

    fn auto_orient_page<'a>(
        &mut self,
        gray: Cow<'a, GrayImage>,
    ) -> Result<(Cow<'a, GrayImage>, Vec<Box2D>, u16)> {
        let boxes = self.detect_page_lines(&gray)?;
        let mut ratios: Vec<f32> = boxes.iter().map(|b| b.aspect_ratio()).collect();
        let tall_vertical = boxes
            .iter()
            .any(|b| b.height() >= 120.0 && b.aspect_ratio() < 0.25);
        ratios.sort_by(f32::total_cmp);
        let median_ratio = median_sorted(&ratios);
        let ink_share = gray.as_raw().iter().filter(|&&v| v < 200).count() as f32
            / gray.as_raw().len().max(1) as f32;
        let suspicious = tall_vertical
            || median_ratio.is_some_and(|m| m < 0.85)
            || (boxes.len() <= 2 && ink_share > 0.015);
        if !suspicious {
            return Ok((gray, boxes, 0));
        }

        let base_score = self.probe_orientation(&gray, &boxes)?;
        let mut best_boxes = boxes;
        let mut best_angle = 0_u16;
        let mut best_score = base_score;

        // Allocate at most one rotated grayscale buffer: start with 90° CCW (`rotate270`),
        // flip it 180° in place to inspect 270° CCW (`rotate90`), and flip back only if 90° won.
        let mut rot = image::imageops::rotate270(gray.as_ref());
        let rb90 = self.detect_page_lines(&rot)?;
        let sc90 = self.probe_orientation(&rot, &rb90)?;
        if sc90 >= 6.0 && sc90 > best_score && (base_score == 0.0 || sc90 > 1.5 * base_score) {
            best_boxes = rb90;
            best_angle = 90;
            best_score = sc90;
        }

        image::imageops::rotate180_in_place(&mut rot);
        let rb270 = self.detect_page_lines(&rot)?;
        let sc270 = self.probe_orientation(&rot, &rb270)?;
        if sc270 >= 6.0 && sc270 > best_score && (base_score == 0.0 || sc270 > 1.5 * base_score) {
            drop(gray);
            return Ok((Cow::Owned(rot), rb270, 270));
        }

        if best_angle == 90 {
            image::imageops::rotate180_in_place(&mut rot);
            drop(gray);
            Ok((Cow::Owned(rot), best_boxes, 90))
        } else {
            drop(rot);
            Ok((gray, best_boxes, 0))
        }
    }

    fn probe_orientation(&mut self, img: &GrayImage, boxes: &[Box2D]) -> Result<f32> {
        let mut horiz: Vec<usize> = boxes
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (b.aspect_ratio() >= 1.2).then_some(i))
            .collect();
        if horiz.is_empty() {
            return Ok(0.0);
        }
        horiz.sort_by(|&a, &b| boxes[b].width().total_cmp(&boxes[a].width()));
        horiz.truncate(5);
        let reads = self.recognize_boxes_chunked(img, boxes, &horiz)?;
        Ok(reads
            .iter()
            .map(|r| r.text.trim().chars().count() as f32 * r.confidence)
            .sum())
    }

    fn recognize_preprocessed(&mut self, inputs: &[(usize, Vec<f32>)]) -> Result<Vec<Recognition>> {
        let mut results = vec![Recognition::default(); inputs.len()];
        if inputs.is_empty() {
            return Ok(results);
        }

        let widths: Vec<usize> = inputs.iter().map(|(w, _)| *w).collect();
        for batch in plan_batches(&widths, self.line_height, self.width_stride) {
            self.run_batch(&batch, inputs, &mut results)?;
        }
        Ok(results)
    }

    fn run_batch(
        &mut self,
        batch: &[usize],
        inputs: &[(usize, Vec<f32>)],
        results: &mut [Recognition],
    ) -> Result<()> {
        let bsz = batch.len();
        let h = self.line_height;
        let (width, x_buf, widths) = pack_batch_tensor(batch, inputs, h, self.width_stride)?;

        let img_tensor = Tensor::from_array(([bsz, 1, h, width], x_buf))
            .map_err(|e| Error::Inference(e.to_string()))?;
        let w_tensor =
            Tensor::from_array(([bsz], widths)).map_err(|e| Error::Inference(e.to_string()))?;

        let outputs = self
            .reader
            .run(ort::inputs!["image" => &img_tensor, "widths" => &w_tensor])
            .map_err(|e| Error::Inference(e.to_string()))?;

        if outputs.len() < 2 {
            return Err(Error::Inference(format!(
                "expected at least 2 reader outputs, got {}",
                outputs.len()
            )));
        }
        let (lp_shape, logprobs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Inference(e.to_string()))?;
        let (_, lengths) = outputs[1]
            .try_extract_tensor::<i64>()
            .map_err(|e| Error::Inference(e.to_string()))?;

        if lp_shape.len() != 3 || lp_shape[0] != bsz as i64 || lp_shape[1] < 0 || lp_shape[2] < 0 {
            return Err(Error::Inference(format!(
                "unexpected reader logprobs shape: {lp_shape:?}"
            )));
        }
        if lengths.len() != bsz {
            return Err(Error::Inference(format!(
                "unexpected reader lengths count {}; expected {bsz}",
                lengths.len()
            )));
        }
        let steps = lp_shape[1] as usize;
        let classes = lp_shape[2] as usize;
        if bsz.checked_mul(steps).and_then(|n| n.checked_mul(classes)) != Some(logprobs.len()) {
            return Err(Error::Inference(
                "reader logprobs tensor length mismatch".into(),
            ));
        }
        if classes != self.alphabet.len() + 1 {
            return Err(Error::Inference(format!(
                "reader class count {classes} does not match alphabet size {}",
                self.alphabet.len() + 1
            )));
        }

        for (row, &idx) in batch.iter().enumerate() {
            let len = (lengths[row].max(0) as usize).min(steps);
            let row_slice = &logprobs[row * steps * classes..(row + 1) * steps * classes];
            let (visual_raw, confs) = ctc_decode(&self.alphabet, row_slice, len, classes);
            let visual = visual_raw.trim().to_owned();
            let text = logical_from_visual(&visual).trim().to_owned();
            let confidence = if confs.is_empty() {
                0.0
            } else {
                confs.iter().sum::<f32>() / confs.len() as f32
            };
            results[idx] = Recognition {
                text,
                visual,
                confidence,
            };
        }
        Ok(())
    }
}

#[derive(Default)]
struct LineChunkStaging {
    inputs: Vec<(usize, Vec<f32>)>,
    owners: Vec<usize>,
    elements: usize,
}

#[derive(Clone, Debug, Default)]
struct LineAccumulator {
    total_crops: usize,
    first: Option<Recognition>,
    non_empty_count: usize,
    text: String,
    visual: String,
    confidence_sum: f32,
}

impl LineAccumulator {
    fn push(&mut self, rec: Recognition) {
        self.total_crops += 1;
        if !rec.text.is_empty() {
            if self.non_empty_count > 0 {
                self.text.push('\n');
                self.visual.push('\n');
            }
            self.text.push_str(&rec.text);
            self.visual.push_str(&rec.visual);
            self.confidence_sum += rec.confidence;
            self.non_empty_count += 1;
        }
        if self.total_crops == 1 {
            self.first = Some(rec);
        } else {
            self.first = None;
        }
    }

    fn finish(self) -> Recognition {
        if self.total_crops == 1 {
            return self.first.unwrap_or_default();
        }
        if self.non_empty_count == 0 {
            return Recognition::default();
        }
        Recognition {
            text: self.text,
            visual: self.visual,
            confidence: self.confidence_sum / self.non_empty_count as f32,
        }
    }
}

fn parse_meta_usize(
    raw: Option<String>,
    key: &str,
    min: usize,
    max: usize,
) -> Option<Result<usize>> {
    raw.map(|value| {
        let parsed = value
            .parse::<usize>()
            .map_err(|_| Error::Model(format!("invalid '{key}' metadata: {value:?}")))?;
        if parsed < min || parsed > max {
            return Err(Error::Model(format!(
                "metadata '{key}' must be between {min} and {max}, got {parsed}"
            )));
        }
        Ok(parsed)
    })
}

fn parse_reader_dimensions(
    line_height_raw: Option<String>,
    max_width_raw: Option<String>,
    width_stride_raw: Option<String>,
) -> Result<(usize, usize, usize)> {
    let line_height = parse_meta_usize(line_height_raw, "line_height", 1, MAX_LINE_HEIGHT)
        .transpose()?
        .unwrap_or(DEFAULT_LINE_HEIGHT);
    let max_width = parse_meta_usize(max_width_raw, "max_width", MIN_LINE_WIDTH, MAX_READER_WIDTH)
        .transpose()?
        .unwrap_or(DEFAULT_MAX_WIDTH);
    let width_stride = parse_meta_usize(width_stride_raw, "width_stride", 1, MAX_WIDTH_STRIDE)
        .transpose()?
        .unwrap_or(DEFAULT_WIDTH_STRIDE);

    u32::try_from(line_height)
        .map_err(|_| Error::Model(format!("metadata 'line_height' exceeds u32: {line_height}")))?;
    u32::try_from(max_width)
        .map_err(|_| Error::Model(format!("metadata 'max_width' exceeds u32: {max_width}")))?;

    let single_line_elements = padded_batch_elements(1, max_width, line_height, width_stride)
        .ok_or_else(|| {
            Error::Model(format!(
                "reader metadata dimensions overflow ({line_height}x{max_width}, stride {width_stride})"
            ))
        })?;
    if single_line_elements > MAX_SINGLE_LINE_ELEMENTS {
        return Err(Error::Model(format!(
            "reader metadata single-line tensor size {single_line_elements} ({line_height}x{max_width}) exceeds maximum {MAX_SINGLE_LINE_ELEMENTS}"
        )));
    }
    Ok((line_height, max_width, width_stride))
}

fn pack_batch_tensor(
    batch: &[usize],
    inputs: &[(usize, Vec<f32>)],
    line_height: usize,
    width_stride: usize,
) -> Result<(usize, Vec<f32>, Vec<i64>)> {
    if batch.is_empty() || line_height == 0 || width_stride == 0 {
        return Err(Error::Inference(
            "invalid empty batch or zero reader dimensions".into(),
        ));
    }
    let max_w = batch
        .iter()
        .map(|&idx| {
            inputs
                .get(idx)
                .map(|(w, _)| *w)
                .ok_or_else(|| Error::Inference(format!("batch index {idx} out of bounds")))
        })
        .collect::<Result<Vec<usize>>>()?
        .into_iter()
        .max()
        .unwrap_or(MIN_LINE_WIDTH);
    let width = max_w
        .checked_add(PAD_RIGHT)
        .and_then(|w| w.checked_next_multiple_of(width_stride))
        .ok_or_else(|| {
            Error::Inference(format!("padded batch width overflow for max_w={max_w}"))
        })?;
    let row_stride = line_height.checked_mul(width).ok_or_else(|| {
        Error::Inference(format!("batch row stride overflow ({line_height}x{width})"))
    })?;
    let total = batch.len().checked_mul(row_stride).ok_or_else(|| {
        Error::Inference(format!(
            "batch tensor allocation overflow ({}x{line_height}x{width})",
            batch.len()
        ))
    })?;
    let max_total = MAX_BATCH_ELEMENTS.max(MAX_SINGLE_LINE_ELEMENTS);
    if total > max_total {
        return Err(Error::Inference(format!(
            "batch tensor element count {total} exceeds limit {max_total}"
        )));
    }

    let mut x_buf = vec![0.0_f32; total];
    let mut widths = Vec::with_capacity(batch.len());
    for (row, &idx) in batch.iter().enumerate() {
        let (w, ref ink) = inputs[idx];
        let expected_len = line_height.checked_mul(w).ok_or_else(|| {
            Error::Inference(format!("line buffer size overflow ({line_height}x{w})"))
        })?;
        if w > width || ink.len() != expected_len {
            return Err(Error::Inference(format!(
                "preprocessed line length {} does not match {line_height}x{w} (padded width {width})",
                ink.len()
            )));
        }
        let w_i64 = i64::try_from(w)
            .map_err(|_| Error::Inference(format!("line width {w} exceeds i64")))?;
        widths.push(w_i64);
        let row_offset = row * row_stride;
        for y in 0..line_height {
            let dst = row_offset + y * width;
            let src = y * w;
            x_buf[dst..dst + w].copy_from_slice(&ink[src..src + w]);
        }
    }
    Ok((width, x_buf, widths))
}

fn ctc_decode(
    alphabet: &[String],
    logprobs: &[f32],
    len: usize,
    classes: usize,
) -> (String, Vec<f32>) {
    let mut out = String::new();
    let mut confs: Vec<f32> = Vec::new();
    let mut prev = 0_usize;
    for t in 0..len {
        let frame = &logprobs[t * classes..(t + 1) * classes];
        let mut best_k = 0_usize;
        let mut best_v = frame[0];
        for (k, &v) in frame.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        let prob = best_v.exp();
        if best_k != 0 && best_k != prev {
            if let Some(ch) = alphabet.get(best_k - 1) {
                out.push_str(ch);
                confs.push(prob);
            }
        } else if best_k != 0
            && let Some(last) = confs.last_mut()
        {
            *last = last.max(prob);
        }
        prev = best_k;
    }
    (out, confs)
}

fn padded_batch_elements(
    batch_len: usize,
    max_width: usize,
    line_height: usize,
    width_stride: usize,
) -> Option<usize> {
    if width_stride == 0 {
        return None;
    }
    let padded_width = max_width
        .checked_add(PAD_RIGHT)?
        .checked_next_multiple_of(width_stride)?;
    batch_len
        .checked_mul(padded_width)?
        .checked_mul(line_height)
}

fn plan_batches(widths: &[usize], line_height: usize, width_stride: usize) -> Vec<Vec<usize>> {
    if widths.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..widths.len()).collect();
    order.sort_by_key(|&i| widths[i]);

    let mut batches = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && (end - start) < MAX_BATCH_LINES {
            let next_len = end - start + 1;
            let next_max_w = widths[order[end]];
            if padded_batch_elements(next_len, next_max_w, line_height, width_stride)
                .is_some_and(|elements| elements <= MAX_BATCH_ELEMENTS)
            {
                end += 1;
            } else {
                break;
            }
        }
        batches.push(order[start..end].to_vec());
        start = end;
    }
    batches
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_decode_collapses_repeats_keeps_peak_confidence_and_splits_on_blank() {
        let alphabet: Vec<String> = ["ا", "ب"].into_iter().map(str::to_owned).collect();
        let classes = 3; // 0 = blank, 1 = ا, 2 = ب
        // Frames: ا(0.5), ا(0.9), blank, ا(0.8), ب(0.7) -> "ااب" with peak confs [0.9, 0.8, 0.7]
        let probs = [
            [0.1_f32, 0.5, 0.1],
            [0.1, 0.9, 0.1],
            [0.95, 0.02, 0.02],
            [0.05, 0.8, 0.05],
            [0.05, 0.05, 0.7],
        ];
        let logprobs: Vec<f32> = probs.iter().flatten().map(|p| p.ln()).collect();
        let (text, confs) = ctc_decode(&alphabet, &logprobs, probs.len(), classes);
        assert_eq!(text, "ااب");
        assert_eq!(confs.len(), 3);
        assert!((confs[0] - 0.9).abs() < 1e-5);
        assert!((confs[1] - 0.8).abs() < 1e-5);
        assert!((confs[2] - 0.7).abs() < 1e-5);
    }

    #[test]
    fn load_rejects_zero_threads_and_missing_runtime_library() {
        let dir = tempfile::tempdir().unwrap();
        let zero_threads = InferenceOptions {
            threads: 0,
            ..InferenceOptions::default()
        };
        assert!(matches!(
            Waraqa::load(Model::V1, dir.path(), &zero_threads),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            Waraqa::load_with_runtime(
                Model::V1,
                dir.path(),
                &dir.path().join("missing.so"),
                &InferenceOptions::default(),
            ),
            Err(Error::Inference(_))
        ));
    }

    #[test]
    fn page_result_text_skips_blank_lines_and_trims() {
        let page = PageResult {
            width: 100,
            height: 100,
            rotation: 0,
            lines: vec![
                LineResult {
                    bounds: Box2D::new(0.0, 0.0, 10.0, 10.0),
                    text: "  السطر الأول  ".into(),
                    visual: String::new(),
                    confidence: 0.9,
                },
                LineResult {
                    bounds: Box2D::new(0.0, 10.0, 10.0, 20.0),
                    text: "   ".into(),
                    visual: String::new(),
                    confidence: 0.0,
                },
                LineResult {
                    bounds: Box2D::new(0.0, 20.0, 10.0, 30.0),
                    text: "السطر الثاني".into(),
                    visual: String::new(),
                    confidence: 0.9,
                },
            ],
        };
        assert_eq!(page.text(), "السطر الأول\nالسطر الثاني");
    }

    #[test]
    fn plan_batches_bounds_line_count_and_padded_tensor_elements() {
        // 8_192 narrow lines (width = 8) must never collapse into one giant batch.
        let narrow = vec![MIN_LINE_WIDTH; 8_192];
        let narrow_batches = plan_batches(&narrow, DEFAULT_LINE_HEIGHT, DEFAULT_WIDTH_STRIDE);
        assert_eq!(narrow_batches.len(), 8_192 / MAX_BATCH_LINES);
        for batch in &narrow_batches {
            assert!(batch.len() <= MAX_BATCH_LINES);
        }

        // 32 wide lines (width = 2048) must split so padded elements stay <= MAX_BATCH_ELEMENTS.
        let wide = vec![DEFAULT_MAX_WIDTH; 32];
        let wide_batches = plan_batches(&wide, DEFAULT_LINE_HEIGHT, DEFAULT_WIDTH_STRIDE);
        assert!(wide_batches.len() >= 8);
        for batch in &wide_batches {
            assert!(batch.len() <= MAX_BATCH_LINES);
            let max_w = batch.iter().map(|&i| wide[i]).max().unwrap();
            let elems = padded_batch_elements(
                batch.len(),
                max_w,
                DEFAULT_LINE_HEIGHT,
                DEFAULT_WIDTH_STRIDE,
            )
            .unwrap();
            assert!(
                elems <= MAX_BATCH_ELEMENTS,
                "batch of {} lines ({elems} elems) exceeded {MAX_BATCH_ELEMENTS}",
                batch.len()
            );
        }

        // Larger line_height shrinks batch sizes proportionally to keep tensor memory bounded.
        let tall_batches = plan_batches(&vec![512; 32], 256, DEFAULT_WIDTH_STRIDE);
        for batch in &tall_batches {
            let elems = padded_batch_elements(batch.len(), 512, 256, DEFAULT_WIDTH_STRIDE).unwrap();
            assert!(elems <= MAX_BATCH_ELEMENTS);
        }

        // Mixed widths preserve every input index exactly once.
        let mixed: Vec<usize> = (0..50).map(|i| 16 + (i * 41) % 2000).collect();
        let mut seen: Vec<usize> = plan_batches(&mixed, DEFAULT_LINE_HEIGHT, DEFAULT_WIDTH_STRIDE)
            .into_iter()
            .flatten()
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn parse_reader_dimensions_rejects_malformed_and_oversized_metadata() {
        assert_eq!(
            parse_reader_dimensions(None, None, None).unwrap(),
            (DEFAULT_LINE_HEIGHT, DEFAULT_MAX_WIDTH, DEFAULT_WIDTH_STRIDE)
        );
        assert_eq!(
            parse_reader_dimensions(Some("64".into()), Some("2048".into()), Some("8".into()),)
                .unwrap(),
            (64, 2048, 8)
        );
        for (lh, mw, ws) in [
            (Some("0"), None, None),
            (Some("not-a-num"), None, None),
            (Some("999999999999999999999"), None, None),
            (Some("2048"), None, None),
            (None, Some("4"), None),
            (None, Some("100000"), None),
            (None, None, Some("0")),
            (None, None, Some("128")),
            // Combined product exceeds MAX_SINGLE_LINE_ELEMENTS (1024 * 16384 = 16M > 4M).
            (Some("1024"), Some("16384"), None),
        ] {
            assert!(
                matches!(
                    parse_reader_dimensions(
                        lh.map(str::to_owned),
                        mw.map(str::to_owned),
                        ws.map(str::to_owned),
                    ),
                    Err(Error::Model(_))
                ),
                "expected Error::Model for ({lh:?}, {mw:?}, {ws:?})"
            );
        }
    }

    #[test]
    fn pack_batch_tensor_rejects_overflow_and_mismatched_line_buffers() {
        let valid_inputs = vec![(8_usize, vec![0.5_f32; 8 * 4])];
        let (padded_w, buf, widths) = pack_batch_tensor(&[0], &valid_inputs, 4, 4).unwrap();
        assert_eq!(padded_w, 24);
        assert_eq!(buf.len(), 4 * 24);
        assert_eq!(widths, vec![8]);

        // Mismatched ink buffer length returns Error::Inference instead of panicking.
        let short_inputs = vec![(16_usize, vec![0.0_f32; 10])];
        assert!(matches!(
            pack_batch_tensor(&[0], &short_inputs, 4, 4),
            Err(Error::Inference(_))
        ));

        // Width arithmetic overflow returns Error::Inference cleanly.
        let huge_width = vec![(usize::MAX, Vec::new())];
        assert!(matches!(
            pack_batch_tensor(&[0], &huge_width, 64, 4),
            Err(Error::Inference(_))
        ));

        // Out-of-bounds batch index returns Error::Inference cleanly.
        assert!(matches!(
            pack_batch_tensor(&[5], &valid_inputs, 4, 4),
            Err(Error::Inference(_))
        ));
    }

    #[test]
    fn line_accumulator_preserves_single_and_multiline_semantics() {
        // Zero crops -> default empty recognition.
        assert_eq!(LineAccumulator::default().finish(), Recognition::default());

        // Single crop returns verbatim.
        let mut single = LineAccumulator::default();
        let rec = Recognition {
            text: "مرحبا".into(),
            visual: "ابحرم".into(),
            confidence: 0.9,
        };
        single.push(rec.clone());
        assert_eq!(single.finish(), rec);

        // Multiple crops across chunk boundaries skip empty crops and average non-empty confidences.
        let mut multi = LineAccumulator::default();
        multi.push(Recognition {
            text: "السطر الأول".into(),
            visual: "v1".into(),
            confidence: 0.8,
        });
        multi.push(Recognition::default());
        multi.push(Recognition {
            text: "السطر الثاني".into(),
            visual: "v2".into(),
            confidence: 1.0,
        });
        let merged = multi.finish();
        assert_eq!(merged.text, "السطر الأول\nالسطر الثاني");
        assert_eq!(merged.visual, "v1\nv2");
        assert!((merged.confidence - 0.9).abs() < 1e-6);

        // All-empty multi-crop input collapses to default recognition.
        let mut all_empty = LineAccumulator::default();
        all_empty.push(Recognition::default());
        all_empty.push(Recognition::default());
        assert_eq!(all_empty.finish(), Recognition::default());
    }

    #[test]
    fn streaming_autosplit_flushes_inside_single_image_crop_loop() {
        // Synthetic 32x900 image with 300 1px horizontal stripes separated by 2 white rows
        // (far exceeding MAX_STAGED_LINES = 64 so flushes must occur inside the per-crop loop).
        let mut img = GrayImage::from_pixel(32, 900, image::Luma([255]));
        for band in 0..300_u32 {
            let y = band * 3 + 1;
            for x in 2..30 {
                img.put_pixel(x, y, image::Luma([0]));
            }
        }
        let mut staging = LineChunkStaging::default();
        let mut total_crops = 0_usize;
        let mut flush_count = 0_usize;
        let mut peak_staged_lines = 0_usize;
        let mut peak_staged_elements = 0_usize;

        crate::preprocess::prepare_line_crops(&img)
            .for_each_split_crop(None, |crop| {
                let scaled = scale_to_height(&crop, DEFAULT_LINE_HEIGHT, DEFAULT_MAX_WIDTH);
                staging.elements = staging.elements.saturating_add(scaled.1.len());
                staging.inputs.push(scaled);
                staging.owners.push(0);
                total_crops += 1;
                peak_staged_lines = peak_staged_lines.max(staging.inputs.len());
                peak_staged_elements = peak_staged_elements.max(staging.elements);
                if staging.inputs.len() >= MAX_STAGED_LINES
                    || staging.elements >= MAX_STAGED_ELEMENTS
                {
                    flush_count += 1;
                    staging.inputs.clear();
                    staging.owners.clear();
                    staging.elements = 0;
                }
                Ok(())
            })
            .unwrap();

        assert_eq!(total_crops, 300);
        assert!(
            flush_count >= 4,
            "expected incremental flushes, got {flush_count}"
        );
        assert!(peak_staged_lines <= MAX_STAGED_LINES);
        assert!(
            peak_staged_elements <= MAX_STAGED_ELEMENTS + DEFAULT_MAX_WIDTH * DEFAULT_LINE_HEIGHT,
            "peak staged elements {peak_staged_elements} exceeded bounded staging cap"
        );
    }

    #[test]
    fn single_buffer_auto_orient_rotation_matches_direct_rotations() {
        for (w, h) in [(16_u32, 12_u32), (17_u32, 13_u32), (9_u32, 20_u32)] {
            let gray =
                GrayImage::from_fn(w, h, |x, y| image::Luma([((x * 31 + y * 17) % 256) as u8]));
            let direct_90ccw = image::imageops::rotate270(&gray);
            let direct_270ccw = image::imageops::rotate90(&gray);

            let mut rot = image::imageops::rotate270(&gray);
            assert_eq!(rot, direct_90ccw);
            image::imageops::rotate180_in_place(&mut rot);
            assert_eq!(rot, direct_270ccw);
            image::imageops::rotate180_in_place(&mut rot);
            assert_eq!(rot, direct_90ccw);
        }
    }
}
