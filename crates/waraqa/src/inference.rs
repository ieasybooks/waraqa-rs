//! Synchronous CPU OCR inference for Arabic text lines and full book pages.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use image::{DynamicImage, GrayImage};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::bidi::logical_from_visual;
use crate::error::{Error, Result};
use crate::models::{LINES_FILE, Model};
use crate::order::{Box2D, order_lines};
use crate::preprocess::{
    DEFAULT_LINE_HEIGHT, DEFAULT_MAX_WIDTH, line_crop, line_crops, normalize_contrast,
    rotate_ccw_90, rotate_cw_90, scale_to_height, to_gray,
};
use crate::runtime;
use crate::text_lines::{DbSettings, detect_lines};

const BATCH_PIXELS: usize = 64 * 1024;
const PAD_RIGHT: usize = 16;

/// Configuration options for loading a [`Waraqa`] CPU session.
#[derive(Clone, Debug)]
pub struct InferenceOptions {
    /// CPU intra-op threads per session (must be `>= 1`; default `1`).
    pub threads: usize,
    /// Optional explicit path to `libonnxruntime.so` / `.dylib` / `.dll`.
    /// Must be `None` when calling [`Waraqa::load_with_environment`].
    pub runtime_path: Option<PathBuf>,
    /// Whether to load the `DBNet` text-line detector (`lines.onnx`) for full-page OCR.
    pub load_line_detector: bool,
    /// Automatically detect and correct 90°/270° sideways pages during full-page OCR.
    pub auto_orient: bool,
}

impl Default for InferenceOptions {
    fn default() -> Self {
        Self {
            threads: 1,
            runtime_path: None,
            load_line_detector: true,
            auto_orient: true,
        }
    }
}

impl InferenceOptions {
    fn validate(&self, allow_runtime_path: bool) -> Result<()> {
        if self.threads == 0 || i32::try_from(self.threads).is_err() {
            return Err(Error::InvalidInput(
                "threads must be between 1 and 2147483647".into(),
            ));
        }
        if !allow_runtime_path && self.runtime_path.is_some() {
            return Err(Error::InvalidInput(
                "runtime_path must be None when using load_with_environment".into(),
            ));
        }
        if self
            .runtime_path
            .as_ref()
            .is_some_and(|p| p.as_os_str().is_empty())
        {
            return Err(Error::InvalidInput("runtime_path must not be empty".into()));
        }
        Ok(())
    }
}

/// Output of reading a single text line (or cropped snippet).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

/// Reusable, synchronous CPU OCR engine holding the Waraqa reader and `DBNet` line detector.
pub struct Waraqa {
    reader: Session,
    lines: Option<(Session, String)>,
    alphabet: Vec<String>,
    line_height: usize,
    max_width: usize,
    version: String,
    auto_orient: bool,
    db_settings: DbSettings,
}

impl Waraqa {
    /// Load local ONNX files from `model_dir` without downloading.
    ///
    /// Expects `<model_dir>/<v1.onnx|v1-int8.onnx>` and (when `options.load_line_detector` is
    /// true) `<model_dir>/lines.onnx`. Call [`crate::models::verify`] beforehand to validate
    /// pinned sizes and SHA-256 hashes.
    #[allow(clippy::needless_pass_by_value)]
    pub fn load(model: Model, model_dir: &Path, options: InferenceOptions) -> Result<Self> {
        options.validate(true)?;
        let env = runtime::environment(&options)?;
        Self::load_inner(model, model_dir, &options, &env)
    }

    /// Load local ONNX files using an existing process-wide [`ort::environment::Environment`].
    ///
    /// Use this when the host process also loads other `ort` crates (such as `tashkeel`).
    #[allow(clippy::needless_pass_by_value)]
    pub fn load_with_environment(
        model: Model,
        model_dir: &Path,
        options: InferenceOptions,
        environment: &Environment,
    ) -> Result<Self> {
        options.validate(false)?;
        Self::load_inner(model, model_dir, &options, environment)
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
        let line_height = meta
            .custom("line_height")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_LINE_HEIGHT);
        let max_width = meta
            .custom("max_width")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_WIDTH);
        drop(meta);

        let lines = if options.load_line_detector {
            let lines_path = model_dir.join(LINES_FILE.name);
            if !lines_path.is_file() {
                return Err(Error::Model(format!(
                    "missing line detector file {}",
                    lines_path.display()
                )));
            }
            let session = runtime::build_session(environment, &lines_path, options.threads)?;
            let input_name = session
                .inputs()
                .first()
                .ok_or_else(|| Error::Model("line detector has no inputs".into()))?
                .name()
                .to_owned();
            Some((session, input_name))
        } else {
            None
        };

        Ok(Self {
            reader,
            lines,
            alphabet,
            line_height,
            max_width,
            version,
            auto_orient: options.auto_orient,
            db_settings: DbSettings::default(),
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

    /// Read a single text-line image (or short multi-line crop when `split = true`).
    pub fn recognize_line(
        &mut self,
        image: &DynamicImage,
        crop: bool,
        split: bool,
    ) -> Result<Recognition> {
        let mut results = self.recognize_lines(std::slice::from_ref(image), crop, split)?;
        Ok(results.pop().unwrap_or(Recognition {
            text: String::new(),
            visual: String::new(),
            confidence: 0.0,
        }))
    }

    /// Read a batch of text-line images with width-sorted dynamic batching.
    pub fn recognize_lines(
        &mut self,
        images: &[DynamicImage],
        crop: bool,
        split: bool,
    ) -> Result<Vec<Recognition>> {
        let mut groups: Vec<std::ops::Range<usize>> = Vec::with_capacity(images.len());
        let mut inputs: Vec<(usize, Vec<f32>)> = Vec::new();
        for image in images {
            let gray = to_gray(image);
            let crops = if crop {
                let db_settings = self.db_settings;
                if let Some((ref mut lines_session, ref input_name)) = self.lines
                    && split
                {
                    let name = input_name.clone();
                    let mut detect_fn =
                        |g: &GrayImage| detect_lines(lines_session, &name, g, db_settings);
                    line_crops(&gray, split, Some(&mut detect_fn))?
                } else {
                    line_crops(&gray, split, None)?
                }
            } else {
                vec![normalize_contrast(&gray, true)]
            };
            let start = inputs.len();
            for c in &crops {
                inputs.push(scale_to_height(c, self.line_height, self.max_width));
            }
            groups.push(start..inputs.len());
        }

        let decoded = self.recognize_preprocessed(&inputs)?;
        let mut out = Vec::with_capacity(groups.len());
        for g in groups {
            if g.len() == 1 {
                out.push(decoded[g.start].clone());
                continue;
            }
            let parts: Vec<&Recognition> =
                decoded[g].iter().filter(|r| !r.text.is_empty()).collect();
            if parts.is_empty() {
                out.push(Recognition {
                    text: String::new(),
                    visual: String::new(),
                    confidence: 0.0,
                });
            } else {
                let text = parts
                    .iter()
                    .map(|r| r.text.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let visual = parts
                    .iter()
                    .map(|r| r.visual.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let conf = parts.iter().map(|r| r.confidence).sum::<f32>() / parts.len() as f32;
                out.push(Recognition {
                    text,
                    visual,
                    confidence: conf,
                });
            }
        }
        Ok(out)
    }

    /// Detect lines, resolve Arabic RTL reading order (including spreads & multi-column),
    /// and recognize an entire scanned page.
    pub fn recognize_page(&mut self, image: &DynamicImage) -> Result<PageResult> {
        let gray = to_gray(image);
        self.recognize_gray_page(&gray)
    }

    /// Recognize a grayscale page directly.
    pub fn recognize_gray_page(&mut self, gray: &GrayImage) -> Result<PageResult> {
        if self.lines.is_none() {
            return Err(Error::InvalidInput(
                "full-page OCR requires load_line_detector = true (lines.onnx)".into(),
            ));
        }

        let (oriented, boxes, rotation) = if self.auto_orient {
            self.auto_orient_page(gray)?
        } else {
            let boxes = self.detect_page_lines(gray)?;
            (gray.clone(), boxes, 0_u16)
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
        let inputs: Vec<(usize, Vec<f32>)> = order
            .iter()
            .map(|&idx| {
                let crop = line_crop(&oriented, boxes[idx], &boxes);
                let norm = normalize_contrast(&crop, true);
                scale_to_height(&norm, self.line_height, self.max_width)
            })
            .collect();
        let reads = self.recognize_preprocessed(&inputs)?;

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
        let db = self.db_settings;
        let Some((ref mut session, ref input_name)) = self.lines else {
            return Err(Error::InvalidInput("line detector is not loaded".into()));
        };
        let name = input_name.clone();
        detect_lines(session, &name, gray, db)
    }

    fn auto_orient_page(&mut self, gray: &GrayImage) -> Result<(GrayImage, Vec<Box2D>, u16)> {
        let boxes = self.detect_page_lines(gray)?;
        let mut ratios: Vec<f32> = boxes
            .iter()
            .map(|b| b.width() / b.height().max(1.0))
            .collect();
        let tall_vertical = boxes
            .iter()
            .any(|b| b.height() >= 120.0 && b.width() / b.height().max(1.0) < 0.25);
        ratios.sort_by(f32::total_cmp);
        let median_ratio = ratios.get(ratios.len() / 2).copied();
        let ink_share = gray.as_raw().iter().filter(|&&v| v < 200).count() as f32
            / gray.as_raw().len().max(1) as f32;
        let suspicious = tall_vertical
            || median_ratio.is_some_and(|m| m < 0.85)
            || (boxes.len() <= 2 && ink_share > 0.015);
        if !suspicious {
            return Ok((gray.clone(), boxes, 0));
        }

        let base_score = self.probe_orientation(gray, &boxes)?;
        let mut best_gray = gray.clone();
        let mut best_boxes = boxes;
        let mut best_angle = 0_u16;
        let mut best_score = base_score;

        for (angle, rot) in [(90_u16, rotate_ccw_90(gray)), (270_u16, rotate_cw_90(gray))] {
            let rb = self.detect_page_lines(&rot)?;
            if !rb.iter().any(|b| b.width() / b.height().max(1.0) >= 1.2) {
                continue;
            }
            let sc = self.probe_orientation(&rot, &rb)?;
            if sc >= 6.0 && sc > best_score && (base_score == 0.0 || sc > 1.5 * base_score) {
                best_gray = rot;
                best_boxes = rb;
                best_angle = angle;
                best_score = sc;
            }
        }
        Ok((best_gray, best_boxes, best_angle))
    }

    fn probe_orientation(&mut self, img: &GrayImage, boxes: &[Box2D]) -> Result<f32> {
        let mut horiz: Vec<Box2D> = boxes
            .iter()
            .copied()
            .filter(|b| b.width() / b.height().max(1.0) >= 1.2)
            .collect();
        if horiz.is_empty() {
            return Ok(0.0);
        }
        horiz.sort_by(|a, b| b.width().total_cmp(&a.width()));
        horiz.truncate(5);
        let inputs: Vec<(usize, Vec<f32>)> = horiz
            .iter()
            .map(|&b| {
                let crop = line_crop(img, b, boxes);
                let norm = normalize_contrast(&crop, true);
                scale_to_height(&norm, self.line_height, self.max_width)
            })
            .collect();
        let reads = self.recognize_preprocessed(&inputs)?;
        Ok(reads
            .iter()
            .map(|r| r.text.trim().chars().count() as f32 * r.confidence)
            .sum())
    }

    fn recognize_preprocessed(&mut self, inputs: &[(usize, Vec<f32>)]) -> Result<Vec<Recognition>> {
        let mut results = vec![
            Recognition {
                text: String::new(),
                visual: String::new(),
                confidence: 0.0,
            };
            inputs.len()
        ];
        if inputs.is_empty() {
            return Ok(results);
        }

        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_by_key(|&i| inputs[i].0);

        let mut start = 0;
        while start < order.len() {
            let mut end = start + 1;
            while end < order.len() && (end - start + 1) * inputs[order[end]].0 <= BATCH_PIXELS {
                end += 1;
            }
            let batch = &order[start..end];
            self.run_batch(batch, inputs, &mut results)?;
            start = end;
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
        let max_w = batch.iter().map(|&i| inputs[i].0).max().unwrap_or(8);
        let width = round_up(max_w + PAD_RIGHT, 4);
        let h = self.line_height;
        let mut x_buf = vec![0.0_f32; bsz * h * width];
        let mut widths = Vec::with_capacity(bsz);

        for (row, &idx) in batch.iter().enumerate() {
            let (w, ref ink) = inputs[idx];
            widths.push(w as i64);
            let row_offset = row * h * width;
            for y in 0..h {
                let dst = row_offset + y * width;
                let src = y * w;
                x_buf[dst..dst + w].copy_from_slice(&ink[src..src + w]);
            }
        }

        let img_tensor = Tensor::from_array(([bsz, 1, h, width], x_buf))
            .map_err(|e| Error::Inference(e.to_string()))?;
        let w_tensor =
            Tensor::from_array(([bsz], widths)).map_err(|e| Error::Inference(e.to_string()))?;

        let outputs = self
            .reader
            .run(ort::inputs!["image" => &img_tensor, "widths" => &w_tensor])
            .map_err(|e| Error::Inference(e.to_string()))?;

        let (lp_shape, logprobs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Inference(e.to_string()))?;
        let (_, lengths) = outputs[1]
            .try_extract_tensor::<i64>()
            .map_err(|e| Error::Inference(e.to_string()))?;

        if lp_shape.len() != 3 || lp_shape[0] as usize != bsz {
            return Err(Error::Inference(format!(
                "unexpected reader logprobs shape: {lp_shape:?}"
            )));
        }
        let steps = lp_shape[1] as usize;
        let classes = lp_shape[2] as usize;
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

const fn round_up(n: usize, multiple: usize) -> usize {
    n.div_ceil(multiple) * multiple
}
