//! Pure-Rust `DBNet` text-line detector (`book/lines.onnx`, PP-OCRv5 mobile, Apache-2.0).
//!
//! Replaces `OpenCV` + pyclipper with pure-Rust 8-connected components, Andrew's monotone
//! chain convex hull, exact hull-edge minimum-area rectangle, and analytically exact
//! oriented-rectangle unclip expansion.

use std::collections::VecDeque;
use std::path::Path;

use image::{GrayImage, imageops::FilterType};
use ort::environment::Environment;
use ort::{session::Session, value::Tensor};

use crate::error::{Error, Result};
use crate::order::Box2D;
use crate::preprocess::{MAX_IMAGE_PIXELS, resize_gray_bounded, validate_image_dimensions};
use crate::runtime;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const SMALL: usize = 160;
const MAX_ZOOM: f32 = 4.0;
const MARGIN: usize = 8;
/// Maximum zoomed pixel count in `prepare_small_image` (~4 MiB grayscale / <= 64 MiB resize staging).
const MAX_SMALL_ZOOM_PIXELS: usize = 4_000_000;

// DBNet post-processing thresholds matching `waraqa.book.text_lines.DBSettings`.
const LONG_SIDE: usize = 960;
const THRESHOLD: f32 = 0.3;
const BOX_THRESHOLD: f32 = 0.6;
const UNCLIP_RATIO: f32 = 1.5;
const MAX_CANDIDATES: usize = 1_000;
const MIN_SIZE: f32 = 3.0;

pub(crate) struct LineDetector {
    session: Session,
    input_name: String,
}

impl LineDetector {
    pub(crate) fn load(environment: &Environment, path: &Path, threads: usize) -> Result<Self> {
        if !path.is_file() {
            return Err(Error::Model(format!(
                "missing line detector file {}",
                path.display()
            )));
        }
        let session = runtime::build_session(environment, path, threads)?;
        let input_name = session
            .inputs()
            .first()
            .ok_or_else(|| Error::Model("line detector has no inputs".into()))?
            .name()
            .to_owned();
        Ok(Self {
            session,
            input_name,
        })
    }

    pub(crate) fn detect(&mut self, gray: &GrayImage) -> Result<Vec<Box2D>> {
        validate_image_dimensions(gray.width(), gray.height())?;
        let (width, height) = (gray.width() as usize, gray.height() as usize);
        if width < 2 || height < 2 {
            return Ok(Vec::new());
        }
        if height >= SMALL {
            return self.detect_single(gray);
        }

        let (big, scale_x, scale_y) = prepare_small_image(gray)?;
        let detected = self.detect_single(&big)?;
        Ok(unscale_small_boxes(
            detected, scale_x, scale_y, width, height,
        ))
    }

    fn detect_single(&mut self, gray: &GrayImage) -> Result<Vec<Box2D>> {
        let (width, height) = (gray.width() as usize, gray.height() as usize);
        let (rh, rw, data) = preprocess_db(gray);
        let input = Tensor::from_array(([1_usize, 3, rh, rw], data))
            .map_err(|e| Error::Inference(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => &input])
            .map_err(|e| Error::Inference(e.to_string()))?;
        if outputs.len() == 0 {
            return Err(Error::Inference("DBNet session returned no outputs".into()));
        }
        let (shape, prob) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Inference(e.to_string()))?;
        if shape.len() != 4 || shape[0] != 1 || shape[1] != 1 || shape[2] <= 0 || shape[3] <= 0 {
            return Err(Error::Inference(format!(
                "unexpected DBNet output shape: {shape:?}"
            )));
        }
        let ph = shape[2] as usize;
        let pw = shape[3] as usize;
        if ph.checked_mul(pw) != Some(prob.len()) {
            return Err(Error::Inference(
                "DBNet output tensor length mismatch".into(),
            ));
        }
        Ok(boxes_from_prob_map(prob, pw, ph, width, height))
    }
}

fn prepare_small_image(gray: &GrayImage) -> Result<(GrayImage, f32, f32)> {
    let padded = pad_replicate(gray, MARGIN)?;
    let scale = (SMALL as f32 / padded.height() as f32).clamp(1.0, MAX_ZOOM);
    if scale > 1.0 {
        let bw = ((padded.width() as f32 * scale).round() as usize).max(1);
        let bh = ((padded.height() as f32 * scale).round() as usize).max(1);
        // Only skip small-image zoom when the actual zoomed image or its resize staging buffer
        // would exceed the bounded memory budget (preserving zoom for wide short strips like 1800x42).
        let fits_budget = bw
            .checked_mul(bh)
            .is_some_and(|px| px <= MAX_SMALL_ZOOM_PIXELS)
            && (padded.width() as usize)
                .checked_mul(bh)
                .is_some_and(|px| px <= MAX_SMALL_ZOOM_PIXELS);
        if !fits_budget {
            return Ok((padded, 1.0, 1.0));
        }
        let sx = bw as f32 / padded.width() as f32;
        let sy = bh as f32 / padded.height() as f32;
        Ok((
            resize_gray_bounded(&padded, bw, bh, FilterType::CatmullRom),
            sx,
            sy,
        ))
    } else {
        Ok((padded, 1.0, 1.0))
    }
}

fn unscale_small_boxes(
    detected: Vec<Box2D>,
    scale_x: f32,
    scale_y: f32,
    width: usize,
    height: usize,
) -> Vec<Box2D> {
    let mut boxes = Vec::new();
    for b in detected {
        let x0 = (b.x0 / scale_x - MARGIN as f32).max(0.0);
        let y0 = (b.y0 / scale_y - MARGIN as f32).max(0.0);
        let x1 = (b.x1 / scale_x - MARGIN as f32).min(width as f32);
        let y1 = (b.y1 / scale_y - MARGIN as f32).min(height as f32);
        if x1 - x0 >= 2.0 && y1 - y0 >= 2.0 {
            boxes.push(Box2D::new(x0, y0, x1, y1));
        }
    }
    boxes
}

fn pad_replicate(src: &GrayImage, margin: usize) -> Result<GrayImage> {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let pad = margin
        .checked_mul(2)
        .ok_or_else(|| Error::InvalidInput("padding margin overflow".into()))?;
    let nw = w
        .checked_add(pad)
        .ok_or_else(|| Error::InvalidInput("padded image width overflow".into()))?;
    let nh = h
        .checked_add(pad)
        .ok_or_else(|| Error::InvalidInput("padded image height overflow".into()))?;
    let total = nw
        .checked_mul(nh)
        .ok_or_else(|| Error::InvalidInput("padded image pixel count overflow".into()))?;
    if total > MAX_IMAGE_PIXELS {
        return Err(Error::InvalidInput(format!(
            "padded image size {nw}x{nh} ({total} pixels) exceeds maximum {MAX_IMAGE_PIXELS}"
        )));
    }
    let out_width = u32::try_from(nw)
        .map_err(|_| Error::InvalidInput("padded image width exceeds u32".into()))?;
    let out_height = u32::try_from(nh)
        .map_err(|_| Error::InvalidInput("padded image height exceeds u32".into()))?;
    let raw = src.as_raw();
    let mut out = vec![0_u8; total];
    for ny in 0..nh {
        let sy = ny.saturating_sub(margin).min(h - 1);
        for nx in 0..nw {
            let sx = nx.saturating_sub(margin).min(w - 1);
            out[ny * nw + nx] = raw[sy * w + sx];
        }
    }
    GrayImage::from_raw(out_width, out_height, out)
        .ok_or_else(|| Error::InvalidInput("matching replicate pad buffer mismatch".into()))
}

fn db_target_size(w: usize, h: usize) -> (usize, usize) {
    let max_side = w.max(h);
    let ratio = if max_side > LONG_SIDE {
        LONG_SIDE as f64 / max_side as f64
    } else {
        1.0_f64
    };
    let rh = ((((h as f64 * ratio).floor() / 32.0).round_ties_even() as usize) * 32).max(32);
    let rw = ((((w as f64 * ratio).floor() / 32.0).round_ties_even() as usize) * 32).max(32);
    (rh, rw)
}

fn preprocess_db(gray: &GrayImage) -> (usize, usize, Vec<f32>) {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let (rh, rw) = db_target_size(w, h);
    let resized = if rh == h && rw == w {
        gray.clone()
    } else {
        resize_gray_bounded(gray, rw, rh, FilterType::Triangle)
    };
    let plane = rh * rw;
    let mut out = vec![0.0_f32; 3 * plane];
    let raw = &resized.as_raw()[..plane];
    for (i, &v) in raw.iter().enumerate() {
        let f = f32::from(v) / 255.0;
        out[i] = (f - MEAN[0]) / STD[0];
        out[plane + i] = (f - MEAN[1]) / STD[1];
        out[2 * plane + i] = (f - MEAN[2]) / STD[2];
    }
    (rh, rw, out)
}

#[derive(Clone, Copy, Debug)]
struct OrientedRect {
    cx: f32,
    cy: f32,
    // Unit vector along local axis U; orthogonal axis is V = (-uy, ux).
    ux: f32,
    uy: f32,
    half_u: f32,
    half_v: f32,
}

impl OrientedRect {
    fn short_side(self) -> f32 {
        (2.0 * self.half_u).min(2.0 * self.half_v)
    }

    // DBNet unclip formula: distance = area * unclip_ratio / perimeter.
    fn expand(self, ratio: f32) -> Self {
        let w = 2.0 * self.half_u;
        let h = 2.0 * self.half_v;
        let perimeter = 2.0 * (w + h);
        let dist = if perimeter > 1e-6 {
            (w * h) * ratio / perimeter
        } else {
            0.0
        };
        Self {
            half_u: self.half_u + dist,
            half_v: self.half_v + dist,
            ..self
        }
    }

    fn corners(self) -> [(f32, f32); 4] {
        let u = (self.ux * self.half_u, self.uy * self.half_u);
        let v = (-self.uy * self.half_v, self.ux * self.half_v);
        [
            (self.cx - u.0 - v.0, self.cy - u.1 - v.1),
            (self.cx + u.0 - v.0, self.cy + u.1 - v.1),
            (self.cx + u.0 + v.0, self.cy + u.1 + v.1),
            (self.cx - u.0 + v.0, self.cy - u.1 + v.1),
        ]
    }

    fn contains(self, x: f32, y: f32) -> bool {
        let dx = x - self.cx;
        let dy = y - self.cy;
        let proj_u = (dx * self.ux + dy * self.uy).abs();
        let proj_v = (-dx * self.uy + dy * self.ux).abs();
        proj_u <= self.half_u + 1e-3 && proj_v <= self.half_v + 1e-3
    }
}

fn boxes_from_prob_map(
    prob: &[f32],
    pw: usize,
    ph: usize,
    orig_w: usize,
    orig_h: usize,
) -> Vec<Box2D> {
    let mut visited = vec![false; pw * ph];
    let mut queue = VecDeque::new();
    let sx = orig_w as f32 / pw as f32;
    let sy = orig_h as f32 / ph as f32;
    let mut out = Vec::new();
    let mut candidates = 0_usize;

    for y in 0..ph {
        for x in 0..pw {
            let start = y * pw + x;
            if visited[start] || prob[start] <= THRESHOLD {
                continue;
            }
            if candidates >= MAX_CANDIDATES {
                return out;
            }
            candidates += 1;

            visited[start] = true;
            queue.push_back((x, y));
            let mut boundary: Vec<(i32, i32)> = Vec::new();
            let mut count = 0_usize;
            while let Some((cx, cy)) = queue.pop_front() {
                count += 1;
                let mut is_border = cx == 0 || cy == 0 || cx + 1 == pw || cy + 1 == ph;
                for dy in -1_isize..=1 {
                    let ny = cy as isize + dy;
                    if ny < 0 || ny >= ph as isize {
                        continue;
                    }
                    for dx in -1_isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as isize + dx;
                        if nx < 0 || nx >= pw as isize {
                            continue;
                        }
                        let nidx = ny as usize * pw + nx as usize;
                        if prob[nidx] <= THRESHOLD {
                            is_border = true;
                        } else if !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nx as usize, ny as usize));
                        }
                    }
                }
                if is_border {
                    boundary.push((cx as i32, cy as i32));
                }
            }
            if count < 4 || boundary.len() < 3 {
                continue;
            }
            let rect = min_area_rect(&boundary);
            if rect.short_side() < MIN_SIZE {
                continue;
            }
            if rect_mean_score(prob, pw, ph, rect) < BOX_THRESHOLD {
                continue;
            }
            let expanded = rect.expand(UNCLIP_RATIO);
            if expanded.short_side() < MIN_SIZE + 2.0 {
                continue;
            }
            if let Some(boxed) =
                Box2D::from_points(expanded.corners().into_iter().map(|(px, py)| {
                    (
                        (px * sx).round().clamp(0.0, orig_w as f32),
                        (py * sy).round().clamp(0.0, orig_h as f32),
                    )
                }))
                && boxed.x1 > boxed.x0
                && boxed.y1 > boxed.y0
            {
                out.push(boxed);
            }
        }
    }
    out
}

fn rect_mean_score(prob: &[f32], pw: usize, ph: usize, rect: OrientedRect) -> f32 {
    let Some(bounds) = Box2D::from_points(rect.corners()) else {
        return 0.0;
    };
    let x0 = (bounds.x0.floor() as isize).clamp(0, (pw - 1) as isize) as usize;
    let x1 = (bounds.x1.ceil() as isize).clamp(0, (pw - 1) as isize) as usize;
    let y0 = (bounds.y0.floor() as isize).clamp(0, (ph - 1) as isize) as usize;
    let y1 = (bounds.y1.ceil() as isize).clamp(0, (ph - 1) as isize) as usize;

    let mut sum = 0.0_f32;
    let mut n = 0_usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            if rect.contains(x as f32, y as f32) {
                sum += prob[y * pw + x];
                n += 1;
            }
        }
    }
    if n > 0 { sum / n as f32 } else { 0.0 }
}

fn min_area_rect(points: &[(i32, i32)]) -> OrientedRect {
    let hull = convex_hull(points);
    if hull.len() <= 2 {
        let bounds = Box2D::from_points(points.iter().map(|&(x, y)| (x as f32, y as f32)))
            .unwrap_or(Box2D::new(0.0, 0.0, 0.0, 0.0));
        return OrientedRect {
            cx: bounds.cx(),
            cy: bounds.cy(),
            ux: 1.0,
            uy: 0.0,
            half_u: 0.5 * bounds.width(),
            half_v: 0.5 * bounds.height(),
        };
    }

    let mut best_area = f32::INFINITY;
    let mut best = OrientedRect {
        cx: 0.0,
        cy: 0.0,
        ux: 1.0,
        uy: 0.0,
        half_u: 0.0,
        half_v: 0.0,
    };
    let m = hull.len();
    for i in 0..m {
        let p0 = hull[i];
        let p1 = hull[(i + 1) % m];
        let ex = (p1.0 - p0.0) as f32;
        let ey = (p1.1 - p0.1) as f32;
        let len = ex.hypot(ey);
        if len < 1e-6 {
            continue;
        }
        let ux = ex / len;
        let uy = ey / len;
        let vx = -uy;
        let vy = ux;

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &(hx, hy) in &hull {
            let pu = hx as f32 * ux + hy as f32 * uy;
            let pv = hx as f32 * vx + hy as f32 * vy;
            min_u = min_u.min(pu);
            max_u = max_u.max(pu);
            min_v = min_v.min(pv);
            max_v = max_v.max(pv);
        }
        let area = (max_u - min_u) * (max_v - min_v);
        if area < best_area {
            best_area = area;
            let center_u = f32::midpoint(min_u, max_u);
            let center_v = f32::midpoint(min_v, max_v);
            best = OrientedRect {
                cx: center_u * ux + center_v * vx,
                cy: center_u * uy + center_v * vy,
                ux,
                uy,
                half_u: 0.5 * (max_u - min_u),
                half_v: 0.5 * (max_v - min_v),
            };
        }
    }
    best
}

fn cross(o: (i32, i32), a: (i32, i32), b: (i32, i32)) -> i64 {
    i64::from(a.0 - o.0) * i64::from(b.1 - o.1) - i64::from(a.1 - o.1) * i64::from(b.0 - o.0)
}

fn convex_hull(points: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let mut pts = points.to_vec();
    pts.sort_unstable();
    pts.dedup();
    if pts.len() <= 2 {
        return pts;
    }
    let mut lower: Vec<(i32, i32)> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(i32, i32)> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

#[cfg(test)]
mod tests {
    use image::Luma;

    use super::*;

    #[test]
    fn prob_map_extracts_expanded_line_box() {
        let (pw, ph) = (128, 128);
        let mut prob = vec![0.0_f32; pw * ph];
        for y in 40..50 {
            for x in 20..100 {
                prob[y * pw + x] = 0.9;
            }
        }
        let boxes = boxes_from_prob_map(&prob, pw, ph, 256, 256);
        assert_eq!(boxes.len(), 1);
        let b = boxes[0];
        assert!(b.x0 < 40.0 && b.x1 > 200.0);
        assert!(b.y0 < 80.0 && b.y1 > 100.0);
    }

    #[test]
    fn small_height_unscale_keeps_exact_coordinates_when_padded_exceeds_small() {
        // For height=155, padded height is 171 > SMALL (160) so prepare_small_image clamps to 1.0.
        let near_threshold = GrayImage::new(900, 155);
        let (big, sx, sy) = prepare_small_image(&near_threshold).unwrap();
        assert_eq!(
            (big.width(), big.height()),
            (900 + 2 * MARGIN as u32, 155 + 2 * MARGIN as u32)
        );
        assert!((sx - 1.0).abs() < 1e-6 && (sy - 1.0).abs() < 1e-6);
        let detected = vec![Box2D::new(
            10.0 + MARGIN as f32,
            20.0 + MARGIN as f32,
            850.0 + MARGIN as f32,
            60.0 + MARGIN as f32,
        )];
        assert_eq!(
            unscale_small_boxes(detected, sx, sy, 900, 155),
            vec![Box2D::new(10.0, 20.0, 850.0, 60.0)]
        );

        // For height=50, prepare_small_image zooms up and unscaling round-trips back accurately.
        let short = GrayImage::new(300, 50);
        let (zoomed, zsx, zsy) = prepare_small_image(&short).unwrap();
        assert!(zoomed.height() >= SMALL as u32 && zsx > 2.0 && zsy > 2.0);
        let scaled_box = Box2D::new(
            (15.0 + MARGIN as f32) * zsx,
            (10.0 + MARGIN as f32) * zsy,
            (280.0 + MARGIN as f32) * zsx,
            (40.0 + MARGIN as f32) * zsy,
        );
        let round_tripped = unscale_small_boxes(vec![scaled_box], zsx, zsy, 300, 50);
        assert_eq!(round_tripped.len(), 1);
        assert!((round_tripped[0].x0 - 15.0).abs() < 1e-3);
        assert!((round_tripped[0].y0 - 10.0).abs() < 1e-3);
        assert!((round_tripped[0].x1 - 280.0).abs() < 1e-3);
        assert!((round_tripped[0].y1 - 40.0).abs() < 1e-3);
    }

    #[test]
    fn prob_map_filters_weak_and_tiny_components_and_handles_tilted_line() {
        let (pw, ph) = (128, 128);
        let mut prob = vec![0.0_f32; pw * ph];
        // Tiny 2x2 dot (smaller than MIN_SIZE = 3)
        for y in 5..7 {
            for x in 5..7 {
                prob[y * pw + x] = 0.95;
            }
        }
        // Weak component (above THRESHOLD 0.3, below BOX_THRESHOLD 0.6)
        for y in 15..25 {
            for x in 10..60 {
                prob[y * pw + x] = 0.45;
            }
        }
        // Tilted strong bar
        for i in 0..50 {
            let x = 25 + i;
            let y = 60 + i / 3;
            for dy in 0..6 {
                prob[(y + dy) * pw + x] = 0.9;
            }
        }
        let boxes = boxes_from_prob_map(&prob, pw, ph, 128, 128);
        assert_eq!(boxes.len(), 1);
        assert!(boxes[0].x0 < 25.0 && boxes[0].x1 > 74.0);
        assert!(boxes[0].y0 < 60.0 && boxes[0].y1 > 80.0);
    }

    #[test]
    fn preprocess_db_handles_oversized_backing_buffer() {
        let oversized = GrayImage::from_raw(64, 64, vec![200_u8; 64 * 64 + 1]).unwrap();
        let (rh, rw, data) = preprocess_db(&oversized);
        assert_eq!((rh, rw, data.len()), (64, 64, 3 * 64 * 64));
    }

    #[test]
    fn extreme_wide_strip_does_not_zoom_or_oom_in_detector_preprocessing() {
        // Wide short strip within memory budget (1800x42) must still zoom up to SMALL height.
        let wide_short = GrayImage::from_pixel(1_800, 42, Luma([255]));
        let (zoomed, zsx, zsy) = prepare_small_image(&wide_short).unwrap();
        assert_eq!(zoomed.height(), SMALL as u32);
        assert!(zsx > 2.5 && zsy > 2.5);

        // Pathological 2_000_000x2 strip exceeds zoom budget and falls back cleanly without OOM.
        let wide = GrayImage::from_pixel(2_000_000, 2, Luma([255]));
        let (prepared, sx, sy) = prepare_small_image(&wide).unwrap();
        assert!((sx - 1.0).abs() < 1e-6 && (sy - 1.0).abs() < 1e-6);
        let (rh, rw, data) = preprocess_db(&prepared);
        assert_eq!((rh, rw, data.len()), (32, LONG_SIDE, 3 * 32 * LONG_SIDE));
    }

    #[test]
    fn db_target_size_matches_python_f64_ties_to_even_rounding() {
        // 1024x768 -> ratio 960/1024 = 0.9375 -> 720/32 = 22.5 -> ties-to-even 22 * 32 = 704.
        assert_eq!(db_target_size(1024, 768), (704, 960));
        // 464x352 -> 464/32 = 14.5 -> ties-to-even 14 * 32 = 448.
        assert_eq!(db_target_size(464, 352), (352, 448));
        // 496x352 -> 496/32 = 15.5 -> ties-to-even 16 * 32 = 512.
        assert_eq!(db_target_size(496, 352), (352, 512));
        // Tiny side clamps to minimum stride 32.
        assert_eq!(db_target_size(10, 10), (32, 32));
    }
}
