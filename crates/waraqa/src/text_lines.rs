//! Pure-Rust `DBNet` text-line detector (`book/lines.onnx`, PP-OCRv5 mobile, Apache-2.0).
//!
//! Replaces `OpenCV` + pyclipper with exact pure-Rust 8-connected components, Andrew's
//! monotone chain convex hull, rotating calipers minimum-area rectangle, and
//! analytically exact oriented-rectangle unclip expansion.

use std::collections::VecDeque;

use image::{GrayImage, imageops::FilterType};
use ort::{session::Session, value::Tensor};

use crate::error::{Error, Result};
use crate::order::Box2D;
use crate::preprocess::pad_replicate;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const SMALL: usize = 160;
const MAX_ZOOM: f32 = 4.0;
const MARGIN: usize = 8;

/// `DBNet` post-processing thresholds matching `waraqa.book.text_lines.DBSettings`.
#[derive(Clone, Copy, Debug)]
pub struct DbSettings {
    /// Target long side before rounding to multiples of 32.
    pub long_side: usize,
    /// Binary probability threshold for connected components.
    pub threshold: f32,
    /// Minimum mean probability score inside the minimum-area bounding box.
    pub box_threshold: f32,
    /// Polygon expansion ratio (`distance = area * unclip_ratio / perimeter`).
    pub unclip_ratio: f32,
    /// Maximum number of candidate components inspected per page.
    pub max_candidates: usize,
    /// Minimum short side in probability-map pixels.
    pub min_size: f32,
}

impl Default for DbSettings {
    fn default() -> Self {
        Self {
            long_side: 960,
            threshold: 0.3,
            box_threshold: 0.6,
            unclip_ratio: 1.5,
            max_candidates: 1000,
            min_size: 3.0,
        }
    }
}

/// Run `DBNet` text-line detection over a grayscale page image.
pub fn detect_lines(
    session: &mut Session,
    input_name: &str,
    gray: &GrayImage,
    settings: DbSettings,
) -> Result<Vec<Box2D>> {
    let (width, height) = (gray.width() as usize, gray.height() as usize);
    if width < 2 || height < 2 {
        return Ok(Vec::new());
    }
    if height >= SMALL {
        return detect_single(session, input_name, gray, settings);
    }

    let padded = pad_replicate(gray, MARGIN);
    let scale = (SMALL as f32 / padded.height() as f32).min(MAX_ZOOM);
    let big = if scale > 1.0 {
        let bw = ((padded.width() as f32 * scale).round() as u32).max(1);
        let bh = ((padded.height() as f32 * scale).round() as u32).max(1);
        image::imageops::resize(&padded, bw, bh, FilterType::CatmullRom)
    } else {
        padded
    };
    let mut boxes = Vec::new();
    for b in detect_single(session, input_name, &big, settings)? {
        let x0 = (b.x0 / scale - MARGIN as f32).max(0.0);
        let y0 = (b.y0 / scale - MARGIN as f32).max(0.0);
        let x1 = (b.x1 / scale - MARGIN as f32).min(width as f32);
        let y1 = (b.y1 / scale - MARGIN as f32).min(height as f32);
        if x1 - x0 >= 2.0 && y1 - y0 >= 2.0 {
            boxes.push(Box2D::new(x0, y0, x1, y1));
        }
    }
    Ok(boxes)
}

fn detect_single(
    session: &mut Session,
    input_name: &str,
    gray: &GrayImage,
    settings: DbSettings,
) -> Result<Vec<Box2D>> {
    let (width, height) = (gray.width() as usize, gray.height() as usize);
    let (rh, rw, data) = preprocess_db(gray, settings.long_side);
    let input = Tensor::from_array(([1_usize, 3, rh, rw], data))
        .map_err(|e| Error::Inference(e.to_string()))?;
    let outputs = session
        .run(ort::inputs![input_name => &input])
        .map_err(|e| Error::Inference(e.to_string()))?;
    let (shape, prob) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| Error::Inference(e.to_string()))?;
    if shape.len() != 4 || shape[0] != 1 || shape[1] != 1 {
        return Err(Error::Inference(format!(
            "unexpected DBNet output shape: {shape:?}"
        )));
    }
    let ph = shape[2] as usize;
    let pw = shape[3] as usize;
    if prob.len() != ph * pw {
        return Err(Error::Inference(
            "DBNet output tensor length mismatch".into(),
        ));
    }
    Ok(boxes_from_prob_map(prob, pw, ph, width, height, settings))
}

fn preprocess_db(gray: &GrayImage, long_side: usize) -> (usize, usize, Vec<f32>) {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let max_side = w.max(h);
    let ratio = if max_side > long_side {
        long_side as f32 / max_side as f32
    } else {
        1.0
    };
    let rh = ((((h as f32 * ratio).floor() / 32.0).round() as usize) * 32).max(32);
    let rw = ((((w as f32 * ratio).floor() / 32.0).round() as usize) * 32).max(32);
    let resized = if rh == h && rw == w {
        gray.clone()
    } else {
        image::imageops::resize(gray, rw as u32, rh as u32, FilterType::Triangle)
    };
    let plane = rh * rw;
    let mut out = vec![0.0_f32; 3 * plane];
    let raw = resized.as_raw();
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
    /// Unit vector along local axis U (width direction).
    ux: f32,
    uy: f32,
    /// Half-extents along U and V (V = (-uy, ux)).
    half_u: f32,
    half_v: f32,
}

impl OrientedRect {
    fn short_side(self) -> f32 {
        (2.0 * self.half_u).min(2.0 * self.half_v)
    }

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

/// Extract axis-aligned line boxes from a `DBNet` probability map.
pub fn boxes_from_prob_map(
    prob: &[f32],
    pw: usize,
    ph: usize,
    orig_w: usize,
    orig_h: usize,
    settings: DbSettings,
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
            if visited[start] || prob[start] <= settings.threshold {
                continue;
            }
            if candidates >= settings.max_candidates {
                return out;
            }
            candidates += 1;

            // Flood-fill 8-connected component, retaining boundary pixels for fast convex hull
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
                        if prob[nidx] <= settings.threshold {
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
            if rect.short_side() < settings.min_size {
                continue;
            }
            if rect_mean_score(prob, pw, ph, rect) < settings.box_threshold {
                continue;
            }
            let expanded = rect.expand(settings.unclip_ratio);
            if expanded.short_side() < settings.min_size + 2.0 {
                continue;
            }
            let corners = expanded.corners();
            let mut bx0 = f32::INFINITY;
            let mut by0 = f32::INFINITY;
            let mut bx1 = f32::NEG_INFINITY;
            let mut by1 = f32::NEG_INFINITY;
            for (px, py) in corners {
                let ox = (px * sx).round().clamp(0.0, orig_w as f32);
                let oy = (py * sy).round().clamp(0.0, orig_h as f32);
                bx0 = bx0.min(ox);
                by0 = by0.min(oy);
                bx1 = bx1.max(ox);
                by1 = by1.max(oy);
            }
            if bx1 > bx0 && by1 > by0 {
                out.push(Box2D::new(bx0, by0, bx1, by1));
            }
        }
    }
    out
}

fn rect_mean_score(prob: &[f32], pw: usize, ph: usize, rect: OrientedRect) -> f32 {
    let corners = rect.corners();
    let x0 = (corners
        .iter()
        .map(|c| c.0)
        .fold(f32::INFINITY, f32::min)
        .floor() as isize)
        .clamp(0, (pw - 1) as isize) as usize;
    let x1 = (corners
        .iter()
        .map(|c| c.0)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as isize)
        .clamp(0, (pw - 1) as isize) as usize;
    let y0 = (corners
        .iter()
        .map(|c| c.1)
        .fold(f32::INFINITY, f32::min)
        .floor() as isize)
        .clamp(0, (ph - 1) as isize) as usize;
    let y1 = (corners
        .iter()
        .map(|c| c.1)
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil() as isize)
        .clamp(0, (ph - 1) as isize) as usize;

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

/// Compute the convex hull (Andrew's monotone chain) and exact minimum-area enclosing rectangle.
fn min_area_rect(points: &[(i32, i32)]) -> OrientedRect {
    let hull = convex_hull(points);
    if hull.len() <= 2 {
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(x, y) in points {
            min_x = min_x.min(x as f32);
            max_x = max_x.max(x as f32);
            min_y = min_y.min(y as f32);
            max_y = max_y.max(y as f32);
        }
        return OrientedRect {
            cx: f32::midpoint(min_x, max_x),
            cy: f32::midpoint(min_y, max_y),
            ux: 1.0,
            uy: 0.0,
            half_u: 0.5 * (max_x - min_x),
            half_v: 0.5 * (max_y - min_y),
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
        let boxes = boxes_from_prob_map(&prob, pw, ph, 256, 256, DbSettings::default());
        assert_eq!(boxes.len(), 1);
        let b = boxes[0];
        assert!(b.x0 < 40.0 && b.x1 > 200.0);
        assert!(b.y0 < 80.0 && b.y1 > 100.0);
    }
}
