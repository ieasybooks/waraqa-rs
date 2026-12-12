//! Image preprocessing matching Waraqa's training and Python inference pipelines.
//!
//! Includes grayscale conversion with white alpha compositing, dark-mode inversion,
//! uneven-paper flattening, contrast stretching, exact area-averaged downscaling /
//! bicubic upscaling, neighbor-safe page line cropping, and single-line auto-cropping.

use std::collections::VecDeque;

#[cfg(test)]
use image::Luma;
use image::{DynamicImage, GrayImage, imageops::FilterType};

use crate::order::Box2D;

/// Default trained line height in pixels (used if model metadata omits `line_height`).
pub const DEFAULT_LINE_HEIGHT: usize = 64;
/// Default maximum line width in pixels (512 CTC steps at 4x horizontal stride).
pub const DEFAULT_MAX_WIDTH: usize = 2048;

const UNEVEN: f32 = 40.0;
const INK_LEVEL: f32 = 0.5;
const GROW: f32 = 0.35;
const GAP: f32 = 0.18;
const FAINT: f32 = 100.0;
const FINDER_INK: f32 = 0.6;

/// Convert any decoded image into 8-bit grayscale, compositing alpha onto white paper.
pub fn to_gray(image: &DynamicImage) -> GrayImage {
    match image {
        DynamicImage::ImageLuma8(g) => g.clone(),
        DynamicImage::ImageRgba8(_)
        | DynamicImage::ImageLumaA8(_)
        | DynamicImage::ImageRgba16(_)
        | DynamicImage::ImageLumaA16(_)
        | DynamicImage::ImageRgba32F(_) => {
            let rgba = image.to_rgba8();
            let (width, height) = rgba.dimensions();
            let mut out = GrayImage::new(width, height);
            for (dst, px) in out.as_mut().iter_mut().zip(rgba.pixels()) {
                let alpha = f32::from(px[3]) / 255.0;
                let red = f32::from(px[0]) * alpha + 255.0 * (1.0 - alpha);
                let green = f32::from(px[1]) * alpha + 255.0 * (1.0 - alpha);
                let blue = f32::from(px[2]) * alpha + 255.0 * (1.0 - alpha);
                *dst = (0.299 * red + 0.587 * green + 0.114 * blue)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            out
        }
        _ => image.to_luma8(),
    }
}

/// Rotate a grayscale image counter-clockwise by 90° (`PIL.Image.ROTATE_90`).
pub fn rotate_ccw_90(gray: &GrayImage) -> GrayImage {
    image::imageops::rotate270(gray)
}

/// Rotate a grayscale image clockwise by 90° (`PIL.Image.ROTATE_270`).
pub fn rotate_cw_90(gray: &GrayImage) -> GrayImage {
    image::imageops::rotate90(gray)
}

/// Histogram-exact percentile in `[0, 100]` over an 8-bit slice (linear interpolation).
pub fn percentile_u8(pixels: &[u8], pct: f32) -> f32 {
    if pixels.is_empty() {
        return 0.0;
    }
    let mut hist = [0_usize; 256];
    for &v in pixels {
        hist[usize::from(v)] += 1;
    }
    let pos = (pct / 100.0) * (pixels.len() - 1) as f32;
    let lo_idx = pos.floor() as usize;
    let hi_idx = pos.ceil() as usize;
    let frac = pos - lo_idx as f32;
    let lo_val = f32::from(hist_nth(&hist, lo_idx));
    let hi_val = f32::from(hist_nth(&hist, hi_idx));
    lo_val * (1.0 - frac) + hi_val * frac
}

fn hist_nth(hist: &[usize; 256], mut target: usize) -> u8 {
    for (v, &count) in hist.iter().enumerate() {
        if target < count {
            return v as u8;
        }
        target -= count;
    }
    255
}

/// Dark text on light paper: invert dark mode, flatten uneven lighting, stretch faint print.
pub fn normalize_contrast(gray: &GrayImage, gentle: bool) -> GrayImage {
    let (w, h) = gray.dimensions();
    if w.min(h) < 4 {
        return gray.clone();
    }
    let mut cur = gray.clone();
    if is_dark(&cur) {
        for p in cur.as_mut() {
            *p = 255 - *p;
        }
    }
    if w.min(h) >= 8 {
        let paper = estimate_paper(&cur);
        let p_lo = percentile_u8(paper.as_raw(), 5.0);
        let p_hi = percentile_u8(paper.as_raw(), 95.0);
        if !gentle || (p_hi - p_lo > UNEVEN) {
            for (dst, &bg) in cur.as_mut().iter_mut().zip(paper.as_raw()) {
                let denom = f32::from(bg.max(1));
                *dst = (f32::from(*dst) / denom * 255.0).clamp(0.0, 255.0) as u8;
            }
        }
    }
    let lo = percentile_u8(cur.as_raw(), 1.0);
    let hi = percentile_u8(cur.as_raw(), 99.0);
    if !gentle || (hi - lo < FAINT) {
        stretch_in_place(&mut cur, lo, hi);
    }
    cur
}

fn is_dark(gray: &GrayImage) -> bool {
    let lo = percentile_u8(gray.as_raw(), 1.0);
    let hi = percentile_u8(gray.as_raw(), 99.0);
    if hi - lo < 25.0 {
        return false;
    }
    let mid = f32::midpoint(lo, hi);
    let bright = gray
        .as_raw()
        .iter()
        .filter(|&&v| f32::from(v) > mid)
        .count();
    (bright as f32 / gray.as_raw().len().max(1) as f32) < 0.5
}

fn stretch_in_place(gray: &mut GrayImage, lo: f32, hi: f32) {
    if hi - lo < 25.0 {
        return;
    }
    let scale = 255.0 / (hi - lo);
    for p in gray.as_mut() {
        *p = ((f32::from(*p) - lo) * scale).clamp(0.0, 255.0) as u8;
    }
}

/// Paper illumination estimate: morphological closing (dilate then erode) + box blur.
fn estimate_paper(gray: &GrayImage) -> GrayImage {
    let (w, h) = gray.dimensions();
    let k = ((w.min(h) as usize / 3) | 1).max(3);
    let radius = k / 2;
    let dilated = morph_separable(gray, radius, true);
    let closed = morph_separable(&dilated, radius, false);
    box_blur(&closed, radius)
}

/// O(H*W) separable sliding-window dilation (`is_max = true`) or erosion (`is_max = false`)
/// with replicate border handling.
fn morph_separable(src: &GrayImage, radius: usize, is_max: bool) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let raw = src.as_raw();
    let mut tmp = vec![0_u8; w * h];
    let mut deque: VecDeque<(usize, u8)> = VecDeque::with_capacity(2 * radius + 2);

    // Horizontal pass
    for y in 0..h {
        let row = &raw[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        deque.clear();
        let total = w + 2 * radius;
        for step in 0..total {
            let x = step.saturating_sub(radius).min(w - 1);
            let val = row[x];
            while let Some(&(_, back)) = deque.back() {
                if (is_max && back <= val) || (!is_max && back >= val) {
                    deque.pop_back();
                } else {
                    break;
                }
            }
            deque.push_back((step, val));
            if step >= 2 * radius {
                let out_x = step - 2 * radius;
                while let Some(&(idx, _)) = deque.front() {
                    if idx < out_x {
                        deque.pop_front();
                    } else {
                        break;
                    }
                }
                out[out_x] = deque.front().map_or(val, |&(_, v)| v);
            }
        }
    }

    // Vertical pass
    let mut dst = vec![0_u8; w * h];
    for x in 0..w {
        deque.clear();
        let total = h + 2 * radius;
        for step in 0..total {
            let y = step.saturating_sub(radius).min(h - 1);
            let val = tmp[y * w + x];
            while let Some(&(_, back)) = deque.back() {
                if (is_max && back <= val) || (!is_max && back >= val) {
                    deque.pop_back();
                } else {
                    break;
                }
            }
            deque.push_back((step, val));
            if step >= 2 * radius {
                let out_y = step - 2 * radius;
                while let Some(&(idx, _)) = deque.front() {
                    if idx < out_y {
                        deque.pop_front();
                    } else {
                        break;
                    }
                }
                dst[out_y * w + x] = deque.front().map_or(val, |&(_, v)| v);
            }
        }
    }

    GrayImage::from_raw(w as u32, h as u32, dst).expect("matching buffer size")
}

/// O(H*W) separable box blur with replicate border handling.
fn box_blur(src: &GrayImage, radius: usize) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let k = (2 * radius + 1) as u32;
    let raw = src.as_raw();
    let mut tmp = vec![0_u32; w * h];

    for y in 0..h {
        let row = &raw[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        let mut sum: u32 = u32::from(row[0]) * (radius as u32 + 1);
        for dx in 1..=radius {
            sum += u32::from(row[dx.min(w - 1)]);
        }
        out[0] = sum;
        for (x, slot) in out.iter_mut().enumerate().take(w).skip(1) {
            let add_x = (x + radius).min(w - 1);
            let sub_x = x.saturating_sub(radius + 1);
            sum = sum + u32::from(row[add_x]) - u32::from(row[sub_x]);
            *slot = sum;
        }
    }

    let area = k * k;
    let mut dst = vec![0_u8; w * h];
    for x in 0..w {
        let mut sum: u32 = tmp[x] * (radius as u32 + 1);
        for dy in 1..=radius {
            sum += tmp[dy.min(h - 1) * w + x];
        }
        dst[x] = ((sum + area / 2) / area).min(255) as u8;
        for y in 1..h {
            let add_y = (y + radius).min(h - 1);
            let sub_y = y.saturating_sub(radius + 1);
            sum = sum + tmp[add_y * w + x] - tmp[sub_y * w + x];
            dst[y * w + x] = ((sum + area / 2) / area).min(255) as u8;
        }
    }

    GrayImage::from_raw(w as u32, h as u32, dst).expect("matching buffer size")
}

/// Scale a grayscale line crop to `line_height`, converting ink to `1.0` and paper to `0.0`.
///
/// Uses exact box-area averaging when downscaling (`h >= line_height`) and bicubic
/// (`CatmullRom`) when upscaling (`h < line_height`), matching `OpenCV` `INTER_AREA` / `INTER_CUBIC`.
pub fn scale_to_height(
    gray: &GrayImage,
    line_height: usize,
    max_width: usize,
) -> (usize, Vec<f32>) {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let new_w =
        ((w as f64 * line_height as f64 / h.max(1) as f64).round() as usize).clamp(8, max_width);
    let resized = if h < line_height {
        image::imageops::resize(
            gray,
            new_w as u32,
            line_height as u32,
            FilterType::CatmullRom,
        )
    } else {
        resize_area_gray(gray, new_w, line_height)
    };
    let ink: Vec<f32> = resized
        .as_raw()
        .iter()
        .map(|&v| 1.0 - f32::from(v) / 255.0)
        .collect();
    (new_w, ink)
}

/// Exact area-averaged downsampler (equivalent to `cv2.INTER_AREA`) preserving thin Arabic strokes.
fn resize_area_gray(src: &GrayImage, dst_w: usize, dst_h: usize) -> GrayImage {
    let (src_w, src_h) = (src.width() as usize, src.height() as usize);
    if src_w == dst_w && src_h == dst_h {
        return src.clone();
    }
    let raw = src.as_raw();
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let mut out = vec![0_u8; dst_w * dst_h];

    for dy in 0..dst_h {
        let sy0 = dy as f32 * scale_y;
        let sy1 = (dy + 1) as f32 * scale_y;
        let iy0 = (sy0.floor() as usize).min(src_h - 1);
        let iy1 = (sy1.ceil() as usize).min(src_h).max(iy0 + 1);
        for dx in 0..dst_w {
            let sx0 = dx as f32 * scale_x;
            let sx1 = (dx + 1) as f32 * scale_x;
            let ix0 = (sx0.floor() as usize).min(src_w - 1);
            let ix1 = (sx1.ceil() as usize).min(src_w).max(ix0 + 1);

            let mut acc = 0.0_f32;
            let mut weight = 0.0_f32;
            for iy in iy0..iy1 {
                let wy = ((iy + 1) as f32).min(sy1) - (iy as f32).max(sy0);
                let wy = wy.max(0.0);
                let row = &raw[iy * src_w..(iy + 1) * src_w];
                for (ix, &pixel) in row.iter().enumerate().take(ix1).skip(ix0) {
                    let wx = ((ix + 1) as f32).min(sx1) - (ix as f32).max(sx0);
                    let w_xy = wy * wx.max(0.0);
                    acc += f32::from(pixel) * w_xy;
                    weight += w_xy;
                }
            }
            let val = if weight > 0.0 { acc / weight } else { 255.0 };
            out[dy * dst_w + dx] = val.round().clamp(0.0, 255.0) as u8;
        }
    }
    GrayImage::from_raw(dst_w as u32, dst_h as u32, out).expect("matching buffer size")
}

/// Neighbor-safe line crop with training-matched margins (`analyze.py:line_crop`).
pub fn line_crop(gray: &GrayImage, b: Box2D, neighbors: &[Box2D]) -> GrayImage {
    let (width, height) = (gray.width() as usize, gray.height() as usize);
    let h = b.height().max(4.0);
    let cy_b = b.cy();

    let mut top_limit = 0.0_f32;
    let mut bot_limit = height as f32;
    for &nb in neighbors {
        if nb == b || nb.x1.min(b.x1) - nb.x0.max(b.x0) <= 0.0 {
            continue;
        }
        let cy_n = nb.cy();
        if cy_n < cy_b {
            top_limit = top_limit.max(f32::midpoint(nb.y1, b.y0).min(b.y0 + 0.12 * h));
        } else if cy_n > cy_b {
            bot_limit = bot_limit.min(f32::midpoint(b.y1, nb.y0).max(b.y1 - 0.12 * h));
        }
    }

    let mut sx0 = ((b.x0 - 0.25 * h).round() as isize).clamp(0, width as isize) as usize;
    let mut sx1 = ((b.x1 + 0.25 * h).round() as isize).clamp(0, width as isize) as usize;
    let mut sy0 =
        (top_limit.max(b.y0 - 0.14 * h).round() as isize).clamp(0, height as isize) as usize;
    let mut sy1 =
        (bot_limit.min(b.y1 + 0.14 * h).round() as isize).clamp(0, height as isize) as usize;

    if sy1 <= sy0 {
        sy0 = (b.y0.round() as isize).clamp(0, height.saturating_sub(1) as isize) as usize;
        sy1 = (b.y1.round() as isize).clamp((sy0 + 1) as isize, height as isize) as usize;
    }
    if sx1 <= sx0 {
        sx0 = (b.x0.round() as isize).clamp(0, width.saturating_sub(1) as isize) as usize;
        sx1 = (b.x1.round() as isize).clamp((sx0 + 1) as isize, width as isize) as usize;
    }

    let crop = crop_gray(gray, sx0, sy0, sx1, sy1);
    if crop.width() == 0 || crop.height() == 0 {
        return crop;
    }

    let pad_t = (sy0 as isize - (b.y0 - 0.18 * h).round() as isize).max(0) as usize;
    let pad_b = ((b.y1 + 0.18 * h).round() as isize - sy1 as isize).max(0) as usize;
    let pad_l = (sx0 as isize - (b.x0 - 0.35 * h).round() as isize).max(0) as usize;
    let pad_r = ((b.x1 + 0.35 * h).round() as isize - sx1 as isize).max(0) as usize;

    if pad_t > 0 || pad_b > 0 || pad_l > 0 || pad_r > 0 {
        let paper = percentile_u8(crop.as_raw(), 90.0) as u8;
        pad_constant(&crop, pad_t, pad_b, pad_l, pad_r, paper)
    } else {
        crop
    }
}

pub(crate) fn crop_gray(gray: &GrayImage, x0: usize, y0: usize, x1: usize, y1: usize) -> GrayImage {
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    let stride = gray.width() as usize;
    let raw = gray.as_raw();
    let mut out = vec![0_u8; w * h];
    for row in 0..h {
        let src_start = (y0 + row) * stride + x0;
        out[row * w..(row + 1) * w].copy_from_slice(&raw[src_start..src_start + w]);
    }
    GrayImage::from_raw(w as u32, h as u32, out).expect("matching crop size")
}

pub(crate) fn pad_constant(
    src: &GrayImage,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    fill: u8,
) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let nw = w + left + right;
    let nh = h + top + bottom;
    let mut out = vec![fill; nw * nh];
    let raw = src.as_raw();
    for y in 0..h {
        let dst_start = (top + y) * nw + left;
        out[dst_start..dst_start + w].copy_from_slice(&raw[y * w..(y + 1) * w]);
    }
    GrayImage::from_raw(nw as u32, nh as u32, out).expect("matching padded size")
}

/// Callback signature for optional `DBNet` line detection during single-snippet splitting.
pub type LineFinder<'a> = &'a mut dyn FnMut(&GrayImage) -> crate::Result<Vec<Box2D>>;

/// Auto-crop a single text line (or short multi-line snippet), matching `ocr.py:line_crops`.
#[allow(clippy::too_many_lines)]
pub fn line_crops(
    gray: &GrayImage,
    split: bool,
    finder: Option<LineFinder<'_>>,
) -> crate::Result<Vec<GrayImage>> {
    let g = normalize_contrast(gray, false);
    let read = normalize_contrast(gray, true);
    let (width, height) = (g.width() as usize, g.height() as usize);
    let min_v = g.as_raw().iter().copied().min().unwrap_or(0);
    let max_v = g.as_raw().iter().copied().max().unwrap_or(0);
    if width.min(height) < 4 || max_v.saturating_sub(min_v) < 25 {
        return Ok(vec![read]);
    }

    let blurred = if width.min(height) < 36 {
        g.clone()
    } else {
        median_3x3(&g)
    };
    let otsu = f32::from(otsu_threshold(&blurred));
    let lo = f32::from(blurred.as_raw().iter().copied().min().unwrap_or(0));
    let hi = percentile_u8(blurred.as_raw(), 99.0);
    let strict = otsu.min(lo + INK_LEVEL * (hi - lo));
    let loose = otsu.min(lo + 0.8 * (hi - lo));

    let seeds: Vec<bool> = blurred
        .as_raw()
        .iter()
        .map(|&v| f32::from(v) <= strict)
        .collect();
    let strict_mask: Vec<bool> = g.as_raw().iter().map(|&v| f32::from(v) <= strict).collect();
    let ink = joined_components(&strict_mask, &seeds, width, height);
    let loose_mask: Vec<bool> = g.as_raw().iter().map(|&v| f32::from(v) <= loose).collect();
    let soft = joined_components(&loose_mask, &ink, width, height);

    let mut bands = text_bands(&ink, width, height);
    if split && let Some(detect_fn) = finder {
        let boxes = detect_fn(&g)?;
        let rows = finder_rows(&boxes, &ink, width, height);
        if rows.len() > bands.len() && ink_in_boxes(&boxes, &ink, width, height) >= FINDER_INK {
            bands = rows;
        }
    }
    if bands.is_empty() {
        return Ok(vec![read]);
    }
    if !split || bands.len() == 1 {
        let best = *bands
            .iter()
            .max_by_key(|&&(a, b)| b.saturating_sub(a))
            .expect("non-empty bands");
        bands = vec![best];
    }

    let mut crops = Vec::with_capacity(bands.len());
    for (i, &(top, bottom)) in bands.iter().enumerate() {
        let mut first_col: Option<usize> = None;
        let mut last_col: usize = 0;
        for x in 0..width {
            if (top..bottom).any(|y| ink[y * width + x]) {
                if first_col.is_none() {
                    first_col = Some(x);
                }
                last_col = x;
            }
        }
        let Some(c0) = first_col else { continue };
        let c1 = last_col + 1;
        let th = (bottom - top) as f32;
        let up = if i > 0 {
            usize::midpoint(bands[i - 1].1, top)
        } else {
            0
        };
        let down = if i + 1 < bands.len() {
            usize::midpoint(bottom, bands[i + 1].0)
        } else {
            height
        };
        let grow = (GROW * th).round().max(1.0) as usize;
        let mut left = c0;
        let mut right = c1;
        let need = (0.003 * (right - left) as f32).max(1.0);
        let mut t = top;
        let mut b = bottom;
        let min_t = up.max(top.saturating_sub(grow));
        let max_b = down.min(bottom + grow);

        while t > min_t
            && ((left..right).filter(|&x| soft[(t - 1) * width + x]).count() as f32) >= need
        {
            t -= 1;
        }
        while b < max_b && ((left..right).filter(|&x| soft[b * width + x]).count() as f32) >= need {
            b += 1;
        }
        let min_l = c0.saturating_sub(grow);
        let max_r = width.min(c1 + grow);
        while left > min_l && (t..b).any(|y| soft[y * width + (left - 1)]) {
            left -= 1;
        }
        while right < max_r && (t..b).any(|y| soft[y * width + right]) {
            right += 1;
        }

        let th_final = (b - t) as f32;
        let pv = (0.2 * th_final).round().max(2.0) as isize;
        let ph = (0.4 * th_final).round().max(2.0) as isize;
        let y0_want = t as isize - pv;
        let y1_want = b as isize + pv;
        let x0_want = left as isize - ph;
        let x1_want = right as isize + ph;
        let y0 = y0_want.max(up as isize) as usize;
        let y1 = y1_want.min(down as isize) as usize;
        let x0 = x0_want.max(0) as usize;
        let x1 = x1_want.min(width as isize) as usize;

        let mut crop = crop_gray(&read, x0, y0, x1, y1);
        let pad_t = if i == 0 {
            (y0 as isize - y0_want).max(0) as usize
        } else {
            0
        };
        let pad_b = if i + 1 == bands.len() {
            (y1_want - y1 as isize).max(0) as usize
        } else {
            0
        };
        let pad_l = (x0 as isize - x0_want).max(0) as usize;
        let pad_r = (x1_want - x1 as isize).max(0) as usize;
        if crop.width() > 0
            && crop.height() > 0
            && (pad_t > 0 || pad_b > 0 || pad_l > 0 || pad_r > 0)
        {
            let paper = percentile_u8(crop.as_raw(), 90.0) as u8;
            crop = pad_constant(&crop, pad_t, pad_b, pad_l, pad_r, paper);
        }
        crops.push(crop);
    }

    if crops.is_empty() {
        Ok(vec![read])
    } else {
        Ok(crops)
    }
}

fn median_3x3(src: &GrayImage) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let raw = src.as_raw();
    let mut dst = vec![0_u8; w * h];
    let mut win = [0_u8; 9];
    for y in 0..h {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(h - 1);
        for x in 0..w {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            win[0] = raw[ym1 * w + xm1];
            win[1] = raw[ym1 * w + x];
            win[2] = raw[ym1 * w + xp1];
            win[3] = raw[y * w + xm1];
            win[4] = raw[y * w + x];
            win[5] = raw[y * w + xp1];
            win[6] = raw[yp1 * w + xm1];
            win[7] = raw[yp1 * w + x];
            win[8] = raw[yp1 * w + xp1];
            win.select_nth_unstable(4);
            dst[y * w + x] = win[4];
        }
    }
    GrayImage::from_raw(w as u32, h as u32, dst).expect("matching median buffer")
}

fn otsu_threshold(src: &GrayImage) -> u8 {
    let mut hist = [0_u64; 256];
    for &v in src.as_raw() {
        hist[usize::from(v)] += 1;
    }
    let total = src.as_raw().len() as f64;
    let sum_all: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let mut bg_weight = 0.0_f64;
    let mut sum_bg = 0.0_f64;
    let mut best_var = -1.0_f64;
    let mut best_t = 0_u8;
    for (t, &count) in hist.iter().enumerate() {
        bg_weight += count as f64;
        if bg_weight == 0.0 {
            continue;
        }
        let fg_weight = total - bg_weight;
        if fg_weight == 0.0 {
            break;
        }
        sum_bg += t as f64 * count as f64;
        let bg_mean = sum_bg / bg_weight;
        let fg_mean = (sum_all - sum_bg) / fg_weight;
        let diff = bg_mean - fg_mean;
        let var = bg_weight * fg_weight * diff * diff;
        if var > best_var {
            best_var = var;
            best_t = t as u8;
        }
    }
    best_t
}

/// 8-connected components of `mask` reachable from `seeds`, with flood guard.
fn joined_components(mask: &[bool], seeds: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = seeds.to_vec();
    let mut visited = vec![false; w * h];
    let mut queue = VecDeque::new();
    for i in 0..(w * h) {
        if seeds[i] && mask[i] {
            visited[i] = true;
            queue.push_back(i);
        }
    }
    while let Some(idx) = queue.pop_front() {
        out[idx] = true;
        let y = idx / w;
        let x = idx % w;
        for dy in -1_isize..=1 {
            let ny = y as isize + dy;
            if ny < 0 || ny >= h as isize {
                continue;
            }
            for dx in -1_isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x as isize + dx;
                if nx < 0 || nx >= w as isize {
                    continue;
                }
                let nidx = ny as usize * w + nx as usize;
                if mask[nidx] && !visited[nidx] {
                    visited[nidx] = true;
                    queue.push_back(nidx);
                }
            }
        }
    }
    let out_sum = out.iter().filter(|&&b| b).count();
    let seed_sum = seeds.iter().filter(|&&b| b).count().max(1);
    if (out_sum as f32 / (w * h).max(1) as f32) > 0.3 && out_sum > 3 * seed_sum {
        seeds.to_vec()
    } else {
        out
    }
}

fn text_bands(ink: &[bool], w: usize, h: usize) -> Vec<(usize, usize)> {
    let thresh = (0.003 * w as f32).max(1.0);
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for y in 0..h {
        let count = (0..w).filter(|&x| ink[y * w + x]).count() as f32;
        if count > thresh {
            if start.is_none() {
                start = Some(y);
            }
        } else if let Some(s) = start.take() {
            runs.push((s, y));
        }
    }
    if let Some(s) = start {
        runs.push((s, h));
    }
    if runs.is_empty() {
        return Vec::new();
    }
    let tallest = runs.iter().map(|&(a, b)| b - a).max().unwrap_or(1) as f32;
    let gap_limit = (GAP * tallest).max(1.0);
    let mut joined: Vec<(usize, usize)> = vec![runs[0]];
    for &(a, b) in &runs[1..] {
        let last = joined.last_mut().expect("non-empty");
        if (a.saturating_sub(last.1)) as f32 <= gap_limit {
            last.1 = b;
        } else {
            joined.push((a, b));
        }
    }
    let tallest = joined.iter().map(|&(a, b)| b - a).max().unwrap_or(1) as f32;
    let mut bands: Vec<(usize, usize)> = joined
        .iter()
        .copied()
        .filter(|&(a, b)| (b - a) as f32 >= 0.4 * tallest)
        .collect();
    let mut small: Vec<(usize, usize)> = joined
        .into_iter()
        .filter(|&(a, b)| ((b - a) as f32) < 0.4 * tallest)
        .collect();
    small.sort_by_key(|&(a, b)| std::cmp::Reverse(b - a));
    let mut extra = Vec::new();
    for (a, b) in small {
        if let Some(near) = bands
            .iter_mut()
            .min_by_key(|&&mut (ra, rb)| (a as isize - rb as isize).max(ra as isize - b as isize))
        {
            let dist = (a as isize - near.1 as isize).max(near.0 as isize - b as isize);
            if (dist as f32) <= 0.55 * (near.1 - near.0) as f32 {
                near.0 = near.0.min(a);
                near.1 = near.1.max(b);
            } else if (b - a) as f32 >= 0.25 * tallest {
                extra.push((a, b));
            }
        }
    }
    bands.extend(extra);
    bands.sort_unstable();
    let full: Vec<(usize, usize)> = bands
        .iter()
        .copied()
        .filter(|&(a, b)| !((a == 0 || b == h) && ((b - a) as f32) < 0.75 * tallest))
        .collect();
    if full.is_empty() { bands } else { full }
}

fn ink_in_boxes(boxes: &[Box2D], ink: &[bool], w: usize, h: usize) -> f32 {
    let total = ink.iter().filter(|&&b| b).count();
    if total == 0 {
        return 0.0;
    }
    let mut inside = vec![false; w * h];
    for b in boxes {
        let y0 = (b.y0.max(0.0) as usize).min(h);
        let y1 = (b.y1.ceil().max(0.0) as usize).min(h);
        let x0 = (b.x0.max(0.0) as usize).min(w);
        let x1 = (b.x1.ceil().max(0.0) as usize).min(w);
        for y in y0..y1 {
            for x in x0..x1 {
                inside[y * w + x] = true;
            }
        }
    }
    let hit = ink.iter().zip(&inside).filter(|&(&a, &b)| a && b).count();
    hit as f32 / total as f32
}

fn finder_rows(boxes: &[Box2D], ink: &[bool], w: usize, h: usize) -> Vec<(usize, usize)> {
    let mut sorted = boxes.to_vec();
    sorted.sort_by(|a, b| b.height().total_cmp(&a.height()));
    let mut rows: Vec<(f32, f32)> = Vec::new();
    for b in sorted {
        let mut merged = false;
        for r in &mut rows {
            let ov = r.1.min(b.y1) - r.0.max(b.y0);
            if ov >= 0.5 * (r.1 - r.0).min(b.height()) {
                r.0 = r.0.min(b.y0);
                r.1 = r.1.max(b.y1);
                merged = true;
                break;
            }
        }
        if !merged {
            rows.push((b.y0, b.y1));
        }
    }
    if rows.is_empty() {
        return Vec::new();
    }
    let tallest = rows.iter().map(|&(a, b)| b - a).fold(0.0_f32, f32::max);
    let mut rows: Vec<(f32, f32)> = rows
        .into_iter()
        .filter(|&(a, b)| b - a >= 0.4 * tallest)
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let filtered: Vec<(f32, f32)> = rows
        .iter()
        .copied()
        .filter(|&(a, b)| !((a <= 1.0 || b >= (h - 1) as f32) && b - a < 0.75 * tallest))
        .collect();
    if !filtered.is_empty() {
        rows = filtered;
    }
    let mut cuts = Vec::with_capacity(rows.len() + 1);
    cuts.push(0_usize);
    for pair in rows.windows(2) {
        cuts.push(f32::midpoint(pair[0].1, pair[1].0).round().max(0.0) as usize);
    }
    cuts.push(h);

    let mut out = Vec::new();
    for (idx, &(ra, rb)) in rows.iter().enumerate() {
        let margin = 0.2 * (rb - ra);
        let top = cuts[idx].max((ra - margin).max(0.0) as usize).min(h);
        let bottom = cuts[idx + 1]
            .min((rb + margin).ceil().max(0.0) as usize)
            .min(h);
        let mut first: Option<usize> = None;
        let mut last: usize = 0;
        for y in top..bottom {
            if (0..w).any(|x| ink[y * w + x]) {
                if first.is_none() {
                    first = Some(y);
                }
                last = y;
            }
        }
        if let Some(f) = first {
            out.push((f, last + 1));
        }
    }
    out
}

/// Replicate-border pad helper used for small-image `DBNet` detection.
pub(crate) fn pad_replicate(src: &GrayImage, margin: usize) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let nw = w + 2 * margin;
    let nh = h + 2 * margin;
    let raw = src.as_raw();
    let mut out = vec![0_u8; nw * nh];
    for ny in 0..nh {
        let sy = ny.saturating_sub(margin).min(h - 1);
        for nx in 0..nw {
            let sx = nx.saturating_sub(margin).min(w - 1);
            out[ny * nw + nx] = raw[sy * w + sx];
        }
    }
    GrayImage::from_raw(nw as u32, nh as u32, out).expect("matching replicate pad")
}

/// Blank-pixel helper for unit tests.
#[cfg(test)]
pub(crate) fn solid_gray(w: u32, h: u32, val: u8) -> GrayImage {
    GrayImage::from_pixel(w, h, Luma([val]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_background_inverts_to_light_paper() {
        let mut img = solid_gray(200, 48, 15);
        for y in 16..32 {
            for x in 30..170 {
                img.put_pixel(x, y, Luma([240]));
            }
        }
        let norm = normalize_contrast(&img, false);
        assert!(norm.get_pixel(5, 5)[0] > 200);
        assert!(norm.get_pixel(100, 24)[0] < 60);
    }

    #[test]
    fn neighbor_safe_line_crop_prevents_vertical_bleed() {
        let mut gray = solid_gray(400, 120, 250);
        for y in 24..36 {
            for x in 100..350 {
                gray.put_pixel(x, y, Luma([15]));
            }
        }
        for y in 45..57 {
            for x in 100..350 {
                gray.put_pixel(x, y, Luma([15]));
            }
        }
        let boxes = [
            Box2D::new(100.0, 20.0, 350.0, 40.0),
            Box2D::new(100.0, 41.0, 350.0, 61.0),
        ];
        let crop_a = line_crop(&gray, boxes[0], &boxes);
        let crop_b = line_crop(&gray, boxes[1], &boxes);
        let w_a = crop_a.width() as usize;
        let h_a = crop_a.height() as usize;
        let w_b = crop_b.width() as usize;
        assert!(
            crop_a.as_raw()[(h_a - 1) * w_a..]
                .iter()
                .copied()
                .min()
                .unwrap()
                > 200
        );
        assert!(crop_b.as_raw()[..w_b].iter().copied().min().unwrap() > 200);
    }
}
