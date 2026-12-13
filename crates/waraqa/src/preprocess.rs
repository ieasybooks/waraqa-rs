//! Image preprocessing matching Waraqa's training and Python inference pipelines.

use std::borrow::Cow;

use image::{DynamicImage, GrayImage, Luma, imageops::FilterType};

use crate::error::{Error, Result};
use crate::order::Box2D;

/// Minimum pixel width for a scaled text-line tensor fed into the SVTR reader.
pub(crate) const MIN_LINE_WIDTH: usize = 8;

/// Maximum supported image dimension along a single axis.
pub(crate) const MAX_IMAGE_SIDE: usize = 65_536;
/// Maximum supported pixel count for an input image (64 megapixels).
pub(crate) const MAX_IMAGE_PIXELS: usize = 64_000_000;
/// Maximum pixel count for a padded line crop (~4 MiB grayscale) to prevent quadratic growth.
const MAX_PADDED_CROP_PIXELS: usize = 4_000_000;
/// Maximum `src_w * dst_h` pixels allowed in `image::imageops::resize`'s `Rgba32F` staging buffer
/// (~64 MiB at 16 bytes/pixel).
const MAX_RESIZE_TMP_PIXELS: usize = 4_000_000;

/// Validate that input image dimensions stay within safe checked memory bounds.
pub(crate) fn validate_image_dimensions(width: u32, height: u32) -> Result<()> {
    let w = width as usize;
    let h = height as usize;
    if w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE {
        return Err(Error::InvalidInput(format!(
            "image dimensions {width}x{height} exceed maximum supported side length {MAX_IMAGE_SIDE}"
        )));
    }
    let Some(pixels) = w.checked_mul(h) else {
        return Err(Error::InvalidInput(format!(
            "image dimensions {width}x{height} overflow pixel count"
        )));
    };
    if pixels > MAX_IMAGE_PIXELS {
        return Err(Error::InvalidInput(format!(
            "image pixel count {pixels} ({width}x{height}) exceeds maximum {MAX_IMAGE_PIXELS}"
        )));
    }
    Ok(())
}

const LOW_CONTRAST: f32 = 25.0;
const UNEVEN: f32 = 40.0;
const INK_LEVEL: f32 = 0.5;
const GROW: f32 = 0.35;
const GAP: f32 = 0.18;
const FAINT: f32 = 100.0;
const FINDER_INK: f32 = 0.6;
const MIN_INK_RATIO: f32 = 0.003;

fn bt601_luma(red: f32, green: f32, blue: f32) -> u8 {
    (0.299 * red + 0.587 * green + 0.114 * blue)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
fn u16_to_u8(sample: u16) -> u8 {
    ((u32::from(sample) + 128) / 257) as u8
}

#[inline]
fn f32_to_u8(sample: f32) -> u8 {
    // Match `image::color::FromPrimitive<f32> for u8`: NaN and >= 1.0 map to 1.0, < 0.0 maps to
    // 0.0, and values scale to `[0, 255]` with `.round()`.
    let clamped = if sample < 1.0 { sample.max(0.0) } else { 1.0 };
    (clamped * 255.0).round() as u8
}

#[inline]
fn composite_alpha_u8(channel: u8, alpha: u8) -> f32 {
    let a = f32::from(alpha) / 255.0;
    f32::from(channel) * a + 255.0 * (1.0 - a)
}

fn map_to_gray<P: image::Pixel>(
    width: u32,
    height: u32,
    pixels: impl Iterator<Item = P>,
    f: impl Fn(P) -> u8,
) -> GrayImage {
    let mut out = GrayImage::new(width, height);
    for (dst, px) in out.as_mut().iter_mut().zip(pixels) {
        *dst = f(px);
    }
    out
}

#[inline]
fn rgba_u8_to_gray(r: u8, g: u8, b: u8, a: u8) -> u8 {
    bt601_luma(
        composite_alpha_u8(r, a),
        composite_alpha_u8(g, a),
        composite_alpha_u8(b, a),
    )
}

pub(crate) fn to_gray_cow(image: &DynamicImage) -> Cow<'_, GrayImage> {
    if let DynamicImage::ImageLuma8(g) = image {
        let (width, height) = g.dimensions();
        let expected = (width as usize).saturating_mul(height as usize);
        if g.as_raw().len() == expected {
            return Cow::Borrowed(g);
        }
    }
    Cow::Owned(to_gray(image))
}

/// Convert a decoded image into the 8-bit grayscale representation used by Waraqa,
/// consuming `image` so large color or 16-bit pixel buffers are released immediately.
///
/// Exact-sized [`DynamicImage::ImageLuma8`] buffers are returned without copying.
pub fn into_grayscale(image: DynamicImage) -> GrayImage {
    match image {
        DynamicImage::ImageLuma8(g) => {
            let (width, height) = g.dimensions();
            let expected = (width as usize).saturating_mul(height as usize);
            if g.as_raw().len() == expected {
                return g;
            }
            let mut raw = g.into_raw();
            raw.truncate(expected);
            GrayImage::from_raw(width, height, raw)
                .expect("truncated grayscale buffer matches dimensions")
        }
        other => to_gray(&other),
    }
}

pub(crate) fn to_gray(image: &DynamicImage) -> GrayImage {
    match image {
        DynamicImage::ImageLuma8(g) => {
            let (width, height) = g.dimensions();
            let expected = (width as usize).saturating_mul(height as usize);
            if g.as_raw().len() == expected {
                return g.clone();
            }
            // `GrayImage::from_raw` permits trailing slack bytes beyond `width * height`.
            GrayImage::from_raw(width, height, g.as_raw()[..expected].to_vec())
                .expect("truncated grayscale buffer matches dimensions")
        }
        DynamicImage::ImageLuma16(g) => {
            map_to_gray(g.width(), g.height(), g.pixels().copied(), |p| {
                u16_to_u8(p[0])
            })
        }
        DynamicImage::ImageLumaA8(g) => {
            map_to_gray(g.width(), g.height(), g.pixels().copied(), |p| {
                composite_alpha_u8(p[0], p[1]).round().clamp(0.0, 255.0) as u8
            })
        }
        DynamicImage::ImageLumaA16(g) => {
            map_to_gray(g.width(), g.height(), g.pixels().copied(), |p| {
                composite_alpha_u8(u16_to_u8(p[0]), u16_to_u8(p[1]))
                    .round()
                    .clamp(0.0, 255.0) as u8
            })
        }
        DynamicImage::ImageRgb8(rgb) => {
            map_to_gray(rgb.width(), rgb.height(), rgb.pixels().copied(), |p| {
                bt601_luma(f32::from(p[0]), f32::from(p[1]), f32::from(p[2]))
            })
        }
        DynamicImage::ImageRgba8(rgba) => {
            map_to_gray(rgba.width(), rgba.height(), rgba.pixels().copied(), |p| {
                rgba_u8_to_gray(p[0], p[1], p[2], p[3])
            })
        }
        DynamicImage::ImageRgb16(rgb) => {
            map_to_gray(rgb.width(), rgb.height(), rgb.pixels().copied(), |p| {
                bt601_luma(
                    f32::from(u16_to_u8(p[0])),
                    f32::from(u16_to_u8(p[1])),
                    f32::from(u16_to_u8(p[2])),
                )
            })
        }
        DynamicImage::ImageRgba16(rgba) => {
            map_to_gray(rgba.width(), rgba.height(), rgba.pixels().copied(), |p| {
                rgba_u8_to_gray(
                    u16_to_u8(p[0]),
                    u16_to_u8(p[1]),
                    u16_to_u8(p[2]),
                    u16_to_u8(p[3]),
                )
            })
        }
        DynamicImage::ImageRgb32F(rgb) => {
            map_to_gray(rgb.width(), rgb.height(), rgb.pixels().copied(), |p| {
                bt601_luma(
                    f32::from(f32_to_u8(p[0])),
                    f32::from(f32_to_u8(p[1])),
                    f32::from(f32_to_u8(p[2])),
                )
            })
        }
        DynamicImage::ImageRgba32F(rgba) => {
            map_to_gray(rgba.width(), rgba.height(), rgba.pixels().copied(), |p| {
                rgba_u8_to_gray(
                    f32_to_u8(p[0]),
                    f32_to_u8(p[1]),
                    f32_to_u8(p[2]),
                    f32_to_u8(p[3]),
                )
            })
        }
        _ => {
            if image.color().has_alpha() {
                let rgba = image.to_rgba8();
                map_to_gray(rgba.width(), rgba.height(), rgba.pixels().copied(), |p| {
                    rgba_u8_to_gray(p[0], p[1], p[2], p[3])
                })
            } else {
                let rgb = image.to_rgb8();
                map_to_gray(rgb.width(), rgb.height(), rgb.pixels().copied(), |p| {
                    bt601_luma(f32::from(p[0]), f32::from(p[1]), f32::from(p[2]))
                })
            }
        }
    }
}

fn percentile_from_hist(hist: &[usize; 256], len: usize, pct: f32) -> f32 {
    if len == 0 {
        return 0.0;
    }
    let pos = (pct / 100.0) * (len - 1) as f32;
    let lo_idx = pos.floor() as usize;
    let hi_idx = pos.ceil() as usize;
    let frac = pos - lo_idx as f32;
    let lo_val = f32::from(hist_nth(hist, lo_idx));
    let hi_val = f32::from(hist_nth(hist, hi_idx));
    lo_val * (1.0 - frac) + hi_val * frac
}

fn percentile_u8(pixels: &[u8], pct: f32) -> f32 {
    if pixels.is_empty() {
        return 0.0;
    }
    let mut hist = [0_usize; 256];
    for &v in pixels {
        hist[usize::from(v)] += 1;
    }
    percentile_from_hist(&hist, pixels.len(), pct)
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

#[cfg(test)]
pub(crate) fn normalize_contrast(gray: &GrayImage) -> GrayImage {
    normalize_contrast_owned(gray.clone())
}

pub(crate) fn normalize_contrast_owned(mut base: GrayImage) -> GrayImage {
    let (w, h) = base.dimensions();
    if w.min(h) < 4 {
        return base;
    }
    invert_if_dark_in_place(&mut base);
    if w.min(h) >= 8 {
        let paper = estimate_paper_compact(&base);
        let (p_lo, p_hi) = paper.percentiles_5_95();
        if p_hi - p_lo > UNEVEN {
            flatten_in_place_paper(&mut base, &paper);
        }
    }
    stretch_gentle(&mut base);
    base
}

/// Returns `(strong, gentle)` normalized grayscale images while computing illumination once.
fn normalize_pair_owned(mut base: GrayImage) -> (GrayImage, GrayImage) {
    let (w, h) = base.dimensions();
    if w.min(h) < 4 {
        let copy = base.clone();
        return (base, copy);
    }
    invert_if_dark_in_place(&mut base);

    let (mut strong, mut gentle) = if w.min(h) >= 8 {
        let paper = estimate_paper_compact(&base);
        let (p_lo, p_hi) = paper.percentiles_5_95();
        if p_hi - p_lo > UNEVEN {
            flatten_in_place_paper(&mut base, &paper);
            drop(paper);
            let gentle = base.clone();
            (base, gentle)
        } else {
            let mut flattened = base.clone();
            flatten_in_place_paper(&mut flattened, &paper);
            drop(paper);
            (flattened, base)
        }
    } else {
        let copy = base.clone();
        (copy, base)
    };

    let s_lo = percentile_u8(strong.as_raw(), 1.0);
    let s_hi = percentile_u8(strong.as_raw(), 99.0);
    stretch_in_place(&mut strong, s_lo, s_hi);
    stretch_gentle(&mut gentle);

    (strong, gentle)
}

#[cfg(test)]
fn normalize_pair(gray: &GrayImage) -> (GrayImage, GrayImage) {
    normalize_pair_owned(gray.clone())
}

fn invert_if_dark_in_place(base: &mut GrayImage) {
    if is_dark(base) {
        for p in base.as_mut() {
            *p = 255 - *p;
        }
    }
}

fn flatten_in_place_paper(img: &mut GrayImage, paper: &PaperEstimate) {
    match paper {
        PaperEstimate::Full(full) => {
            for (dst, &bg) in img.as_mut().iter_mut().zip(full.as_raw()) {
                let denom = f32::from(bg.max(1));
                *dst = (f32::from(*dst) / denom * 255.0).clamp(0.0, 255.0) as u8;
            }
        }
        PaperEstimate::Downsampled {
            small,
            width,
            height,
        } => {
            let x_map = build_bilinear_x_map(small.width() as usize, *width);
            let mut row_bg = vec![0_u8; *width];
            let raw = img.as_mut();
            for y in 0..*height {
                sample_bilinear_row(small, *height, y, &x_map, &mut row_bg);
                let dst_row = &mut raw[y * *width..(y + 1) * *width];
                for (dst, &bg) in dst_row.iter_mut().zip(&row_bg) {
                    let denom = f32::from(bg.max(1));
                    *dst = (f32::from(*dst) / denom * 255.0).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

fn stretch_gentle(gray: &mut GrayImage) {
    let lo = percentile_u8(gray.as_raw(), 1.0);
    let hi = percentile_u8(gray.as_raw(), 99.0);
    if hi - lo < FAINT {
        stretch_in_place(gray, lo, hi);
    }
}

fn is_dark(gray: &GrayImage) -> bool {
    let lo = percentile_u8(gray.as_raw(), 1.0);
    let hi = percentile_u8(gray.as_raw(), 99.0);
    if hi - lo < LOW_CONTRAST {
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
    if hi - lo < LOW_CONTRAST {
        return;
    }
    let scale = 255.0 / (hi - lo);
    for p in gray.as_mut() {
        *p = ((f32::from(*p) - lo) * scale).clamp(0.0, 255.0) as u8;
    }
}

/// Maximum radius for direct full-resolution elliptical morphology (`min(w, h) <= 387`).
const MAX_EXACT_ELLIPSE_RADIUS: usize = 64;

#[derive(Clone, Copy)]
enum MorphOp {
    Dilate,
    Erode,
}

impl MorphOp {
    #[inline]
    fn combine(self, a: u8, b: u8) -> u8 {
        match self {
            Self::Dilate => a.max(b),
            Self::Erode => a.min(b),
        }
    }

    #[inline]
    const fn identity(self) -> u8 {
        match self {
            Self::Dilate => 0,
            Self::Erode => 255,
        }
    }
}

enum PaperEstimate {
    Full(GrayImage),
    Downsampled {
        small: GrayImage,
        width: usize,
        height: usize,
    },
}

fn build_bilinear_x_map(src_w: usize, dst_w: usize) -> Vec<(usize, usize, f32)> {
    let max_x = src_w.saturating_sub(1) as f32;
    let scale = src_w as f32 / dst_w.max(1) as f32;
    (0..dst_w)
        .map(|dx| {
            let fx = ((dx as f32 + 0.5) * scale - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w.saturating_sub(1));
            (x0, x1, fx - x0 as f32)
        })
        .collect()
}

fn sample_bilinear_row(
    small: &GrayImage,
    dst_h: usize,
    y: usize,
    x_map: &[(usize, usize, f32)],
    out: &mut [u8],
) {
    let sw = small.width() as usize;
    let sh = small.height() as usize;
    let raw = small.as_raw();
    let fy = ((y as f32 + 0.5) * sh as f32 / dst_h.max(1) as f32 - 0.5)
        .clamp(0.0, sh.saturating_sub(1) as f32);
    let y0 = fy.floor() as usize;
    let y1 = (y0 + 1).min(sh.saturating_sub(1));
    let wy = fy - y0 as f32;
    let row_w0 = 1.0 - wy;
    let row0 = &raw[y0 * sw..(y0 + 1) * sw];
    let row1 = &raw[y1 * sw..(y1 + 1) * sw];
    for (dst, &(x0, x1, wx)) in out.iter_mut().zip(x_map) {
        let col_w0 = 1.0 - wx;
        let top = col_w0 * f32::from(row0[x0]) + wx * f32::from(row0[x1]);
        let bot = col_w0 * f32::from(row1[x0]) + wx * f32::from(row1[x1]);
        *dst = (row_w0 * top + wy * bot).round().clamp(0.0, 255.0) as u8;
    }
}

impl PaperEstimate {
    fn percentiles_5_95(&self) -> (f32, f32) {
        match self {
            Self::Full(img) => (
                percentile_u8(img.as_raw(), 5.0),
                percentile_u8(img.as_raw(), 95.0),
            ),
            Self::Downsampled {
                small,
                width,
                height,
            } => {
                let x_map = build_bilinear_x_map(small.width() as usize, *width);
                let mut row_buf = vec![0_u8; *width];
                let mut hist = [0_usize; 256];
                for y in 0..*height {
                    sample_bilinear_row(small, *height, y, &x_map, &mut row_buf);
                    for &v in &row_buf {
                        hist[usize::from(v)] += 1;
                    }
                }
                let total = width.saturating_mul(*height);
                (
                    percentile_from_hist(&hist, total, 5.0),
                    percentile_from_hist(&hist, total, 95.0),
                )
            }
        }
    }

    #[cfg(test)]
    fn materialize(&self) -> GrayImage {
        match self {
            Self::Full(img) => img.clone(),
            Self::Downsampled {
                small,
                width,
                height,
            } => {
                let x_map = build_bilinear_x_map(small.width() as usize, *width);
                let mut out = vec![0_u8; width * height];
                for y in 0..*height {
                    sample_bilinear_row(
                        small,
                        *height,
                        y,
                        &x_map,
                        &mut out[y * *width..(y + 1) * *width],
                    );
                }
                GrayImage::from_raw(*width as u32, *height as u32, out)
                    .expect("matching paper size")
            }
        }
    }
}

fn estimate_paper_compact(gray: &GrayImage) -> PaperEstimate {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let k = ((w.min(h) / 3) | 1).max(3);
    let radius = k / 2;
    if radius <= MAX_EXACT_ELLIPSE_RADIUS {
        let dilated = morph_ellipse(gray, radius, MorphOp::Dilate);
        let closed = morph_ellipse(&dilated, radius, MorphOp::Erode);
        return PaperEstimate::Full(box_blur(&closed, radius));
    }
    // For very large pages passed to line/contrast normalization, estimate the smooth
    // low-frequency paper background at reduced resolution and stream bilinear rows during
    // flattening to avoid materializing a full-resolution background copy.
    let divisor = radius.div_ceil(MAX_EXACT_ELLIPSE_RADIUS);
    let sw = (w / divisor).max(8);
    let sh = (h / divisor).max(8);
    let small = resize_area_gray(gray, sw, sh);
    let sk = ((sw.min(sh) / 3) | 1).max(3);
    let sr = sk / 2;
    let dilated = morph_ellipse(&small, sr, MorphOp::Dilate);
    let closed = morph_ellipse(&dilated, sr, MorphOp::Erode);
    let blurred = box_blur(&closed, sr);
    PaperEstimate::Downsampled {
        small: blurred,
        width: w,
        height: h,
    }
}

#[cfg(test)]
fn estimate_paper(gray: &GrayImage) -> GrayImage {
    estimate_paper_compact(gray).materialize()
}

/// Half-widths `dx` for each vertical offset `abs_dy in 0..=radius`, matching
/// `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))`.
fn ellipse_half_widths(radius: usize) -> Vec<usize> {
    let rf = radius as f64;
    let r2 = rf * rf;
    let inv_r2 = if radius > 0 { 1.0 / r2 } else { 0.0 };
    (0..=radius)
        .map(|abs_dy| {
            let dy = abs_dy as f64;
            (rf * ((r2 - dy * dy).max(0.0) * inv_r2).sqrt()).round_ties_even() as usize
        })
        .collect()
}

fn fold_row(dst: &mut [u8], src: &[u8], op: MorphOp) {
    match op {
        MorphOp::Dilate => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = (*d).max(s);
            }
        }
        MorphOp::Erode => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = (*d).min(s);
            }
        }
    }
}

/// Exact 2D morphological dilation or erosion with an `OpenCV` `MORPH_ELLIPSE` kernel.
///
/// Uses a per-row 1D sparse table (L1-resident) to evaluate each elliptical row span in `O(1)`
/// per pixel and folds row-major slices into the output buffer.
fn morph_ellipse(src: &GrayImage, radius: usize, op: MorphOp) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    if w == 0 || h == 0 || radius == 0 {
        return src.clone();
    }
    let half_widths = ellipse_half_widths(radius);
    let max_win = w.min(2 * radius + 1).max(1);
    let levels = max_win.bit_width() as usize;

    let raw = src.as_raw();
    let mut st = vec![0_u8; levels * w];
    let mut hval = vec![0_u8; w];
    let mut dst = vec![op.identity(); w * h];

    for sy in 0..h {
        let src_row = &raw[sy * w..(sy + 1) * w];
        st[..w].copy_from_slice(src_row);
        for lvl in 1..levels {
            let step = 1_usize << (lvl - 1);
            let span = step << 1;
            let prev_off = (lvl - 1) * w;
            let curr_off = lvl * w;
            let limit = w + 1 - span;
            for x in 0..limit {
                st[curr_off + x] = op.combine(st[prev_off + x], st[prev_off + x + step]);
            }
        }

        for (abs_dy, &dx) in half_widths.iter().enumerate() {
            let has_up = sy >= abs_dy;
            let has_down = abs_dy > 0 && sy + abs_dy < h;
            if !has_up && !has_down {
                continue;
            }
            let horiz: &[u8] = if dx == 0 {
                &st[..w]
            } else {
                let left_end = dx.min(w);
                let right_start = w.saturating_sub(dx).max(left_end);
                for (x, slot) in hval.iter_mut().enumerate().take(left_end) {
                    let x1 = (x + dx).min(w - 1);
                    let win = x1 + 1;
                    let lvl = win.ilog2() as usize;
                    let shift = win - (1_usize << lvl);
                    let base = lvl * w;
                    *slot = op.combine(st[base], st[base + shift]);
                }
                if left_end < right_start {
                    let win = 2 * dx + 1;
                    let lvl = win.ilog2() as usize;
                    let shift = win - (1_usize << lvl);
                    let row_st = &st[lvl * w..(lvl + 1) * w];
                    let count = right_start - left_end;
                    for ((slot, &a), &b) in hval[left_end..right_start]
                        .iter_mut()
                        .zip(&row_st[..count])
                        .zip(&row_st[shift..shift + count])
                    {
                        *slot = op.combine(a, b);
                    }
                }
                for (x, slot) in hval.iter_mut().enumerate().skip(right_start) {
                    let x0 = x - dx;
                    let win = w - x0;
                    let lvl = win.ilog2() as usize;
                    let shift = win - (1_usize << lvl);
                    let base = lvl * w;
                    *slot = op.combine(st[base + x0], st[base + x0 + shift]);
                }
                &hval
            };

            if has_up {
                let ty = sy - abs_dy;
                fold_row(&mut dst[ty * w..(ty + 1) * w], horiz, op);
            }
            if has_down {
                let ty = sy + abs_dy;
                fold_row(&mut dst[ty * w..(ty + 1) * w], horiz, op);
            }
        }
    }

    GrayImage::from_raw(w as u32, h as u32, dst).expect("matching buffer size")
}

fn box_blur(src: &GrayImage, radius: usize) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let k = (2 * radius + 1) as u64;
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
        let mut sum: u64 = u64::from(tmp[x]) * (radius as u64 + 1);
        for dy in 1..=radius {
            sum += u64::from(tmp[dy.min(h - 1) * w + x]);
        }
        dst[x] = ((sum + area / 2) / area).min(255) as u8;
        for y in 1..h {
            let add_y = (y + radius).min(h - 1);
            let sub_y = y.saturating_sub(radius + 1);
            sum = sum + u64::from(tmp[add_y * w + x]) - u64::from(tmp[sub_y * w + x]);
            dst[y * w + x] = ((sum + area / 2) / area).min(255) as u8;
        }
    }

    GrayImage::from_raw(w as u32, h as u32, dst).expect("matching buffer size")
}

/// Resize a grayscale image without letting `image::imageops::resize` allocate an unbounded
/// `src_w * dst_h` `Rgba32F` intermediate buffer on extreme-aspect images.
pub(crate) fn resize_gray_bounded(
    src: &GrayImage,
    dst_w: usize,
    dst_h: usize,
    filter: FilterType,
) -> GrayImage {
    let (src_w, src_h) = (src.width() as usize, src.height() as usize);
    if src_w == dst_w && src_h == dst_h {
        return src.clone();
    }
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        let Ok(w_u32) = u32::try_from(dst_w) else {
            return src.clone();
        };
        let Ok(h_u32) = u32::try_from(dst_h) else {
            return src.clone();
        };
        return GrayImage::from_pixel(w_u32, h_u32, Luma([255]));
    }
    if src_w
        .checked_mul(dst_h)
        .is_some_and(|px| px <= MAX_RESIZE_TMP_PIXELS)
        && let (Ok(w_u32), Ok(h_u32)) = (u32::try_from(dst_w), u32::try_from(dst_h))
    {
        return image::imageops::resize(src, w_u32, h_u32, filter);
    }
    if dst_w <= src_w && dst_h <= src_h {
        return resize_area_gray(src, dst_w, dst_h);
    }
    if dst_w < src_w
        && dst_w
            .checked_mul(src_h)
            .is_some_and(|px| px <= MAX_IMAGE_PIXELS)
    {
        let mid = resize_area_gray(src, dst_w, src_h);
        if dst_w
            .checked_mul(dst_h)
            .is_some_and(|px| px <= MAX_RESIZE_TMP_PIXELS)
            && let (Ok(w_u32), Ok(h_u32)) = (u32::try_from(dst_w), u32::try_from(dst_h))
        {
            return image::imageops::resize(&mid, w_u32, h_u32, filter);
        }
        return resize_area_gray(&mid, dst_w, dst_h);
    }
    resize_area_gray(src, dst_w, dst_h)
}

/// Scales a line crop to `line_height`, converting ink to `1.0` and paper to `0.0`.
///
/// Uses exact box-area averaging when downscaling (`h >= line_height`) and `CatmullRom`
/// when upscaling, matching `OpenCV` `INTER_AREA` / `INTER_CUBIC` used in training.
pub(crate) fn scale_to_height(
    gray: &GrayImage,
    line_height: usize,
    max_width: usize,
) -> (usize, Vec<f32>) {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let max_width = max_width.max(MIN_LINE_WIDTH);
    if w == 0 || h == 0 || line_height == 0 {
        return (MIN_LINE_WIDTH, vec![0.0_f32; line_height * MIN_LINE_WIDTH]);
    }
    let new_w = ((w as f64 * line_height as f64 / h as f64).round() as usize)
        .clamp(MIN_LINE_WIDTH, max_width);
    let resized = if h < line_height {
        resize_gray_bounded(gray, new_w, line_height, FilterType::CatmullRom)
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
    if src_w == 0 || src_h == 0 {
        return GrayImage::from_pixel(dst_w as u32, dst_h as u32, Luma([255]));
    }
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
                let wy = (((iy + 1) as f32).min(sy1) - (iy as f32).max(sy0)).max(0.0);
                let row = &raw[iy * src_w..(iy + 1) * src_w];
                for (ix, &pixel) in row.iter().enumerate().take(ix1).skip(ix0) {
                    let wx = (((ix + 1) as f32).min(sx1) - (ix as f32).max(sx0)).max(0.0);
                    let w_xy = wy * wx;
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
pub(crate) fn line_crop(gray: &GrayImage, b: Box2D, neighbors: &[Box2D]) -> GrayImage {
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
    let pad_t = (sy0 as isize - (b.y0 - 0.18 * h).round() as isize).max(0) as usize;
    let pad_b = ((b.y1 + 0.18 * h).round() as isize - sy1 as isize).max(0) as usize;
    let pad_l = (sx0 as isize - (b.x0 - 0.35 * h).round() as isize).max(0) as usize;
    let pad_r = ((b.x1 + 0.35 * h).round() as isize - sx1 as isize).max(0) as usize;
    pad_to_paper(crop, pad_t, pad_b, pad_l, pad_r)
}

/// Proportionally shrink padding margins when extreme aspect ratios would otherwise
/// cause quadratic memory growth or exceed safe side/pixel limits.
fn bound_padding(
    width: usize,
    height: usize,
    pad_t: usize,
    pad_b: usize,
    pad_l: usize,
    pad_r: usize,
) -> (usize, usize, usize, usize) {
    let fits = |pt: usize, pb: usize, pl: usize, pr: usize| -> bool {
        let Some(nw) = width.checked_add(pl).and_then(|v| v.checked_add(pr)) else {
            return false;
        };
        let Some(nh) = height.checked_add(pt).and_then(|v| v.checked_add(pb)) else {
            return false;
        };
        nw <= MAX_IMAGE_SIDE
            && nh <= MAX_IMAGE_SIDE
            && nw
                .checked_mul(nh)
                .is_some_and(|p| p <= MAX_PADDED_CROP_PIXELS)
    };
    if fits(pad_t, pad_b, pad_l, pad_r) {
        return (pad_t, pad_b, pad_l, pad_r);
    }
    if !fits(0, 0, 0, 0) {
        return (0, 0, 0, 0);
    }

    let pv = pad_t.saturating_add(pad_b) as f64;
    let ph = pad_l.saturating_add(pad_r) as f64;
    let wf = width as f64;
    let hf = height as f64;
    let budget = MAX_PADDED_CROP_PIXELS as f64;

    let mut scale = 1.0_f64;
    if ph > 0.0 {
        scale = scale.min((MAX_IMAGE_SIDE - width) as f64 / ph);
    }
    if pv > 0.0 {
        scale = scale.min((MAX_IMAGE_SIDE - height) as f64 / pv);
    }
    let quad_a = ph * pv;
    let quad_b = wf * pv + hf * ph;
    let quad_c = wf * hf - budget;
    if quad_c < 0.0 {
        let s_area = if quad_a > 0.0 {
            let disc = (quad_b * quad_b - 4.0 * quad_a * quad_c).max(0.0).sqrt();
            (-quad_b + disc) / (2.0 * quad_a)
        } else if quad_b > 0.0 {
            -quad_c / quad_b
        } else {
            1.0
        };
        scale = scale.min(s_area);
    } else {
        scale = 0.0;
    }
    scale = scale.clamp(0.0, 1.0);

    let pt = (pad_t as f64 * scale).floor() as usize;
    let pb = (pad_b as f64 * scale).floor() as usize;
    let pl = (pad_l as f64 * scale).floor() as usize;
    let pr = (pad_r as f64 * scale).floor() as usize;
    if fits(pt, pb, pl, pr) {
        (pt, pb, pl, pr)
    } else {
        (0, 0, 0, 0)
    }
}

fn pad_to_paper(
    crop: GrayImage,
    pad_t: usize,
    pad_b: usize,
    pad_l: usize,
    pad_r: usize,
) -> GrayImage {
    let (w, h) = (crop.width() as usize, crop.height() as usize);
    if w == 0 || h == 0 || (pad_t == 0 && pad_b == 0 && pad_l == 0 && pad_r == 0) {
        return crop;
    }
    let (pad_t, pad_b, pad_l, pad_r) = bound_padding(w, h, pad_t, pad_b, pad_l, pad_r);
    if pad_t == 0 && pad_b == 0 && pad_l == 0 && pad_r == 0 {
        return crop;
    }
    let paper = percentile_u8(crop.as_raw(), 90.0) as u8;
    pad_constant(&crop, pad_t, pad_b, pad_l, pad_r, paper)
}

fn crop_gray(gray: &GrayImage, x0: usize, y0: usize, x1: usize, y1: usize) -> GrayImage {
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

fn pad_constant(
    src: &GrayImage,
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    fill: u8,
) -> GrayImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let Some(nw) = w.checked_add(left).and_then(|v| v.checked_add(right)) else {
        return src.clone();
    };
    let Some(nh) = h.checked_add(top).and_then(|v| v.checked_add(bottom)) else {
        return src.clone();
    };
    let Some(len) = nw.checked_mul(nh) else {
        return src.clone();
    };
    let (Ok(out_width), Ok(out_height)) = (u32::try_from(nw), u32::try_from(nh)) else {
        return src.clone();
    };
    let mut out = vec![fill; len];
    let raw = src.as_raw();
    for y in 0..h {
        let dst_start = (top + y) * nw + left;
        out[dst_start..dst_start + w].copy_from_slice(&raw[y * w..(y + 1) * w]);
    }
    GrayImage::from_raw(out_width, out_height, out).expect("matching padded size")
}

#[derive(Clone)]
pub(crate) struct BitMask {
    bits: Vec<u64>,
}

impl BitMask {
    fn new(len: usize) -> Self {
        Self {
            bits: vec![0; len.div_ceil(64)],
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        (self.bits[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        self.bits[idx >> 6] |= 1_u64 << (idx & 63);
    }

    fn count_ones(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }
}

pub(crate) enum PreparedLine {
    Passthrough(GrayImage),
    Masked {
        strong: Option<GrayImage>,
        read: GrayImage,
        width: usize,
        height: usize,
        ink: BitMask,
        soft: BitMask,
        bands: Vec<(usize, usize)>,
    },
}

/// Auto-crop preparation for single text lines or short snippets (`ocr.py:line_crops`).
#[cfg(test)]
pub(crate) fn prepare_line_crops(gray: &GrayImage) -> PreparedLine {
    prepare_line_crops_owned(gray.clone(), true)
}

/// Owned auto-crop preparation consuming `gray` in place and dropping `strong` immediately
/// when no line-detector pass is needed.
pub(crate) fn prepare_line_crops_owned(gray: GrayImage, keep_strong: bool) -> PreparedLine {
    let (strong, read) = normalize_pair_owned(gray);
    let (width, height) = (strong.width() as usize, strong.height() as usize);
    let min_v = strong.as_raw().iter().copied().min().unwrap_or(0);
    let max_v = strong.as_raw().iter().copied().max().unwrap_or(0);
    if width.min(height) < 4 || f32::from(max_v.saturating_sub(min_v)) < LOW_CONTRAST {
        return PreparedLine::Passthrough(read);
    }

    let use_median = width.min(height) >= 36;
    let hist = if use_median {
        median_3x3_histogram(&strong)
    } else {
        gray_histogram(strong.as_raw())
    };
    let total = width * height;
    let otsu = f32::from(otsu_from_hist(&hist, total));
    let lo = f32::from(hist.iter().position(|&c| c > 0).unwrap_or(0) as u8);
    let hi = percentile_from_hist(&hist, total, 99.0);
    let strict = otsu.min(lo + INK_LEVEL * (hi - lo));
    let loose = otsu.min(lo + 0.8 * (hi - lo));

    let seeds = if use_median {
        median_3x3_mask(&strong, strict)
    } else {
        threshold_mask(strong.as_raw(), strict)
    };
    let ink = joined_components_threshold(strong.as_raw(), strict, &seeds, width, height);
    drop(seeds);
    let soft = joined_components_threshold(strong.as_raw(), loose, &ink, width, height);
    let bands = text_bands(&ink, width, height);

    PreparedLine::Masked {
        strong: keep_strong.then_some(strong),
        read,
        width,
        height,
        ink,
        soft,
        bands,
    }
}

impl PreparedLine {
    pub(crate) const fn detection_image(&self) -> Option<&GrayImage> {
        match self {
            Self::Passthrough(_) => None,
            Self::Masked { strong, .. } => strong.as_ref(),
        }
    }

    pub(crate) fn finish_single(self) -> Vec<GrayImage> {
        match self {
            Self::Passthrough(read) => vec![read],
            Self::Masked {
                read,
                height,
                ink,
                soft,
                bands,
                ..
            } => {
                let Some(best) = bands.iter().copied().reduce(|best, band| {
                    if band.1.saturating_sub(band.0) > best.1.saturating_sub(best.0) {
                        band
                    } else {
                        best
                    }
                }) else {
                    return vec![read];
                };
                crop_bands(read, &ink, &soft, height, &[best])
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn finish_split(self, detected_boxes: Option<&[Box2D]>) -> Vec<GrayImage> {
        let mut crops = Vec::new();
        let _ = self.for_each_split_crop(detected_boxes, |crop| {
            crops.push(crop);
            Ok(())
        });
        crops
    }

    pub(crate) fn for_each_split_crop<F>(
        self,
        detected_boxes: Option<&[Box2D]>,
        mut visit: F,
    ) -> Result<()>
    where
        F: FnMut(GrayImage) -> Result<()>,
    {
        match self {
            Self::Passthrough(read) => visit(read),
            Self::Masked {
                read,
                width,
                height,
                ink,
                soft,
                mut bands,
                ..
            } => {
                if let Some(boxes) = detected_boxes {
                    let rows = finder_rows(boxes, &ink, width, height);
                    if rows.len() > bands.len()
                        && ink_in_boxes(boxes, &ink, width, height) >= FINDER_INK
                    {
                        bands = rows;
                    }
                }
                if bands.is_empty() {
                    return visit(read);
                }
                for_each_band_crop(read, &ink, &soft, height, &bands, visit)
            }
        }
    }
}

fn crop_bands(
    read: GrayImage,
    ink: &BitMask,
    soft: &BitMask,
    height: usize,
    bands: &[(usize, usize)],
) -> Vec<GrayImage> {
    let mut crops = Vec::with_capacity(bands.len());
    let _ = for_each_band_crop(read, ink, soft, height, bands, |crop| {
        crops.push(crop);
        Ok(())
    });
    crops
}

fn for_each_band_crop<F>(
    read: GrayImage,
    ink: &BitMask,
    soft: &BitMask,
    height: usize,
    bands: &[(usize, usize)],
    mut visit: F,
) -> Result<()>
where
    F: FnMut(GrayImage) -> Result<()>,
{
    let mut emitted = false;
    for (i, &(top, bottom)) in bands.iter().enumerate() {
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
        if let Some(crop) = crop_band(
            &read,
            ink,
            soft,
            (top, bottom),
            (up, down),
            i == 0,
            i + 1 == bands.len(),
        ) {
            emitted = true;
            visit(crop)?;
        }
    }
    if !emitted {
        visit(read)?;
    }
    Ok(())
}

fn crop_band(
    read: &GrayImage,
    ink: &BitMask,
    soft: &BitMask,
    band: (usize, usize),
    limits: (usize, usize),
    is_first: bool,
    is_last: bool,
) -> Option<GrayImage> {
    let (width, _) = (read.width() as usize, read.height() as usize);
    let (top, bottom) = band;
    let (up, down) = limits;
    let mut first_col: Option<usize> = None;
    let mut last_col: usize = 0;
    for x in 0..width {
        if (top..bottom).any(|y| ink.get(y * width + x)) {
            if first_col.is_none() {
                first_col = Some(x);
            }
            last_col = x;
        }
    }
    let c0 = first_col?;
    let c1 = last_col + 1;
    let th = (bottom - top) as f32;
    let grow = (GROW * th).round().max(1.0) as usize;
    let mut left = c0;
    let mut right = c1;
    let need = (MIN_INK_RATIO * (right - left) as f32).max(1.0);
    let mut t = top;
    let mut b = bottom;
    let min_t = up.max(top.saturating_sub(grow));
    let max_b = down.min(bottom + grow);

    while t > min_t
        && ((left..right)
            .filter(|&x| soft.get((t - 1) * width + x))
            .count() as f32)
            >= need
    {
        t -= 1;
    }
    while b < max_b && ((left..right).filter(|&x| soft.get(b * width + x)).count() as f32) >= need {
        b += 1;
    }
    let min_l = c0.saturating_sub(grow);
    let max_r = width.min(c1 + grow);
    while left > min_l && (t..b).any(|y| soft.get(y * width + (left - 1))) {
        left -= 1;
    }
    while right < max_r && (t..b).any(|y| soft.get(y * width + right)) {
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

    let crop = crop_gray(read, x0, y0, x1, y1);
    let pad_t = if is_first {
        (y0 as isize - y0_want).max(0) as usize
    } else {
        0
    };
    let pad_b = if is_last {
        (y1_want - y1 as isize).max(0) as usize
    } else {
        0
    };
    let pad_l = (x0 as isize - x0_want).max(0) as usize;
    let pad_r = (x1_want - x1 as isize).max(0) as usize;
    Some(pad_to_paper(crop, pad_t, pad_b, pad_l, pad_r))
}

fn gray_histogram(raw: &[u8]) -> [usize; 256] {
    let mut hist = [0_usize; 256];
    for &v in raw {
        hist[usize::from(v)] += 1;
    }
    hist
}

#[inline]
fn median_3x3_pixel(raw: &[u8], w: usize, h: usize, x: usize, y: usize) -> u8 {
    let ym1 = y.saturating_sub(1);
    let yp1 = (y + 1).min(h - 1);
    let xm1 = x.saturating_sub(1);
    let xp1 = (x + 1).min(w - 1);
    let mut win = [
        raw[ym1 * w + xm1],
        raw[ym1 * w + x],
        raw[ym1 * w + xp1],
        raw[y * w + xm1],
        raw[y * w + x],
        raw[y * w + xp1],
        raw[yp1 * w + xm1],
        raw[yp1 * w + x],
        raw[yp1 * w + xp1],
    ];
    win.select_nth_unstable(4);
    win[4]
}

fn median_3x3_histogram(src: &GrayImage) -> [usize; 256] {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let raw = src.as_raw();
    let mut hist = [0_usize; 256];
    for y in 0..h {
        for x in 0..w {
            hist[usize::from(median_3x3_pixel(raw, w, h, x, y))] += 1;
        }
    }
    hist
}

fn median_3x3_mask(src: &GrayImage, threshold: f32) -> BitMask {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let raw = src.as_raw();
    let mut mask = BitMask::new(w * h);
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            if f32::from(median_3x3_pixel(raw, w, h, x, y)) <= threshold {
                mask.set(row_off + x);
            }
        }
    }
    mask
}

fn threshold_mask(raw: &[u8], threshold: f32) -> BitMask {
    let mut mask = BitMask::new(raw.len());
    for (idx, &v) in raw.iter().enumerate() {
        if f32::from(v) <= threshold {
            mask.set(idx);
        }
    }
    mask
}

fn otsu_from_hist(hist: &[usize; 256], len: usize) -> u8 {
    let total = len as f64;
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

/// Connected-component flood fill over `strong_raw[i] <= threshold` seeded from `seeds`,
/// using a bit-packed output mask and a compact `u32` DFS stack so only non-seed pixels of
/// one component are buffered at a time.
fn joined_components_threshold(
    strong_raw: &[u8],
    threshold: f32,
    seeds: &BitMask,
    w: usize,
    h: usize,
) -> BitMask {
    let len = w * h;
    let mut out = seeds.clone();
    let mut stack: Vec<u32> = Vec::new();
    for start in 0..len {
        if !seeds.get(start) || f32::from(strong_raw[start]) > threshold {
            continue;
        }
        stack.push(start as u32);
        while let Some(idx_u32) = stack.pop() {
            let idx = idx_u32 as usize;
            let y = idx / w;
            let x = idx % w;
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(h - 1);
            let x_lo = x.saturating_sub(1);
            let x_hi = (x + 1).min(w - 1);
            for ny in y_lo..=y_hi {
                let row_off = ny * w;
                for nx in x_lo..=x_hi {
                    let nidx = row_off + nx;
                    if !out.get(nidx) && f32::from(strong_raw[nidx]) <= threshold {
                        out.set(nidx);
                        stack.push(nidx as u32);
                    }
                }
            }
        }
    }
    let out_sum = out.count_ones();
    let seed_sum = seeds.count_ones().max(1);
    if (out_sum as f32 / len.max(1) as f32) > 0.3 && out_sum > 3 * seed_sum {
        seeds.clone()
    } else {
        out
    }
}

fn text_bands(ink: &BitMask, w: usize, h: usize) -> Vec<(usize, usize)> {
    let thresh = (MIN_INK_RATIO * w as f32).max(1.0);
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for y in 0..h {
        let row_off = y * w;
        let count = (0..w).filter(|&x| ink.get(row_off + x)).count() as f32;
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

fn ink_in_boxes(boxes: &[Box2D], ink: &BitMask, w: usize, h: usize) -> f32 {
    let total = ink.count_ones();
    if total == 0 || boxes.is_empty() {
        return 0.0;
    }
    let rects: Vec<(usize, usize, usize, usize)> = boxes
        .iter()
        .filter_map(|b| {
            let y0 = (b.y0.max(0.0) as usize).min(h);
            let y1 = (b.y1.ceil().max(0.0) as usize).min(h);
            let x0 = (b.x0.max(0.0) as usize).min(w);
            let x1 = (b.x1.ceil().max(0.0) as usize).min(w);
            (y0 < y1 && x0 < x1).then_some((x0, y0, x1, y1))
        })
        .collect();
    if rects.is_empty() {
        return 0.0;
    }
    let mut hit = 0_usize;
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(rects.len());
    for y in 0..h {
        spans.clear();
        for &(x0, y0, x1, y1) in &rects {
            if y >= y0 && y < y1 {
                spans.push((x0, x1));
            }
        }
        if spans.is_empty() {
            continue;
        }
        spans.sort_unstable();
        let mut cur_x0 = spans[0].0;
        let mut cur_x1 = spans[0].1;
        let row_off = y * w;
        for &(x0, x1) in &spans[1..] {
            if x0 <= cur_x1 {
                cur_x1 = cur_x1.max(x1);
            } else {
                hit += (cur_x0..cur_x1).filter(|&x| ink.get(row_off + x)).count();
                cur_x0 = x0;
                cur_x1 = x1;
            }
        }
        hit += (cur_x0..cur_x1).filter(|&x| ink.get(row_off + x)).count();
    }
    hit as f32 / total as f32
}

fn finder_rows(boxes: &[Box2D], ink: &BitMask, w: usize, h: usize) -> Vec<(usize, usize)> {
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
            let row_off = y * w;
            if (0..w).any(|x| ink.get(row_off + x)) {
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

#[cfg(test)]
mod tests {
    use image::{Luma, Rgba, RgbaImage};

    use super::*;

    #[test]
    fn to_gray_composites_transparent_pixels_onto_white() {
        let mut rgba = RgbaImage::from_pixel(4, 4, Rgba([0, 0, 0, 0]));
        rgba.put_pixel(1, 1, Rgba([0, 0, 0, 255]));
        let gray = to_gray(&DynamicImage::ImageRgba8(rgba));
        assert_eq!(gray.get_pixel(0, 0)[0], 255);
        assert_eq!(gray.get_pixel(1, 1)[0], 0);
    }

    #[test]
    fn to_gray_matches_bt601_between_rgb_opaque_rgba_and_16bit() {
        let colors = [[0_u8, 255, 0], [255, 154, 255], [255, 0, 0], [0, 0, 255]];
        let mut rgb = image::RgbImage::new(colors.len() as u32, 1);
        let mut rgba = RgbaImage::new(colors.len() as u32, 1);
        let mut rgb16 =
            image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(colors.len() as u32, 1);
        for (x, [r, g, b]) in colors.into_iter().enumerate() {
            rgb.put_pixel(x as u32, 0, image::Rgb([r, g, b]));
            rgba.put_pixel(x as u32, 0, Rgba([r, g, b, 255]));
            rgb16.put_pixel(
                x as u32,
                0,
                image::Rgb([u16::from(r) * 257, u16::from(g) * 257, u16::from(b) * 257]),
            );
        }
        let gray_rgb = to_gray(&DynamicImage::ImageRgb8(rgb));
        let gray_rgba = to_gray(&DynamicImage::ImageRgba8(rgba));
        let gray_rgb16 = to_gray(&DynamicImage::ImageRgb16(rgb16));
        assert_eq!(gray_rgb, gray_rgba);
        assert_eq!(gray_rgb, gray_rgb16);
        // BT.601 distinguishes (0, 255, 0) [150] from (255, 154, 255) [196], unlike BT.709.
        assert_eq!(gray_rgb.get_pixel(0, 0)[0], 150);
        assert_eq!(gray_rgb.get_pixel(1, 0)[0], 196);

        let luma16 = image::ImageBuffer::from_pixel(2, 2, Luma([0x8080_u16]));
        let gray_luma16 = to_gray(&DynamicImage::ImageLuma16(luma16));
        assert_eq!(gray_luma16.get_pixel(0, 0)[0], 0x80);
    }

    #[test]
    fn dark_background_inverts_to_light_paper() {
        let mut img = GrayImage::from_pixel(200, 48, Luma([15]));
        for y in 16..32 {
            for x in 30..170 {
                img.put_pixel(x, y, Luma([240]));
            }
        }
        let (norm, _) = normalize_pair(&img);
        assert!(norm.get_pixel(5, 5)[0] > 200);
        assert!(norm.get_pixel(100, 24)[0] < 60);
    }

    #[test]
    fn neighbor_safe_line_crop_prevents_vertical_bleed() {
        let mut gray = GrayImage::from_pixel(400, 120, Luma([250]));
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

    #[test]
    fn prepare_line_crops_splits_two_stacked_lines_when_requested() {
        let mut gray = GrayImage::from_pixel(300, 120, Luma([250]));
        for y in 20..36 {
            for x in 40..260 {
                gray.put_pixel(x, y, Luma([10]));
            }
        }
        for y in 74..90 {
            for x in 40..260 {
                gray.put_pixel(x, y, Luma([10]));
            }
        }
        assert_eq!(prepare_line_crops(&gray).finish_split(None).len(), 2);
        assert_eq!(prepare_line_crops(&gray).finish_single().len(), 1);
    }

    #[test]
    fn finish_single_picks_first_tied_band_matching_python() {
        // Two equal-height (16px) stacked bands with distinct widths (top: 80px, bottom: 200px).
        // Python's max(bands, key=height) returns the first (top) band on an exact height tie.
        let mut gray = GrayImage::from_pixel(300, 120, Luma([250]));
        for y in 20..36 {
            for x in 40..120 {
                gray.put_pixel(x, y, Luma([10]));
            }
        }
        for y in 74..90 {
            for x in 40..240 {
                gray.put_pixel(x, y, Luma([10]));
            }
        }
        let crops = prepare_line_crops(&gray).finish_single();
        assert_eq!(crops.len(), 1);
        // Top band is 80px wide (+ ~12px horizontal margin); bottom band would be > 200px wide.
        assert!(
            crops[0].width() < 140,
            "expected first (narrower) tied band, got width {}",
            crops[0].width()
        );
    }

    #[test]
    fn normalize_contrast_matches_gentle_branch_of_normalize_pair() {
        let mut uneven = GrayImage::new(160, 48);
        for y in 0..48 {
            for x in 0..160 {
                let bg = (120 + x * 120 / 160) as u8;
                let px = if (18..30).contains(&y) && (20..140).contains(&x) {
                    20
                } else {
                    bg
                };
                uneven.put_pixel(x, y, Luma([px]));
            }
        }
        let even = GrayImage::from_pixel(160, 48, Luma([240]));
        assert_eq!(normalize_contrast(&uneven), normalize_pair(&uneven).1);
        assert_eq!(normalize_contrast(&even), normalize_pair(&even).1);
    }

    #[test]
    fn scale_to_height_handles_upscale_downscale_clamping_and_empty_images() {
        let tall = GrayImage::from_pixel(256, 128, Luma([255]));
        let (w_down, ink_down) = scale_to_height(&tall, 64, 2048);
        assert_eq!(w_down, 128);
        assert_eq!(ink_down.len(), 64 * 128);
        assert!(ink_down.iter().all(|&v| v == 0.0));

        let short = GrayImage::from_pixel(10, 32, Luma([0]));
        let (w_up, ink_up) = scale_to_height(&short, 64, 2048);
        assert_eq!(w_up, 20);
        assert!(ink_up.iter().all(|&v| (v - 1.0).abs() < 1e-4));

        let narrow = GrayImage::from_pixel(1, 64, Luma([255]));
        assert_eq!(scale_to_height(&narrow, 64, 2048).0, MIN_LINE_WIDTH);
        let wide = GrayImage::from_pixel(4000, 64, Luma([255]));
        assert_eq!(scale_to_height(&wide, 64, 512).0, 512);

        let empty = GrayImage::new(0, 64);
        let (w_empty, ink_empty) = scale_to_height(&empty, 64, 2048);
        assert_eq!(w_empty, MIN_LINE_WIDTH);
        assert!(ink_empty.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn finder_rows_and_ink_in_boxes_split_touching_detected_rows() {
        let (w, h) = (200, 100);
        let mut ink = BitMask::new(w * h);
        for y in 15..35 {
            for x in 20..180 {
                ink.set(y * w + x);
            }
        }
        for y in 60..80 {
            for x in 20..180 {
                ink.set(y * w + x);
            }
        }
        let boxes = [
            Box2D::new(20.0, 15.0, 180.0, 35.0),
            Box2D::new(20.0, 60.0, 180.0, 80.0),
        ];
        assert!(ink_in_boxes(&boxes, &ink, w, h) > 0.99);
        assert_eq!(finder_rows(&boxes, &ink, w, h), vec![(15, 35), (60, 80)]);
    }

    #[test]
    fn to_gray_trims_oversized_luma_backing_buffers() {
        let oversized = GrayImage::from_raw(64, 64, vec![240_u8; 64 * 64 + 1]).unwrap();
        assert_eq!(oversized.as_raw().len(), 64 * 64 + 1);
        let gray = to_gray(&DynamicImage::ImageLuma8(oversized));
        assert_eq!(gray.dimensions(), (64, 64));
        assert_eq!(gray.as_raw().len(), 64 * 64);
        let (w, ink) = scale_to_height(&gray, 64, 2048);
        assert_eq!((w, ink.len()), (64, 64 * 64));
    }

    #[test]
    fn box_blur_handles_large_radius_without_u32_overflow() {
        // Radius 2050 -> kernel width 4101 -> white sum + area/2 = 4,297,050,355 (> u32::MAX).
        let white = GrayImage::from_pixel(4, 4, Luma([255]));
        let blurred = box_blur(&white, 2_050);
        assert!(blurred.as_raw().iter().all(|&v| v == 255));
    }

    #[test]
    fn extreme_aspect_images_stay_within_bounded_memory() {
        // Public dimension validation rejects extreme side lengths and excessive pixel budgets.
        validate_image_dimensions(0, 64).unwrap();
        validate_image_dimensions(4, 50_000).unwrap();
        assert!(matches!(
            validate_image_dimensions(2_000_000, 1),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_image_dimensions(2_000_000, 2),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_image_dimensions(10_000, 10_000),
            Err(Error::InvalidInput(_))
        ));

        // 4x50_000 with two black center columns must bound quadratic crop padding.
        let mut tall = GrayImage::from_pixel(4, 50_000, Luma([255]));
        for y in 0..50_000 {
            tall.put_pixel(1, y, Luma([0]));
            tall.put_pixel(2, y, Luma([0]));
        }
        let crops = prepare_line_crops(&tall).finish_split(None);
        assert_eq!(crops.len(), 1);
        for crop in &crops {
            assert!(
                (crop.width() as usize) * (crop.height() as usize) <= MAX_PADDED_CROP_PIXELS,
                "crop {}x{} exceeded padded crop budget",
                crop.width(),
                crop.height()
            );
            let (w, ink) = scale_to_height(crop, 64, 2048);
            assert_eq!(ink.len(), w * 64);
        }

        let box_full = Box2D::new(0.0, 0.0, 4.0, 50_000.0);
        let page_crop = line_crop(&tall, box_full, &[box_full]);
        assert!(
            (page_crop.width() as usize) * (page_crop.height() as usize) <= MAX_PADDED_CROP_PIXELS
        );

        // 2_000_000x1 direct resize must shrink width before upscaling height (no gigabyte staging).
        let wide_strip = GrayImage::from_pixel(2_000_000, 1, Luma([128]));
        let (w, ink) = scale_to_height(&wide_strip, 64, 2048);
        assert_eq!((w, ink.len()), (2048, 2048 * 64));
    }

    #[test]
    fn morph_ellipse_matches_exact_2d_elliptical_structuring_element() {
        // Impulse at center (10, 10) dilated with radius 5 must form an ellipse, not a square:
        // axial distance 5 is lit, diagonal corner (5, 5) at distance sqrt(50) > 5 stays 0.
        let mut impulse = GrayImage::from_pixel(21, 21, Luma([0]));
        impulse.put_pixel(10, 10, Luma([255]));
        let dilated = morph_ellipse(&impulse, 5, MorphOp::Dilate);
        assert_eq!(dilated.get_pixel(10, 5)[0], 255);
        assert_eq!(dilated.get_pixel(5, 10)[0], 255);
        assert_eq!(dilated.get_pixel(5, 5)[0], 0);
        assert_eq!(dilated.get_pixel(15, 15)[0], 0);

        // Compare sparse-table morph_ellipse pixel-for-pixel against direct 2D definition on a
        // non-uniform pattern for both Dilate and Erode across edge and interior pixels.
        let (w, h, r) = (37_usize, 29_usize, 6_usize);
        let mut img = GrayImage::new(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 37 + y * 53 + (x ^ y) * 11) % 256) as u8;
                img.put_pixel(x as u32, y as u32, Luma([v]));
            }
        }
        let hw = ellipse_half_widths(r);
        for op in [MorphOp::Dilate, MorphOp::Erode] {
            let actual = morph_ellipse(&img, r, op);
            for y in 0..h {
                for x in 0..w {
                    let mut expected = op.identity();
                    for dy in -(r as isize)..=(r as isize) {
                        let sy = y as isize + dy;
                        if sy < 0 || sy >= h as isize {
                            continue;
                        }
                        let dx_max = hw[dy.unsigned_abs()] as isize;
                        for dx in -dx_max..=dx_max {
                            let sx = x as isize + dx;
                            if sx < 0 || sx >= w as isize {
                                continue;
                            }
                            let px = img.get_pixel(sx as u32, sy as u32)[0];
                            expected = op.combine(expected, px);
                        }
                    }
                    assert_eq!(actual.get_pixel(x as u32, y as u32)[0], expected);
                }
            }
        }

        // Large-radius uneven-paper branch (> MAX_EXACT_ELLIPSE_RADIUS) stays accurate & fast.
        let mut large = GrayImage::new(420, 420);
        for y in 0..420 {
            for x in 0..420 {
                let bg = (130 + x * 110 / 420) as u8;
                let px = if (200..212).contains(&y) && (80..340).contains(&x) {
                    15
                } else {
                    bg
                };
                large.put_pixel(x, y, Luma([px]));
            }
        }
        let paper = estimate_paper(&large);
        assert_eq!(paper.dimensions(), (420, 420));
        // Paper estimate over the dark text stroke must recover the surrounding bright paper.
        assert!(paper.get_pixel(210, 206)[0] > 160);
    }

    #[test]
    fn to_gray_16bit_and_float_variants_match_bt601_without_intermediate_rgb8_buffer() {
        use image::{ImageBuffer, LumaA, Rgb, Rgba};

        // Verify all 65,536 u16 values match image::DynamicImage::ImageLuma16::to_luma8() bit-for-bit.
        let luma16_buf: Vec<u16> = (0..=u16::MAX).collect();
        let luma16 = DynamicImage::ImageLuma16(
            ImageBuffer::<Luma<u16>, _>::from_raw(256, 256, luma16_buf).unwrap(),
        );
        assert_eq!(to_gray(&luma16).as_raw(), luma16.to_luma8().as_raw());

        // RGB16 direct conversion matches to_rgb8() -> BT.601 bit-for-bit.
        let mut color16 = ImageBuffer::<Rgb<u16>, Vec<u16>>::new(16, 16);
        let mut alpha16 = ImageBuffer::<Rgba<u16>, Vec<u16>>::new(16, 16);
        let mut gray_alpha16 = ImageBuffer::<LumaA<u16>, Vec<u16>>::new(16, 16);
        let mut color_f32 = ImageBuffer::<Rgb<f32>, Vec<f32>>::new(16, 16);
        let mut alpha_f32 = ImageBuffer::<Rgba<f32>, Vec<f32>>::new(16, 16);
        for y in 0..16_u32 {
            for x in 0..16_u32 {
                let r = ((x * 4369) & 0xFFFF) as u16;
                let g = ((y * 4369) & 0xFFFF) as u16;
                let b = (((x ^ y) * 4369) & 0xFFFF) as u16;
                let a = (((x + y) * 2184) & 0xFFFF) as u16;
                color16.put_pixel(x, y, Rgb([r, g, b]));
                alpha16.put_pixel(x, y, Rgba([r, g, b, a]));
                gray_alpha16.put_pixel(x, y, LumaA([g, a]));
                color_f32.put_pixel(
                    x,
                    y,
                    Rgb([
                        f32::from(r) / 65535.0,
                        f32::from(g) / 65535.0,
                        f32::from(b) / 65535.0,
                    ]),
                );
                alpha_f32.put_pixel(
                    x,
                    y,
                    Rgba([
                        f32::from(r) / 65535.0,
                        f32::from(g) / 65535.0,
                        f32::from(b) / 65535.0,
                        f32::from(a) / 65535.0,
                    ]),
                );
            }
        }
        let opaque16 = DynamicImage::ImageRgb16(color16);
        assert_eq!(
            to_gray(&opaque16).as_raw(),
            to_gray(&DynamicImage::ImageRgb8(opaque16.to_rgb8())).as_raw()
        );
        let trans16 = DynamicImage::ImageRgba16(alpha16);
        assert_eq!(
            to_gray(&trans16).as_raw(),
            to_gray(&DynamicImage::ImageRgba8(trans16.to_rgba8())).as_raw()
        );
        let gray_trans16 = DynamicImage::ImageLumaA16(gray_alpha16);
        assert_eq!(
            to_gray(&gray_trans16).as_raw(),
            to_gray(&DynamicImage::ImageRgba8(gray_trans16.to_rgba8())).as_raw()
        );
        let opaque_float = DynamicImage::ImageRgb32F(color_f32);
        assert_eq!(
            to_gray(&opaque_float).as_raw(),
            to_gray(&DynamicImage::ImageRgb8(opaque_float.to_rgb8())).as_raw()
        );
        let trans_float = DynamicImage::ImageRgba32F(alpha_f32);
        assert_eq!(
            to_gray(&trans_float).as_raw(),
            to_gray(&DynamicImage::ImageRgba8(trans_float.to_rgba8())).as_raw()
        );
    }

    #[test]
    fn float_channel_edge_cases_match_image() {
        use image::{ImageBuffer, Rgb, Rgba};

        let values = [
            f32::NAN,
            (0.5_f32 / 255.0).next_down(),
            0.5 / 255.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            1.0,
        ];
        let width = u32::try_from(values.len()).unwrap();
        let rgb = DynamicImage::ImageRgb32F(ImageBuffer::from_fn(width, 1, |x, _| {
            Rgb([values[x as usize]; 3])
        }));
        let rgba = DynamicImage::ImageRgba32F(ImageBuffer::from_fn(width, 1, |x, _| {
            Rgba([0.0, 0.0, 0.0, values[x as usize]])
        }));
        assert_eq!(
            to_gray(&rgb).into_raw(),
            to_gray(&DynamicImage::ImageRgb8(rgb.to_rgb8())).into_raw()
        );
        assert_eq!(
            to_gray(&rgba).into_raw(),
            to_gray(&DynamicImage::ImageRgba8(rgba.to_rgba8())).into_raw()
        );
    }

    #[test]
    fn bitpacked_line_crop_helpers_preserve_connectivity_and_drop_unused_strong() {
        // Verify 8-connected flood fill keeps diagonal bridges, skips unseeded components,
        // and preserves seed-only pixels where mask is false.
        let (w, h) = (8, 8);
        let mut raw = vec![240_u8; w * h];
        // Diagonal bridge from seed (1,1) to (3,3), plus disconnected dark pixel at (6,6).
        for &(x, y) in &[(1, 1), (2, 2), (3, 3), (6, 6)] {
            raw[y * w + x] = 20;
        }
        let mut seeds = BitMask::new(w * h);
        seeds.set(w + 1); // (1,1) in mask
        seeds.set(5); // (5,0) seed outside mask: stays set, does not expand
        let out = joined_components_threshold(&raw, 50.0, &seeds, w, h);
        assert!(out.get(w + 1));
        assert!(out.get(2 * w + 2));
        assert!(out.get(3 * w + 3));
        assert!(out.get(5));
        assert!(!out.get(6 * w + 6));

        // Overlapping boxes in `ink_in_boxes` must not double-count ink pixels.
        let boxes = [
            Box2D::new(0.0, 0.0, 5.0, 5.0),
            Box2D::new(1.0, 1.0, 6.0, 5.0),
        ];
        assert!((ink_in_boxes(&boxes, &out, w, h) - 0.75).abs() < 1e-6);

        // `prepare_line_crops_owned(..., false)` drops `strong` while matching crops bit-for-bit.
        let mut img = GrayImage::from_pixel(240, 120, Luma([245]));
        for y in 20..40 {
            for x in 30..210 {
                img.put_pixel(x, y, Luma([15]));
            }
        }
        for y in 75..95 {
            for x in 30..210 {
                img.put_pixel(x, y, Luma([15]));
            }
        }
        let with_strong = prepare_line_crops_owned(img.clone(), true);
        let without_strong = prepare_line_crops_owned(img, false);
        assert!(with_strong.detection_image().is_some());
        assert!(without_strong.detection_image().is_none());
        assert_eq!(
            with_strong.finish_split(None),
            without_strong.finish_split(None)
        );
    }

    #[test]
    fn into_grayscale_and_to_gray_cow_avoid_copies_and_match_to_gray() {
        // Exact-sized Luma8: `to_gray_cow` borrows without cloning and `into_grayscale` moves in place.
        let exact = GrayImage::from_fn(16, 12, |x, y| Luma([((x * 13 + y * 7) % 256) as u8]));
        let ptr = exact.as_raw().as_ptr();
        let dyn_exact = DynamicImage::ImageLuma8(exact);
        let borrowed = to_gray_cow(&dyn_exact);
        assert!(matches!(borrowed, Cow::Borrowed(_)));
        assert_eq!(borrowed.as_raw().as_ptr(), ptr);
        let expected_bytes = to_gray(&dyn_exact).into_raw();
        let moved = into_grayscale(dyn_exact);
        assert_eq!(moved.as_raw().as_ptr(), ptr);
        assert_eq!(moved.into_raw(), expected_bytes);

        // Slack-padded Luma8 trims trailing bytes cleanly in both `to_gray_cow` and `into_grayscale`.
        let mut padded_raw = vec![42_u8; 4 * 3];
        padded_raw.extend_from_slice(&[99, 100, 101]);
        let padded = DynamicImage::ImageLuma8(GrayImage::from_raw(4, 3, padded_raw).unwrap());
        let expected_padded = to_gray(&padded);
        assert_eq!(to_gray_cow(&padded).as_ref(), &expected_padded);
        assert_eq!(into_grayscale(padded), expected_padded);

        // 16-bit RGBA converts identically to `to_gray` and releases the large RGBA16 buffer.
        let mut rgba16 = image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::new(10, 8);
        for (x, y, px) in rgba16.enumerate_pixels_mut() {
            *px = image::Rgba([
                (x * 5000) as u16,
                (y * 7000) as u16,
                ((x + y) * 3000) as u16,
                if (x + y) % 2 == 0 { 65_535 } else { 32_768 },
            ]);
        }
        let dyn_rgba16 = DynamicImage::ImageRgba16(rgba16);
        let expected_rgba16 = to_gray(&dyn_rgba16);
        assert_eq!(to_gray_cow(&dyn_rgba16).as_ref(), &expected_rgba16);
        assert_eq!(into_grayscale(dyn_rgba16), expected_rgba16);
    }
}
