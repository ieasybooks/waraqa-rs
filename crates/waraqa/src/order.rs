//! RTL Arabic page reading order: two-page spreads, multi-column layouts, and spanning headings.

use serde::{Deserialize, Serialize};

/// Axis-aligned bounding box in page pixel coordinates `(x0, y0, x1, y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Box2D {
    /// Left edge in pixels.
    pub x0: f32,
    /// Top edge in pixels.
    pub y0: f32,
    /// Right edge in pixels.
    pub x1: f32,
    /// Bottom edge in pixels.
    pub y1: f32,
}

impl Box2D {
    /// Create a bounding box from corner coordinates.
    pub const fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Horizontal span (`x1 - x0`).
    pub fn width(self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    /// Vertical span (`y1 - y0`).
    pub fn height(self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }

    /// Horizontal midpoint.
    pub fn cx(self) -> f32 {
        f32::midpoint(self.x0, self.x1)
    }

    /// Vertical midpoint.
    pub fn cy(self) -> f32 {
        f32::midpoint(self.y0, self.y1)
    }
}

/// Median line height across all boxes (minimum 1.0).
pub fn median_line_height(boxes: &[Box2D]) -> f32 {
    if boxes.is_empty() {
        return 1.0;
    }
    let mut hs: Vec<f32> = boxes.iter().map(|b| b.height()).collect();
    hs.sort_by(f32::total_cmp);
    hs[hs.len() / 2].max(1.0)
}

/// Split a landscape two-page spread into `(right_page_indices, left_page_indices)` (RTL order).
pub fn split_spread(boxes: &[Box2D], width: f32, height: f32) -> Option<(Vec<usize>, Vec<usize>)> {
    if width < 1.1 * height || boxes.len() < 6 {
        return None;
    }
    let w_int = (width as usize).saturating_add(1);
    let mut cover = vec![0_usize; w_int];
    let mut cys: Vec<f32> = boxes.iter().map(|b| b.cy()).collect();
    cys.sort_by(f32::total_cmp);
    let y_lo = percentile_sorted(&cys, 5.0);
    let y_hi = percentile_sorted(&cys, 95.0);

    for b in boxes {
        let c = b.cy();
        if b.width() < 0.6 * width && c >= y_lo && c <= y_hi {
            let s = (b.x0.max(0.0) as usize).min(w_int.saturating_sub(1));
            let e = ((b.x1.max(0.0) as usize).saturating_add(1)).min(w_int);
            for slot in &mut cover[s..e] {
                *slot += 1;
            }
        }
    }

    let allowed = (0.04 * boxes.len() as f32).floor() as usize;
    let allowed = allowed.max(1);
    let x_start = (0.35 * width) as usize;
    let x_end = ((0.65 * width) as usize).min(w_int);
    let mut best_run = 0_usize;
    let mut gutter: Option<usize> = None;
    let mut run = 0_usize;
    for (x, &count) in cover.iter().enumerate().take(x_end).skip(x_start) {
        if count <= allowed {
            run += 1;
        } else {
            run = 0;
        }
        if run > best_run {
            best_run = run;
            gutter = Some(x - run / 2);
        }
    }
    let gutter = gutter?;
    if (best_run as f32) < 0.01 * width {
        return None;
    }
    let g = gutter as f32;
    let right = boxes
        .iter()
        .enumerate()
        .filter_map(|(i, b)| (b.cx() >= g).then_some(i))
        .collect();
    let left = boxes
        .iter()
        .enumerate()
        .filter_map(|(i, b)| (b.cx() < g).then_some(i))
        .collect();
    Some((right, left))
}

/// Group line indices into horizontal columns, returned right-to-left.
pub fn columns(ids: &[usize], boxes: &[Box2D], hm: f32) -> Vec<Vec<usize>> {
    struct Group {
        x1: f32,
        ids: Vec<usize>,
    }
    let mut sorted = ids.to_vec();
    sorted.sort_by(|&a, &b| boxes[a].x0.total_cmp(&boxes[b].x0));
    let mut groups: Vec<Group> = Vec::new();
    for i in sorted {
        let b = boxes[i];
        if let Some(last) = groups.last_mut()
            && b.x0 <= last.x1 - 0.4 * hm
        {
            last.ids.push(i);
            last.x1 = last.x1.max(b.x1);
        } else {
            groups.push(Group {
                x1: b.x1,
                ids: vec![i],
            });
        }
    }
    groups.sort_by(|a, b| b.x1.total_cmp(&a.x1));
    groups.into_iter().map(|g| g.ids).collect()
}

/// Compute Arabic RTL reading order for all detected line boxes on a page.
///
/// Handles landscape two-page spreads (right page before left page), single-column pages,
/// and portrait multi-column layouts with full-width spanning headings or intro lines.
pub fn order_lines(boxes: &[Box2D], width: f32, height: f32) -> Vec<usize> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let hm = median_line_height(boxes);
    if let Some((right, left)) = split_spread(boxes, width, height) {
        let mut out = order_page_part(&right, boxes, hm);
        out.extend(order_page_part(&left, boxes, hm));
        return out;
    }
    let all: Vec<usize> = (0..boxes.len()).collect();
    order_page_part(&all, boxes, hm)
}

fn emit_band(band: &[usize], boxes: &[Box2D], hm: f32) -> Vec<usize> {
    let mut out = Vec::with_capacity(band.len());
    for mut col in columns(band, boxes, hm) {
        col.sort_by(|&a, &b| {
            boxes[a]
                .y0
                .total_cmp(&boxes[b].y0)
                .then_with(|| boxes[b].x1.total_cmp(&boxes[a].x1))
        });
        out.extend(col);
    }
    out
}

fn order_page_part(ids: &[usize], boxes: &[Box2D], hm: f32) -> Vec<usize> {
    if ids.len() < 3 {
        return emit_band(ids, boxes, hm);
    }
    let x_min = ids
        .iter()
        .map(|&i| boxes[i].x0)
        .fold(f32::INFINITY, f32::min);
    let x_max = ids
        .iter()
        .map(|&i| boxes[i].x1)
        .fold(f32::NEG_INFINITY, f32::max);
    let span_w = (x_max - x_min).max(1.0);

    let narrow: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|&i| boxes[i].width() < 0.58 * span_w)
        .collect();
    let narrow_cols: Vec<Vec<usize>> = columns(&narrow, boxes, hm)
        .into_iter()
        .filter(|c| c.len() >= 2)
        .collect();
    if narrow_cols.len() < 2 {
        return emit_band(ids, boxes, hm);
    }

    let col_bounds: Vec<(f32, f32, f32, f32)> = narrow_cols
        .iter()
        .map(|c| {
            let cx0 = c.iter().map(|&i| boxes[i].x0).fold(f32::INFINITY, f32::min);
            let cy0 = c.iter().map(|&i| boxes[i].y0).fold(f32::INFINITY, f32::min);
            let cx1 = c
                .iter()
                .map(|&i| boxes[i].x1)
                .fold(f32::NEG_INFINITY, f32::max);
            let cy1 = c
                .iter()
                .map(|&i| boxes[i].y1)
                .fold(f32::NEG_INFINITY, f32::max);
            (cx0, cy0, cx1, cy1)
        })
        .collect();

    let has_side_by_side = col_bounds.iter().enumerate().any(|(idx, a)| {
        col_bounds[idx + 1..]
            .iter()
            .any(|b| a.1.max(b.1) < a.3.min(b.3))
    });
    if !has_side_by_side {
        return emit_band(ids, boxes, hm);
    }

    let mut spanning: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|&i| {
            let eb = boxes[i];
            let overlaps = col_bounds
                .iter()
                .filter(|&&(cx0, _, cx1, _)| eb.x1.min(cx1) - eb.x0.max(cx0) > 0.2 * hm)
                .count();
            overlaps >= 2
        })
        .collect();

    if spanning.is_empty() {
        return emit_band(ids, boxes, hm);
    }

    spanning.sort_by(|&a, &b| {
        boxes[a]
            .cy()
            .total_cmp(&boxes[b].cy())
            .then_with(|| boxes[b].x1.total_cmp(&boxes[a].x1))
    });

    let mut remaining: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|i| !spanning.contains(i))
        .collect();
    let mut flow = Vec::with_capacity(ids.len());
    for s in spanning {
        let sy = boxes[s].cy();
        let (before, after): (Vec<usize>, Vec<usize>) =
            remaining.into_iter().partition(|&i| boxes[i].cy() < sy);
        if !before.is_empty() {
            flow.extend(emit_band(&before, boxes, hm));
        }
        flow.push(s);
        remaining = after;
    }
    if !remaining.is_empty() {
        flow.extend(emit_band(&remaining, boxes, hm));
    }
    flow
}

fn percentile_sorted(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (p / 100.0) * (sorted.len() - 1) as f32;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_two_column_with_spanning_headings_keeps_rtl_order() {
        let boxes = vec![
            Box2D::new(150.0, 80.0, 850.0, 130.0),  // 0: spanning heading 1
            Box2D::new(540.0, 180.0, 900.0, 215.0), // 1: right col 1
            Box2D::new(540.0, 235.0, 900.0, 270.0), // 2: right col 1
            Box2D::new(100.0, 180.0, 460.0, 215.0), // 3: left col 1
            Box2D::new(100.0, 235.0, 460.0, 270.0), // 4: left col 1
            Box2D::new(150.0, 340.0, 850.0, 390.0), // 5: spanning heading 2
            Box2D::new(540.0, 440.0, 900.0, 475.0), // 6: right col 2
            Box2D::new(540.0, 495.0, 900.0, 530.0), // 7: right col 2
            Box2D::new(100.0, 440.0, 460.0, 475.0), // 8: left col 2
            Box2D::new(100.0, 495.0, 460.0, 530.0), // 9: left col 2
        ];
        assert_eq!(
            order_lines(&boxes, 1000.0, 1400.0),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        );
    }

    #[test]
    fn landscape_spread_reads_right_page_before_left_page() {
        let boxes = vec![
            Box2D::new(100.0, 100.0, 700.0, 140.0), // 0: left page line 1
            Box2D::new(100.0, 160.0, 700.0, 200.0), // 1: left page line 2
            Box2D::new(100.0, 220.0, 700.0, 260.0), // 2: left page line 3
            Box2D::new(1050.0, 100.0, 1650.0, 140.0), // 3: right page line 1
            Box2D::new(1050.0, 160.0, 1650.0, 200.0), // 4: right page line 2
            Box2D::new(1050.0, 220.0, 1650.0, 260.0), // 5: right page line 3
        ];
        assert_eq!(order_lines(&boxes, 1800.0, 1000.0), vec![3, 4, 5, 0, 1, 2]);
    }
}
