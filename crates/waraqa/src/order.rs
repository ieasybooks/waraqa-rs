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
    /// Construct a bounding box from `(x0, y0, x1, y1)` corners.
    pub const fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub(crate) fn from_points(points: impl IntoIterator<Item = (f32, f32)>) -> Option<Self> {
        let mut iter = points.into_iter();
        let (x, y) = iter.next()?;
        let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
        for (px, py) in iter {
            x0 = x0.min(px);
            y0 = y0.min(py);
            x1 = x1.max(px);
            y1 = y1.max(py);
        }
        Some(Self { x0, y0, x1, y1 })
    }

    fn union_all(boxes: impl IntoIterator<Item = Self>) -> Option<Self> {
        let mut iter = boxes.into_iter();
        let mut acc = iter.next()?;
        for b in iter {
            acc.x0 = acc.x0.min(b.x0);
            acc.y0 = acc.y0.min(b.y0);
            acc.x1 = acc.x1.max(b.x1);
            acc.y1 = acc.y1.max(b.y1);
        }
        Some(acc)
    }

    /// Horizontal span (`x1 - x0`, clamped at `0.0`).
    pub fn width(self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    /// Vertical span (`y1 - y0`, clamped at `0.0`).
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

    pub(crate) fn aspect_ratio(self) -> f32 {
        self.width() / self.height().max(1.0)
    }
}

pub(crate) fn median_sorted(sorted: &[f32]) -> Option<f32> {
    if sorted.is_empty() {
        return None;
    }
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some(f32::midpoint(sorted[mid - 1], sorted[mid]))
    } else {
        Some(sorted[mid])
    }
}

fn median_line_height(boxes: &[Box2D]) -> f32 {
    let mut hs: Vec<f32> = boxes.iter().map(|b| b.height()).collect();
    hs.sort_by(f32::total_cmp);
    median_sorted(&hs).unwrap_or(1.0).max(1.0)
}

fn split_spread(boxes: &[Box2D], width: f32, height: f32) -> Option<(Vec<usize>, Vec<usize>)> {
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

    let allowed = ((0.04 * boxes.len() as f32).floor() as usize).max(1);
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
    let mut left_only = 0_usize;
    let mut right_only = 0_usize;
    let mut body_crossing = 0_usize;
    let mut total_crossing = 0_usize;
    for b in boxes {
        let crosses = b.x0 < g && b.x1 > g;
        if crosses {
            total_crossing += 1;
            let c = b.cy();
            if c >= y_lo && c <= y_hi {
                body_crossing += 1;
            }
        } else if b.width() < 0.6 * width {
            if b.x1 <= g {
                left_only += 1;
            } else if b.x0 >= g {
                right_only += 1;
            }
        }
    }
    if left_only < 2
        || right_only < 2
        || body_crossing > allowed
        || total_crossing * 4 >= boxes.len()
    {
        return None;
    }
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

fn columns(ids: &[usize], boxes: &[Box2D], hm: f32) -> Vec<Vec<usize>> {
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

pub(crate) fn order_lines(boxes: &[Box2D], width: f32, height: f32) -> Vec<usize> {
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

fn group_rows(ids: &[usize], boxes: &[Box2D], hm: f32) -> Vec<Vec<usize>> {
    let mut sorted = ids.to_vec();
    sorted.sort_by(|&a, &b| boxes[a].cy().total_cmp(&boxes[b].cy()));
    let mut out: Vec<(f32, Vec<usize>)> = Vec::new();
    for i in sorted {
        let cy = boxes[i].cy();
        if let Some((row_cy, members)) = out.last_mut()
            && (cy - *row_cy).abs() < 0.5 * hm
        {
            members.push(i);
        } else {
            out.push((cy, vec![i]));
        }
    }
    out.into_iter().map(|(_, members)| members).collect()
}

fn detect_columns(candidates: &[usize], boxes: &[Box2D], hm: f32) -> Vec<Box2D> {
    let mut cols: Vec<Vec<usize>> = columns(candidates, boxes, hm)
        .into_iter()
        .filter(|c| c.len() >= 2)
        .collect();
    if cols.len() >= 3 {
        // Drop stacks of vertically isolated gutter headings that never share a y-band
        // with any line in another column (matches Python `rules.py:_detect_columns`).
        let filtered: Vec<Vec<usize>> = cols
            .iter()
            .enumerate()
            .filter_map(|(idx, col)| {
                let shares_band = col.iter().any(|&i| {
                    let bi = boxes[i];
                    cols.iter().enumerate().any(|(other_idx, other)| {
                        other_idx != idx
                            && other
                                .iter()
                                .any(|&j| bi.y0 < boxes[j].y1 && bi.y1 > boxes[j].y0)
                    })
                });
                shares_band.then(|| col.clone())
            })
            .collect();
        if filtered.len() >= 2 {
            cols = filtered;
        }
    }
    if cols.len() < 2 {
        return Vec::new();
    }
    let bounds: Vec<Box2D> = cols
        .iter()
        .filter_map(|c| Box2D::union_all(c.iter().map(|&i| boxes[i])))
        .collect();
    let has_side_by_side = bounds.iter().enumerate().any(|(idx, a)| {
        bounds[idx + 1..]
            .iter()
            .any(|b| a.y0.max(b.y0) < a.y1.min(b.y1))
    });
    if has_side_by_side { bounds } else { Vec::new() }
}

/// Stage 3 fallback for staggered two-column layouts with narrow bridging lines:
/// find the gutter x-coordinate in the middle 50% of the span that minimizes crossings.
fn detect_gutter_valley_columns(
    narrow: &[usize],
    boxes: &[Box2D],
    part_bounds: Box2D,
    hm: f32,
) -> Vec<Box2D> {
    if narrow.len() < 4 {
        return Vec::new();
    }
    let span_w = part_bounds.width().max(1.0);
    let lo = part_bounds.x0 + 0.25 * span_w;
    let hi = part_bounds.x1 - 0.25 * span_w;
    if hi <= lo {
        return Vec::new();
    }

    let mut stops = Vec::with_capacity(narrow.len() * 2 + 2);
    stops.push(lo);
    stops.push(hi);
    for &i in narrow {
        let b = boxes[i];
        if b.x0 > lo && b.x0 < hi {
            stops.push(b.x0);
        }
        if b.x1 > lo && b.x1 < hi {
            stops.push(b.x1);
        }
    }
    stops.sort_by(f32::total_cmp);

    let mut runs: Vec<(f32, f32, usize)> = Vec::new();
    for pair in stops.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if b - a <= 1e-6 {
            continue;
        }
        let mid = f32::midpoint(a, b);
        let count = narrow
            .iter()
            .filter(|&&i| boxes[i].x0 < mid && mid < boxes[i].x1)
            .count();
        if let Some(last) = runs.last_mut()
            && last.2 == count
        {
            last.1 = b;
        } else {
            runs.push((a, b, count));
        }
    }
    let Some(min_cross) = runs.iter().map(|&(_, _, c)| c).min() else {
        return Vec::new();
    };
    let Some(&(best_a, best_b, _)) = runs
        .iter()
        .filter(|&&(_, _, c)| c == min_cross)
        .max_by(|&&(a0, b0, _), &&(a1, b1, _)| (b0 - a0).total_cmp(&(b1 - a1)))
    else {
        return Vec::new();
    };
    let gx = f32::midpoint(best_a, best_b);

    let mut left_side = Vec::new();
    let mut right_side = Vec::new();
    let mut crossers = 0_usize;
    for &i in narrow {
        let b = boxes[i];
        let fits_left = b.x1 <= gx + 0.2 * hm;
        let fits_right = b.x0 >= gx - 0.2 * hm;
        if fits_left && !fits_right {
            left_side.push(i);
        } else if fits_right && !fits_left {
            right_side.push(i);
        } else {
            crossers += 1;
        }
    }
    if left_side.len() < 2
        || right_side.len() < 2
        || crossers >= left_side.len().min(right_side.len())
    {
        return Vec::new();
    }
    let Some(left_bounds) = Box2D::union_all(left_side.iter().map(|&i| boxes[i])) else {
        return Vec::new();
    };
    let Some(right_bounds) = Box2D::union_all(right_side.iter().map(|&i| boxes[i])) else {
        return Vec::new();
    };
    let separated = left_bounds.x1 < right_bounds.x0 - 0.4 * hm;
    let overlaps_vertically =
        left_bounds.y0.max(right_bounds.y0) < left_bounds.y1.min(right_bounds.y1);
    if separated && overlaps_vertically {
        vec![right_bounds, left_bounds]
    } else {
        Vec::new()
    }
}

fn order_page_part(ids: &[usize], boxes: &[Box2D], hm: f32) -> Vec<usize> {
    if ids.len() < 3 {
        return emit_band(ids, boxes, hm);
    }
    let Some(part_bounds) = Box2D::union_all(ids.iter().map(|&i| boxes[i])) else {
        return Vec::new();
    };
    let span_w = part_bounds.width().max(1.0);

    let narrow: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|&i| boxes[i].width() < 0.58 * span_w)
        .collect();

    // Stage 1: direct clustering of narrow lines.
    let mut col_bounds = detect_columns(&narrow, boxes, hm);
    // Stage 2: paired-row fallback so standalone centered headings cannot bridge columns.
    if col_bounds.is_empty() {
        let paired: Vec<usize> = group_rows(&narrow, boxes, hm)
            .into_iter()
            .filter(|row| row.len() >= 2)
            .flatten()
            .collect();
        col_bounds = detect_columns(&paired, boxes, hm);
    }
    // Stage 3: gutter-valley fallback for staggered columns with narrow bridging lines.
    if col_bounds.is_empty() {
        col_bounds = detect_gutter_valley_columns(&narrow, boxes, part_bounds, hm);
    }
    if col_bounds.len() < 2 {
        return emit_band(ids, boxes, hm);
    }

    let mut sorted_cols = col_bounds.clone();
    sorted_cols.sort_by(|a, b| a.x0.total_cmp(&b.x0));
    let gutters: Vec<(f32, f32)> = sorted_cols
        .windows(2)
        .filter_map(|pair| (pair[1].x0 > pair[0].x1).then_some((pair[0].x1, pair[1].x0)))
        .collect();

    let mut spanning: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|&i| {
            let eb = boxes[i];
            let overlaps = col_bounds
                .iter()
                .filter(|col| eb.x1.min(col.x1) - eb.x0.max(col.x0) > 0.2 * hm)
                .count();
            if overlaps >= 2 {
                return true;
            }
            let cx = eb.cx();
            let in_gutter = gutters.iter().any(|&(gx0, gx1)| gx0 <= cx && cx <= gx1);
            if !in_gutter || eb.width() < 1.2 * hm {
                return false;
            }
            !ids.iter().any(|&j| {
                if j == i {
                    return false;
                }
                let ob = boxes[j];
                ob.y0.max(eb.y0) < ob.y1.min(eb.y1) || (ob.cy() - eb.cy()).abs() < 0.5 * hm
            })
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
        // Provided in scrambled left-to-right / bottom-to-top order to catch no-op regressions.
        let boxes = vec![
            Box2D::new(100.0, 235.0, 460.0, 270.0), // 0: section 1, left col line 2
            Box2D::new(540.0, 495.0, 900.0, 530.0), // 1: section 2, right col line 2
            Box2D::new(150.0, 80.0, 850.0, 130.0),  // 2: top spanning heading
            Box2D::new(100.0, 440.0, 460.0, 475.0), // 3: section 2, left col line 1
            Box2D::new(540.0, 180.0, 900.0, 215.0), // 4: section 1, right col line 1
            Box2D::new(150.0, 340.0, 850.0, 390.0), // 5: middle spanning heading
            Box2D::new(100.0, 180.0, 460.0, 215.0), // 6: section 1, left col line 1
            Box2D::new(540.0, 235.0, 900.0, 270.0), // 7: section 1, right col line 2
            Box2D::new(100.0, 495.0, 460.0, 530.0), // 8: section 2, left col line 2
            Box2D::new(540.0, 440.0, 900.0, 475.0), // 9: section 2, right col line 1
        ];
        assert_eq!(
            order_lines(&boxes, 1000.0, 1400.0),
            vec![2, 4, 7, 6, 0, 5, 9, 1, 3, 8]
        );
    }

    #[test]
    fn landscape_spread_reads_right_page_before_left_page() {
        let boxes = vec![
            Box2D::new(100.0, 100.0, 700.0, 140.0),
            Box2D::new(100.0, 160.0, 700.0, 200.0),
            Box2D::new(100.0, 220.0, 700.0, 260.0),
            Box2D::new(1050.0, 100.0, 1650.0, 140.0),
            Box2D::new(1050.0, 160.0, 1650.0, 200.0),
            Box2D::new(1050.0, 220.0, 1650.0, 260.0),
        ];
        assert_eq!(order_lines(&boxes, 1800.0, 1000.0), vec![3, 4, 5, 0, 1, 2]);
    }

    #[test]
    fn landscape_single_page_with_wide_alternating_lines_is_not_split_as_spread() {
        // Six wide lines (>60% of 456 px width) whose horizontal midpoints alternate across
        // the page midpoint (228 px). Without positive two-column evidence, a naive gutter
        // check would falsely split them into [0, 2, 4, 1, 3, 5].
        let boxes = vec![
            Box2D::new(60.0, 30.0, 420.0, 70.0),   // 0: cx = 240 (> 228)
            Box2D::new(30.0, 90.0, 400.0, 130.0),  // 1: cx = 215 (< 228)
            Box2D::new(65.0, 150.0, 425.0, 190.0), // 2: cx = 245 (> 228)
            Box2D::new(25.0, 210.0, 395.0, 250.0), // 3: cx = 210 (< 228)
            Box2D::new(70.0, 270.0, 430.0, 310.0), // 4: cx = 250 (> 228)
            Box2D::new(20.0, 330.0, 390.0, 370.0), // 5: cx = 205 (< 228)
        ];
        assert_eq!(order_lines(&boxes, 456.0, 402.0), vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn narrow_centered_headings_do_not_merge_two_columns() {
        // Two sections separated by narrow centered headings (width 400 < 0.58 * 800 = 464).
        let boxes = vec![
            Box2D::new(300.0, 80.0, 700.0, 115.0), // 0: section 1 narrow centered heading
            Box2D::new(540.0, 170.0, 900.0, 205.0), // 1: s1 right 1
            Box2D::new(100.0, 170.0, 460.0, 205.0), // 2: s1 left 1
            Box2D::new(540.0, 230.0, 900.0, 265.0), // 3: s1 right 2
            Box2D::new(100.0, 230.0, 460.0, 265.0), // 4: s1 left 2
            Box2D::new(300.0, 340.0, 700.0, 375.0), // 5: section 2 narrow centered heading
            Box2D::new(540.0, 430.0, 900.0, 465.0), // 6: s2 right 1
            Box2D::new(100.0, 430.0, 460.0, 465.0), // 7: s2 left 1
            Box2D::new(540.0, 490.0, 900.0, 525.0), // 8: s2 right 2
            Box2D::new(100.0, 490.0, 460.0, 525.0), // 9: s2 left 2
        ];
        assert_eq!(
            order_lines(&boxes, 1000.0, 1400.0),
            vec![0, 1, 3, 2, 4, 5, 6, 8, 7, 9]
        );
    }

    #[test]
    fn staggered_two_columns_with_narrow_centered_heading_use_gutter_valley() {
        // Every left-column line is offset vertically by 30px (> 0.5 * 35) from right-column lines
        // so paired-row grouping finds no 2-line rows; Stage 3 gutter valley must recover both cols.
        let boxes = vec![
            Box2D::new(300.0, 80.0, 700.0, 115.0), // 0: top narrow centered heading
            Box2D::new(540.0, 160.0, 900.0, 195.0), // 1: s1 right 1
            Box2D::new(100.0, 190.0, 460.0, 225.0), // 2: s1 left 1 (staggered)
            Box2D::new(540.0, 240.0, 900.0, 275.0), // 3: s1 right 2
            Box2D::new(100.0, 270.0, 460.0, 305.0), // 4: s1 left 2 (staggered)
            Box2D::new(300.0, 360.0, 700.0, 395.0), // 5: middle narrow centered heading
            Box2D::new(540.0, 440.0, 900.0, 475.0), // 6: s2 right 1
            Box2D::new(100.0, 470.0, 460.0, 505.0), // 7: s2 left 1 (staggered)
            Box2D::new(540.0, 520.0, 900.0, 555.0), // 8: s2 right 2
            Box2D::new(100.0, 550.0, 460.0, 585.0), // 9: s2 left 2 (staggered)
        ];
        assert_eq!(
            order_lines(&boxes, 1000.0, 1400.0),
            vec![0, 1, 3, 2, 4, 5, 6, 8, 7, 9]
        );
    }

    #[test]
    fn super_short_gutter_heading_divides_sections_but_tiny_speckle_does_not() {
        // Heading 470..530 (width 60 >= 1.2 * 35 = 42) sits wholly inside gutter 460..540.
        let boxes = vec![
            Box2D::new(540.0, 160.0, 900.0, 195.0), // 0: s1 right 1
            Box2D::new(100.0, 160.0, 460.0, 195.0), // 1: s1 left 1
            Box2D::new(540.0, 220.0, 900.0, 255.0), // 2: s1 right 2
            Box2D::new(100.0, 220.0, 460.0, 255.0), // 3: s1 left 2
            Box2D::new(470.0, 320.0, 530.0, 355.0), // 4: super-short gutter heading
            Box2D::new(540.0, 420.0, 900.0, 455.0), // 5: s2 right 1
            Box2D::new(100.0, 420.0, 460.0, 455.0), // 6: s2 left 1
            Box2D::new(540.0, 480.0, 900.0, 515.0), // 7: s2 right 2
            Box2D::new(100.0, 480.0, 460.0, 515.0), // 8: s2 left 2
        ];
        assert_eq!(
            order_lines(&boxes, 1000.0, 1400.0),
            vec![0, 2, 1, 3, 4, 5, 7, 6, 8]
        );

        // Replace the heading with a tiny smudge (width 16 < 1.2 * 35): must NOT divide sections,
        // so the full right column reads before the smudge and the full left column.
        let mut with_speckle = boxes;
        with_speckle[4] = Box2D::new(492.0, 320.0, 508.0, 355.0);
        assert_eq!(
            order_lines(&with_speckle, 1000.0, 1400.0),
            vec![0, 2, 5, 7, 4, 1, 3, 6, 8]
        );
    }

    #[test]
    fn column_local_heading_stays_inside_right_column() {
        // Heading 600..840 sits strictly inside the right column (540..900) and must not split
        // the page into horizontal bands across both columns.
        let boxes = vec![
            Box2D::new(540.0, 160.0, 900.0, 195.0), // 0: right 1
            Box2D::new(100.0, 160.0, 460.0, 195.0), // 1: left 1
            Box2D::new(540.0, 220.0, 900.0, 255.0), // 2: right 2
            Box2D::new(100.0, 220.0, 460.0, 255.0), // 3: left 2
            Box2D::new(600.0, 320.0, 840.0, 355.0), // 4: right-column local heading
            Box2D::new(540.0, 420.0, 900.0, 455.0), // 5: right 3
            Box2D::new(100.0, 420.0, 460.0, 455.0), // 6: left 3
            Box2D::new(540.0, 480.0, 900.0, 515.0), // 7: right 4
            Box2D::new(100.0, 480.0, 460.0, 515.0), // 8: left 4
        ];
        assert_eq!(
            order_lines(&boxes, 1000.0, 1400.0),
            vec![0, 2, 4, 5, 7, 1, 3, 6, 8]
        );
    }

    #[test]
    fn repeated_gutter_headings_divide_sections_instead_of_forming_third_column() {
        // Exact 10-box geometry from Python `test_turath_book_pipeline.py:1780`:
        // two vertically isolated narrow gutter headings (470..530) separating two 2-column sections.
        let boxes = vec![
            Box2D::new(470.0, 40.0, 530.0, 72.0), // 0: section 1 gutter heading
            Box2D::new(540.0, 110.0, 900.0, 140.0), // 1: s1 right 1
            Box2D::new(540.0, 155.0, 900.0, 185.0), // 2: s1 right 2
            Box2D::new(100.0, 110.0, 460.0, 140.0), // 3: s1 left 1
            Box2D::new(100.0, 155.0, 460.0, 185.0), // 4: s1 left 2
            Box2D::new(470.0, 250.0, 530.0, 282.0), // 5: section 2 gutter heading
            Box2D::new(540.0, 320.0, 900.0, 350.0), // 6: s2 right 1
            Box2D::new(540.0, 365.0, 900.0, 395.0), // 7: s2 right 2
            Box2D::new(100.0, 320.0, 460.0, 350.0), // 8: s2 left 1
            Box2D::new(100.0, 365.0, 460.0, 395.0), // 9: s2 left 2
        ];
        assert_eq!(
            order_lines(&boxes, 1000.0, 1400.0),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        );
    }

    #[test]
    fn median_sorted_averages_two_middle_elements_for_even_slices() {
        assert_eq!(median_sorted(&[]), None);
        assert_eq!(median_sorted(&[3.0]), Some(3.0));
        assert!((median_sorted(&[0.5, 0.7, 0.9, 1.1]).unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(median_sorted(&[0.5, 0.7, 1.1]), Some(0.7));

        let boxes = [
            Box2D::new(0.0, 0.0, 100.0, 20.0),
            Box2D::new(0.0, 30.0, 100.0, 70.0),
        ];
        assert!((median_line_height(&boxes) - 30.0).abs() < 1e-6);
    }
}
