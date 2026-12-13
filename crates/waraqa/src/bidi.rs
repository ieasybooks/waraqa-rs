//! Bidirectional reading-order reconstruction for mixed RTL/LTR OCR output.
//!
//! The CTC line reader emits characters left-to-right in visual order.
//! `logical_from_visual` reconstructs logical Unicode reading order (UAX #9)
//! and verifies candidate strings against `visual_label`.
//!
//! Quranic ornate parentheses `﴾` (U+FD3E) and `﴿` (U+FD3F) are intentionally
//! excluded from mirroring per UAX #9 (`Bidi_Mirrored = No`).

use unicode_bidi::{BidiClass, bidi_class};

const BRACKET_PAIRS: [(char, char); 3] = [('(', ')'), ('[', ']'), ('{', '}')];
const MIRROR_PAIRS: [(char, char); 6] = [
    ('(', ')'),
    ('[', ']'),
    ('{', '}'),
    ('<', '>'),
    ('«', '»'),
    ('‹', '›'),
];

fn mirror(c: char) -> char {
    for (open, close) in MIRROR_PAIRS {
        if c == open {
            return close;
        }
        if c == close {
            return open;
        }
    }
    c
}

fn closing_bracket(c: char) -> Option<char> {
    BRACKET_PAIRS
        .iter()
        .find_map(|&(open, close)| (open == c).then_some(close))
}

fn is_closing_bracket(c: char) -> bool {
    BRACKET_PAIRS.iter().any(|&(_, close)| close == c)
}

fn is_arabic_punct(c: char) -> bool {
    matches!(c, '،' | '؛' | '؟' | '«' | '»')
}

pub(crate) fn logical_from_visual(visual: &str) -> String {
    if !has_rtl(visual) {
        return visual.to_owned();
    }
    let candidates = [
        islands(visual, true),
        reverse_runs(visual),
        islands(visual, false),
    ];
    for base in [1_u8, 0_u8] {
        for candidate in &candidates {
            if visual_label(candidate, base) == visual {
                return candidate.clone();
            }
        }
    }
    candidates[0].clone()
}

fn visual_label(text: &str, base: u8) -> String {
    let chars: Vec<char> = text.chars().collect();
    let levels = bidi_levels(&chars, base);
    visual_order(&levels)
        .into_iter()
        .map(|i| {
            if levels[i] % 2 == 1 {
                mirror(chars[i])
            } else {
                chars[i]
            }
        })
        .collect()
}

fn normalized_class(c: char) -> BidiClass {
    match bidi_class(c) {
        class @ (BidiClass::L
        | BidiClass::R
        | BidiClass::AL
        | BidiClass::EN
        | BidiClass::AN
        | BidiClass::ES
        | BidiClass::ET
        | BidiClass::CS
        | BidiClass::NSM
        | BidiClass::BN
        | BidiClass::B
        | BidiClass::S
        | BidiClass::WS) => class,
        _ => BidiClass::ON,
    }
}

fn strong(k: BidiClass) -> Option<BidiClass> {
    match k {
        BidiClass::R | BidiClass::EN | BidiClass::AN => Some(BidiClass::R),
        BidiClass::L => Some(BidiClass::L),
        _ => None,
    }
}

fn as_strong(k: BidiClass) -> BidiClass {
    match k {
        BidiClass::R | BidiClass::EN | BidiClass::AN => BidiClass::R,
        other => other,
    }
}

fn runs<T>(items: &[T], pred: impl Fn(&T) -> bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (k, item) in items.iter().enumerate() {
        if pred(item) {
            if start.is_none() {
                start = Some(k);
            }
        } else if let Some(s) = start.take() {
            out.push((s, k));
        }
    }
    if let Some(s) = start {
        out.push((s, items.len()));
    }
    out
}

fn bracket_pairs(chars: &[char], types: &[BidiClass]) -> Vec<(usize, usize)> {
    let mut stack: Vec<(char, usize)> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (k, &ch) in chars.iter().enumerate() {
        if types[k] != BidiClass::ON {
            continue;
        }
        if let Some(close) = closing_bracket(ch) {
            if stack.len() < 63 {
                stack.push((close, k));
            }
        } else if is_closing_bracket(ch) {
            for depth in (0..stack.len()).rev() {
                if stack[depth].0 == ch {
                    pairs.push((stack[depth].1, k));
                    stack.truncate(depth);
                    break;
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

#[allow(clippy::too_many_lines)]
fn bidi_levels(chars: &[char], base: u8) -> Vec<u8> {
    let n = chars.len();
    let types: Vec<BidiClass> = chars.iter().copied().map(normalized_class).collect();
    let real: Vec<usize> = (0..n).filter(|&i| types[i] != BidiClass::BN).collect();
    let mut t: Vec<BidiClass> = real.iter().map(|&i| types[i]).collect();
    let sos = if base % 2 == 1 {
        BidiClass::R
    } else {
        BidiClass::L
    };
    let embedding = sos;

    // W1
    for k in 0..t.len() {
        if t[k] == BidiClass::NSM {
            t[k] = if k > 0 { t[k - 1] } else { sos };
        }
    }
    // W2
    let mut last = sos;
    for k in &mut t {
        if matches!(*k, BidiClass::R | BidiClass::L | BidiClass::AL) {
            last = *k;
        } else if *k == BidiClass::EN && last == BidiClass::AL {
            *k = BidiClass::AN;
        }
    }
    // W3
    for k in &mut t {
        if *k == BidiClass::AL {
            *k = BidiClass::R;
        }
    }
    // W4
    if t.len() >= 3 {
        for k in 1..(t.len() - 1) {
            if t[k] == BidiClass::ES && t[k - 1] == BidiClass::EN && t[k + 1] == BidiClass::EN {
                t[k] = BidiClass::EN;
            } else if t[k] == BidiClass::CS
                && t[k - 1] == t[k + 1]
                && matches!(t[k - 1], BidiClass::EN | BidiClass::AN)
            {
                t[k] = t[k - 1];
            }
        }
    }
    // W5
    for (start, end) in runs(&t, |&x| x == BidiClass::ET) {
        if (start > 0 && t[start - 1] == BidiClass::EN)
            || (end < t.len() && t[end] == BidiClass::EN)
        {
            t[start..end].fill(BidiClass::EN);
        }
    }
    // W6
    for k in &mut t {
        if matches!(*k, BidiClass::ES | BidiClass::ET | BidiClass::CS) {
            *k = BidiClass::ON;
        }
    }
    // W7
    let mut last = sos;
    for k in &mut t {
        if matches!(*k, BidiClass::R | BidiClass::L) {
            last = *k;
        } else if *k == BidiClass::EN && last == BidiClass::L {
            *k = BidiClass::L;
        }
    }
    // N0
    let real_chars: Vec<char> = real.iter().map(|&i| chars[i]).collect();
    for (open, close) in bracket_pairs(&real_chars, &t) {
        let mut has_l = false;
        let mut has_r = false;
        for &x in &t[(open + 1)..close] {
            match strong(x) {
                Some(BidiClass::L) => has_l = true,
                Some(BidiClass::R) => has_r = true,
                _ => {}
            }
        }
        if !has_l && !has_r {
            continue;
        }
        let emb_in = (embedding == BidiClass::L && has_l) || (embedding == BidiClass::R && has_r);
        let direction = if emb_in {
            embedding
        } else {
            (0..open).rev().find_map(|q| strong(t[q])).unwrap_or(sos)
        };
        t[open] = direction;
        t[close] = direction;
    }
    // N1, N2
    for (start, end) in runs(&t, |&x| {
        matches!(
            x,
            BidiClass::B | BidiClass::S | BidiClass::WS | BidiClass::ON
        )
    }) {
        let before = if start > 0 {
            as_strong(t[start - 1])
        } else {
            sos
        };
        let after = if end < t.len() {
            as_strong(t[end])
        } else {
            sos
        };
        let fill = if before == after { before } else { embedding };
        t[start..end].fill(fill);
    }
    // I1, I2
    let mut levels = vec![base; n];
    for (&i, &x) in real.iter().zip(&t) {
        levels[i] = if base.is_multiple_of(2) {
            base + match x {
                BidiClass::R => 1,
                BidiClass::AN | BidiClass::EN => 2,
                _ => 0,
            }
        } else {
            base + u8::from(matches!(x, BidiClass::L | BidiClass::EN | BidiClass::AN))
        };
    }
    for i in 0..n {
        if types[i] == BidiClass::BN {
            levels[i] = if i > 0 {
                levels[i - 1]
            } else if i + 1 < n {
                levels[i + 1]
            } else {
                base
            };
        }
    }
    // L1: trailing whitespace resets to base level
    let mut i = n;
    while i > 0 && matches!(types[i - 1], BidiClass::WS | BidiClass::BN) {
        i -= 1;
        levels[i] = base;
    }
    levels
}

fn visual_order(levels: &[u8]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..levels.len()).collect();
    let Some(min_odd) = levels.iter().copied().filter(|&l| l % 2 == 1).min() else {
        return order;
    };
    let max_level = levels.iter().copied().max().unwrap_or(0);
    for level in (min_odd..=max_level).rev() {
        for (start, end) in runs(&order, |&i| levels[i] >= level) {
            order[start..end].reverse();
        }
    }
    order
}

fn has_rtl(s: &str) -> bool {
    if s.chars()
        .any(|c| matches!(bidi_class(c), BidiClass::R | BidiClass::AL))
    {
        return true;
    }
    if s.chars().any(|c| bidi_class(c) == BidiClass::L) {
        return false;
    }
    s.chars()
        .any(|c| bidi_class(c) == BidiClass::AN || is_arabic_punct(c))
}

fn reverse_runs(visual: &str) -> String {
    let reversed: Vec<char> = visual.chars().rev().map(mirror).collect();
    let levels = bidi_levels(&reversed, 1);
    let mut out = String::with_capacity(visual.len());
    let mut cursor = 0;
    for (start, end) in runs(&levels, |&l| l.is_multiple_of(2)) {
        out.extend(&reversed[cursor..start]);
        for &c in reversed[start..end].iter().rev() {
            out.push(mirror(c));
        }
        cursor = end;
    }
    out.extend(&reversed[cursor..]);
    out
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum IslandKind {
    Ltr,
    Rtl,
    Digit,
    Neutral,
}

fn open_brackets(chars: &[char]) -> i32 {
    let mut balance = 0_i32;
    for &c in chars {
        if closing_bracket(c).is_some() {
            balance += 1;
        } else if is_closing_bracket(c) {
            balance -= 1;
        }
    }
    balance
}

fn islands(visual: &str, digits_join: bool) -> String {
    let chars: Vec<char> = visual.chars().collect();
    let kinds: Vec<IslandKind> = chars
        .iter()
        .map(|&c| match bidi_class(c) {
            BidiClass::L => IslandKind::Ltr,
            BidiClass::EN | BidiClass::AN if digits_join => IslandKind::Ltr,
            BidiClass::R | BidiClass::AL => IslandKind::Rtl,
            BidiClass::EN | BidiClass::AN => IslandKind::Digit,
            _ => IslandKind::Neutral,
        })
        .collect();

    let mut tokens: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if matches!(kinds[i], IslandKind::Ltr | IslandKind::Digit) {
            let k = kinds[i];
            let mut j = i;
            let mut last = i;
            while j < chars.len()
                && kinds[j] != IslandKind::Rtl
                && !(matches!(kinds[j], IslandKind::Ltr | IslandKind::Digit) && kinds[j] != k)
            {
                if kinds[j] == k {
                    last = j;
                }
                j += 1;
            }
            while last + 1 < chars.len()
                && is_closing_bracket(chars[last + 1])
                && open_brackets(&chars[i..=last]) > 0
            {
                last += 1;
            }
            tokens.push(chars[i..=last].iter().collect());
            i = last + 1;
        } else {
            tokens.push(mirror(chars[i]).to_string());
            i += 1;
        }
    }
    tokens.into_iter().rev().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstructs_logical_order_from_known_visual_ctc_strings() {
        // External visual-LTR -> logical-Unicode ground-truth oracles.
        let cases = [
            // Pure Arabic RTL with trailing period on visual left
            (".ابحرم", "مرحبا."),
            // Arabic with Latin embedded run and digits
            (".CPU ىلع ONNX Runtime دمتعت", "تعتمد ONNX Runtime على CPU."),
            // Parentheses around Arabic-Indic digits: logical '(' mirrors to ')' on visual right,
            // and logical ')' mirrors to '(' on visual left, so visual LTR is "(١٤٢)".
            (".٢٠٢٦ ماع (١٤٢) ةحفص", "صفحة (١٤٢) عام ٢٠٢٦."),
            // Arabic guillemets mirror identically, so visual LTR is "«ةينلا»".
            ("«ةينلا»", "«النية»"),
            // Quranic ornate parentheses are NOT mirrored (UAX #9 Bidi_Mirrored = No)
            (".﴾ركذلا﴿", "﴿الذكر﴾."),
            // Pure LTR English passes through untouched
            ("Plain English 123 (2026)", "Plain English 123 (2026)"),
            // Pure Arabic-Indic digits stay LTR
            ("١٢٣", "١٢٣"),
            // Arabic + Latin + Arabic-Indic digits exercises islands(..., false)
            ("١٢٣ ABC لاثم", "مثال ABC ١٢٣"),
        ];
        for (visual, expected_logical) in cases {
            assert_eq!(
                logical_from_visual(visual),
                expected_logical,
                "failed for visual {visual:?}"
            );
        }
        // Verify LTR paragraph base (base = 0) mirrors UAX #9 directly in visual_label,
        // including W2 (EN after AL becomes AN inside the RTL run) vs strong L.
        assert_eq!(
            visual_label("Figure 1: مثال (2026)", 0),
            "Figure 1: (2026) لاثم"
        );
        assert_eq!(
            visual_label("Figure 1: مثال (ABC)", 0),
            "Figure 1: لاثم (ABC)"
        );
    }

    #[test]
    fn numeric_only_strings_match_python_bidi_policy() {
        // European-digit-only strings have no RTL characters and pass through unchanged.
        assert_eq!(logical_from_visual("-123"), "-123");
        assert_eq!(logical_from_visual("10 - 25"), "10 - 25");
        assert_eq!(logical_from_visual("(123)"), "(123)");

        // Arabic-Indic digit strings (BidiClass::AN) resolve under an RTL paragraph base (base=1),
        // matching Python `waraqa.bidi.logical_from_visual` and round-tripping via `visual_label`.
        for (visual, expected_logical) in [
            ("-١٢٣", "١٢٣-"),
            ("١٢٣-", "-١٢٣"),
            ("١٠ - ٢٥", "٢٥ - ١٠"),
            ("٢٥ - ١٠", "١٠ - ٢٥"),
            ("(١٢٣)", "(١٢٣)"),
        ] {
            let logical = logical_from_visual(visual);
            assert_eq!(logical, expected_logical, "visual={visual:?}");
            assert_eq!(visual_label(&logical, 1), visual, "round-trip={visual:?}");
        }
    }
}
