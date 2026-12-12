//! Bidirectional reading-order reconstruction for mixed RTL/LTR OCR output.
//!
//! The CTC line reader emits characters left-to-right in visual order.
//! [`logical_from_visual`] reconstructs logical Unicode reading order (UAX #9)
//! and verifies candidate strings against [`visual_label`].
//!
//! Quranic ornate parentheses `﴾` (U+FD3E) and `﴿` (U+FD3F) are intentionally
//! excluded from mirroring per UAX #9 (`Bidi_Mirrored = No`).

use unicode_bidi::{BidiClass, bidi_class};

fn mirror(c: char) -> char {
    match c {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        '«' => '»',
        '»' => '«',
        '‹' => '›',
        '›' => '‹',
        _ => c,
    }
}

fn closing_bracket(c: char) -> Option<char> {
    match c {
        '(' => Some(')'),
        '[' => Some(']'),
        '{' => Some('}'),
        _ => None,
    }
}

fn is_closing_bracket(c: char) -> bool {
    matches!(c, ')' | ']' | '}')
}

fn is_arabic_punct(c: char) -> bool {
    matches!(c, '،' | '؛' | '؟' | '«' | '»')
}

/// Convert a left-to-right visual string from the CTC decoder into logical reading order.
pub fn logical_from_visual(visual: &str) -> String {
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

/// Convert logical text into the left-to-right visual order it is displayed in
/// (`base = 1` for RTL paragraph, `base = 0` for LTR paragraph).
pub fn visual_label(text: &str, base: u8) -> String {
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

/// Whether the first strong directional character in `text` is left-to-right.
pub fn starts_ltr(text: &str) -> bool {
    for ch in text.chars() {
        match bidi_class(ch) {
            BidiClass::R | BidiClass::AL => return false,
            BidiClass::L => return true,
            _ => {}
        }
    }
    false
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Kind {
    L,
    R,
    AL,
    EN,
    AN,
    ES,
    ET,
    CS,
    Nsm,
    BN,
    B,
    S,
    WS,
    ON,
}

fn kind_of(c: char) -> Kind {
    match bidi_class(c) {
        BidiClass::L => Kind::L,
        BidiClass::R => Kind::R,
        BidiClass::AL => Kind::AL,
        BidiClass::EN => Kind::EN,
        BidiClass::AN => Kind::AN,
        BidiClass::ES => Kind::ES,
        BidiClass::ET => Kind::ET,
        BidiClass::CS => Kind::CS,
        BidiClass::NSM => Kind::Nsm,
        BidiClass::BN => Kind::BN,
        BidiClass::B => Kind::B,
        BidiClass::S => Kind::S,
        BidiClass::WS => Kind::WS,
        _ => Kind::ON,
    }
}

fn strong(k: Kind) -> Option<Kind> {
    match k {
        Kind::R | Kind::EN | Kind::AN => Some(Kind::R),
        Kind::L => Some(Kind::L),
        _ => None,
    }
}

fn as_strong(k: Kind) -> Kind {
    match k {
        Kind::R | Kind::EN | Kind::AN => Kind::R,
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

fn bracket_pairs(chars: &[char], types: &[Kind]) -> Vec<(usize, usize)> {
    let mut stack: Vec<(char, usize)> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (k, &ch) in chars.iter().enumerate() {
        if types[k] != Kind::ON {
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
    let types: Vec<Kind> = chars.iter().copied().map(kind_of).collect();
    let real: Vec<usize> = (0..n).filter(|&i| types[i] != Kind::BN).collect();
    let mut t: Vec<Kind> = real.iter().map(|&i| types[i]).collect();
    let sos = if base % 2 == 1 { Kind::R } else { Kind::L };
    let embedding = sos;

    // W1
    for k in 0..t.len() {
        if t[k] == Kind::Nsm {
            t[k] = if k > 0 { t[k - 1] } else { sos };
        }
    }
    // W2
    let mut last = sos;
    for k in &mut t {
        if matches!(*k, Kind::R | Kind::L | Kind::AL) {
            last = *k;
        } else if *k == Kind::EN && last == Kind::AL {
            *k = Kind::AN;
        }
    }
    // W3
    for k in &mut t {
        if *k == Kind::AL {
            *k = Kind::R;
        }
    }
    // W4
    if t.len() >= 3 {
        for k in 1..(t.len() - 1) {
            if t[k] == Kind::ES && t[k - 1] == Kind::EN && t[k + 1] == Kind::EN {
                t[k] = Kind::EN;
            } else if t[k] == Kind::CS
                && t[k - 1] == t[k + 1]
                && matches!(t[k - 1], Kind::EN | Kind::AN)
            {
                t[k] = t[k - 1];
            }
        }
    }
    // W5
    for (start, end) in runs(&t, |&x| x == Kind::ET) {
        if (start > 0 && t[start - 1] == Kind::EN) || (end < t.len() && t[end] == Kind::EN) {
            t[start..end].fill(Kind::EN);
        }
    }
    // W6
    for k in &mut t {
        if matches!(*k, Kind::ES | Kind::ET | Kind::CS) {
            *k = Kind::ON;
        }
    }
    // W7
    let mut last = sos;
    for k in &mut t {
        if matches!(*k, Kind::R | Kind::L) {
            last = *k;
        } else if *k == Kind::EN && last == Kind::L {
            *k = Kind::L;
        }
    }
    // N0
    let real_chars: Vec<char> = real.iter().map(|&i| chars[i]).collect();
    for (open, close) in bracket_pairs(&real_chars, &t) {
        let mut has_l = false;
        let mut has_r = false;
        for &x in &t[(open + 1)..close] {
            match strong(x) {
                Some(Kind::L) => has_l = true,
                Some(Kind::R) => has_r = true,
                _ => {}
            }
        }
        if !has_l && !has_r {
            continue;
        }
        let emb_in = (embedding == Kind::L && has_l) || (embedding == Kind::R && has_r);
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
        matches!(x, Kind::B | Kind::S | Kind::WS | Kind::ON)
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
                Kind::R => 1,
                Kind::AN | Kind::EN => 2,
                _ => 0,
            }
        } else {
            base + u8::from(matches!(x, Kind::L | Kind::EN | Kind::AN))
        };
    }
    // Boundary neutrals take neighbor level
    for i in 0..n {
        if types[i] == Kind::BN {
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
    while i > 0 && matches!(types[i - 1], Kind::WS | Kind::BN) {
        i -= 1;
        levels[i] = base;
    }
    levels
}

fn visual_order(levels: &[u8]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..levels.len()).collect();
    let min_odd = levels.iter().copied().filter(|&l| l % 2 == 1).min();
    let Some(min_odd) = min_odd else {
        return order;
    };
    let max_level = levels.iter().copied().max().unwrap_or(0);
    for level in (min_odd..=max_level).rev() {
        let spans = runs(&order, |&i| levels[i] >= level);
        for (start, end) in spans {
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
    let mut i = 0;
    while i < reversed.len() {
        if levels[i].is_multiple_of(2) {
            let mut j = i;
            while j < reversed.len() && levels[j].is_multiple_of(2) {
                j += 1;
            }
            for &c in reversed[i..j].iter().rev() {
                out.push(mirror(c));
            }
            i = j;
        } else {
            out.push(reversed[i]);
            i += 1;
        }
    }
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
        match c {
            '(' | '[' | '{' => balance += 1,
            ')' | ']' | '}' => balance -= 1,
            _ => {}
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
    fn roundtrip_arabic_turath_and_mixed_lines() {
        let samples = [
            "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
            "قَالَ اللَّهُ تَعَالَى: ﴿إِنَّا نَحْنُ نَزَّلْنَا الذِّكْرَ﴾.",
            "عَنْ عُمَرَ ؓ قَالَ: سَمِعْتُ رَسُولَ اللَّهِ ﷺ يَقُولُ: «إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ».",
            "انظر صفحة (١٤٢) في الطبعة الثانية عام ٢٠٢٦.",
            "تعتمد تقنية ONNX Runtime على CPU بسرعة عالية.",
            "رقم الهاتف: ٠١٠٢٣٤٥٦٧٨٩ (القاهرة)",
            "Plain English line 123 (2026)",
            "(٣٣٧، ٩٤٥، ٩٤٦، ٩٤٧، ٩٤٨).",
            "، ٧٠٩، ٧١٠، ٧٣٣، ٨٥٤، ٩٦٣، ١٠٣٣).",
            "١٢٣",
        ];
        for s in samples {
            let base = u8::from(!starts_ltr(s));
            let vis = visual_label(s, base);
            let back = logical_from_visual(&vis);
            assert_eq!(back, s, "roundtrip failed for {s:?} (visual: {vis:?})");
        }
    }

    #[test]
    fn visual_equivalence_for_ambiguous_digits_before_latin() {
        let s = "العدد 42 من كتاب Test (2026)";
        let vis = visual_label(s, 1);
        let back = logical_from_visual(&vis);
        assert_eq!(visual_label(&back, 1), vis);
    }
}
