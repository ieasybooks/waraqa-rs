//! Measure idle memory in a separate test process so other sessions cannot affect RSS.

#![cfg(target_os = "linux")]

use std::path::PathBuf;

use image::{DynamicImage, GrayImage, Luma, imageops};
use waraqa::{InferenceOptions, LineCrop, Model, Waraqa, models};

fn status_kib(key: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .expect("read process memory usage")
        .lines()
        .find_map(|line| line.strip_prefix(key))
        .and_then(|value| value.split_whitespace().next())
        .unwrap_or_else(|| panic!("{key} in /proc/self/status"))
        .parse()
        .unwrap_or_else(|_| panic!("{key} KiB integer"))
}

fn anonymous_rss_kib() -> u64 {
    status_kib("RssAnon:")
}

fn peak_rss_kib() -> u64 {
    status_kib("VmHWM:")
}

#[test]
#[ignore = "requires ORT_DYLIB_PATH and WARAQA_TEST_MODEL_DIR"]
fn repeated_pages_release_temporary_buffers() {
    let model_dir = PathBuf::from(
        std::env::var_os("WARAQA_TEST_MODEL_DIR").expect("set WARAQA_TEST_MODEL_DIR"),
    );
    models::verify(Model::V1, &model_dir).expect("pinned model verification");
    let mut ocr = Waraqa::load(Model::V1, &model_dir, &InferenceOptions::default())
        .expect("load Waraqa v1 ONNX sessions");
    let sample = image::load_from_memory(include_bytes!("fixtures/arabic_page.png"))
        .expect("decode Arabic sample fixture")
        .into_luma8();
    let baseline = anonymous_rss_kib();

    // Alternate 8- and 16-line batches to exercise different tensor shapes on one engine.
    for copies in [4, 8, 4, 8] {
        let mut image = GrayImage::new(sample.width(), sample.height() * copies);
        imageops::tile(&mut image, &sample);
        let page = ocr
            .recognize_page(&DynamicImage::ImageLuma8(image))
            .expect("recognize tiled Arabic page");
        assert_eq!(page.lines.len(), 2 * copies as usize);
        assert!(page.lines.iter().all(|line| !line.text.trim().is_empty()));
    }

    // Allow allocator variation while catching the CPU arena's ~400 MiB of retained buffers.
    let growth = anonymous_rss_kib().saturating_sub(baseline);
    assert!(
        growth < 192 * 1024,
        "idle anonymous RSS grew by {growth} KiB"
    );

    // Exercise wide batches (32 x 2048x64), narrow batches (256 x 8x64), and extreme-aspect
    // strips (64 x 32x1 -> 2048x64, forcing chunked preprocessing flushes) and verify peak RSS
    // stays well bounded.
    let wide_line = DynamicImage::ImageLuma8(GrayImage::from_pixel(2048, 64, Luma([255])));
    let wide_batch = vec![wide_line; 32];
    let wide_res = ocr
        .recognize_lines(&wide_batch, LineCrop::None)
        .expect("recognize 32 wide lines");
    assert_eq!(wide_res.len(), 32);

    let narrow_line = DynamicImage::ImageLuma8(GrayImage::from_pixel(8, 64, Luma([255])));
    let narrow_batch = vec![narrow_line; 256];
    let narrow_res = ocr
        .recognize_lines(&narrow_batch, LineCrop::None)
        .expect("recognize 256 narrow lines");
    assert_eq!(narrow_res.len(), 256);

    let thin_strip = DynamicImage::ImageLuma8(GrayImage::from_pixel(32, 1, Luma([255])));
    let strip_batch = vec![thin_strip; 64];
    let strip_res = ocr
        .recognize_lines(&strip_batch, LineCrop::None)
        .expect("recognize 64 thin strips");
    assert_eq!(strip_res.len(), 64);

    let peak = peak_rss_kib();
    assert!(
        peak < 450 * 1024,
        "peak RSS reached {peak} KiB ({} MiB); expected < 450 MiB",
        peak / 1024
    );
}
