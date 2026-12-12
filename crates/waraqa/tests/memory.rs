//! Measure idle memory in a separate test process so other sessions cannot affect RSS.

#![cfg(target_os = "linux")]

use std::path::PathBuf;

use image::{DynamicImage, GrayImage, imageops};
use waraqa::{InferenceOptions, Model, Waraqa, models};

fn anonymous_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .expect("read process memory usage")
        .lines()
        .find_map(|line| line.strip_prefix("RssAnon:"))
        .and_then(|value| value.split_whitespace().next())
        .expect("RssAnon in /proc/self/status")
        .parse()
        .expect("anonymous RSS in KiB")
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
}
