//! Opt-in real-model integration tests (require `ORT_DYLIB_PATH` and `WARAQA_TEST_MODEL_DIR`).

use std::ops::ControlFlow;
use std::path::PathBuf;

use image::{DynamicImage, GrayImage, Luma};
use waraqa::{InferenceOptions, LineCrop, Model, Waraqa, models};

const ARABIC_SAMPLE_PNG: &[u8] = include_bytes!("fixtures/arabic_page.png");

fn strip_tashkeel(text: &str) -> String {
    text.chars()
        .filter(|&c| !('\u{064b}'..='\u{065f}').contains(&c) && c != '\u{0670}')
        .collect()
}

#[test]
#[ignore = "requires ORT_DYLIB_PATH and WARAQA_TEST_MODEL_DIR"]
fn recognizes_real_arabic_page_and_handles_blank_and_cancellation() {
    let model_dir = PathBuf::from(
        std::env::var("WARAQA_TEST_MODEL_DIR")
            .expect("set WARAQA_TEST_MODEL_DIR to a verified waraqa/v1 model directory"),
    );
    models::verify(Model::V1, &model_dir).expect("pinned model verification");

    // On Linux, if `ort` has already loaded the dynamic library before Waraqa builds an
    // environment, requesting a different library path must fail without poisoning Waraqa's
    // runtime guard so loading the actually mapped runtime immediately afterwards succeeds.
    #[cfg(target_os = "linux")]
    if let Some(ort_path) = std::env::var_os("ORT_DYLIB_PATH").filter(|p| !p.is_empty()) {
        let _ = ort::init_from(&ort_path).expect("pre-initialize ort dynamic library");
        let other_dir = tempfile::tempdir().expect("create tempdir");
        let other_lib = other_dir.path().join("libonnxruntime.so");
        std::fs::write(&other_lib, b"not-the-loaded-runtime").expect("write dummy library");
        let Err(err) = Waraqa::load_with_runtime(
            Model::V1,
            &model_dir,
            &other_lib,
            &InferenceOptions::default(),
        ) else {
            panic!("expected mismatched runtime path to fail");
        };
        assert!(
            matches!(err, waraqa::Error::Inference(ref msg) if msg.contains("already loaded from")),
            "unexpected error: {err}"
        );
    }

    let mut ocr = Waraqa::load(Model::V1, &model_dir, &InferenceOptions::default())
        .expect("load Waraqa v1 ONNX sessions");
    assert_eq!(ocr.version(), "v1");
    assert_eq!(ocr.line_height(), 64);

    let sample = image::load_from_memory(ARABIC_SAMPLE_PNG).expect("decode Arabic sample fixture");
    let page = ocr.recognize_page(&sample).expect("Arabic page OCR");
    assert_eq!(page.lines.len(), 2, "expected 2 lines, got: {page:?}");
    let text = page.text();
    let stripped = strip_tashkeel(&text);
    assert!(
        stripped.contains("بسم الله الرحمن الرحيم"),
        "missing basmala in OCR output: {text:?}"
    );
    assert!(
        stripped.contains("اللغة العربية"),
        "missing second line in OCR output: {text:?}"
    );
    assert!(
        text.chars().any(|c| ('\u{064b}'..='\u{0652}').contains(&c)),
        "expected diacritics preserved in output: {text:?}"
    );

    let snippet = ocr
        .recognize_line(&sample, LineCrop::AutoSplit)
        .expect("snippet line OCR");
    assert!(
        strip_tashkeel(&snippet.text).contains("اللغة العربية"),
        "unexpected snippet output: {snippet:?}"
    );

    let blank = DynamicImage::ImageLuma8(GrayImage::from_pixel(320, 480, Luma([255])));
    let res = ocr.recognize_page(&blank).expect("blank page OCR");
    assert_eq!(res.lines, [] as [waraqa::LineResult; 0]);
    assert_eq!(res.text(), "");
    let blank_line = ocr
        .recognize_line(&blank, LineCrop::None)
        .expect("blank line probe");
    assert_eq!(blank_line.text, "");

    let empty = DynamicImage::ImageLuma8(GrayImage::new(0, 64));
    assert_eq!(
        ocr.recognize_line(&empty, LineCrop::AutoSplit)
            .expect("empty image line OCR")
            .text,
        ""
    );

    // Sideways 90° CW page must be auto-oriented back (rotation == 90° CCW) and read cleanly.
    let sideways = sample.rotate90();
    let oriented = ocr.recognize_page(&sideways).expect("auto-orient OCR");
    assert_eq!(oriented.rotation, 90);
    assert!(
        strip_tashkeel(&oriented.text()).contains("اللغة العربية"),
        "sideways OCR failed: {:?}",
        oriented.text()
    );

    let pages = vec![blank.clone(), blank.clone(), blank];
    let mut seen = 0;
    let partial = ocr
        .recognize_pages_with_progress(&pages, |progress| {
            seen = progress.completed;
            assert_eq!(progress.total, 3);
            ControlFlow::Break(())
        })
        .expect("cancellable page batch");
    assert_eq!(seen, 1);
    assert_eq!(partial.len(), 1);
}
