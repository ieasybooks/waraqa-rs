//! Opt-in real-model integration tests (require `ORT_DYLIB_PATH` and `WARAQA_TEST_MODEL_DIR`).

use std::ops::ControlFlow;
use std::path::PathBuf;

use image::{DynamicImage, GrayImage, Luma};
use waraqa::{InferenceOptions, Model, Waraqa, models};

#[test]
#[ignore = "requires ORT_DYLIB_PATH and WARAQA_TEST_MODEL_DIR"]
fn loads_verified_v1_models_and_handles_blank_and_cancellation() {
    let model_dir = PathBuf::from(
        std::env::var("WARAQA_TEST_MODEL_DIR")
            .expect("set WARAQA_TEST_MODEL_DIR to a verified waraqa/v1 model directory"),
    );
    models::verify(Model::V1, &model_dir).expect("pinned model verification");

    let mut ocr = Waraqa::load(Model::V1, &model_dir, InferenceOptions::default())
        .expect("load Waraqa v1 ONNX sessions");
    assert_eq!(ocr.version(), "v1");
    assert_eq!(ocr.line_height(), 64);

    // Blank page should cleanly return zero lines without erroring.
    let blank = DynamicImage::ImageLuma8(GrayImage::from_pixel(320, 480, Luma([255])));
    let res = ocr.recognize_page(&blank).expect("blank page OCR");
    assert_eq!(res.lines, [] as [waraqa::LineResult; 0]);
    assert_eq!(res.text(), "");

    // Early cancellation stops after page 1 of 3.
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
