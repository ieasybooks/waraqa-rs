//! Opt-in test for caller-owned `ort::environment::Environment` and line-only mode.

use std::path::PathBuf;

use waraqa::{Error, InferenceOptions, LineCrop, Model, Waraqa, models};

const ARABIC_SAMPLE_PNG: &[u8] = include_bytes!("fixtures/arabic_page.png");

fn strip_tashkeel(text: &str) -> String {
    text.chars()
        .filter(|&c| !('\u{064b}'..='\u{065f}').contains(&c) && c != '\u{0670}')
        .collect()
}

#[test]
#[ignore = "requires ORT_DYLIB_PATH and WARAQA_TEST_MODEL_DIR"]
fn loads_with_caller_owned_environment_and_supports_line_only_mode() {
    let model_dir = PathBuf::from(
        std::env::var("WARAQA_TEST_MODEL_DIR")
            .expect("set WARAQA_TEST_MODEL_DIR to a verified waraqa/v1 model directory"),
    );
    let ort_path = std::env::var("ORT_DYLIB_PATH")
        .expect("set ORT_DYLIB_PATH to libonnxruntime for ignored tests");
    models::verify_reader(Model::V1, &model_dir).expect("pinned reader verification");

    let env = ort::init_from(&ort_path)
        .expect("init shared ort environment")
        .build()
        .expect("build shared ort environment");

    let line_only_opts = InferenceOptions {
        load_line_detector: false,
        ..InferenceOptions::default()
    };
    let mut line_only = Waraqa::load_with_environment(Model::V1, &model_dir, &line_only_opts, &env)
        .expect("load line-only Waraqa with shared environment");

    let sample = image::load_from_memory(ARABIC_SAMPLE_PNG).expect("decode Arabic sample fixture");
    assert!(matches!(
        line_only.recognize_page(&sample),
        Err(Error::InvalidInput(_))
    ));
    let rec = line_only
        .recognize_line(&sample, LineCrop::AutoSplit)
        .expect("line-only OCR");
    assert!(
        strip_tashkeel(&rec.text).contains("اللغة العربية"),
        "unexpected line-only output: {rec:?}"
    );

    let mut full =
        Waraqa::load_with_environment(Model::V1, &model_dir, &InferenceOptions::default(), &env)
            .expect("load second Waraqa session on same environment");
    let page = full.recognize_page(&sample).expect("shared-env page OCR");
    assert!(
        strip_tashkeel(&page.text()).contains("بسم الله الرحمن الرحيم"),
        "unexpected shared-env output: {:?}",
        page.text()
    );
}
