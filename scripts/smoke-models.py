#!/usr/bin/env python3
"""Smoke test an extracted waraqa binary against both pinned v1 and v1-int8 models."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

FIXTURE = Path(__file__).resolve().parents[1] / "crates/waraqa/tests/fixtures/arabic_page.png"
DIACRITICS = re.compile(r"[\u064b-\u065f\u0670]")


def strip_diacritics(text: str) -> str:
    return DIACRITICS.sub("", text)


def verify_output(model: str, stdout: str, offline_stdout: str) -> None:
    plain = strip_diacritics(stdout)
    if "بسم الله الرحمن الرحيم" not in plain or "اللغة العربية" not in plain:
        raise SystemExit(f"{model}: unexpected OCR output: {stdout!r}")
    if not DIACRITICS.search(stdout):
        raise SystemExit(f"{model}: expected diacritics in OCR output: {stdout!r}")
    if stdout != offline_stdout:
        raise SystemExit(
            f"{model}: offline output differs from cached run ({offline_stdout!r} != {stdout!r})"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory(prefix="waraqa-smoke-") as tmp:
        cache = Path(os.environ.get("WARAQA_SMOKE_CACHE", Path(tmp) / "cache"))
        for model in ("v1", "v1-int8"):
            command = [str(binary), "--model", model, "--cache-dir", str(cache), str(FIXTURE)]
            result = subprocess.run(command, cwd=tmp, capture_output=True, check=True, encoding="utf-8")
            model_dir = cache / "waraqa" / model
            offline = subprocess.run(
                [str(binary), "--model", model, "--model-dir", str(model_dir), str(FIXTURE)],
                cwd=tmp,
                capture_output=True,
                check=True,
                encoding="utf-8",
            )
            verify_output(model, result.stdout, offline.stdout)
            print(f"{model}: CPU OCR, diacritics, and offline model-dir execution: OK")


if __name__ == "__main__":
    main()
