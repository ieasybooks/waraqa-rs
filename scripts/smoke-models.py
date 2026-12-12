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
            plain = strip_diacritics(result.stdout)
            assert "بسم الله الرحمن الرحيم" in plain and "اللغة العربية" in plain, (model, result.stdout)
            assert DIACRITICS.search(result.stdout), (model, "expected diacritics", result.stdout)
            model_dir = cache / "waraqa" / model
            offline = subprocess.run(
                [str(binary), "--model", model, "--model-dir", str(model_dir), str(FIXTURE)],
                cwd=tmp,
                capture_output=True,
                check=True,
                encoding="utf-8",
            )
            assert result.stdout == offline.stdout, (model, "offline output differs")
            print(f"{model}: CPU OCR, diacritics, and offline model-dir execution: OK")


if __name__ == "__main__":
    main()
