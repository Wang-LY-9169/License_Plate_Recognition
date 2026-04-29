r"""Run the full license plate detection and OCR pipeline.

Put images in the input/ directory, then run:
    .\.venv\Scripts\python.exe run.py
"""

from __future__ import annotations

from scripts.predict_plate_ocr import main


if __name__ == "__main__":
    main()
