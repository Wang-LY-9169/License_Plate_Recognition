r"""
Detect license plates with YOLOv8, crop them, and recognize text with PaddleOCR.

Outputs:
    - vis_ocr/: images with YOLO boxes and OCR labels
    - crops/: cropped plate images
    - ocr_raw/: raw PaddleOCR json results
    - results.csv: image path, crop path, YOLO box, OCR text, confidence
    - report.html: visual report for quick review

Run:
    .\.venv\Scripts\python.exe scripts\predict_plate_ocr.py
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.lpr.config import load_pipeline_config


os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("FLAGS_use_mkldnn", "0")

PIPELINE_CONFIG = load_pipeline_config()
DEFAULT_WEIGHTS = str(PIPELINE_CONFIG.get("detector_weights", r"weights\detector_best.pt"))
DEFAULT_SOURCE = str(PIPELINE_CONFIG.get("default_source", "input"))
DEFAULT_CONF = float(PIPELINE_CONFIG.get("confidence", 0.25))
DEFAULT_OUT = str(PIPELINE_CONFIG.get("default_output", r"outputs\result"))
DEFAULT_LANG = str(PIPELINE_CONFIG.get("ocr_lang", "ch"))
DEFAULT_PAD = float(PIPELINE_CONFIG.get("crop_padding", 0.06))
DEFAULT_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect plates with YOLOv8 and recognize text with PaddleOCR.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Path to YOLO detector weights.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Image, directory, video, or camera id.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="YOLO confidence threshold.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output directory.")
    parser.add_argument("--lang", default=DEFAULT_LANG, help="PaddleOCR language, usually 'ch' for Chinese plates.")
    parser.add_argument("--pad", type=float, default=DEFAULT_PAD, help="Extra crop padding ratio around detected plate.")
    return parser.parse_args()


def create_ocr(lang: str) -> Any:
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise SystemExit(
            "PaddleOCR is not installed. Install it first:\n"
            r".\.venv\Scripts\python.exe -m pip install paddlepaddle==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/"
            "\n"
            r".\.venv\Scripts\python.exe -m pip install paddleocr"
        ) from exc

    try:
        return PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="cpu",
            engine="paddle_static",
            enable_mkldnn=False,
        )
    except TypeError:
        return PaddleOCR(lang=lang, use_angle_cls=False, enable_mkldnn=False)


def clean_plate_text(text: str) -> str:
    text = text.strip().upper()
    return re.sub(r"[^0-9A-Z\u4e00-\u9fff]", "", text)


def collect_text_scores(value: Any) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []

    if isinstance(value, dict):
        texts = value.get("rec_texts")
        scores = value.get("rec_scores") or []
        if isinstance(texts, list):
            for i, text in enumerate(texts):
                score = scores[i] if i < len(scores) else 0.0
                if isinstance(text, str):
                    found.append((text, float(score)))
        for item in value.values():
            found.extend(collect_text_scores(item))
        return found

    if isinstance(value, (list, tuple)):
        if len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], (int, float)):
            return [(value[0], float(value[1]))]
        for item in value:
            found.extend(collect_text_scores(item))
    return found


def result_to_plain(result: Any) -> Any:
    if isinstance(result, (dict, list, tuple, str, int, float, type(None))):
        return result
    if hasattr(result, "json"):
        data = result.json
        if callable(data):
            data = data()
        return data
    if hasattr(result, "to_dict"):
        return result.to_dict()
    return str(result)


def recognize_crop(ocr: Any, crop_path: Path) -> tuple[str, float, Any]:
    if hasattr(ocr, "predict"):
        raw = ocr.predict(str(crop_path))
    else:
        raw = ocr.ocr(str(crop_path))

    plain = result_to_plain(raw)
    candidates = [(clean_plate_text(text), score) for text, score in collect_text_scores(plain)]
    candidates = [(text, score) for text, score in candidates if text]
    if not candidates:
        return "", 0.0, plain

    text, score = max(candidates, key=lambda item: (len(item[0]), item[1]))
    return text, score, plain


def padded_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int, pad_ratio: float) -> tuple[int, int, int, int]:
    pad_x = int((x2 - x1) * pad_ratio)
    pad_y = int((y2 - y1) * pad_ratio)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def load_chinese_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in DEFAULT_FONT_CANDIDATES:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def fit_font_to_width(text: str, max_width: int, preferred_size: int, min_size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = preferred_size
    while size >= min_size:
        font = load_chinese_font(size)
        left, top, right, bottom = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
        if right - left <= max_width:
            return font
        size -= 2
    return load_chinese_font(min_size)


def draw_plate_label(
    image_bgr: Any,
    box_xyxy: tuple[int, int, int, int],
    label: str,
    *,
    color: tuple[int, int, int] = (0, 120, 255),
) -> Any:
    """Draw a YOLO box and a Chinese OCR label on a BGR image."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_image)

    width, height = pil_image.size
    x1, y1, x2, y2 = box_xyxy
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)

    thickness = max(2, round(min(width, height) / 320))
    font_size = max(16, round(min(width, height) / 28))
    margin = max(4, thickness * 2)

    font = fit_font_to_width(label, max_width=max(40, width - 2 * margin), preferred_size=font_size)
    text_left, text_top, text_right, text_bottom = draw.textbbox((0, 0), label, font=font)
    text_width = text_right - text_left
    text_height = text_bottom - text_top

    label_x = min(max(margin, x1), max(margin, width - text_width - 2 * margin))
    label_y = y1 - text_height - 2 * margin
    if label_y < margin:
        label_y = min(height - text_height - 2 * margin, y2 + margin)
    label_y = max(margin, label_y)

    bg = (color[0], color[1], color[2], 230)
    text_color = (255, 255, 255, 255)
    overlay = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    for offset in range(thickness):
        overlay_draw.rectangle((x1 - offset, y1 - offset, x2 + offset, y2 + offset), outline=color + (255,))

    overlay_draw.rectangle(
        (
            label_x - margin,
            label_y - margin,
            label_x + text_width + margin,
            label_y + text_height + margin,
        ),
        fill=bg,
    )
    overlay_draw.text((label_x, label_y - text_top), label, font=font, fill=text_color)

    composed = Image.alpha_composite(pil_image.convert("RGBA"), overlay).convert("RGB")
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


def make_display_label(text: str, det_conf: float, ocr_score: float) -> str:
    display_text = text if text else "NO_TEXT"
    return f"{display_text} | YOLO {det_conf:.2f} | OCR {ocr_score:.2f}"


def relative_uri(path: Path, base: Path) -> str:
    try:
        rel = path.resolve().relative_to(base.resolve())
    except ValueError:
        rel = path
    return rel.as_posix()


def write_html_report(out_dir: Path, rows: list[dict[str, Any]], vis_paths: list[Path], csv_path: Path) -> Path:
    report_path = out_dir / "report.html"
    image_cards = "\n".join(
        f"""
        <figure class="card">
          <img src="{html.escape(relative_uri(path, out_dir))}" alt="{html.escape(path.name)}">
          <figcaption>{html.escape(path.name)}</figcaption>
        </figure>
        """
        for path in vis_paths
    )

    table_rows = "\n".join(
        f"""
        <tr>
          <td>{html.escape(Path(str(row["image"])).name)}</td>
          <td class="plate">{html.escape(str(row["ocr_text"]))}</td>
          <td>{float(row["det_conf"]):.3f}</td>
          <td>{float(row["ocr_score"]):.3f}</td>
          <td><a href="{html.escape(relative_uri(Path(str(row["crop"])), out_dir))}">crop</a></td>
        </tr>
        """
        for row in rows
    )
    if not table_rows:
        table_rows = '<tr><td colspan="5">No plates detected.</td></tr>'

    report_path.write_text(
        f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>License Plate OCR Report</title>
  <style>
    body {{
      margin: 0;
      font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      background: #f5f7fb;
      color: #1f2937;
    }}
    header {{
      padding: 24px 32px;
      background: #111827;
      color: white;
    }}
    header h1 {{
      margin: 0 0 8px;
      font-size: 24px;
    }}
    header p {{
      margin: 0;
      color: #cbd5e1;
    }}
    main {{
      padding: 24px 32px 40px;
    }}
    .stats {{
      display: flex;
      gap: 16px;
      flex-wrap: wrap;
      margin-bottom: 24px;
    }}
    .stat {{
      min-width: 160px;
      padding: 14px 16px;
      background: white;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
    }}
    .stat strong {{
      display: block;
      font-size: 24px;
      margin-top: 4px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
      gap: 18px;
      margin-bottom: 28px;
    }}
    .card {{
      margin: 0;
      padding: 12px;
      background: white;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
    }}
    .card img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 4px;
    }}
    figcaption {{
      margin-top: 8px;
      font-size: 13px;
      color: #64748b;
      word-break: break-all;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: white;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      overflow: hidden;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid #e5e7eb;
      text-align: left;
      font-size: 14px;
    }}
    th {{
      background: #f8fafc;
      color: #475569;
    }}
    .plate {{
      font-weight: 700;
      color: #0f766e;
    }}
    a {{
      color: #2563eb;
    }}
  </style>
</head>
<body>
  <header>
    <h1>License Plate OCR Report</h1>
    <p>YOLO detection + PaddleOCR recognition. Label format: plate | YOLO confidence | OCR confidence.</p>
  </header>
  <main>
    <section class="stats">
      <div class="stat">Images<strong>{len(vis_paths)}</strong></div>
      <div class="stat">Detected Plates<strong>{len(rows)}</strong></div>
      <div class="stat">CSV<a href="{html.escape(relative_uri(csv_path, out_dir))}"><strong>results.csv</strong></a></div>
    </section>
    <section class="grid">
      {image_cards}
    </section>
    <section>
      <table>
        <thead>
          <tr>
            <th>Image</th>
            <th>OCR Text</th>
            <th>YOLO</th>
            <th>OCR</th>
            <th>Crop</th>
          </tr>
        </thead>
        <tbody>
          {table_rows}
        </tbody>
      </table>
    </section>
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )
    return report_path


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    crop_dir = out_dir / "crops"
    raw_ocr_dir = out_dir / "ocr_raw"
    vis_dir = out_dir / "vis_ocr"
    crop_dir.mkdir(parents=True, exist_ok=True)
    raw_ocr_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    detector = YOLO(args.weights)
    ocr = create_ocr(args.lang)

    results = detector.predict(source=args.source, conf=args.conf, save=False)
    rows: list[dict[str, Any]] = []
    vis_paths: list[Path] = []

    for result_index, result in enumerate(results):
        image = result.orig_img.copy()
        height, width = image.shape[:2]
        image_stem = Path(result.path).stem

        for i, box in enumerate(result.boxes.xyxy.cpu().numpy()):
            yolo_x1, yolo_y1, yolo_x2, yolo_y2 = [int(v) for v in box]
            crop_x1, crop_y1, crop_x2, crop_y2 = padded_box(yolo_x1, yolo_y1, yolo_x2, yolo_y2, width, height, args.pad)
            crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
            if crop.size == 0:
                continue

            crop_path = crop_dir / f"{image_stem}_plate_{i}.jpg"
            cv2.imwrite(str(crop_path), crop)

            text, ocr_score, raw = recognize_crop(ocr, crop_path)
            det_conf = float(result.boxes.conf[i].cpu().item())
            label = make_display_label(text, det_conf, ocr_score)
            raw_path = raw_ocr_dir / f"{image_stem}_plate_{i}.json"
            raw_path.write_text(json.dumps(result_to_plain(raw), ensure_ascii=False, default=str, indent=2), encoding="utf-8")

            image = draw_plate_label(image, (yolo_x1, yolo_y1, yolo_x2, yolo_y2), label)

            rows.append(
                {
                    "image": result.path,
                    "crop": str(crop_path),
                    "yolo_box_xyxy": f"{yolo_x1},{yolo_y1},{yolo_x2},{yolo_y2}",
                    "crop_box_xyxy": f"{crop_x1},{crop_y1},{crop_x2},{crop_y2}",
                    "det_conf": det_conf,
                    "ocr_text": text,
                    "ocr_score": ocr_score,
                    "display_label": label,
                }
            )
            print(f"{Path(result.path).name} -> {label}")

        vis_path = vis_dir / f"{image_stem}_{result_index}_ocr.jpg"
        cv2.imwrite(str(vis_path), image)
        vis_paths.append(vis_path)

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "crop",
                "yolo_box_xyxy",
                "crop_box_xyxy",
                "det_conf",
                "ocr_text",
                "ocr_score",
                "display_label",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved_results={len(rows)} csv={csv_path}")
    print(f"crops={crop_dir}")
    print(f"vis_ocr={vis_dir}")
    report_path = write_html_report(out_dir, rows, vis_paths, csv_path)
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
