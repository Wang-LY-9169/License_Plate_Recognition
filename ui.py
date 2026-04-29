r"""Desktop UI for the license plate recognition pipeline.

Run from the project root:
    .\.venv\Scripts\python.exe ui.py
"""

from __future__ import annotations

import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

from scripts.predict_plate_ocr import (
    DEFAULT_CONF,
    DEFAULT_LANG,
    DEFAULT_WEIGHTS,
    clean_plate_text,
    create_ocr,
    draw_plate_label,
    make_display_label,
    padded_box,
    recognize_crop,
    result_to_plain,
)


IMAGE_TYPES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


class PlateRecognitionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("License Plate Recognition")
        self.root.geometry("1280x760")
        self.root.minsize(980, 620)

        self.weights = Path(DEFAULT_WEIGHTS)
        self.out_dir = Path("outputs/ui")
        self.crop_dir = self.out_dir / "crops"
        self.raw_ocr_dir = self.out_dir / "ocr_raw"
        self.vis_dir = self.out_dir / "vis_ocr"
        for directory in (self.crop_dir, self.raw_ocr_dir, self.vis_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.detector: YOLO | None = None
        self.ocr: Any | None = None
        self.current_image: Path | None = None
        self.original_preview: ImageTk.PhotoImage | None = None
        self.result_preview: ImageTk.PhotoImage | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(self.root, padding=(12, 10))
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew")
        toolbar.columnconfigure(5, weight=1)

        ttk.Button(toolbar, text="选择图片", command=self.select_image).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(toolbar, text="识别当前图片", command=self.run_current_image).grid(row=0, column=1, padx=(0, 12))

        ttk.Label(toolbar, text="YOLO置信度").grid(row=0, column=2, padx=(0, 6))
        self.conf_var = tk.DoubleVar(value=DEFAULT_CONF)
        self.conf_spin = ttk.Spinbox(toolbar, from_=0.05, to=0.95, increment=0.05, textvariable=self.conf_var, width=6)
        self.conf_spin.grid(row=0, column=3, padx=(0, 12))

        self.status_var = tk.StringVar(value="请选择一张图片，或把图片放进 input/ 后从这里选择。")
        ttk.Label(toolbar, textvariable=self.status_var).grid(row=0, column=5, sticky="w")

        left = ttk.Frame(self.root, padding=(12, 0, 6, 12))
        right = ttk.Frame(self.root, padding=(6, 0, 12, 12))
        left.grid(row=1, column=0, sticky="nsew")
        right.grid(row=1, column=1, sticky="nsew")
        left.rowconfigure(1, weight=1)
        right.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        ttk.Label(left, text="输入图片").grid(row=0, column=0, sticky="w", pady=(0, 8))
        ttk.Label(right, text="识别结果").grid(row=0, column=0, sticky="w", pady=(0, 8))

        self.original_label = ttk.Label(left, anchor="center", background="#f3f4f6")
        self.result_label = ttk.Label(right, anchor="center", background="#f3f4f6")
        self.original_label.grid(row=1, column=0, sticky="nsew")
        self.result_label.grid(row=1, column=0, sticky="nsew")

        details_frame = ttk.Frame(right)
        details_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        details_frame.columnconfigure(0, weight=1)

        self.details = tk.Text(details_frame, height=8, wrap="word", font=("Microsoft YaHei UI", 10))
        self.details.grid(row=0, column=0, sticky="ew")
        self.details.insert("1.0", "识别后会在这里显示：车牌号码、YOLO置信度、OCR置信度、裁剪图路径。")
        self.details.configure(state="disabled")

    def select_image(self) -> None:
        initial_dir = Path("input")
        if not initial_dir.exists():
            initial_dir = Path.cwd()

        path = filedialog.askopenfilename(
            title="选择待识别图片",
            initialdir=str(initial_dir),
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        image_path = Path(path)
        if image_path.suffix.lower() not in IMAGE_TYPES:
            messagebox.showerror("文件类型不支持", "请选择 jpg、jpeg、png、bmp 或 webp 图片。")
            return

        self.current_image = image_path
        self._show_image(image_path, self.original_label, "original")
        self._clear_result()
        self.status_var.set(f"已选择：{image_path.name}")

    def run_current_image(self) -> None:
        if self.current_image is None:
            messagebox.showinfo("还没有图片", "请先点击“选择图片”。")
            return
        conf = float(self.conf_var.get())
        thread = threading.Thread(target=self._run_pipeline_safe, args=(self.current_image, conf), daemon=True)
        thread.start()

    def _run_pipeline_safe(self, image_path: Path, conf: float) -> None:
        self._set_status("正在加载模型并识别，请稍等...")
        try:
            rows, vis_path = self.process_image(image_path, conf)
        except Exception as exc:  # UI boundary: show clear error instead of closing the window.
            self.root.after(0, lambda: messagebox.showerror("识别失败", str(exc)))
            self._set_status("识别失败。")
            return

        self.root.after(0, lambda: self._show_image(vis_path, self.result_label, "result"))
        self.root.after(0, lambda: self._show_details(rows, vis_path))
        self._set_status(f"识别完成：{len(rows)} 个车牌。结果图：{vis_path}")

    def process_image(self, image_path: Path, conf: float) -> tuple[list[dict[str, Any]], Path]:
        if self.detector is None:
            self.detector = YOLO(str(self.weights))
        if self.ocr is None:
            self.ocr = create_ocr(DEFAULT_LANG)

        results = self.detector.predict(source=str(image_path), conf=conf, save=False)
        rows: list[dict[str, Any]] = []
        final_vis_path = self.vis_dir / f"{image_path.stem}_ocr.jpg"

        for result in results:
            image = result.orig_img.copy()
            height, width = image.shape[:2]

            for i, box in enumerate(result.boxes.xyxy.cpu().numpy()):
                yolo_x1, yolo_y1, yolo_x2, yolo_y2 = [int(v) for v in box]
                crop_x1, crop_y1, crop_x2, crop_y2 = padded_box(yolo_x1, yolo_y1, yolo_x2, yolo_y2, width, height, 0.06)
                crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
                if crop.size == 0:
                    continue

                crop_path = self.crop_dir / f"{image_path.stem}_plate_{i}.jpg"
                cv2.imwrite(str(crop_path), crop)

                text, ocr_score, raw = recognize_crop(self.ocr, crop_path)
                text = clean_plate_text(text)
                det_conf = float(result.boxes.conf[i].cpu().item())
                label = make_display_label(text, det_conf, ocr_score)
                raw_path = self.raw_ocr_dir / f"{image_path.stem}_plate_{i}.json"
                raw_path.write_text(json.dumps(result_to_plain(raw), ensure_ascii=False, default=str, indent=2), encoding="utf-8")

                image = draw_plate_label(image, (yolo_x1, yolo_y1, yolo_x2, yolo_y2), label)
                rows.append(
                    {
                        "ocr_text": text,
                        "det_conf": det_conf,
                        "ocr_score": ocr_score,
                        "display_label": label,
                        "crop": str(crop_path),
                        "raw": str(raw_path),
                    }
                )

            cv2.imwrite(str(final_vis_path), image)

        return rows, final_vis_path

    def _show_image(self, path: Path, widget: ttk.Label, target: str) -> None:
        image = Image.open(path).convert("RGB")
        max_w = max(420, widget.winfo_width() - 24)
        max_h = max(320, widget.winfo_height() - 24)
        image.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        preview = ImageTk.PhotoImage(image)
        widget.configure(image=preview, text="")
        if target == "original":
            self.original_preview = preview
        else:
            self.result_preview = preview

    def _clear_result(self) -> None:
        self.result_label.configure(image="", text="等待识别结果")
        self.result_preview = None
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", "识别后会在这里显示：车牌号码、YOLO置信度、OCR置信度、裁剪图路径。")
        self.details.configure(state="disabled")

    def _show_details(self, rows: list[dict[str, Any]], vis_path: Path) -> None:
        lines = [f"结果图：{vis_path}", ""]
        if not rows:
            lines.append("未检测到车牌。")
        for index, row in enumerate(rows, 1):
            lines.extend(
                [
                    f"{index}. {row['display_label']}",
                    f"   车牌号码：{row['ocr_text'] or 'NO_TEXT'}",
                    f"   YOLO置信度：{row['det_conf']:.3f}",
                    f"   OCR置信度：{row['ocr_score']:.3f}",
                    f"   裁剪图：{row['crop']}",
                    "",
                ]
            )
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", "\n".join(lines))
        self.details.configure(state="disabled")

    def _set_status(self, message: str) -> None:
        self.root.after(0, lambda: self.status_var.set(message))


def main() -> None:
    root = tk.Tk()
    PlateRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
