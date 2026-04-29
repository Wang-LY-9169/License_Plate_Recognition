r"""
车牌检测与裁剪脚本

使用训练好的 YOLOv8 模型检测图像中的车牌，并裁剪保存车牌区域。
支持单张图片、图片目录、视频文件或摄像头作为输入源。

输出:
    - vis/: 可视化检测结果（带标注框的图片）
    - crops/: 裁剪的车牌图片

示例:
    python scripts/predict_plate.py --weights runs/.../best.pt --source images/test.jpg
    python scripts/predict_plate.py --weights runs/.../best.pt --source 0  # 使用摄像头
    .\.venv\Scripts\python.exe scripts\predict_plate.py

"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.lpr.config import load_pipeline_config

PIPELINE_CONFIG = load_pipeline_config()
DEFAULT_WEIGHTS = str(PIPELINE_CONFIG.get("detector_weights", r"weights\detector_best.pt"))
DEFAULT_SOURCE = str(PIPELINE_CONFIG.get("default_source", "input"))
DEFAULT_CONF = float(PIPELINE_CONFIG.get("confidence", 0.25))
DEFAULT_OUT = str(PIPELINE_CONFIG.get("default_output", r"outputs\result"))


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Detect and crop license plates with YOLOv8.")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Path to detector weights.")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Image, directory, video, or camera id.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="置信度阈值，默认 0.25")
    parser.add_argument("--out", default=DEFAULT_OUT, help="输出目录，默认 outputs/desktop_picture_test")
    return parser.parse_args()


def save_plate_crops(result, out_dir: Path) -> list[Path]:
    """
    从检测结果中裁剪并保存车牌图片。

    Args:
        result: YOLO 检测结果对象
        out_dir: 裁剪图片保存目录

    Returns:
        保存的图片路径列表
    """
    image = result.orig_img
    saved: list[Path] = []

    # 遍历所有检测框
    for i, box in enumerate(result.boxes.xyxy.cpu().numpy()):
        # 获取边界框坐标，确保在图像范围内
        x1, y1, x2, y2 = [max(0, int(v)) for v in box]

        # 裁剪车牌区域
        crop = image[y1:y2, x1:x2]

        # 跳过空裁剪
        if crop.size == 0:
            continue

        # 保存裁剪图片，命名格式: 原图名_plate_序号.jpg
        path = out_dir / f"{Path(result.path).stem}_plate_{i}.jpg"
        cv2.imwrite(str(path), crop)
        saved.append(path)

    return saved


def main() -> None:
    """主函数：加载模型、执行检测、保存结果。"""
    args = parse_args()

    # 创建输出目录
    out_dir = Path(args.out)
    crop_dir = out_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    # 加载 YOLO 模型
    model = YOLO(args.weights)

    # 执行预测，保存可视化结果到 vis 目录
    results = model.predict(source=args.source, conf=args.conf, save=True, project=str(out_dir), name="vis")

    # 裁剪并保存所有检测到的车牌
    total = 0
    for result in results:
        total += len(save_plate_crops(result, crop_dir))

    print(f"saved_plate_crops={total} dir={crop_dir}")


if __name__ == "__main__":
    main()
