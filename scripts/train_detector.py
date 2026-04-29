from __future__ import annotations

# argparse 用来读取命令行参数，例如 --epochs 10、--device cpu。
import argparse

# Path 用来处理文件路径，比直接拼接字符串更稳妥。
from pathlib import Path

# PyYAML 用来读取 .yaml 配置文件。
import yaml

# Ultralytics 提供的 YOLO 类，负责加载模型、训练、验证和预测。
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    这些参数不是必须全部传入；没有传入时会使用配置文件中的默认值。
    返回值 args 可以通过 args.config、args.epochs 等方式读取。
    """
    # 定义训练脚本支持的命令行参数；这些参数可以临时覆盖 YAML 配置。
    parser = argparse.ArgumentParser(description="Train a YOLOv8 license plate detector.")

    # 训练配置文件路径，里面保存 model、data、epochs、batch 等默认训练参数。
    parser.add_argument("--config", default="configs/models/yolov8_plate.yaml")

    # 指定预训练模型，例如 yolov8n.pt、yolov8s.pt；不传则使用 YAML 中的 model。
    parser.add_argument("--model", default=None, help="Override pretrained model, e.g. yolov8s.pt")

    # 指定数据集配置文件，例如 configs/datasets/ccpd_plate_detection.yaml。
    parser.add_argument("--data", default=None, help="Override dataset yaml path.")

    # 训练轮数；数值越大训练越久，通常效果也更充分，但可能过拟合。
    parser.add_argument("--epochs", type=int, default=None)

    # 输入图片尺寸；YOLO 常用 640，较大尺寸更慢但可能提升小目标检测效果。
    parser.add_argument("--imgsz", type=int, default=None)

    # 每次送入模型的图片数量；显存不够时需要调小。
    parser.add_argument("--batch", type=int, default=None)

    # 训练设备：cpu 表示 CPU，0 表示第 1 张 GPU，0,1 表示多卡。
    parser.add_argument("--device", default=None, help="Use 'cpu', '0', or '0,1'.")

    # 真正解析当前命令行输入，并返回 argparse.Namespace 对象。
    return parser.parse_args()


def main() -> None:
    """训练入口函数。

    流程：
    1. 读取命令行参数；
    2. 读取 YAML 默认配置；
    3. 用命令行参数覆盖 YAML 中的同名配置；
    4. 加载 YOLO 模型并开始训练。
    """
    # 获取用户在命令行中传入的参数。
    args = parse_args()

    # 读取默认训练配置，例如模型、数据集、训练轮数、图片尺寸和输出目录。
    # encoding="utf-8" 可以避免中文路径或中文注释在 Windows 上出现编码问题。
    with open(args.config, "r", encoding="utf-8") as f:
        # safe_load 会把 YAML 文件内容转成 Python 字典，例如 {"epochs": 100}。
        cfg = yaml.safe_load(f)

    # 命令行参数优先级高于 YAML 配置，便于快速试跑或切换设备。
    # 这里只允许覆盖这些常用字段，其他字段仍然保持 YAML 文件中的设置。
    for key in ("model", "data", "epochs", "imgsz", "batch", "device"):
        # getattr(args, key) 等价于读取 args.model、args.data、args.epochs 等属性。
        value = getattr(args, key)

        # 参数值为 None 表示用户没有在命令行里传这个参数，此时不覆盖 YAML。
        if value is not None:
            cfg[key] = value

    # 先加载预训练模型，再把剩余配置交给 Ultralytics YOLOv8 训练接口。
    # pop("model") 会从 cfg 中取出 model，同时把它从 cfg 删除，避免重复传参。
    model = YOLO(cfg.pop("model"))

    # pop("data") 取出数据集配置路径；Path 负责把它包装成路径对象。
    data = Path(cfg.pop("data"))

    # model.train 是 Ultralytics 的训练入口。
    # data=str(data) 指定数据集；**cfg 会展开剩余训练参数，例如 epochs、batch、device。
    model.train(data=str(data), **cfg)


if __name__ == "__main__":
    # 当直接运行 python scripts/train_detector.py 时，执行 main()。
    # 如果这个文件被其他 Python 文件 import，则不会自动开始训练。
    main()
