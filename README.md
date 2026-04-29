# License Plate Recognition

基于 YOLOv8 + PaddleOCR 的中国车牌检测与号码识别工程。

当前工程已经包含两段流程：

```text
整车图片 -> YOLOv8 检测车牌 -> 裁剪车牌
整车图片 -> YOLOv8 检测车牌 -> 裁剪车牌 -> PaddleOCR 识别号码
```

## 目录结构

```text
configs/
  datasets/                  YOLO 数据集配置
  models/                    YOLO 训练参数
  pipeline.yaml              推理流程默认配置，包含当前检测模型路径
docs/                        工程说明
images/                      CCPD/Roboflow YOLO 格式数据集
input/                       放待测试图片的默认输入目录
ui.py                        本地桌面 UI，左侧输入图片，右侧显示识别结果
scripts/
  audit_dataset.py           检查检测数据集标签
  train_detector.py          训练 YOLO 车牌检测模型
  predict_plate.py           检测并裁剪车牌
  predict_plate_ocr.py       检测、裁剪、识别号码，并在原图上绘制结果
  build_recognition_manifest.py
                              从 CCPD 文件名生成号码识别标签清单
src/lpr/
  ccpd.py                    CCPD 文件名车牌号解析工具
tests/                       单元测试
weights/
  yolov8n.pt                 YOLOv8n 预训练权重
  detector_best.pt           当前训练好的车牌检测模型
  ltt_all_best.pt            当前默认使用的车牌检测模型
```

`outputs/` 和 `runs/` 是运行后自动生成的结果目录，已加入 `.gitignore`。

## 环境安装

建议使用项目内虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果要使用 `predict_plate_ocr.py`，还需要安装 PaddleOCR：

```powershell
.\.venv\Scripts\python.exe -m pip install paddlepaddle==3.3.0 `
  -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ `
  --timeout 120 --retries 10

.\.venv\Scripts\python.exe -m pip install paddleocr `
  -i https://pypi.tuna.tsinghua.edu.cn/simple `
  --timeout 120 --retries 10
```

## 数据集检查

```powershell
.\.venv\Scripts\python.exe scripts\audit_dataset.py
```

严格模式会在发现空标签、缺失标签、类别错误或坐标越界时返回失败：

```powershell
.\.venv\Scripts\python.exe scripts\audit_dataset.py --strict
```

## 训练检测模型

```powershell
.\.venv\Scripts\python.exe scripts\train_detector.py
```

训练配置位于：

```text
configs\models\yolov8_plate.yaml
```

如果有 NVIDIA GPU，可以把配置里的：

```yaml
device: cpu
```

改成：

```yaml
device: 0
```

训练完成后建议把最佳权重复制到：

```text
weights\detector_best.pt
```

## 检测并裁剪车牌

默认输入目录已经写在 `scripts/predict_plate.py` 中：

```text
C:\Users\10698\Desktop\chepai\picture
```

直接运行：

```powershell
.\.venv\Scripts\python.exe scripts\predict_plate.py
```

输出：

```text
outputs\vis      带检测框图片
outputs\crops    裁剪车牌图片
```

也可以临时指定输入和输出：

```powershell
.\.venv\Scripts\python.exe scripts\predict_plate.py `
  --source "C:\Users\10698\Desktop\chepai\picture" `
  --out outputs\predict_demo
```

## 检测 + OCR 识别

默认推理配置位于：

```text
configs\pipeline.yaml
```

当前默认检测模型：

```text
weights\ltt_all_best.pt
```

以后切换 YOLO 检测模型，只需要改：

```yaml
detector_weights: weights/ltt_all_best.pt
```

也可以运行时临时指定：

```powershell
.\.venv\Scripts\python.exe run.py --weights weights\detector_best.pt
```

### 桌面 UI

运行：

```powershell
.\.venv\Scripts\python.exe ui.py
```

界面使用方式：

```text
左侧点击“选择图片”加载原图
点击“识别当前图片”
右侧显示带框识别图和识别详情
```

UI 的中间结果会保留在：

```text
outputs\ui\vis_ocr
outputs\ui\crops
outputs\ui\ocr_raw
```

### 批量命令行

把要测试的图片放到：

```text
input\
```

运行：

```powershell
.\.venv\Scripts\python.exe run.py
```

输出目录：

```text
outputs\result
```

汇总展示页面：

```text
outputs\result\report.html
```

重点查看：

```text
outputs\result\results.csv
```

可视化图片位于：

```text
outputs\result\vis_ocr
```

图片上会直接显示：

```text
皖AD51888 | YOLO 0.96 | OCR 0.99
```

表格字段：

```text
image       原图路径
crop        裁剪车牌图路径
yolo_box_xyxy  原始 YOLO 检测框坐标
crop_box_xyxy  带 padding 的 OCR 裁剪框坐标
det_conf    YOLO 检测置信度
ocr_text    PaddleOCR 识别结果
ocr_score   OCR 置信度
display_label  绘制在原图上的文本
```

如果要换输出目录：

```powershell
.\.venv\Scripts\python.exe scripts\predict_plate_ocr.py --out outputs\plate_ocr_fixed
```

## 号码识别训练准备

当前项目还没有自训练号码识别模型。`build_recognition_manifest.py` 用来从 CCPD 文件名中解析真实车牌号，生成后续训练 OCR/CRNN/LPRNet 所需的标签清单：

```powershell
.\.venv\Scripts\python.exe scripts\build_recognition_manifest.py
```

输出格式：

```text
图片路径    车牌号码
```

示例：

```text
images/train/images/xxx.jpg    皖AD04079
```

后续如果要训练专门的号码识别模型，推荐流程是：

```text
用 YOLO 标签裁剪训练集车牌 -> 解析 CCPD 文件名得到号码 -> 训练 CRNN/CTC 或 LPRNet
```

## 当前模型表现

当前默认使用的检测模型：

```text
weights\ltt_all_best.pt
```

`weights\detector_best.pt` 是此前训练保留的检测模型备份。它此前在 test 集 5006 张图片上评估结果约为：

```text
Precision: 0.995
Recall:    0.978
mAP50:     0.985
mAP50-95:  0.815
```

检测模型负责找车牌位置；号码识别目前由 PaddleOCR 临时完成，准确率还需要后续优化。

## 后续优化方向

1. 对裁剪车牌增加透视矫正、边缘扩展和清晰度增强。
2. 增加车牌号码规则后处理，例如省份简称、第二位字母、普通车牌 7 位、新能源 8 位。
3. 训练专用号码识别模型，替代通用 PaddleOCR。
4. 整理成统一 API 或桌面/网页测试界面。
