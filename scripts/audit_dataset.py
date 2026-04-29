from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a YOLO detection dataset.")
    parser.add_argument("--data", default="configs/datasets/ccpd_plate_detection.yaml")
    parser.add_argument("--strict", action="store_true", help="Return a non-zero exit code when issues are found.")
    return parser.parse_args()


def resolve_dataset_base(data_yaml: Path, data: dict) -> Path:
    base = Path(data.get("path", ""))
    if base.is_absolute():
        return base
    candidates = [
        (Path.cwd() / base).resolve(),
        (data_yaml.parent / base).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def audit_split(base: Path, split_name: str, image_rel: str) -> list[str]:
    issues: list[str] = []
    image_dir = (base / image_rel).resolve()
    label_dir = image_dir.parent / "labels"
    if not image_dir.exists():
        return [f"{split_name}: missing image directory {image_dir}"]
    if not label_dir.exists():
        return [f"{split_name}: missing label directory {label_dir}"]

    images = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    labels = sorted(label_dir.glob("*.txt"))
    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}
    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    print(f"{split_name}: images={len(images)} labels={len(labels)}")
    if missing_labels:
        issues.append(f"{split_name}: {len(missing_labels)} images have no label file")
    if orphan_labels:
        issues.append(f"{split_name}: {len(orphan_labels)} labels have no image file")

    for label in labels:
        lines = label.read_text(encoding="utf-8").strip().splitlines()
        if not lines:
            issues.append(f"{split_name}: empty label {label}")
            continue
        for line_no, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                issues.append(f"{split_name}: {label} line {line_no} has {len(parts)} columns")
                continue
            try:
                class_id = int(parts[0])
                coords = [float(value) for value in parts[1:]]
            except ValueError:
                issues.append(f"{split_name}: {label} line {line_no} is not numeric")
                continue
            if class_id != 0:
                issues.append(f"{split_name}: {label} line {line_no} has unknown class {class_id}")
            if not all(0 <= coord <= 1 for coord in coords):
                issues.append(f"{split_name}: {label} line {line_no} has coordinates outside [0, 1]")
    return issues


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    with data_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    base = resolve_dataset_base(data_yaml.resolve(), data)
    print(f"dataset_base={base}")
    issues: list[str] = []
    for split_name, key in (("train", "train"), ("valid", "val"), ("test", "test")):
        issues.extend(audit_split(base, split_name, data[key]))

    if issues:
        print("\nissues:")
        for issue in issues:
            print(f"- {issue}")
        if args.strict:
            raise SystemExit(1)
    else:
        print("\nNo dataset issues found.")


if __name__ == "__main__":
    main()
