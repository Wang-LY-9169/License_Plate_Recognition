from __future__ import annotations

from pathlib import Path


PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
]

ALPHABETS = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
ADS = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")


def decode_ccpd_plate_name(image_path: str | Path) -> str:
    """Decode a CCPD-style file name into a Chinese license plate string."""
    stem = Path(image_path).stem
    raw_name = stem.split("_jpg", 1)[0]
    parts = raw_name.split("-")
    if len(parts) < 3:
        raise ValueError(f"Not a CCPD-style file name: {image_path}")

    # Roboflow keeps CCPD's trailing "...-plate-brightness-blur" fields but
    # can add extra dash-separated perspective fields before the plate code.
    try:
        indices = [int(x) for x in parts[-3].split("_")]
    except ValueError as exc:
        raise ValueError(f"Invalid CCPD plate code in file name: {image_path}") from exc

    if len(indices) < 7:
        raise ValueError(f"CCPD plate code should contain at least 7 indices: {image_path}")
    if not 0 <= indices[0] < len(PROVINCES):
        raise ValueError(f"Province index out of range in file name: {image_path}")
    if not 0 <= indices[1] < len(ALPHABETS):
        raise ValueError(f"Alphabet index out of range in file name: {image_path}")
    for index in indices[2:]:
        if not 0 <= index < len(ADS):
            raise ValueError(f"Plate character index out of range in file name: {image_path}")

    province = PROVINCES[indices[0]]
    alphabet = ALPHABETS[indices[1]]
    suffix = "".join(ADS[i] for i in indices[2:])
    return province + alphabet + suffix
