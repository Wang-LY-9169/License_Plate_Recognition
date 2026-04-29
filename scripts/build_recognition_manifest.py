from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lpr.ccpd import decode_ccpd_plate_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build image-to-plate-label manifests from CCPD-style file names.")
    parser.add_argument("--dataset", default="images")
    parser.add_argument("--out", default="outputs/manifests")
    parser.add_argument("--strict", action="store_true", help="Fail if any image file name cannot be decoded.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid", "test"):
        image_dir = root / split / "images"
        lines: list[str] = []
        skipped: list[tuple[Path, str]] = []
        image_paths = sorted(
            path for path in image_dir.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for image_path in image_paths:
            try:
                plate = decode_ccpd_plate_name(image_path)
            except ValueError as exc:
                skipped.append((image_path, str(exc)))
                continue
            lines.append(f"{image_path.as_posix()}\t{plate}")
        if skipped and args.strict:
            details = "\n".join(f"{path}: {error}" for path, error in skipped[:10])
            raise SystemExit(f"{split}: failed to decode {len(skipped)} files\n{details}")
        manifest = out / f"{split}.txt"
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{split}: {len(lines)} labels, {len(skipped)} skipped -> {manifest}")


if __name__ == "__main__":
    main()
