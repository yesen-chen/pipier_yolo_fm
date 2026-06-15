#!/usr/bin/env python
"""Merge multiple LabelMe-annotated folders into a single YOLO-format dataset.

Each input folder is expected to contain image files (.jpg / .png / ...) and
optionally a LabelMe-style ``<stem>.json`` next to each image. Images without a
matching JSON are still copied into the output and assigned an *empty* label
file (they become pure-negative samples for YOLO).

Output layout (Ultralytics YOLO):

    output_dir/
        images/{train,val}/*.jpg
        labels/{train,val}/*.txt
        classes.txt
        data.yaml
        vis/                 # a few annotated previews

Examples
--------
Merge the two folders that the user already labelled, classes ``false`` (id 0)
and ``true`` (id 1), 90% train / 10% val::

    python labelme_to_yolo.py \\
        --input-dirs \\
            ~/tbm_data/yolo_images_false/observation_images_wrist \\
            ~/tbm_data/yolo_images_true/observation_images_wrist \\
        --output-dir ~/tbm_data/yolo_dataset \\
        --classes false true \\
        --val-ratio 0.1 \\
        --vis-count 12

Skip the train/val split (put everything under ``images/train``)::

    python labelme_to_yolo.py ... --val-ratio 0.0
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def derive_prefix(input_dir: Path, idx: int) -> str:
    """Pick a sensible prefix for files coming from ``input_dir``.

    Prefers the parent directory name (e.g. ``yolo_images_false``) when the
    immediate folder is a generic name like ``observation_images_wrist``;
    otherwise uses the folder's own name. Falls back to ``srcN`` if neither
    is informative.
    """
    name = input_dir.name
    parent_name = input_dir.parent.name
    generic = {"observation_images_wrist", "observation_images", "images", "rgb"}
    if name in generic and parent_name:
        return parent_name
    return name or parent_name or f"src{idx}"


def list_images(input_dir: Path) -> list[Path]:
    return sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )


def labelme_to_yolo_lines(
    json_path: Path, class_to_id: dict[str, int]
) -> tuple[list[str], list[str]]:
    """Return (yolo_lines, skipped_labels) for a single LabelMe JSON."""
    with json_path.open() as f:
        data = json.load(f)
    img_w = float(data["imageWidth"])
    img_h = float(data["imageHeight"])

    lines: list[str] = []
    skipped: list[str] = []
    for shape in data.get("shapes", []):
        label = shape.get("label", "")
        if label not in class_to_id:
            skipped.append(label)
            continue
        pts = np.asarray(shape.get("points", []), dtype=float)
        if pts.size == 0:
            continue
        # Works for rectangles, polygons and points alike (axis-aligned bbox).
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        # Clip to image bounds.
        x1, x2 = max(0.0, min(x1, img_w)), max(0.0, min(x2, img_w))
        y1, y2 = max(0.0, min(y1, img_h)), max(0.0, min(y2, img_h))
        if x2 <= x1 or y2 <= y1:
            skipped.append(f"{label}(zero-area)")
            continue
        cx = ((x1 + x2) / 2.0) / img_w
        cy = ((y1 + y2) / 2.0) / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        lines.append(
            f"{class_to_id[label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        )
    return lines, skipped


def write_data_yaml(
    output_dir: Path, classes: list[str], has_val: bool
) -> Path:
    yaml_path = output_dir / "data.yaml"
    with yaml_path.open("w") as f:
        f.write(f"path: {output_dir.resolve()}\n")
        f.write("train: images/train\n")
        f.write(f"val: images/{'val' if has_val else 'train'}\n")
        f.write("names:\n")
        for i, name in enumerate(classes):
            f.write(f"  {i}: {name}\n")
    return yaml_path


def make_visualizations(
    samples: list[tuple[Path, Path]],
    classes: list[str],
    vis_dir: Path,
    count: int,
    seed: int,
) -> int:
    """Draw bboxes on a few labelled samples and save them to ``vis_dir``."""
    labelled = [(img, lbl) for img, lbl in samples if lbl.exists() and lbl.stat().st_size > 0]
    if not labelled:
        logger.warning("No labelled samples available for visualization.")
        return 0

    rng = random.Random(seed)
    rng.shuffle(labelled)
    chosen = labelled[: count]
    vis_dir.mkdir(parents=True, exist_ok=True)

    palette = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
        (255, 0, 255), (255, 255, 0), (255, 128, 0), (128, 0, 255),
    ]

    for img_path, lbl_path in chosen:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        with lbl_path.open() as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id, cx, cy, bw, bh = parts
                cls_id = int(cls_id)
                cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
                x1 = int((cx - bw / 2) * w)
                y1 = int((cy - bh / 2) * h)
                x2 = int((cx + bw / 2) * w)
                y2 = int((cy + bh / 2) * h)
                color = palette[cls_id % len(palette)]
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cls_name = classes[cls_id] if cls_id < len(classes) else str(cls_id)
                label_text = cls_name
                (tw, th), _ = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                cv2.rectangle(
                    img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1
                )
                cv2.putText(
                    img, label_text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
                )
        cv2.imwrite(str(vis_dir / img_path.name), img)
    return len(chosen)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert LabelMe folders to a merged YOLO dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input-dirs", type=Path, nargs="+", required=True,
        help="One or more directories containing <image>.<ext> and <image>.json pairs.",
    )
    parser.add_argument(
        "--prefixes", type=str, nargs="+", default=None,
        help="Optional filename prefixes (one per input-dir) to avoid name collisions. "
             "Default: derived from each input directory's name.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Output dataset root directory.",
    )
    parser.add_argument(
        "--classes", type=str, nargs="+", required=True,
        help="Class names in order of YOLO id. Example: --classes false true",
    )
    parser.add_argument(
        "--val-ratio", type=float, default=0.1,
        help="Fraction of samples to put in the val split, in [0, 1). Default: 0.1.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for the train/val split and visualization picks.",
    )
    parser.add_argument(
        "--copy-mode", choices=["copy", "symlink"], default="copy",
        help="How to materialize images in the output (copy or symlink). Default: copy.",
    )
    parser.add_argument(
        "--vis-count", type=int, default=8,
        help="How many annotated images to save under output_dir/vis/. Default: 8.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not 0.0 <= args.val_ratio < 1.0:
        raise ValueError(f"--val-ratio must be in [0, 1), got {args.val_ratio}")

    input_dirs = [d.expanduser().resolve() for d in args.input_dirs]
    for d in input_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"Input dir not found: {d}")

    if args.prefixes is None:
        prefixes = [derive_prefix(d, i) for i, d in enumerate(input_dirs)]
    else:
        if len(args.prefixes) != len(input_dirs):
            raise ValueError("Number of --prefixes must match --input-dirs.")
        prefixes = args.prefixes

    classes: list[str] = list(args.classes)
    class_to_id = {name: i for i, name in enumerate(classes)}

    output_dir = args.output_dir.expanduser().resolve()
    has_val = args.val_ratio > 0.0
    (output_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    if has_val:
        (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    # Gather every (image, json, prefix) tuple from all sources.
    records: list[tuple[Path, Path | None, str]] = []
    for src_dir, prefix in zip(input_dirs, prefixes):
        imgs = list_images(src_dir)
        logger.info("Source %s -> prefix=%s, found %d images.", src_dir, prefix, len(imgs))
        for img in imgs:
            json_path = img.with_suffix(".json")
            records.append((img, json_path if json_path.exists() else None, prefix))

    if not records:
        raise RuntimeError("No images found across input directories.")

    # Reproducible shuffle for the train/val split.
    rng = random.Random(args.seed)
    rng.shuffle(records)

    n_total = len(records)
    n_val = int(round(n_total * args.val_ratio)) if has_val else 0
    val_records = set(range(n_val))

    skipped_label_counter: Counter[str] = Counter()
    per_class_box_counts: Counter[int] = Counter()
    n_labeled, n_empty, n_used_names = 0, 0, set()
    samples_for_vis: list[tuple[Path, Path]] = []

    for i, (img_path, json_path, prefix) in enumerate(records):
        split = "val" if i in val_records else "train"
        out_name = f"{prefix}__{img_path.stem}"
        if out_name in n_used_names:
            out_name = f"{out_name}_{i}"
        n_used_names.add(out_name)
        out_img = output_dir / "images" / split / f"{out_name}{img_path.suffix.lower()}"
        out_lbl = output_dir / "labels" / split / f"{out_name}.txt"

        if args.copy_mode == "symlink":
            if out_img.exists() or out_img.is_symlink():
                out_img.unlink()
            out_img.symlink_to(img_path)
        else:
            shutil.copy2(img_path, out_img)

        if json_path is None:
            out_lbl.write_text("")
            n_empty += 1
        else:
            lines, skipped = labelme_to_yolo_lines(json_path, class_to_id)
            for sk in skipped:
                skipped_label_counter[sk] += 1
            out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
            if lines:
                n_labeled += 1
                for ln in lines:
                    per_class_box_counts[int(ln.split()[0])] += 1
            else:
                n_empty += 1
        samples_for_vis.append((out_img, out_lbl))

    yaml_path = write_data_yaml(output_dir, classes, has_val)

    logger.info("Wrote %d samples (train=%d, val=%d) to %s",
                n_total, n_total - n_val, n_val, output_dir)
    logger.info("Labelled images: %d, empty (negative) images: %d", n_labeled, n_empty)
    for i, name in enumerate(classes):
        logger.info("  class %d (%s): %d boxes", i, name, per_class_box_counts.get(i, 0))
    if skipped_label_counter:
        logger.warning(
            "Skipped boxes with unknown labels (not in --classes): %s",
            dict(skipped_label_counter),
        )
    logger.info("YOLO data.yaml: %s", yaml_path)

    n_vis = make_visualizations(
        samples_for_vis, classes,
        vis_dir=output_dir / "vis",
        count=args.vis_count,
        seed=args.seed,
    )
    logger.info("Saved %d visualization previews to %s", n_vis, output_dir / "vis")


if __name__ == "__main__":
    main()
