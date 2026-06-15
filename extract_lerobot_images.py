#!/usr/bin/env python
"""Extract images from a local LeRobot dataset (video or image modalities).

Examples:
    # Extract all frames from all cameras
    python extract_lerobot_images.py \\
        --dataset-root ~/.cache/huggingface/lerobot/0514/locate_all_155ep \\
        --output-dir ./extracted_images

    # Randomly sample 50% of all frames (reproducible with --seed)
    python extract_lerobot_images.py \\
        --dataset-root ~/.cache/huggingface/lerobot/0514/locate_all_155ep \\
        --output-dir ./extracted_images \\
        --sample-ratio 0.5 \\
        --seed 42

    # Only consider the first 50% of each episode's trajectory
    python extract_lerobot_images.py \\
        --dataset-root ~/.cache/huggingface/lerobot/0514/locate_all_155ep \\
        --output-dir ./extracted_images \\
        --episode-start-ratio 0.0 \\
        --episode-end-ratio 0.5

    # Only the last 30% of each episode (e.g. for grasp-success frames)
    python extract_lerobot_images.py \\
        --dataset-root ~/.cache/huggingface/lerobot/0514/locate_all_155ep \\
        --output-dir ./extracted_images \\
        --episode-start-ratio 0.7 \\
        --episode-end-ratio 1.0

    # The middle 60% (skip the 20% head and 20% tail), then randomly take 30%
    python extract_lerobot_images.py \\
        --dataset-root ~/.cache/huggingface/lerobot/0514/locate_all_155ep \\
        --output-dir ./extracted_images \\
        --episode-start-ratio 0.2 \\
        --episode-end-ratio 0.8 \\
        --sample-ratio 0.3
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from lerobot.datasets.image_writer import write_image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def to_hwc_uint8_numpy(chw_float32_torch: torch.Tensor) -> np.ndarray:
    """Convert CHW float32 tensor in [0, 1] to HWC uint8 numpy array."""
    assert chw_float32_torch.dtype == torch.float32
    assert chw_float32_torch.ndim == 3
    c, h, w = chw_float32_torch.shape
    assert c < h and c < w, f"expect channel-first image, got shape {chw_float32_torch.shape}"
    return (chw_float32_torch * 255).type(torch.uint8).permute(1, 2, 0).numpy()


def camera_key_to_dirname(camera_key: str) -> str:
    """Map feature key to a filesystem-safe subdirectory name."""
    return camera_key.replace(".", "_")


def get_episode_frame_arrays(dataset) -> tuple[np.ndarray, np.ndarray]:
    """Return parallel int64 arrays of (episode_index, frame_index) for every
    item in the (possibly episode-filtered) dataset. The order follows
    ``dataset[i]`` indexing, so the i-th entry corresponds to ``dataset[i]``.
    """

    def _to_int(x):
        return int(x.item()) if hasattr(x, "item") else int(x)

    ep_col = dataset.hf_dataset["episode_index"]
    fr_col = dataset.hf_dataset["frame_index"]
    ep_arr = np.fromiter((_to_int(x) for x in ep_col), dtype=np.int64, count=len(ep_col))
    fr_arr = np.fromiter((_to_int(x) for x in fr_col), dtype=np.int64, count=len(fr_col))
    return ep_arr, fr_arr


def build_episode_window_mask(
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    start_ratio: float,
    end_ratio: float,
) -> np.ndarray:
    """Boolean mask selecting only frames whose ``frame_index`` lies in the
    per-episode window ``[start, end)`` where
    ``start = floor(episode_length * start_ratio)`` and
    ``end   = ceil(episode_length * end_ratio)``.

    Both ratios are in ``[0.0, 1.0]`` and must satisfy ``start_ratio < end_ratio``.
    Using floor/ceil ensures that any non-empty interval keeps at least one
    frame even on short episodes, and that contiguous windows tile without
    gaps when several windows are concatenated (e.g. [0, 0.5) ∪ [0.5, 1)).
    """
    if not 0.0 <= start_ratio < end_ratio <= 1.0:
        raise ValueError(
            "Need 0.0 <= start_ratio < end_ratio <= 1.0, "
            f"got start={start_ratio}, end={end_ratio}"
        )
    if start_ratio == 0.0 and end_ratio == 1.0:
        return np.ones(len(ep_arr), dtype=bool)

    _, inv, counts = np.unique(ep_arr, return_inverse=True, return_counts=True)
    starts_per_ep = np.floor(counts * start_ratio).astype(np.int64)
    ends_per_ep = np.ceil(counts * end_ratio).astype(np.int64)
    # Guarantee non-empty window per episode (relevant for very short episodes).
    ends_per_ep = np.maximum(ends_per_ep, starts_per_ep + 1)

    starts = starts_per_ep[inv]
    ends = ends_per_ep[inv]
    return (fr_arr >= starts) & (fr_arr < ends)


def select_frame_indices(
    eligible_indices: np.ndarray,
    sample_ratio: float,
    max_images: int | None,
    seed: int | None,
) -> list[int]:
    """Randomly sub-sample from ``eligible_indices`` according to ``sample_ratio``,
    optionally capped by ``max_images``. The returned indices are sorted.
    """
    if not 0.0 < sample_ratio <= 1.0:
        raise ValueError(f"sample_ratio must be in (0, 1], got {sample_ratio}")

    eligible_indices = np.asarray(eligible_indices, dtype=np.int64)

    if sample_ratio < 1.0:
        n_sample = max(1, int(round(len(eligible_indices) * sample_ratio)))
        rng = np.random.default_rng(seed)
        selected = rng.choice(eligible_indices, size=n_sample, replace=False)
        selected = np.sort(selected)
    else:
        selected = eligible_indices

    if max_images is not None and len(selected) > max_images:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(selected, size=max_images, replace=False))

    return selected.tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract images from a LeRobot dataset and save them to disk.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Local path to the dataset root (contains data/, meta/, videos/).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Repo id used only for logging. Defaults to the dataset folder name.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where extracted images will be saved.",
    )
    parser.add_argument(
        "--camera-keys",
        type=str,
        nargs="+",
        default=None,
        help="Camera keys to export (e.g. observation.images.wrist). Defaults to all camera keys.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        default=None,
        help="Only export frames from these episode indices. Defaults to all episodes.",
    )
    parser.add_argument(
        "--episode-start-ratio",
        type=float,
        default=0.0,
        help=(
            "Lower bound of the per-episode trajectory window, in [0.0, 1.0). "
            "E.g. 0.5 means start from the middle of every episode. Default: 0.0."
        ),
    )
    parser.add_argument(
        "--episode-end-ratio",
        type=float,
        default=1.0,
        help=(
            "Upper bound (exclusive) of the per-episode trajectory window, in (0.0, 1.0]. "
            "E.g. 0.5 means stop at the middle of every episode. Default: 1.0."
        ),
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=1.0,
        help=(
            "After applying the per-episode window, fraction of remaining frames to "
            "randomly sample, in (0, 1]. Default: 1.0 (keep all eligible frames)."
        ),
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Cap the number of exported frames after sampling (optional).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling. Default: 42.",
    )
    parser.add_argument(
        "--image-format",
        type=str,
        default="jpg",
        choices=["jpg", "png"],
        help="Output image format. Default: jpg.",
    )
    parser.add_argument(
        "--video-backend",
        type=str,
        default=None,
        help="Video decoder backend: torchcodec, pyav, or video_reader. Defaults to auto.",
    )
    parser.add_argument(
        "--tolerance-s",
        type=float,
        default=1e-4,
        help="Timestamp tolerance for video frame decoding. Default: 1e-4.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    repo_id = args.repo_id or dataset_root.name
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset from %s", dataset_root)
    dataset = LeRobotDataset(
        repo_id,
        root=dataset_root,
        episodes=args.episodes,
        tolerance_s=args.tolerance_s,
        video_backend=args.video_backend,
    )

    camera_keys = args.camera_keys or dataset.meta.camera_keys
    for key in camera_keys:
        if key not in dataset.meta.camera_keys:
            raise ValueError(
                f"Unknown camera key '{key}'. Available keys: {dataset.meta.camera_keys}"
            )

    num_frames = len(dataset)

    ep_arr, fr_arr = get_episode_frame_arrays(dataset)

    unique_eps, ep_lengths = np.unique(ep_arr, return_counts=True)
    num_episodes = len(unique_eps)
    logger.info(
        "Trajectory lengths over %d episodes: "
        "mean=%.2f, std=%.2f, min=%d, median=%.1f, max=%d, total_frames=%d",
        num_episodes,
        float(ep_lengths.mean()),
        float(ep_lengths.std()),
        int(ep_lengths.min()),
        float(np.median(ep_lengths)),
        int(ep_lengths.max()),
        num_frames,
    )

    window_mask = build_episode_window_mask(
        ep_arr, fr_arr, args.episode_start_ratio, args.episode_end_ratio
    )
    eligible_indices = np.flatnonzero(window_mask)
    num_eligible = len(eligible_indices)

    if args.episode_start_ratio > 0.0 or args.episode_end_ratio < 1.0:
        logger.info(
            "Episode-window filter: keeping %d / %d frames "
            "(per-episode window [%.1f%%, %.1f%%) over %d episodes)",
            num_eligible,
            num_frames,
            args.episode_start_ratio * 100,
            args.episode_end_ratio * 100,
            num_episodes,
        )

    frame_indices = select_frame_indices(
        eligible_indices, args.sample_ratio, args.max_images, args.seed
    )

    logger.info(
        "Exporting %d / %d frames (eligible after window filter: %d) "
        "from cameras %s to %s",
        len(frame_indices),
        num_frames,
        num_eligible,
        camera_keys,
        output_dir,
    )

    for cam_key in camera_keys:
        cam_dir = output_dir / camera_key_to_dirname(cam_key)
        cam_dir.mkdir(parents=True, exist_ok=True)

    for idx in tqdm(frame_indices, desc="Extracting images"):
        item = dataset[idx]
        ep_idx = item["episode_index"].item()
        frame_idx = item["frame_index"].item()

        for cam_key in camera_keys:
            img = to_hwc_uint8_numpy(item[cam_key])
            cam_dir = output_dir / camera_key_to_dirname(cam_key)
            fname = f"ep{ep_idx:04d}_frame{frame_idx:06d}.{args.image_format}"
            write_image(img, cam_dir / fname)

    # Save sampling metadata for reproducibility
    meta_path = output_dir / "extraction_meta.txt"
    with meta_path.open("w") as f:
        f.write(f"dataset_root: {dataset_root}\n")
        f.write(f"repo_id: {repo_id}\n")
        f.write(f"num_episodes: {num_episodes}\n")
        f.write(f"num_frames_total: {num_frames}\n")
        f.write(
            "episode_length_stats: "
            f"mean={float(ep_lengths.mean()):.2f}, "
            f"std={float(ep_lengths.std()):.2f}, "
            f"min={int(ep_lengths.min())}, "
            f"median={float(np.median(ep_lengths)):.1f}, "
            f"max={int(ep_lengths.max())}\n"
        )
        f.write(f"num_frames_eligible_after_window_filter: {num_eligible}\n")
        f.write(f"num_frames_exported: {len(frame_indices)}\n")
        f.write(f"episode_start_ratio: {args.episode_start_ratio}\n")
        f.write(f"episode_end_ratio: {args.episode_end_ratio}\n")
        f.write(f"sample_ratio: {args.sample_ratio}\n")
        f.write(f"max_images: {args.max_images}\n")
        f.write(f"seed: {args.seed}\n")
        f.write(f"camera_keys: {camera_keys}\n")
        f.write(f"episodes: {args.episodes}\n")
        f.write(f"frame_indices: {frame_indices}\n")

    logger.info("Done. Images saved to %s", output_dir)
    logger.info("Sampling metadata written to %s", meta_path)


if __name__ == "__main__":
    main()
