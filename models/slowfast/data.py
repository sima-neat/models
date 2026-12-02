"""Kinetics-400 calibration clips, preprocessing, SDK input packing, and logit helpers."""

import os
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np

from config import (
    CROP, FAST_FRAMES, FRAME_NAMES, K400_VAL_ANNOTATION_URL, K400_VAL_CLIPS, K400_VAL_COMPRESSED_GB,
    K400_VAL_PART_URL, K400_VAL_PARTS, MEAN, NUM_CLASSES, SAMPLING_RATE, SHORT_SIDE, SLOW_INDEX,
    STD, VIDEO_EXTS, log,
)
from fetch import download


def preprocess_bgr(bgr: np.ndarray) -> np.ndarray:
    """Short-side 256, center crop 224, RGB, mean 0.45, std 0.225. Returns HWC."""
    height, width = bgr.shape[:2]
    scale = SHORT_SIDE / min(height, width)
    resized = cv2.resize(
        bgr,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_LINEAR,
    )
    if resized.shape[0] < CROP or resized.shape[1] < CROP:
        raise ValueError(f"Resized frame is {resized.shape[:2]}, smaller than {CROP}")
    y = (resized.shape[0] - CROP) // 2
    x = (resized.shape[1] - CROP) // 2
    crop = resized[y:y + CROP, x:x + CROP]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (rgb - MEAN) / STD


def pack_clip(frames_hwc) -> tuple:
    """32 fast frames as ``(T, H, W, C)``, and the four slow frames PySlowFast indexes."""
    if len(frames_hwc) != FAST_FRAMES:
        raise ValueError(f"Expected {FAST_FRAMES} frames, got {len(frames_hwc)}")
    fast = np.stack(frames_hwc, axis=0)
    slow = fast[list(SLOW_INDEX)]
    return slow, fast


def sample_video(path: Path):
    """Center window of 32 frames at stride 2. Short files are tiled to fill the window."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Failed to open video: {path}")
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError(f"Video has no frames: {path}")
    span = FAST_FRAMES * SAMPLING_RATE
    if len(frames) < span:
        tiled = []
        while len(tiled) < span:
            tiled.extend(frames)
        frames = tiled
    start = (len(frames) - span) // 2
    chosen = [frames[start + i * SAMPLING_RATE] for i in range(FAST_FRAMES)]
    return pack_clip([preprocess_bgr(frame) for frame in chosen])


def clip_from_path(path: Path):
    if path.suffix.lower() not in VIDEO_EXTS:
        raise ValueError(f"Expected a video ({', '.join(VIDEO_EXTS)}): {path}")
    return sample_video(path)


def _list_media(folder: str, extensions) -> list:
    names = [name for name in sorted(os.listdir(folder)) if name.lower().endswith(extensions)]
    return [Path(folder) / name for name in names]


def load_calibration_videos(folder: str, num_samples: int) -> np.ndarray:
    """Fast clips (B, 32, H, W, C). The graph takes the slow frames from these."""
    fasts = []
    for path in _list_media(folder, VIDEO_EXTS):
        if len(fasts) >= num_samples:
            break
        try:
            _, fast = sample_video(path)
        except ValueError as exc:
            log.warning("Skipping %s: %s", path.name, exc)
            continue
        fasts.append(fast)
    if len(fasts) < num_samples:
        raise FileNotFoundError(
            f"Need {num_samples} readable calibration videos in {folder}, found {len(fasts)}"
        )
    return np.stack(fasts)


def video_count(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return len(_list_media(str(folder), VIDEO_EXTS))


def _extract_videos(archive: Path, dest: Path) -> int:
    """Unpack video members of a Kinetics tar. Member paths are flattened to the basename."""
    written = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name.lower().endswith(VIDEO_EXTS):
                continue
            target = dest / name
            if target.is_file():
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            temporary = target.with_suffix(target.suffix + ".part")
            try:
                with temporary.open("wb") as handle:
                    shutil.copyfileobj(source, handle)
                temporary.replace(target)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            written += 1
    return written


def ensure_kinetics_val(dest: Path, num_clips: int, full: bool) -> Path:
    """Download Kinetics-400 validation clips from the CVDF S3 archive.

    The full validation split is 30.4 GB compressed. One part is about 1.5 GB
    and about 1,000 clips, which covers the default calibration count.
    """
    dest.mkdir(parents=True, exist_ok=True)
    annotation = dest / "val.csv"
    if not annotation.is_file():
        download(K400_VAL_ANNOTATION_URL, annotation)
    target = K400_VAL_CLIPS if full else num_clips
    if video_count(dest) >= target:
        log.info("Using %d Kinetics-400 validation clips in %s", video_count(dest), dest)
        return dest
    scope = "the full validation split" if full else f"{num_clips} calibration clips"
    log.info(
        "Kinetics-400 validation is %.1f GB compressed (%d clips, 20 parts of about 1.5 GB). Fetching %s into %s.",
        K400_VAL_COMPRESSED_GB, K400_VAL_CLIPS, scope, dest,
    )
    for index in range(K400_VAL_PARTS):
        if video_count(dest) >= target:
            break
        marker = dest / f"part_{index}.complete"
        if marker.is_file():
            continue
        archive = dest / f"part_{index}.tar.gz"
        if not archive.is_file():
            download(K400_VAL_PART_URL.format(index=index), archive)
        before = video_count(dest)
        written = _extract_videos(archive, dest)
        if video_count(dest) == before:
            raise RuntimeError(f"No video files found in {archive}")
        archive.unlink()
        marker.write_text(f"{written}\n")
        log.info("Extracted %d clips from part_%d (%d total)", written, index, video_count(dest))
    if video_count(dest) < num_clips:
        raise FileNotFoundError(
            f"Kinetics-400 download produced {video_count(dest)} clips, need {num_clips}"
        )
    return dest


def pick_validate_video(folder: Path, num_calib: int) -> Path:
    paths = _list_media(str(folder), VIDEO_EXTS)
    if not paths:
        raise FileNotFoundError(f"No videos in {folder}")
    if len(paths) > num_calib:
        return paths[num_calib]
    return paths[0]


def runtime_inputs(fast, layout: str) -> dict:
    """One input per fast frame. Model SDK inputs are NHWC (B, H, W, C); ``nchw`` is the ONNX order."""
    fast = np.asarray(fast)
    if fast.shape[1] != len(FRAME_NAMES):
        raise ValueError(f"Expected {len(FRAME_NAMES)} frames, got clip shape {fast.shape}")
    frames = {}
    for t, name in enumerate(FRAME_NAMES):
        frame = fast[:, t]
        if layout == "nchw":
            frame = np.transpose(frame, (0, 3, 1, 2))
        frames[name] = np.ascontiguousarray(frame)
    return frames


def as_logits(array) -> np.ndarray:
    """(1, 400, 1, 1) from ONNX and (1, 1, 1, 400) from the SDK both flatten to class order."""
    array = np.asarray(array, dtype=np.float32)
    if array.size != NUM_CLASSES:
        raise ValueError(f"Unexpected logit shape {array.shape}")
    return array.reshape(1, NUM_CLASSES)


def cosine_snr(reference, quantized):
    left = reference.reshape(-1).astype(np.float64)
    right = quantized.reshape(-1).astype(np.float64)
    cosine = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-12))
    snr = float(10 * np.log10(np.sum(left ** 2) / (np.sum((left - right) ** 2) + 1e-12)))
    return cosine, snr


def topk(logits, labels, k=5):
    flat = logits.reshape(-1).astype(np.float64)
    flat = flat - flat.max()
    probs = np.exp(flat)
    probs /= probs.sum()
    order = np.argsort(-probs)[:k]
    rows = []
    for index in order:
        name = labels[int(index)] if labels is not None else f"class {int(index)}"
        rows.append(f"{name:<24} {probs[int(index)]:.3f}")
    return rows


def load_labels(path) -> list:
    if path is None:
        return None
    lines = Path(path).read_text().splitlines()
    labels = [line.split(",", 1)[-1].strip().strip('"') for line in lines if line.strip()]
    if len(labels) != NUM_CLASSES:
        raise ValueError(f"{path} has {len(labels)} labels, expected {NUM_CLASSES}")
    return labels


def resolve_validate_path(requested) -> Path:
    if not requested:
        raise FileNotFoundError("Pass --validate with a video, or --no-validate.")
    path = Path(requested).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Validation file not found: {path}")
    if path.suffix.lower() not in VIDEO_EXTS:
        raise ValueError(f"Validation file must be a video ({', '.join(VIDEO_EXTS)}): {path}")
    return path
