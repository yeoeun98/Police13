"""CLI for YOLO pose inference and lying-candidate geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from .geometry import GeometryMode, PoseMetrics, ViewProfile, analyze_pose
from .person_gate import (
    DEFAULT_BOUNDARY_MARGIN_RATIO,
    DEFAULT_BOUNDARY_MIN_BODY_KEYPOINTS,
    DEFAULT_BOUNDARY_MIN_HIPS,
    DEFAULT_BOUNDARY_MIN_SHOULDERS,
    DEFAULT_BOUNDARY_MIN_VERIFIER_CONFIDENCE,
    DEFAULT_BOUNDARY_MAX_LOWER_BODY,
    DEFAULT_ROTATED_CROP_MIN_CONFIDENCE,
    DEFAULT_MIN_BODY_KEYPOINTS,
    DEFAULT_MIN_HIPS,
    DEFAULT_MIN_LOWER_BODY,
    DEFAULT_MIN_SHOULDERS,
    PersonGateDecision,
    analyze_anatomical_support,
    evaluate_person_gate,
)
from .temporal import TemporalDecision, TemporalPersistence


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
ROTATED_CROP_VERIFIER_MAX_DIMENSION = 640
ROTATED_CROP_VERIFIER_INFERENCE_CONFIDENCE = 0.001
ROTATED_CROP_PADDING_RATIO = 0.25


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(project_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _git_dirty(project_root: Path) -> bool | None:
    try:
        status = subprocess.check_output(
            [
                "git",
                "-C",
                str(project_root),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return None


def _runtime_info(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
    }
    if torch.cuda.is_available() and device.lower() != "cpu":
        try:
            device_index = int(device.split(",")[0])
            info["gpu_name"] = torch.cuda.get_device_name(device_index)
        except (ValueError, RuntimeError):
            info["gpu_name"] = None
    return info


def _discover_sources(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"source does not exist: {source}")
    accepted = IMAGE_SUFFIXES | VIDEO_SUFFIXES
    return sorted(path for path in source.rglob("*") if path.suffix.lower() in accepted)


def _sources_from_manifest(source_manifest: Path) -> list[Path]:
    payload = json.loads(source_manifest.read_text())
    sources = []
    accepted = IMAGE_SUFFIXES | VIDEO_SUFFIXES
    for entry in payload.get("entries", []):
        local_path = entry.get("local_path")
        if local_path is None:
            continue
        source = Path(local_path).expanduser().resolve()
        if source.suffix.lower() not in accepted:
            continue
        if not source.is_file():
            raise FileNotFoundError(f"manifest source does not exist: {source}")
        sources.append(source)
    return sorted(sources)


def _load_view_profiles(source_manifest: Path | None) -> dict[Path, ViewProfile]:
    if source_manifest is None:
        return {}
    payload = json.loads(source_manifest.read_text())
    profiles: dict[Path, ViewProfile] = {}
    for entry in payload.get("entries", []):
        local_path = entry.get("local_path")
        view_profile = entry.get("view_profile")
        if local_path is None or view_profile is None:
            continue
        if view_profile not in ("oblique", "overhead"):
            raise ValueError(
                f"unsupported view_profile in source manifest: {view_profile}"
            )
        profiles[Path(local_path).expanduser().resolve()] = view_profile
    return profiles


def _view_profile_for_source(
    source: Path,
    requested_profile: str,
    manifest_profiles: dict[Path, ViewProfile],
) -> ViewProfile:
    if requested_profile in ("oblique", "overhead"):
        return requested_profile
    source_path = source.expanduser().resolve()
    if source_path not in manifest_profiles:
        raise ValueError(
            "view profile is missing from the source manifest for "
            f"{source_path}"
        )
    return manifest_profiles[source_path]


def _draw_candidate(
    frame: np.ndarray,
    box: np.ndarray,
    detector_confidence: float,
    metrics: PoseMetrics,
    *,
    fallen_candidate: bool,
    person_gate: PersonGateDecision,
    compact: bool = False,
) -> None:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    rejected_posture = metrics.fallen_candidate and not fallen_candidate
    if fallen_candidate:
        color = (0, 220, 220)
        status = "LYING CAND"
    elif rejected_posture:
        color = (0, 165, 255)
        status = "REJECTED"
    else:
        color = (0, 180, 0)
        status = "POSE"
    label = (
        f"{status} {detector_confidence:.2f}"
        if compact
        else f"{status} score={metrics.score:.2f} det={detector_confidence:.2f}"
    )
    if compact and status == "POSE":
        label = f"PERSON {detector_confidence:.2f}"
    if rejected_posture:
        reasons = {
            "missing_anatomical_support": "anatomy",
            "person_verifier_no_match": "verify",
        }
        if not compact:
            label += " gate=" + "+".join(
                reasons.get(reason, reason)
                for reason in person_gate.rejection_reasons
            )
    angle = metrics.body_axis_angle_deg
    if angle is not None and not compact:
        label += f" axis={angle:.0f}deg"
    if metrics.geometry_mode == "view-aware" and not compact:
        label += (
            f" base={metrics.baseline_score:.2f} "
            f"view={metrics.view_score:.2f}"
        )

    if compact:
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    text_origin = (max(x1, 0), max(y1 - 8, 18))
    if compact:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.52
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            scale,
            thickness,
        )
        text_x, text_y = text_origin
        text_x = min(max(text_x, 0), max(0, frame.shape[1] - text_width - 8))
        cv2.rectangle(
            frame,
            (
                text_x,
                max(0, text_y - text_height - baseline - 4),
            ),
            (
                min(frame.shape[1] - 1, text_x + text_width + 8),
                min(frame.shape[0] - 1, text_y + baseline + 3),
            ),
            (0, 0, 0),
            -1,
        )
        text_origin = (text_x + 4, text_y)
    cv2.putText(
        frame,
        label,
        text_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color,
        2,
        cv2.LINE_AA,
    )


def _draw_temporal_status(
    frame: np.ndarray,
    decision: TemporalDecision,
    *,
    min_hits: int,
) -> None:
    if not decision.confirmed:
        return
    label = (
        "LYING EVENT "
        f"hits={decision.hits_in_window}/{decision.observations_in_window} "
        f"required={min_hits}"
    )
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 46), (0, 0, 180), -1)
    cv2.putText(
        frame,
        label,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _rotated_crop_person_confidence(
    person_model: YOLO,
    frame: np.ndarray,
    box: np.ndarray,
    *,
    device: str,
) -> float:
    """Verify a horizontal pose after rotating its padded crop upright."""

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in box]
    pad_x = max(x2 - x1, 0.0) * ROTATED_CROP_PADDING_RATIO
    pad_y = max(y2 - y1, 0.0) * ROTATED_CROP_PADDING_RATIO
    left = max(0, int(x1 - pad_x))
    top = max(0, int(y1 - pad_y))
    right = min(width, int(x2 + pad_x))
    bottom = min(height, int(y2 + pad_y))
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return 0.0

    max_confidence = 0.0
    for rotated in (
        cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ):
        result = person_model.predict(
            source=rotated,
            device=device,
            conf=ROTATED_CROP_VERIFIER_INFERENCE_CONFIDENCE,
            classes=[0],
            imgsz=640,
            verbose=False,
        )[0]
        if result.boxes is None:
            continue
        confidences = result.boxes.conf.detach().cpu().numpy()
        max_confidence = max(
            max_confidence,
            max(
                (float(confidence) for confidence in confidences),
                default=0.0,
            ),
        )
    return max_confidence


def _infer_frame(
    model: YOLO,
    frame: np.ndarray,
    *,
    person_model: YOLO | None = None,
    device: str,
    detection_confidence: float,
    keypoint_confidence: float,
    fallen_threshold: float,
    image_size: int,
    geometry_mode: GeometryMode,
    view_profile: ViewProfile,
    person_verifier_confidence: float = 0.05,
    person_verifier_min_iou: float = 0.25,
    person_verifier_min_pose_coverage: float = 0.50,
    person_gate_min_body_keypoints: int = DEFAULT_MIN_BODY_KEYPOINTS,
    person_gate_min_shoulders: int = DEFAULT_MIN_SHOULDERS,
    person_gate_min_hips: int = DEFAULT_MIN_HIPS,
    person_gate_min_lower_body: int = DEFAULT_MIN_LOWER_BODY,
    person_gate_boundary_margin_ratio: float = (
        DEFAULT_BOUNDARY_MARGIN_RATIO
    ),
    person_gate_boundary_min_verifier_confidence: float = (
        DEFAULT_BOUNDARY_MIN_VERIFIER_CONFIDENCE
    ),
    rotated_crop_verifier_max_dimension: int = (
        ROTATED_CROP_VERIFIER_MAX_DIMENSION
    ),
    rotated_crop_verifier_min_confidence: float = (
        DEFAULT_ROTATED_CROP_MIN_CONFIDENCE
    ),
    compact_annotations: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    result = model.predict(
        source=frame,
        device=device,
        conf=detection_confidence,
        imgsz=image_size,
        verbose=False,
    )[0]
    annotated = result.plot(labels=False, conf=False)

    if result.boxes is None or result.keypoints is None:
        return annotated, []

    boxes = result.boxes.xyxy.detach().cpu().numpy()
    detector_confidences = result.boxes.conf.detach().cpu().numpy()
    keypoints = result.keypoints.data.detach().cpu().numpy()
    count = min(len(boxes), len(detector_confidences), len(keypoints))

    metrics_by_detection = [
        analyze_pose(
            boxes[index],
            keypoints[index],
            keypoint_confidence=keypoint_confidence,
            fallen_threshold=fallen_threshold,
            geometry_mode=geometry_mode,
            view_profile=view_profile,
        )
        for index in range(count)
    ]
    has_posture_candidate = any(
        metrics.fallen_candidate for metrics in metrics_by_detection
    )
    verifier_invoked = person_model is not None and has_posture_candidate
    verifier_boxes = np.empty((0, 4), dtype=np.float64)
    verifier_confidences = np.empty((0,), dtype=np.float64)
    if verifier_invoked:
        verifier_result = person_model.predict(
            source=frame,
            device=device,
            conf=person_verifier_confidence,
            classes=[0],
            imgsz=image_size,
            verbose=False,
        )[0]
        if verifier_result.boxes is not None:
            verifier_boxes = (
                verifier_result.boxes.xyxy.detach().cpu().numpy()
            )
            verifier_confidences = (
                verifier_result.boxes.conf.detach().cpu().numpy()
            )

    detections: list[dict[str, Any]] = []
    for index, metrics in enumerate(metrics_by_detection):
        person_gate = evaluate_person_gate(
            boxes[index],
            keypoints[index],
            keypoint_confidence=keypoint_confidence,
            verifier_boxes_xyxy=verifier_boxes,
            verifier_confidences=verifier_confidences,
            verifier_enabled=verifier_invoked,
            verifier_min_confidence=person_verifier_confidence,
            verifier_min_iou=person_verifier_min_iou,
            verifier_min_pose_coverage=person_verifier_min_pose_coverage,
            min_body_keypoints=person_gate_min_body_keypoints,
            min_shoulders=person_gate_min_shoulders,
            min_hips=person_gate_min_hips,
            min_lower_body=person_gate_min_lower_body,
            image_height=frame.shape[0],
            boundary_margin_ratio=person_gate_boundary_margin_ratio,
            boundary_min_verifier_confidence=(
                person_gate_boundary_min_verifier_confidence
            ),
        )
        anatomical = analyze_anatomical_support(
            keypoints[index],
            keypoint_confidence=keypoint_confidence,
            min_body_keypoints=person_gate_min_body_keypoints,
            min_shoulders=person_gate_min_shoulders,
            min_hips=person_gate_min_hips,
            min_lower_body=person_gate_min_lower_body,
        )
        use_rotated_crop_verifier = bool(
            metrics.fallen_candidate
            and not person_gate.accepted
            and anatomical.accepted
            and person_model is not None
            and verifier_invoked
            and rotated_crop_verifier_max_dimension > 0
            and max(frame.shape[:2])
            <= rotated_crop_verifier_max_dimension
        )
        if use_rotated_crop_verifier:
            rotated_crop_confidence = _rotated_crop_person_confidence(
                person_model,
                frame,
                boxes[index],
                device=device,
            )
            person_gate = evaluate_person_gate(
                boxes[index],
                keypoints[index],
                keypoint_confidence=keypoint_confidence,
                verifier_boxes_xyxy=verifier_boxes,
                verifier_confidences=verifier_confidences,
                verifier_enabled=verifier_invoked,
                verifier_min_confidence=person_verifier_confidence,
                verifier_min_iou=person_verifier_min_iou,
                verifier_min_pose_coverage=(
                    person_verifier_min_pose_coverage
                ),
                min_body_keypoints=person_gate_min_body_keypoints,
                min_shoulders=person_gate_min_shoulders,
                min_hips=person_gate_min_hips,
                min_lower_body=person_gate_min_lower_body,
                image_height=frame.shape[0],
                boundary_margin_ratio=(
                    person_gate_boundary_margin_ratio
                ),
                boundary_min_verifier_confidence=(
                    person_gate_boundary_min_verifier_confidence
                ),
                rotated_crop_verifier_confidence=(
                    rotated_crop_confidence
                ),
                rotated_crop_min_confidence=(
                    rotated_crop_verifier_min_confidence
                ),
            )
        fallen_candidate = bool(
            metrics.fallen_candidate and person_gate.accepted
        )
        _draw_candidate(
            annotated,
            boxes[index],
            float(detector_confidences[index]),
            metrics,
            fallen_candidate=fallen_candidate,
            person_gate=person_gate,
            compact=compact_annotations,
        )
        detections.append(
            {
                "detection_index": index,
                "box_xyxy": [round(float(value), 3) for value in boxes[index]],
                "detector_confidence": round(float(detector_confidences[index]), 6),
                "fallen_candidate": fallen_candidate,
                "posture_candidate": metrics.fallen_candidate,
                "person_gate": person_gate.to_dict(),
                "metrics": metrics.to_dict(),
            }
        )
    return annotated, detections


def _safe_stem(source: Path) -> str:
    return f"{source.parent.name}_{source.stem}".replace(" ", "_")


def _process_image(
    source: Path,
    output_root: Path,
    model: YOLO,
    args: argparse.Namespace,
) -> dict[str, Any]:
    frame = cv2.imread(str(source))
    if frame is None:
        raise RuntimeError(f"failed to read image: {source}")

    view_profile = _view_profile_for_source(
        source,
        args.view_profile,
        args.manifest_view_profiles,
    )
    annotated, detections = _infer_frame(
        model,
        frame,
        device=args.device,
        detection_confidence=args.detection_confidence,
        keypoint_confidence=args.keypoint_confidence,
        fallen_threshold=args.fallen_threshold,
        image_size=args.image_size,
        geometry_mode=args.geometry_mode,
        view_profile=view_profile,
        person_model=args.person_model,
        person_verifier_confidence=args.person_verifier_confidence,
        person_verifier_min_iou=args.person_verifier_min_iou,
        person_verifier_min_pose_coverage=(
            args.person_verifier_min_pose_coverage
        ),
        person_gate_min_body_keypoints=(
            args.person_gate_min_body_keypoints
        ),
        person_gate_min_shoulders=args.person_gate_min_shoulders,
        person_gate_min_hips=args.person_gate_min_hips,
        person_gate_min_lower_body=args.person_gate_min_lower_body,
        person_gate_boundary_margin_ratio=(
            args.person_gate_boundary_margin_ratio
        ),
        person_gate_boundary_min_verifier_confidence=(
            args.person_gate_boundary_min_verifier_confidence
        ),
        rotated_crop_verifier_max_dimension=(
            args.rotated_crop_verifier_max_dimension
        ),
        rotated_crop_verifier_min_confidence=(
            args.rotated_crop_verifier_min_confidence
        ),
    )
    item_dir = output_root / _safe_stem(source)
    item_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = item_dir / "annotated.jpg"
    cv2.imwrite(str(annotated_path), annotated)

    summary = {
        "source": str(source.resolve()),
        "source_sha256": _sha256(source),
        "media_type": "image",
        "geometry_mode": args.geometry_mode,
        "view_profile": view_profile,
        "frames_processed": 1,
        "detections": len(detections),
        "fallen_candidates": sum(
            int(item["fallen_candidate"]) for item in detections
        ),
        "posture_candidates": sum(
            int(item["posture_candidate"]) for item in detections
        ),
        "person_gate_rejected_candidates": sum(
            int(item["posture_candidate"] and not item["fallen_candidate"])
            for item in detections
        ),
        "max_score": max(
            (float(item["metrics"]["score"]) for item in detections), default=0.0
        ),
        "max_verified_score": max(
            (
                float(item["metrics"]["score"])
                for item in detections
                if item["fallen_candidate"]
            ),
            default=0.0,
        ),
        "baseline_fallen_candidates": sum(
            int(
                item["person_gate"]["accepted"]
                and item["metrics"]["baseline_candidate"]
            )
            for item in detections
        ),
        "view_branch_candidates": sum(
            int(
                item["person_gate"]["accepted"]
                and item["metrics"]["view_candidate"]
            )
            for item in detections
        ),
        "view_aware_fallen_candidates": sum(
            int(
                item["person_gate"]["accepted"]
                and (
                    item["metrics"]["baseline_candidate"]
                    or item["metrics"]["view_candidate"]
                )
            )
            for item in detections
        ),
        "max_baseline_score": max(
            (float(item["metrics"]["baseline_score"]) for item in detections),
            default=0.0,
        ),
        "max_view_score": max(
            (float(item["metrics"]["view_score"]) for item in detections),
            default=0.0,
        ),
        "max_view_aware_score": max(
            (
                max(
                    float(item["metrics"]["baseline_score"]),
                    float(item["metrics"]["view_score"]),
                )
                for item in detections
            ),
            default=0.0,
        ),
        "annotated_output": str(annotated_path.resolve()),
    }
    (item_dir / "detections.json").write_text(
        json.dumps(detections, indent=2, ensure_ascii=False) + "\n"
    )
    (item_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    return summary


def _process_video(
    source: Path,
    output_root: Path,
    model: YOLO,
    args: argparse.Namespace,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {source}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    item_dir = output_root / _safe_stem(source)
    item_dir.mkdir(parents=True, exist_ok=True)
    video_path = item_dir / "annotated.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps / args.frame_stride,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"failed to create video writer: {video_path}")

    frame_index = -1
    processed = 0
    detection_count = 0
    fallen_count = 0
    posture_candidate_count = 0
    person_gate_rejected_count = 0
    max_score = 0.0
    max_verified_score = 0.0
    baseline_fallen_count = 0
    view_branch_count = 0
    view_aware_fallen_count = 0
    max_baseline_score = 0.0
    max_view_score = 0.0
    max_view_aware_score = 0.0
    posture_candidate_frames = 0
    raw_candidate_frames = 0
    temporal_confirmed_frames = 0
    temporal_events = 0
    jsonl_path = item_dir / "detections.jsonl"
    view_profile = _view_profile_for_source(
        source,
        args.view_profile,
        args.manifest_view_profiles,
    )
    temporal = TemporalPersistence(
        window=args.temporal_window,
        min_hits=args.temporal_min_hits,
    )

    with jsonl_path.open("w", encoding="utf-8") as records:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % args.frame_stride:
                continue
            if args.max_frames and processed >= args.max_frames:
                break

            annotated, detections = _infer_frame(
                model,
                frame,
                device=args.device,
                detection_confidence=args.detection_confidence,
                keypoint_confidence=args.keypoint_confidence,
                fallen_threshold=args.fallen_threshold,
                image_size=args.image_size,
                geometry_mode=args.geometry_mode,
                view_profile=view_profile,
                person_model=args.person_model,
                person_verifier_confidence=args.person_verifier_confidence,
                person_verifier_min_iou=args.person_verifier_min_iou,
                person_verifier_min_pose_coverage=(
                    args.person_verifier_min_pose_coverage
                ),
                person_gate_min_body_keypoints=(
                    args.person_gate_min_body_keypoints
                ),
                person_gate_min_shoulders=args.person_gate_min_shoulders,
                person_gate_min_hips=args.person_gate_min_hips,
                person_gate_min_lower_body=args.person_gate_min_lower_body,
                person_gate_boundary_margin_ratio=(
                    args.person_gate_boundary_margin_ratio
                ),
                person_gate_boundary_min_verifier_confidence=(
                    args.person_gate_boundary_min_verifier_confidence
                ),
                rotated_crop_verifier_max_dimension=(
                    args.rotated_crop_verifier_max_dimension
                ),
                rotated_crop_verifier_min_confidence=(
                    args.rotated_crop_verifier_min_confidence
                ),
            )
            frame_has_posture_candidate = any(
                bool(detection["posture_candidate"])
                for detection in detections
            )
            frame_has_candidate = any(
                bool(detection["fallen_candidate"])
                for detection in detections
            )
            temporal_decision = temporal.update(frame_has_candidate)
            posture_candidate_frames += int(frame_has_posture_candidate)
            raw_candidate_frames += int(frame_has_candidate)
            temporal_confirmed_frames += int(temporal_decision.confirmed)
            temporal_events += int(temporal_decision.event_started)
            _draw_temporal_status(
                annotated,
                temporal_decision,
                min_hits=args.temporal_min_hits,
            )
            writer.write(annotated)

            for detection in detections:
                detection["frame_index"] = frame_index
                detection["timestamp_seconds"] = round(frame_index / source_fps, 6)
                detection["temporal"] = {
                    "confirmed_frame": temporal_decision.confirmed,
                    "event_started": temporal_decision.event_started,
                    "hits_in_window": temporal_decision.hits_in_window,
                    "observations_in_window": (
                        temporal_decision.observations_in_window
                    ),
                    "candidate_after_persistence": bool(
                        temporal_decision.confirmed
                        and detection["fallen_candidate"]
                    ),
                }
                records.write(json.dumps(detection, ensure_ascii=False) + "\n")
                detection_count += 1
                metrics = detection["metrics"]
                gate_accepted = bool(detection["person_gate"]["accepted"])
                fallen_count += int(detection["fallen_candidate"])
                posture_candidate_count += int(detection["posture_candidate"])
                person_gate_rejected_count += int(
                    detection["posture_candidate"]
                    and not detection["fallen_candidate"]
                )
                baseline_fallen_count += int(
                    gate_accepted and metrics["baseline_candidate"]
                )
                view_branch_count += int(
                    gate_accepted and metrics["view_candidate"]
                )
                view_aware_fallen_count += int(
                    gate_accepted
                    and (
                        metrics["baseline_candidate"]
                        or metrics["view_candidate"]
                    )
                )
                max_score = max(max_score, float(metrics["score"]))
                if detection["fallen_candidate"]:
                    max_verified_score = max(
                        max_verified_score,
                        float(metrics["score"]),
                    )
                max_baseline_score = max(
                    max_baseline_score,
                    float(metrics["baseline_score"]),
                )
                max_view_score = max(
                    max_view_score,
                    float(metrics["view_score"]),
                )
                max_view_aware_score = max(
                    max_view_aware_score,
                    float(metrics["baseline_score"]),
                    float(metrics["view_score"]),
                )
            processed += 1

    capture.release()
    writer.release()

    summary = {
        "source": str(source.resolve()),
        "source_sha256": _sha256(source),
        "media_type": "video",
        "geometry_mode": args.geometry_mode,
        "view_profile": view_profile,
        "source_fps": source_fps,
        "source_frame_count": source_frames,
        "frame_stride": args.frame_stride,
        "frames_processed": processed,
        "detections": detection_count,
        "fallen_candidates": fallen_count,
        "posture_candidates": posture_candidate_count,
        "person_gate_rejected_candidates": person_gate_rejected_count,
        "max_score": round(max_score, 6),
        "max_verified_score": round(max_verified_score, 6),
        "baseline_fallen_candidates": baseline_fallen_count,
        "view_branch_candidates": view_branch_count,
        "view_aware_fallen_candidates": view_aware_fallen_count,
        "max_baseline_score": round(max_baseline_score, 6),
        "max_view_score": round(max_view_score, 6),
        "max_view_aware_score": round(max_view_aware_score, 6),
        "temporal_window": args.temporal_window,
        "temporal_min_hits": args.temporal_min_hits,
        "posture_candidate_frames": posture_candidate_frames,
        "raw_candidate_frames": raw_candidate_frames,
        "temporal_confirmed_frames": temporal_confirmed_frames,
        "temporal_events": temporal_events,
        "annotated_output": str(video_path.resolve()),
        "detections_output": str(jsonl_path.resolve()),
    }
    (item_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="YOLO pose plus geometry baseline for lying pedestrians"
    )
    parser.add_argument("source", type=Path, help="image, video, or directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        help="optional dataset manifest to hash into the run manifest",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="process only local_path entries listed in --source-manifest",
    )
    parser.add_argument("--model", default="yolo11n-pose.pt")
    parser.add_argument(
        "--person-verifier-model",
        default="yolo11n.pt",
        help="independent COCO person detector used to verify posture candidates",
    )
    parser.add_argument(
        "--disable-person-verifier",
        action="store_true",
        help="use the anatomical gate only",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--detection-confidence", type=float, default=0.15)
    parser.add_argument("--keypoint-confidence", type=float, default=0.25)
    parser.add_argument("--fallen-threshold", type=float, default=0.62)
    parser.add_argument(
        "--person-verifier-confidence",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--person-verifier-min-iou",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--person-verifier-min-pose-coverage",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--person-gate-min-body-keypoints",
        type=int,
        default=DEFAULT_MIN_BODY_KEYPOINTS,
    )
    parser.add_argument(
        "--person-gate-min-shoulders",
        type=int,
        default=DEFAULT_MIN_SHOULDERS,
    )
    parser.add_argument(
        "--person-gate-min-hips",
        type=int,
        default=DEFAULT_MIN_HIPS,
    )
    parser.add_argument(
        "--person-gate-min-lower-body",
        type=int,
        default=DEFAULT_MIN_LOWER_BODY,
    )
    parser.add_argument(
        "--person-gate-boundary-margin-ratio",
        type=float,
        default=DEFAULT_BOUNDARY_MARGIN_RATIO,
    )
    parser.add_argument(
        "--person-gate-boundary-min-verifier-confidence",
        type=float,
        default=DEFAULT_BOUNDARY_MIN_VERIFIER_CONFIDENCE,
    )
    parser.add_argument(
        "--rotated-crop-verifier-max-dimension",
        type=int,
        default=ROTATED_CROP_VERIFIER_MAX_DIMENSION,
        help=(
            "maximum frame dimension for rotated-crop verification; "
            "0 disables it"
        ),
    )
    parser.add_argument(
        "--rotated-crop-verifier-min-confidence",
        type=float,
        default=DEFAULT_ROTATED_CROP_MIN_CONFIDENCE,
    )
    parser.add_argument(
        "--geometry-mode",
        choices=("baseline", "view-aware"),
        default="baseline",
        help="frozen baseline or training-free view-aware extension",
    )
    parser.add_argument(
        "--view-profile",
        choices=("oblique", "overhead", "manifest"),
        default="oblique",
        help=(
            "known camera family; manifest reads per-file view_profile values "
            "from --source-manifest"
        ),
    )
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--temporal-window",
        type=int,
        default=1,
        help="processed-frame window used for video persistence",
    )
    parser.add_argument(
        "--temporal-min-hits",
        type=int,
        default=1,
        help="candidate frames required inside --temporal-window",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="maximum processed frames per video; 0 means all",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.frame_stride < 1:
        parser.error("--frame-stride must be at least 1")
    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative")
    if args.temporal_window < 1:
        parser.error("--temporal-window must be at least 1")
    if args.temporal_min_hits < 1:
        parser.error("--temporal-min-hits must be at least 1")
    if args.temporal_min_hits > args.temporal_window:
        parser.error("--temporal-min-hits cannot exceed --temporal-window")
    for name in (
        "detection_confidence",
        "keypoint_confidence",
        "fallen_threshold",
        "person_verifier_confidence",
        "person_verifier_min_iou",
        "person_verifier_min_pose_coverage",
        "person_gate_boundary_margin_ratio",
        "person_gate_boundary_min_verifier_confidence",
        "rotated_crop_verifier_min_confidence",
    ):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    for name in (
        "person_gate_min_body_keypoints",
        "person_gate_min_shoulders",
        "person_gate_min_hips",
        "person_gate_min_lower_body",
    ):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} cannot be negative")
    if args.rotated_crop_verifier_max_dimension < 0:
        parser.error(
            "--rotated-crop-verifier-max-dimension cannot be negative"
        )

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    source_manifest = (
        args.source_manifest.expanduser().resolve()
        if args.source_manifest is not None
        else None
    )
    if source_manifest is not None and not source_manifest.is_file():
        parser.error(f"--source-manifest does not exist: {source_manifest}")
    if args.manifest_only and source_manifest is None:
        parser.error("--manifest-only requires --source-manifest")
    if args.view_profile == "manifest" and source_manifest is None:
        parser.error("--view-profile manifest requires --source-manifest")
    args.manifest_view_profiles = _load_view_profiles(source_manifest)
    output.mkdir(parents=True, exist_ok=True)
    sources = (
        _sources_from_manifest(source_manifest)
        if args.manifest_only and source_manifest is not None
        else _discover_sources(source)
    )
    if not sources:
        raise RuntimeError(f"no supported media found under {source}")

    model = YOLO(args.model)
    args.person_model = (
        None
        if args.disable_person_verifier
        else YOLO(args.person_verifier_model)
    )
    weights_path = Path(args.model).expanduser().resolve()
    person_weights_path = (
        Path(args.person_verifier_model).expanduser().resolve()
        if args.person_model is not None
        else None
    )
    project_root = Path(__file__).resolve().parents[2]
    run_started = datetime.now(timezone.utc).isoformat()
    summaries: list[dict[str, Any]] = []

    for index, media_path in enumerate(sources, start=1):
        print(f"[{index}/{len(sources)}] {media_path}", flush=True)
        if media_path.suffix.lower() in IMAGE_SUFFIXES:
            summary = _process_image(media_path, output, model, args)
        else:
            summary = _process_video(media_path, output, model, args)
        summaries.append(summary)
        print(
            f"  detections={summary['detections']} "
            f"fallen_candidates={summary['fallen_candidates']} "
            f"max_score={summary['max_score']:.3f}",
            flush=True,
        )

    run_manifest = {
        "started_at_utc": run_started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_git_commit": _git_commit(project_root),
        "project_git_dirty": _git_dirty(project_root),
        "model": args.model,
        "model_weights_path": str(weights_path) if weights_path.is_file() else None,
        "model_weights_sha256": _sha256(weights_path) if weights_path.is_file() else None,
        "person_verifier": {
            "enabled": args.person_model is not None,
            "model": (
                args.person_verifier_model
                if args.person_model is not None
                else None
            ),
            "model_weights_path": (
                str(person_weights_path)
                if person_weights_path is not None
                and person_weights_path.is_file()
                else None
            ),
            "model_weights_sha256": (
                _sha256(person_weights_path)
                if person_weights_path is not None
                and person_weights_path.is_file()
                else None
            ),
            "confidence": args.person_verifier_confidence,
            "min_iou": args.person_verifier_min_iou,
            "min_pose_coverage": args.person_verifier_min_pose_coverage,
        },
        "person_anatomy_gate": {
            "min_body_keypoints": args.person_gate_min_body_keypoints,
            "min_shoulders": args.person_gate_min_shoulders,
            "min_hips": args.person_gate_min_hips,
            "min_lower_body": args.person_gate_min_lower_body,
            "boundary_margin_ratio": (
                args.person_gate_boundary_margin_ratio
            ),
            "boundary_min_body_keypoints": (
                DEFAULT_BOUNDARY_MIN_BODY_KEYPOINTS
            ),
            "boundary_min_shoulders": DEFAULT_BOUNDARY_MIN_SHOULDERS,
            "boundary_min_hips": DEFAULT_BOUNDARY_MIN_HIPS,
            "boundary_max_lower_body": DEFAULT_BOUNDARY_MAX_LOWER_BODY,
            "boundary_min_verifier_confidence": (
                args.person_gate_boundary_min_verifier_confidence
            ),
            "rotated_crop_verifier": {
                "max_frame_dimension": (
                    args.rotated_crop_verifier_max_dimension
                ),
                "inference_confidence": (
                    ROTATED_CROP_VERIFIER_INFERENCE_CONFIDENCE
                ),
                "min_confidence": (
                    args.rotated_crop_verifier_min_confidence
                ),
                "padding_ratio": ROTATED_CROP_PADDING_RATIO,
                "rotations_degrees": [90, -90],
            },
        },
        "runtime": _runtime_info(args.device),
        "device": args.device,
        "image_size": args.image_size,
        "detection_confidence": args.detection_confidence,
        "keypoint_confidence": args.keypoint_confidence,
        "fallen_threshold": args.fallen_threshold,
        "geometry_mode": args.geometry_mode,
        "view_profile": args.view_profile,
        "frame_stride": args.frame_stride,
        "temporal_window": args.temporal_window,
        "temporal_min_hits": args.temporal_min_hits,
        "max_frames_per_video": args.max_frames,
        "source_root": str(source),
        "source_manifest_path": (
            str(source_manifest) if source_manifest is not None else None
        ),
        "source_manifest_sha256": (
            _sha256(source_manifest) if source_manifest is not None else None
        ),
        "manifest_only": args.manifest_only,
        "items": summaries,
        "totals": {
            "media": len(summaries),
            "frames_processed": sum(item["frames_processed"] for item in summaries),
            "detections": sum(item["detections"] for item in summaries),
            "fallen_candidates": sum(item["fallen_candidates"] for item in summaries),
            "posture_candidates": sum(
                item["posture_candidates"] for item in summaries
            ),
            "person_gate_rejected_candidates": sum(
                item["person_gate_rejected_candidates"]
                for item in summaries
            ),
            "baseline_fallen_candidates": sum(
                item["baseline_fallen_candidates"] for item in summaries
            ),
            "view_branch_candidates": sum(
                item["view_branch_candidates"] for item in summaries
            ),
            "view_aware_fallen_candidates": sum(
                item["view_aware_fallen_candidates"] for item in summaries
            ),
            "raw_candidate_frames": sum(
                item.get("raw_candidate_frames", 0) for item in summaries
            ),
            "posture_candidate_frames": sum(
                item.get("posture_candidate_frames", 0)
                for item in summaries
            ),
            "temporal_confirmed_frames": sum(
                item.get("temporal_confirmed_frames", 0) for item in summaries
            ),
            "temporal_events": sum(
                item.get("temporal_events", 0) for item in summaries
            ),
        },
    }
    manifest_path = output / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"run manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
