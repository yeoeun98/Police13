"""Pose geometry used by the training-free baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import atan2, degrees
from typing import Iterable, Literal

import numpy as np


GeometryMode = Literal["baseline", "view-aware"]
ViewProfile = Literal["oblique", "overhead"]

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


@dataclass(frozen=True)
class PoseMetrics:
    """Interpretable measurements and the final candidate decision."""

    score: float
    fallen_candidate: bool
    geometry_mode: str
    view_profile: str
    selected_branch: str
    baseline_score: float
    view_score: float
    baseline_candidate: bool
    view_candidate: bool
    bbox_aspect_ratio: float
    body_axis_angle_deg: float | None
    torso_angle_deg: float | None
    keypoint_extent_ratio: float | None
    keypoint_pca_ratio: float | None
    oriented_extent_ratio: float | None
    body_axis_coverage: float | None
    body_length_over_width: float | None
    visible_keypoints: int
    reliability: float

    def to_dict(self) -> dict[str, float | int | bool | str | None]:
        return asdict(self)


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        raise ValueError("high must be greater than low")
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _midpoint(
    xy: np.ndarray,
    confidence: np.ndarray,
    indices: Iterable[int],
    threshold: float,
) -> np.ndarray | None:
    valid_points = [
        xy[index]
        for index in indices
        if confidence[index] >= threshold and np.isfinite(xy[index]).all()
    ]
    if not valid_points:
        return None
    return np.mean(np.asarray(valid_points, dtype=np.float64), axis=0)


def _angle_from_horizontal(start: np.ndarray | None, end: np.ndarray | None) -> float | None:
    if start is None or end is None:
        return None
    delta = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    if float(np.linalg.norm(delta)) < 1e-6:
        return None
    return float(degrees(atan2(abs(float(delta[1])), abs(float(delta[0])))))


def _distance_ratio(
    start: np.ndarray | None,
    end: np.ndarray | None,
    scale: float | None,
) -> float | None:
    if start is None or end is None or scale is None or scale < 1e-6:
        return None
    return float(np.linalg.norm(end - start) / scale)


def _pair_width(
    xy: np.ndarray,
    confidence: np.ndarray,
    indices: tuple[int, int],
    threshold: float,
) -> float | None:
    if not all(
        confidence[index] >= threshold and np.isfinite(xy[index]).all()
        for index in indices
    ):
        return None
    return float(np.linalg.norm(xy[indices[0]] - xy[indices[1]]))


def _weighted_score(components: list[tuple[float, float]]) -> float:
    if not components:
        return 0.0
    total_weight = sum(weight for _, weight in components)
    return sum(value * weight for value, weight in components) / total_weight


def analyze_pose(
    box_xyxy: np.ndarray,
    keypoints: np.ndarray,
    *,
    keypoint_confidence: float = 0.25,
    fallen_threshold: float = 0.62,
    geometry_mode: GeometryMode = "baseline",
    view_profile: ViewProfile = "oblique",
) -> PoseMetrics:
    """Score one YOLO pose detection as an interpretable lying candidate.

    Args:
        box_xyxy: Person box as ``[x1, y1, x2, y2]``.
        keypoints: COCO keypoints with shape ``(17, 2)`` or ``(17, 3)``.
        keypoint_confidence: Minimum confidence for a keypoint to contribute.
        fallen_threshold: Final weighted-score threshold.
        geometry_mode: Frozen baseline or the view-aware extension.
        view_profile: Known camera family for the view-aware extension.
    """

    if geometry_mode not in ("baseline", "view-aware"):
        raise ValueError(f"unsupported geometry_mode: {geometry_mode}")
    if view_profile not in ("oblique", "overhead"):
        raise ValueError(f"unsupported view_profile: {view_profile}")

    box = np.asarray(box_xyxy, dtype=np.float64).reshape(-1)
    if box.size != 4:
        raise ValueError("box_xyxy must contain four values")

    points = np.asarray(keypoints, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 17 or points.shape[1] not in (2, 3):
        raise ValueError("keypoints must have shape (17, 2) or (17, 3)")

    xy = points[:17, :2]
    confidence = points[:17, 2] if points.shape[1] == 3 else np.ones(17, dtype=np.float64)
    finite = np.isfinite(xy).all(axis=1) & np.isfinite(confidence)
    visible = finite & (confidence >= keypoint_confidence)
    visible_count = int(visible.sum())

    width = max(float(box[2] - box[0]), 1e-6)
    height = max(float(box[3] - box[1]), 1e-6)
    bbox_aspect = width / height

    shoulders = _midpoint(
        xy, confidence, (LEFT_SHOULDER, RIGHT_SHOULDER), keypoint_confidence
    )
    hips = _midpoint(xy, confidence, (LEFT_HIP, RIGHT_HIP), keypoint_confidence)
    knees = _midpoint(xy, confidence, (LEFT_KNEE, RIGHT_KNEE), keypoint_confidence)
    ankles = _midpoint(xy, confidence, (LEFT_ANKLE, RIGHT_ANKLE), keypoint_confidence)

    body_end = ankles if ankles is not None else knees if knees is not None else hips
    body_axis_angle = _angle_from_horizontal(shoulders, body_end)
    torso_angle = _angle_from_horizontal(shoulders, hips)

    body_visible = visible[LEFT_SHOULDER : RIGHT_ANKLE + 1]
    body_xy = xy[LEFT_SHOULDER : RIGHT_ANKLE + 1][body_visible]
    extent_ratio: float | None = None
    pca_ratio: float | None = None
    oriented_extent_ratio: float | None = None
    if len(body_xy) >= 4:
        span_x = float(np.ptp(body_xy[:, 0]))
        span_y = float(np.ptp(body_xy[:, 1]))
        extent_ratio = span_x / max(span_y, 1e-6)
        centered = body_xy - body_xy.mean(axis=0, keepdims=True)
        _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
        if len(singular_values) >= 2:
            pca_ratio = float(singular_values[0] / max(singular_values[1], 1e-6))
            projected = centered @ axes.T
            oriented_spans = np.ptp(projected, axis=0)
            oriented_extent_ratio = float(
                max(oriented_spans) / max(min(oriented_spans), 1e-6)
            )

    shoulder_width = _pair_width(
        xy,
        confidence,
        (LEFT_SHOULDER, RIGHT_SHOULDER),
        keypoint_confidence,
    )
    hip_width = _pair_width(
        xy,
        confidence,
        (LEFT_HIP, RIGHT_HIP),
        keypoint_confidence,
    )
    body_width_candidates = [
        value for value in (shoulder_width, hip_width) if value is not None
    ]
    body_width = max(body_width_candidates, default=None)
    body_axis_coverage = _distance_ratio(
        shoulders,
        body_end,
        max(width, height),
    )
    body_length_over_width = _distance_ratio(shoulders, body_end, body_width)

    baseline_components: list[tuple[float, float]] = [
        (_ramp(bbox_aspect, 0.75, 1.55), 0.30),
    ]
    if body_axis_angle is not None:
        baseline_components.append(
            (1.0 - min(body_axis_angle, 90.0) / 90.0, 0.30)
        )
    if torso_angle is not None:
        baseline_components.append(
            (1.0 - min(torso_angle, 90.0) / 90.0, 0.20)
        )
    if extent_ratio is not None:
        baseline_components.append((_ramp(extent_ratio, 0.70, 1.60), 0.20))

    baseline_score = _weighted_score(baseline_components)
    reliability = min(1.0, visible_count / 8.0)

    horizontal_evidence = (
        bbox_aspect >= 1.0
        or (body_axis_angle is not None and body_axis_angle <= 35.0)
        or (torso_angle is not None and torso_angle <= 35.0)
        or (extent_ratio is not None and extent_ratio >= 1.15)
    )
    baseline_candidate = bool(
        baseline_score >= fallen_threshold
        and horizontal_evidence
        and visible_count >= 4
        and reliability >= 0.5
    )

    if view_profile == "oblique":
        view_components = [
            (_ramp(bbox_aspect, 0.60, 1.05), 0.40),
        ]
        if body_axis_coverage is not None:
            view_components.append(
                (_ramp(body_axis_coverage, 0.45, 0.75), 0.40)
            )
        if pca_ratio is not None:
            view_components.append((_ramp(pca_ratio, 1.50, 3.50), 0.20))
        view_evidence = bool(
            bbox_aspect >= 0.75
            and body_axis_coverage is not None
            and body_axis_coverage >= 0.55
            and pca_ratio is not None
            and pca_ratio >= 1.60
            and visible_count >= 8
        )
        view_branch = "oblique_diagonal"
    else:
        view_components = []
        if body_axis_coverage is not None:
            view_components.append(
                (_ramp(body_axis_coverage, 0.35, 0.70), 0.50)
            )
        if pca_ratio is not None:
            view_components.append((_ramp(pca_ratio, 1.50, 4.00), 0.25))
        if body_length_over_width is not None:
            view_components.append(
                (_ramp(body_length_over_width, 2.50, 7.00), 0.25)
            )
        view_evidence = bool(
            body_axis_coverage is not None
            and body_axis_coverage >= 0.45
            and pca_ratio is not None
            and pca_ratio >= 1.60
            and body_length_over_width is not None
            and body_length_over_width >= 3.00
            and visible_count >= 10
        )
        view_branch = "overhead_projection"

    view_score = _weighted_score(view_components)
    view_candidate = bool(
        view_score >= fallen_threshold
        and view_evidence
        and reliability >= 0.5
    )

    if geometry_mode == "baseline":
        score = baseline_score
        fallen_candidate = baseline_candidate
        selected_branch = "baseline"
    else:
        score = max(baseline_score, view_score)
        fallen_candidate = baseline_candidate or view_candidate
        selected_branch = (
            view_branch if view_score > baseline_score else "baseline"
        )

    return PoseMetrics(
        score=round(float(score), 6),
        fallen_candidate=fallen_candidate,
        geometry_mode=geometry_mode,
        view_profile=view_profile,
        selected_branch=selected_branch,
        baseline_score=round(float(baseline_score), 6),
        view_score=round(float(view_score), 6),
        baseline_candidate=baseline_candidate,
        view_candidate=view_candidate,
        bbox_aspect_ratio=round(float(bbox_aspect), 6),
        body_axis_angle_deg=(
            round(float(body_axis_angle), 6) if body_axis_angle is not None else None
        ),
        torso_angle_deg=round(float(torso_angle), 6) if torso_angle is not None else None,
        keypoint_extent_ratio=round(float(extent_ratio), 6) if extent_ratio is not None else None,
        keypoint_pca_ratio=round(float(pca_ratio), 6) if pca_ratio is not None else None,
        oriented_extent_ratio=(
            round(float(oriented_extent_ratio), 6)
            if oriented_extent_ratio is not None
            else None
        ),
        body_axis_coverage=(
            round(float(body_axis_coverage), 6)
            if body_axis_coverage is not None
            else None
        ),
        body_length_over_width=(
            round(float(body_length_over_width), 6)
            if body_length_over_width is not None
            else None
        ),
        visible_keypoints=visible_count,
        reliability=round(float(reliability), 6),
    )
