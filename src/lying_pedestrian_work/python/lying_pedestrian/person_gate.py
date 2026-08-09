"""Independent person verification before accepting a posture candidate."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

DEFAULT_MIN_BODY_KEYPOINTS = 6
DEFAULT_MIN_SHOULDERS = 1
DEFAULT_MIN_HIPS = 1
DEFAULT_MIN_LOWER_BODY = 2
DEFAULT_BOUNDARY_MARGIN_RATIO = 0.02
DEFAULT_BOUNDARY_MIN_BODY_KEYPOINTS = 7
DEFAULT_BOUNDARY_MIN_SHOULDERS = 2
DEFAULT_BOUNDARY_MIN_HIPS = 1
DEFAULT_BOUNDARY_MAX_LOWER_BODY = 0
DEFAULT_BOUNDARY_MIN_VERIFIER_CONFIDENCE = 0.50
DEFAULT_ROTATED_CROP_MIN_CONFIDENCE = 0.10


@dataclass(frozen=True)
class AnatomicalSupport:
    """Visible body-part groups required before posture geometry is trusted."""

    accepted: bool
    visible_body_keypoints: int
    visible_shoulders: int
    visible_hips: int
    visible_lower_body: int

    def to_dict(self) -> dict[str, bool | int]:
        return asdict(self)


@dataclass(frozen=True)
class PersonGateDecision:
    """Result of anatomical and independent person-detector checks."""

    accepted: bool
    anatomical_support: bool
    strict_anatomical_support: bool
    boundary_clipped_support: bool
    box_touches_bottom: bool
    verifier_enabled: bool
    verifier_matched: bool | None
    full_frame_verifier_matched: bool | None
    rotated_crop_verifier_used: bool
    rotated_crop_verifier_matched: bool | None
    rotated_crop_verifier_confidence: float | None
    visible_body_keypoints: int
    visible_shoulders: int
    visible_hips: int
    visible_lower_body: int
    verifier_confidence: float | None
    verifier_iou: float | None
    verifier_pose_coverage: float | None
    rejection_reasons: tuple[str, ...]

    def to_dict(
        self,
    ) -> dict[str, bool | int | float | str | None | list[str]]:
        payload = asdict(self)
        payload["rejection_reasons"] = list(self.rejection_reasons)
        return payload


def analyze_anatomical_support(
    keypoints: np.ndarray,
    *,
    keypoint_confidence: float = 0.25,
    min_body_keypoints: int = DEFAULT_MIN_BODY_KEYPOINTS,
    min_shoulders: int = DEFAULT_MIN_SHOULDERS,
    min_hips: int = DEFAULT_MIN_HIPS,
    min_lower_body: int = DEFAULT_MIN_LOWER_BODY,
) -> AnatomicalSupport:
    """Require body anchors instead of trusting box shape or face points alone."""

    points = np.asarray(keypoints, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 17 or points.shape[1] not in (2, 3):
        raise ValueError("keypoints must have shape (17, 2) or (17, 3)")

    xy = points[:17, :2]
    confidence = (
        points[:17, 2]
        if points.shape[1] == 3
        else np.ones(17, dtype=np.float64)
    )
    visible = (
        np.isfinite(xy).all(axis=1)
        & np.isfinite(confidence)
        & (confidence >= keypoint_confidence)
    )
    visible_body = int(visible[LEFT_SHOULDER : RIGHT_ANKLE + 1].sum())
    visible_shoulders = int(visible[[LEFT_SHOULDER, RIGHT_SHOULDER]].sum())
    visible_hips = int(visible[[LEFT_HIP, RIGHT_HIP]].sum())
    visible_lower = int(
        visible[
            [
                LEFT_KNEE,
                RIGHT_KNEE,
                LEFT_ANKLE,
                RIGHT_ANKLE,
            ]
        ].sum()
    )
    accepted = bool(
        visible_body >= min_body_keypoints
        and visible_shoulders >= min_shoulders
        and visible_hips >= min_hips
        and visible_lower >= min_lower_body
    )
    return AnatomicalSupport(
        accepted=accepted,
        visible_body_keypoints=visible_body,
        visible_shoulders=visible_shoulders,
        visible_hips=visible_hips,
        visible_lower_body=visible_lower,
    )


def _box_overlap(
    pose_box_xyxy: np.ndarray,
    verifier_box_xyxy: np.ndarray,
) -> tuple[float, float]:
    pose_box = np.asarray(pose_box_xyxy, dtype=np.float64).reshape(-1)
    verifier_box = np.asarray(verifier_box_xyxy, dtype=np.float64).reshape(-1)
    if pose_box.size != 4 or verifier_box.size != 4:
        raise ValueError("boxes must contain four values")

    intersection_size = np.maximum(
        np.minimum(pose_box[2:], verifier_box[2:])
        - np.maximum(pose_box[:2], verifier_box[:2]),
        0.0,
    )
    intersection = float(intersection_size[0] * intersection_size[1])
    pose_area = float(np.prod(np.maximum(pose_box[2:] - pose_box[:2], 0.0)))
    verifier_area = float(
        np.prod(np.maximum(verifier_box[2:] - verifier_box[:2], 0.0))
    )
    union = pose_area + verifier_area - intersection
    return (
        intersection / max(union, 1e-6),
        intersection / max(pose_area, 1e-6),
    )


def evaluate_person_gate(
    pose_box_xyxy: np.ndarray,
    keypoints: np.ndarray,
    *,
    verifier_boxes_xyxy: np.ndarray | None = None,
    verifier_confidences: np.ndarray | None = None,
    verifier_enabled: bool = True,
    keypoint_confidence: float = 0.25,
    verifier_min_confidence: float = 0.05,
    verifier_min_iou: float = 0.25,
    verifier_min_pose_coverage: float = 0.50,
    min_body_keypoints: int = DEFAULT_MIN_BODY_KEYPOINTS,
    min_shoulders: int = DEFAULT_MIN_SHOULDERS,
    min_hips: int = DEFAULT_MIN_HIPS,
    min_lower_body: int = DEFAULT_MIN_LOWER_BODY,
    image_height: int | None = None,
    boundary_margin_ratio: float = DEFAULT_BOUNDARY_MARGIN_RATIO,
    boundary_min_body_keypoints: int = (
        DEFAULT_BOUNDARY_MIN_BODY_KEYPOINTS
    ),
    boundary_min_shoulders: int = DEFAULT_BOUNDARY_MIN_SHOULDERS,
    boundary_min_hips: int = DEFAULT_BOUNDARY_MIN_HIPS,
    boundary_max_lower_body: int = DEFAULT_BOUNDARY_MAX_LOWER_BODY,
    boundary_min_verifier_confidence: float = (
        DEFAULT_BOUNDARY_MIN_VERIFIER_CONFIDENCE
    ),
    rotated_crop_verifier_confidence: float | None = None,
    rotated_crop_min_confidence: float = (
        DEFAULT_ROTATED_CROP_MIN_CONFIDENCE
    ),
) -> PersonGateDecision:
    """Accept only anatomically supported poses matched by a person detector."""

    anatomical = analyze_anatomical_support(
        keypoints,
        keypoint_confidence=keypoint_confidence,
        min_body_keypoints=min_body_keypoints,
        min_shoulders=min_shoulders,
        min_hips=min_hips,
        min_lower_body=min_lower_body,
    )
    matched: bool | None = None
    full_frame_matched: bool | None = None
    best_confidence: float | None = None
    best_iou: float | None = None
    best_pose_coverage: float | None = None

    if verifier_enabled:
        full_frame_matched = False
        boxes = np.asarray(
            verifier_boxes_xyxy
            if verifier_boxes_xyxy is not None
            else np.empty((0, 4)),
            dtype=np.float64,
        ).reshape(-1, 4)
        confidences = np.asarray(
            verifier_confidences
            if verifier_confidences is not None
            else np.empty((0,)),
            dtype=np.float64,
        ).reshape(-1)
        count = min(len(boxes), len(confidences))
        best_rank = (-1.0, -1.0)
        for box, confidence in zip(boxes[:count], confidences[:count]):
            iou, pose_coverage = _box_overlap(pose_box_xyxy, box)
            rank = (max(iou, pose_coverage), float(confidence))
            if rank > best_rank:
                best_rank = rank
                best_confidence = float(confidence)
                best_iou = iou
                best_pose_coverage = pose_coverage
            if (
                float(confidence) >= verifier_min_confidence
                and (
                    iou >= verifier_min_iou
                    or pose_coverage >= verifier_min_pose_coverage
                )
            ):
                full_frame_matched = True

    rotated_crop_used = bool(
        verifier_enabled and rotated_crop_verifier_confidence is not None
    )
    rotated_crop_matched: bool | None = (
        bool(
            rotated_crop_verifier_confidence
            >= rotated_crop_min_confidence
        )
        if rotated_crop_used
        else None
    )
    if verifier_enabled:
        matched = bool(full_frame_matched or rotated_crop_matched)

    pose_box = np.asarray(pose_box_xyxy, dtype=np.float64).reshape(-1)
    if pose_box.size != 4:
        raise ValueError("pose_box_xyxy must contain four values")
    box_touches_bottom = bool(
        image_height is not None
        and image_height > 0
        and pose_box[3]
        >= float(image_height) * (1.0 - boundary_margin_ratio)
    )
    boundary_clipped_support = bool(
        not anatomical.accepted
        and box_touches_bottom
        and anatomical.visible_body_keypoints
        >= boundary_min_body_keypoints
        and anatomical.visible_shoulders >= boundary_min_shoulders
        and anatomical.visible_hips >= boundary_min_hips
        and anatomical.visible_lower_body <= boundary_max_lower_body
        and verifier_enabled
        and full_frame_matched
        and best_confidence is not None
        and best_confidence >= boundary_min_verifier_confidence
    )
    anatomical_support = bool(
        anatomical.accepted or boundary_clipped_support
    )
    reasons: list[str] = []
    if not anatomical_support:
        reasons.append("missing_anatomical_support")
    if verifier_enabled and not matched:
        reasons.append("person_verifier_no_match")

    accepted = bool(
        anatomical_support and (matched if verifier_enabled else True)
    )
    return PersonGateDecision(
        accepted=accepted,
        anatomical_support=anatomical_support,
        strict_anatomical_support=anatomical.accepted,
        boundary_clipped_support=boundary_clipped_support,
        box_touches_bottom=box_touches_bottom,
        verifier_enabled=verifier_enabled,
        verifier_matched=matched,
        full_frame_verifier_matched=full_frame_matched,
        rotated_crop_verifier_used=rotated_crop_used,
        rotated_crop_verifier_matched=rotated_crop_matched,
        rotated_crop_verifier_confidence=(
            round(float(rotated_crop_verifier_confidence), 6)
            if rotated_crop_verifier_confidence is not None
            else None
        ),
        visible_body_keypoints=anatomical.visible_body_keypoints,
        visible_shoulders=anatomical.visible_shoulders,
        visible_hips=anatomical.visible_hips,
        visible_lower_body=anatomical.visible_lower_body,
        verifier_confidence=(
            round(best_confidence, 6) if best_confidence is not None else None
        ),
        verifier_iou=round(best_iou, 6) if best_iou is not None else None,
        verifier_pose_coverage=(
            round(best_pose_coverage, 6)
            if best_pose_coverage is not None
            else None
        ),
        rejection_reasons=tuple(reasons),
    )
