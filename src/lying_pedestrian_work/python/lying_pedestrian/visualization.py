"""Drawing helpers shared by offline and ROS lying-pedestrian outputs."""

from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np


FALLEN_COLOR = (0, 0, 255)
OUTLINE_COLOR = (0, 0, 0)


def draw_confirmed_fallen_pedestrians(
    frame: np.ndarray,
    detections: Sequence[dict[str, Any]],
    *,
    label: str = "FALLEN PEDESTRIAN",
) -> int:
    """Draw red evidence boxes for verified candidates in a confirmed event."""

    height, width = frame.shape[:2]
    confirmed = [
        detection
        for detection in detections
        if bool(detection.get("fallen_candidate", False))
    ]
    for detection in confirmed:
        values = detection.get("box_xyxy", ())
        if len(values) != 4:
            continue
        x1, y1, x2, y2 = [int(round(float(value))) for value in values]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(x1 + 1, min(width - 1, x2))
        y2 = max(y1 + 1, min(height - 1, y2))
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            OUTLINE_COLOR,
            6,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            FALLEN_COLOR,
            3,
            cv2.LINE_AA,
        )

        score = float(detection.get("metrics", {}).get("score", 0.0))
        text = f"{label} {score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.55, min(0.9, width / 1600.0))
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            font,
            scale,
            thickness,
        )
        text_x = max(2, min(width - text_width - 10, x1))
        text_y = y1 - 10
        if text_y - text_height - baseline < 0:
            text_y = min(height - baseline - 4, y1 + text_height + 14)
        background_top = max(0, text_y - text_height - baseline - 6)
        background_bottom = min(height - 1, text_y + baseline + 5)
        background_right = min(width - 1, text_x + text_width + 10)
        cv2.rectangle(
            frame,
            (text_x, background_top),
            (background_right, background_bottom),
            OUTLINE_COLOR,
            -1,
        )
        cv2.putText(
            frame,
            text,
            (text_x + 5, text_y),
            font,
            scale,
            (255, 255, 255),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            text,
            (text_x + 5, text_y),
            font,
            scale,
            FALLEN_COLOR,
            thickness,
            cv2.LINE_AA,
        )

    if confirmed:
        banner_height = max(44, min(64, height // 10))
        cv2.rectangle(
            frame,
            (0, height - banner_height),
            (width, height),
            (0, 0, 180),
            -1,
        )
        cv2.putText(
            frame,
            f"FALLEN PEDESTRIAN DETECTED: {len(confirmed)}",
            (12, height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.65, min(0.9, width / 1500.0)),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return len(confirmed)
