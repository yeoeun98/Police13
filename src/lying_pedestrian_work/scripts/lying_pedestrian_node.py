#!/usr/bin/env python3
"""ROS Noetic image-topic adapter for the lying-pedestrian detector."""

from __future__ import annotations

import datetime
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge, CvBridgeError
from custom_msgs.msg import PreventivePatrol112Data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool, Float32, String
from ultralytics import YOLO

import lying_pedestrian
from lying_pedestrian.cli import (
    _draw_temporal_status,
    _git_commit,
    _git_dirty,
    _infer_frame,
    _runtime_info,
    _sha256,
)
from lying_pedestrian.temporal import TemporalPersistence
from lying_pedestrian.visualization import (
    draw_confirmed_fallen_pedestrians,
)


class LyingPedestrianNode:
    """Run pose geometry and independent person verification on ROS images."""

    def __init__(self) -> None:
        self.input_topic = str(
            rospy.get_param("~input_topic", "/image_jpeg/compressed")
        )
        self.input_transport = str(
            rospy.get_param("~input_transport", "compressed")
        ).lower()
        if self.input_transport not in ("compressed", "raw"):
            raise ValueError("~input_transport must be 'compressed' or 'raw'")

        self.model_path = Path(
            str(
                rospy.get_param(
                    "~model_path",
                    "/opt/PoliceLyingPed/models/yolo11n-pose.pt",
                )
            )
        ).expanduser()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"model does not exist: {self.model_path}")
        self.person_verifier_model_path = Path(
            str(
                rospy.get_param(
                    "~person_verifier_model_path",
                    "/opt/PoliceLyingPed/models/yolo11n.pt",
                )
            )
        ).expanduser()
        if not self.person_verifier_model_path.is_file():
            raise FileNotFoundError(
                "person verifier model does not exist: "
                f"{self.person_verifier_model_path}"
            )

        self.device = str(rospy.get_param("~device", "cpu"))
        self.image_size = int(rospy.get_param("~image_size", 960))
        self.detection_confidence = float(
            rospy.get_param("~detection_confidence", 0.15)
        )
        self.keypoint_confidence = float(
            rospy.get_param("~keypoint_confidence", 0.25)
        )
        self.fallen_threshold = float(rospy.get_param("~fallen_threshold", 0.62))
        self.person_verifier_confidence = float(
            rospy.get_param("~person_verifier_confidence", 0.05)
        )
        self.person_verifier_min_iou = float(
            rospy.get_param("~person_verifier_min_iou", 0.25)
        )
        self.person_verifier_min_pose_coverage = float(
            rospy.get_param("~person_verifier_min_pose_coverage", 0.50)
        )
        self.person_gate_min_body_keypoints = int(
            rospy.get_param("~person_gate_min_body_keypoints", 6)
        )
        self.person_gate_min_shoulders = int(
            rospy.get_param("~person_gate_min_shoulders", 1)
        )
        self.person_gate_min_hips = int(
            rospy.get_param("~person_gate_min_hips", 1)
        )
        self.person_gate_min_lower_body = int(
            rospy.get_param("~person_gate_min_lower_body", 2)
        )
        self.person_gate_boundary_margin_ratio = float(
            rospy.get_param("~person_gate_boundary_margin_ratio", 0.02)
        )
        self.person_gate_boundary_min_verifier_confidence = float(
            rospy.get_param(
                "~person_gate_boundary_min_verifier_confidence",
                0.50,
            )
        )
        self.rotated_crop_verifier_max_dimension = int(
            rospy.get_param("~rotated_crop_verifier_max_dimension", 640)
        )
        self.rotated_crop_verifier_min_confidence = float(
            rospy.get_param("~rotated_crop_verifier_min_confidence", 0.10)
        )
        self.geometry_mode = str(rospy.get_param("~geometry_mode", "view-aware"))
        self.view_profile = str(rospy.get_param("~view_profile", "oblique"))
        self.temporal_window = int(rospy.get_param("~temporal_window", 5))
        self.temporal_min_hits = int(rospy.get_param("~temporal_min_hits", 2))
        self.process_every_n = int(rospy.get_param("~process_every_n", 1))
        self.publish_annotated = bool(
            rospy.get_param("~publish_annotated", True)
        )
        self.publish_event_image = bool(
            rospy.get_param("~publish_event_image", True)
        )
        self.event_image_label = str(
            rospy.get_param("~event_image_label", "FALLEN PEDESTRIAN")
        )
        self.compact_annotations = bool(
            rospy.get_param("~compact_annotations", True)
        )
        self.jpeg_quality = int(rospy.get_param("~jpeg_quality", 90))
        self.preventive_patrol_topic = str(
            rospy.get_param(
                "~preventive_patrol_topic",
                "/preventive_patrol/fallen_pedestrian",
            )
        )
        self.mission_id = str(rospy.get_param("~mission_id", ""))
        self.mission_assignment_id = str(
            rospy.get_param("~mission_assignment_id", "")
        )
        self.vehicle_id = str(rospy.get_param("~vehicle_id", ""))

        if self.process_every_n < 1:
            raise ValueError("~process_every_n must be at least 1")
        if self.geometry_mode not in ("baseline", "view-aware"):
            raise ValueError("~geometry_mode must be 'baseline' or 'view-aware'")
        if self.view_profile not in ("oblique", "overhead"):
            raise ValueError("~view_profile must be 'oblique' or 'overhead'")

        self.bridge = CvBridge()
        self.temporal = TemporalPersistence(
            window=self.temporal_window,
            min_hits=self.temporal_min_hits,
        )
        self.callback_lock = threading.Lock()
        self.received_frames = 0
        self.processed_frames = 0
        self.dropped_busy_frames = 0
        self.preventive_patrol_msg_count = 0

        rospy.loginfo(
            "loading pose model: %s on device=%s",
            self.model_path,
            self.device,
        )
        self.model = YOLO(str(self.model_path))
        rospy.loginfo(
            "loading person verifier: %s on device=%s",
            self.person_verifier_model_path,
            self.device,
        )
        self.person_model = YOLO(str(self.person_verifier_model_path))

        self.event_publisher = rospy.Publisher("~event", Bool, queue_size=1)
        self.posture_candidate_publisher = rospy.Publisher(
            "~posture_candidate", Bool, queue_size=1
        )
        self.raw_candidate_publisher = rospy.Publisher(
            "~raw_candidate", Bool, queue_size=1
        )
        self.score_publisher = rospy.Publisher("~score", Float32, queue_size=1)
        self.processing_publisher = rospy.Publisher(
            "~processing_ms", Float32, queue_size=1
        )
        self.detections_publisher = rospy.Publisher(
            "~detections", String, queue_size=1
        )
        self.annotated_publisher = rospy.Publisher(
            "~annotated/compressed", CompressedImage, queue_size=1
        )
        self.event_image_publisher = rospy.Publisher(
            "~event_image/compressed", CompressedImage, queue_size=1
        )
        self.runtime_publisher = rospy.Publisher(
            "~runtime", String, queue_size=1, latch=True
        )
        self.preventive_patrol_publisher = rospy.Publisher(
            self.preventive_patrol_topic,
            PreventivePatrol112Data,
            queue_size=10,
        )

        project_root = Path(lying_pedestrian.__file__).resolve().parents[2]
        source_commit_path = project_root / "SOURCE_COMMIT"
        packaged_source_commit = (
            source_commit_path.read_text().strip()
            if source_commit_path.is_file()
            else ""
        )
        project_git_commit = packaged_source_commit or _git_commit(project_root)
        project_git_dirty = (
            None
            if packaged_source_commit
            else _git_dirty(project_root)
        )
        runtime = _runtime_info(self.device)
        runtime.update(
            {
                "node": rospy.get_name(),
                "ros_distro": os.environ.get("ROS_DISTRO"),
                "project_root": str(project_root),
                "project_git_commit": project_git_commit,
                "project_git_dirty": project_git_dirty,
                "model_path": str(self.model_path.resolve()),
                "model_sha256": _sha256(self.model_path),
                "person_verifier_model_path": str(
                    self.person_verifier_model_path.resolve()
                ),
                "person_verifier_model_sha256": _sha256(
                    self.person_verifier_model_path
                ),
                "input_topic": self.input_topic,
                "input_transport": self.input_transport,
                "output_topics": {
                    "annotated": f"{rospy.get_name()}/annotated/compressed",
                    "event_image": f"{rospy.get_name()}/event_image/compressed",
                    "preventive_patrol": self.preventive_patrol_topic,
                },
                "parameters": {
                    "device": self.device,
                    "image_size": self.image_size,
                    "detection_confidence": self.detection_confidence,
                    "keypoint_confidence": self.keypoint_confidence,
                    "fallen_threshold": self.fallen_threshold,
                    "person_verifier_confidence": (
                        self.person_verifier_confidence
                    ),
                    "person_verifier_min_iou": self.person_verifier_min_iou,
                    "person_verifier_min_pose_coverage": (
                        self.person_verifier_min_pose_coverage
                    ),
                    "person_gate_min_body_keypoints": (
                        self.person_gate_min_body_keypoints
                    ),
                    "person_gate_min_shoulders": (
                        self.person_gate_min_shoulders
                    ),
                    "person_gate_min_hips": self.person_gate_min_hips,
                    "person_gate_min_lower_body": (
                        self.person_gate_min_lower_body
                    ),
                    "person_gate_boundary_margin_ratio": (
                        self.person_gate_boundary_margin_ratio
                    ),
                    "person_gate_boundary_min_verifier_confidence": (
                        self.person_gate_boundary_min_verifier_confidence
                    ),
                    "rotated_crop_verifier_max_dimension": (
                        self.rotated_crop_verifier_max_dimension
                    ),
                    "rotated_crop_verifier_min_confidence": (
                        self.rotated_crop_verifier_min_confidence
                    ),
                    "geometry_mode": self.geometry_mode,
                    "view_profile": self.view_profile,
                    "temporal_window": self.temporal_window,
                    "temporal_min_hits": self.temporal_min_hits,
                    "process_every_n": self.process_every_n,
                    "publish_annotated": self.publish_annotated,
                    "publish_event_image": self.publish_event_image,
                    "event_image_label": self.event_image_label,
                    "compact_annotations": self.compact_annotations,
                    "mission_id": self.mission_id,
                    "mission_assignment_id": self.mission_assignment_id,
                    "vehicle_id": self.vehicle_id,
                },
            }
        )
        self.runtime_publisher.publish(
            String(data=json.dumps(runtime, ensure_ascii=False, sort_keys=True))
        )
        rospy.loginfo("runtime: %s", json.dumps(runtime, sort_keys=True))

        message_type = (
            CompressedImage if self.input_transport == "compressed" else Image
        )
        self.subscriber = rospy.Subscriber(
            self.input_topic,
            message_type,
            self._image_callback,
            queue_size=1,
            buff_size=64 * 1024 * 1024,
            tcp_nodelay=True,
        )
        rospy.loginfo(
            "subscribed to %s (%s); outputs are under %s",
            self.input_topic,
            message_type._type,
            rospy.get_name(),
        )

    def _decode(self, message: object) -> np.ndarray:
        if self.input_transport == "compressed":
            encoded = np.frombuffer(message.data, dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("cv2.imdecode returned no image")
            return frame
        try:
            return self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        except CvBridgeError as exc:
            raise ValueError(f"cv_bridge failed: {exc}") from exc

    def _encode_compressed(
        self,
        header: object,
        frame: np.ndarray,
    ) -> CompressedImage:
        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not success:
            raise RuntimeError("failed to encode annotated image")
        output = CompressedImage()
        output.header = header
        output.format = "jpeg"
        output.data = encoded.tobytes()
        return output

    @staticmethod
    def _message_stamp(header: object) -> object:
        stamp = getattr(header, "stamp", None)
        if stamp is None or stamp.is_zero():
            return rospy.Time.now()
        return stamp

    @staticmethod
    def _fill_standard_datetime(target: object, stamp: object) -> None:
        utc = datetime.datetime.fromtimestamp(
            stamp.to_sec(),
            tz=datetime.timezone.utc,
        )
        target.dyear = utc.year
        target.dmonth = utc.month
        target.dday = utc.day
        target.dhour = utc.hour
        target.dminute = utc.minute
        target.dsecond = utc.second * 1000 + utc.microsecond // 1000
        target.doffset = 0

    @staticmethod
    def _primary_fallen_detection(
        detections: List[Dict],
    ) -> Optional[Dict]:
        candidates = [
            detection
            for detection in detections
            if bool(detection.get("fallen_candidate", False))
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda detection: float(
                detection.get("metrics", {}).get("score", 0.0)
            ),
        )

    @staticmethod
    def _event_box(
        detection: Dict,
        frame: np.ndarray,
    ) -> Tuple[int, int, int, int]:
        values = detection.get("box_xyxy", ())
        if len(values) != 4:
            return (-1, -1, -1, -1)
        frame_height, frame_width = frame.shape[:2]
        x1 = int(np.clip(np.floor(float(values[0])), 0, frame_width))
        y1 = int(np.clip(np.floor(float(values[1])), 0, frame_height))
        x2 = int(np.clip(np.ceil(float(values[2])), x1, frame_width))
        y2 = int(np.clip(np.ceil(float(values[3])), y1, frame_height))
        return (x1, y1, x2 - x1, y2 - y1)

    def _preventive_patrol_message(
        self,
        *,
        header: object,
        detection: Dict,
        frame: np.ndarray,
        event_image: CompressedImage,
    ) -> PreventivePatrol112Data:
        """Build section 2.2/6.4 data without inventing unavailable values."""
        stamp = self._message_stamp(header)
        message = PreventivePatrol112Data()
        message.msgCnt = int(self.preventive_patrol_msg_count)
        self._fill_standard_datetime(message.timeStamp, stamp)

        message.missionInfo.missionId = self.mission_id[:36]
        message.missionInfo.missionAsignmentId = (
            self.mission_assignment_id[:36]
        )
        message.missionInfo.vehicleId = self.vehicle_id[:255]
        message.missionInfo.serviceType = (
            message.SERVICE_PREVENTIVE_PATROL
        )
        message.missionInfo.missionType = (
            message.MISSION_112_PREVENTIVE_PATROL
        )

        self._fill_standard_datetime(message.eventInfo.eventTime, stamp)
        message.eventInfo.eventType = message.eventInfo.FALLEN_PEDESTRIAN
        message.eventInfo.lat = message.eventInfo.LATITUDE_UNAVAILABLE
        message.eventInfo.lon = message.eventInfo.LONGITUDE_UNAVAILABLE
        message.eventInfo.elev = message.eventInfo.ELEVATION_UNAVAILABLE
        message.eventInfo.hasElev = False

        pos_x, pos_y, width, height = self._event_box(detection, frame)
        message.eventInfo.eventPos.posX = pos_x
        message.eventInfo.eventPos.posY = pos_y
        message.eventInfo.eventPos.width = width
        message.eventInfo.eventPos.height = height

        image_data = bytes(event_image.data)
        message.eventInfo.file.id = str(uuid.uuid4())
        message.eventInfo.file.formatType = 11
        message.eventInfo.file.name = "fallen_pedestrian_{}.jpg".format(
            int(stamp.to_nsec())
        )
        message.eventInfo.file.fileSize = list(
            len(image_data).to_bytes(8, byteorder="big", signed=False)
        )
        message.eventInfo.file.fileData = image_data

        message.eventInfo.lane = 0
        message.eventInfo.hasLane = False
        message.eventInfo.vehNumber = ""
        message.eventInfo.hasVehNumber = False
        return message

    def _image_callback(self, message: object) -> None:
        self.received_frames += 1
        if (self.received_frames - 1) % self.process_every_n:
            return
        if not self.callback_lock.acquire(False):
            self.dropped_busy_frames += 1
            return

        started = time.perf_counter()
        try:
            frame = self._decode(message)
            annotated, detections = _infer_frame(
                self.model,
                frame,
                person_model=self.person_model,
                device=self.device,
                detection_confidence=self.detection_confidence,
                keypoint_confidence=self.keypoint_confidence,
                fallen_threshold=self.fallen_threshold,
                image_size=self.image_size,
                geometry_mode=self.geometry_mode,
                view_profile=self.view_profile,
                person_verifier_confidence=(
                    self.person_verifier_confidence
                ),
                person_verifier_min_iou=self.person_verifier_min_iou,
                person_verifier_min_pose_coverage=(
                    self.person_verifier_min_pose_coverage
                ),
                person_gate_min_body_keypoints=(
                    self.person_gate_min_body_keypoints
                ),
                person_gate_min_shoulders=self.person_gate_min_shoulders,
                person_gate_min_hips=self.person_gate_min_hips,
                person_gate_min_lower_body=(
                    self.person_gate_min_lower_body
                ),
                person_gate_boundary_margin_ratio=(
                    self.person_gate_boundary_margin_ratio
                ),
                person_gate_boundary_min_verifier_confidence=(
                    self.person_gate_boundary_min_verifier_confidence
                ),
                rotated_crop_verifier_max_dimension=(
                    self.rotated_crop_verifier_max_dimension
                ),
                rotated_crop_verifier_min_confidence=(
                    self.rotated_crop_verifier_min_confidence
                ),
                compact_annotations=self.compact_annotations,
            )
            posture_candidate = any(
                bool(detection["posture_candidate"])
                for detection in detections
            )
            raw_candidate = any(
                bool(detection["fallen_candidate"])
                for detection in detections
            )
            rejected_posture_candidates = sum(
                int(
                    detection["posture_candidate"]
                    and not detection["fallen_candidate"]
                )
                for detection in detections
            )
            temporal = self.temporal.update(raw_candidate)
            _draw_temporal_status(
                annotated,
                temporal,
                min_hits=self.temporal_min_hits,
            )
            fallen_pedestrian_count = 0
            if temporal.confirmed and raw_candidate:
                fallen_pedestrian_count = (
                    draw_confirmed_fallen_pedestrians(
                        annotated,
                        detections,
                        label=self.event_image_label,
                    )
                )
            event_image_published = bool(
                self.publish_event_image
                and temporal.confirmed
                and fallen_pedestrian_count > 0
            )
            primary_fallen_detection = self._primary_fallen_detection(
                detections
            )
            preventive_patrol_pending = bool(
                temporal.event_started
                and primary_fallen_detection is not None
            )
            processing_ms = (time.perf_counter() - started) * 1000.0
            max_score = max(
                (
                    float(detection["metrics"]["score"])
                    for detection in detections
                ),
                default=0.0,
            )
            self.processed_frames += 1

            annotated_message = None
            if (
                self.publish_annotated
                or event_image_published
                or preventive_patrol_pending
            ):
                annotated_message = self._encode_compressed(
                    message.header,
                    annotated,
                )

            preventive_patrol_published = False
            if preventive_patrol_pending and annotated_message is not None:
                standard_message = self._preventive_patrol_message(
                    header=message.header,
                    detection=primary_fallen_detection,
                    frame=frame,
                    event_image=annotated_message,
                )
                self.preventive_patrol_publisher.publish(standard_message)
                self.preventive_patrol_msg_count = (
                    self.preventive_patrol_msg_count + 1
                ) % 1000000001
                preventive_patrol_published = True

            payload = {
                "header": {
                    "seq": int(message.header.seq),
                    "stamp": float(message.header.stamp.to_sec()),
                    "frame_id": str(message.header.frame_id),
                },
                "received_frames": self.received_frames,
                "processed_frames": self.processed_frames,
                "dropped_busy_frames": self.dropped_busy_frames,
                "processing_ms": round(processing_ms, 3),
                "posture_candidate": posture_candidate,
                "person_gate_rejected_candidates": (
                    rejected_posture_candidates
                ),
                "raw_candidate": temporal.raw_candidate,
                "confirmed_event": temporal.confirmed,
                "fallen_pedestrian_count": fallen_pedestrian_count,
                "event_image_published": event_image_published,
                "preventive_patrol_published": (
                    preventive_patrol_published
                ),
                "event_started": temporal.event_started,
                "hits_in_window": temporal.hits_in_window,
                "observations_in_window": temporal.observations_in_window,
                "max_score": round(max_score, 6),
                "detections": detections,
            }

            self.posture_candidate_publisher.publish(
                Bool(data=posture_candidate)
            )
            self.raw_candidate_publisher.publish(Bool(data=temporal.raw_candidate))
            self.event_publisher.publish(Bool(data=temporal.confirmed))
            self.score_publisher.publish(Float32(data=max_score))
            self.processing_publisher.publish(Float32(data=processing_ms))
            self.detections_publisher.publish(
                String(data=json.dumps(payload, ensure_ascii=False))
            )
            if annotated_message is not None:
                if self.publish_annotated:
                    self.annotated_publisher.publish(annotated_message)
                if event_image_published:
                    self.event_image_publisher.publish(annotated_message)

            if temporal.event_started:
                rospy.logwarn(
                    "lying event started: score=%.3f hits=%d/%d",
                    max_score,
                    temporal.hits_in_window,
                    temporal.observations_in_window,
                )
                if preventive_patrol_published:
                    rospy.logwarn(
                        "published fallenPedestrian(20): topic=%s msgCnt=%d",
                        self.preventive_patrol_topic,
                        standard_message.msgCnt,
                    )
            elif self.processed_frames == 1:
                rospy.loginfo(
                    "first frame processed: detections=%d time=%.1f ms",
                    len(detections),
                    processing_ms,
                )
        except Exception as exc:
            rospy.logerr_throttle(5.0, "image callback failed: %s", exc)
        finally:
            self.callback_lock.release()


def main() -> None:
    rospy.init_node("lying_pedestrian")
    LyingPedestrianNode()
    rospy.spin()


if __name__ == "__main__":
    main()
