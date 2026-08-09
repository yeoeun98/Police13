#!/usr/bin/env python3
import math
import os
import struct
import sys
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from tf2_msgs.msg import TFMessage


Point2D = Tuple[float, float]


@dataclass
class TrafficLight:
    light_id: str
    point_local: np.ndarray
    point_global: np.ndarray
    attrs: Dict[str, object]


@dataclass
class MapLine:
    line_id: str
    points: List[Point2D]
    attrs: Dict[str, object]


class SimpleShapefile:
    SHAPE_POINT = 1
    SHAPE_POINT_Z = 11
    SHAPE_POLYLINE = 3
    SHAPE_POLYLINE_Z = 13
    SHAPE_POLYGON_Z = 15

    def __init__(self, shp_path: str):
        self.shp_path = shp_path
        base, _ = os.path.splitext(shp_path)
        self.dbf_path = base + ".dbf"

    def read(self):
        return list(zip(self._read_dbf(self.dbf_path), self._read_shp(self.shp_path)))

    @staticmethod
    def _read_dbf(dbf_path: str) -> List[Dict[str, object]]:
        with open(dbf_path, "rb") as f:
            data = f.read()

        record_count = struct.unpack("<I", data[4:8])[0]
        header_length = struct.unpack("<H", data[8:10])[0]
        record_length = struct.unpack("<H", data[10:12])[0]
        fields = []
        offset = 32
        field_pos = 1
        while offset < header_length and data[offset] != 0x0D:
            raw = data[offset : offset + 32]
            name = raw[:11].split(b"\x00", 1)[0].decode("cp949", "ignore")
            field_type = chr(raw[11])
            size = raw[16]
            fields.append((name, field_type, size, field_pos))
            field_pos += size
            offset += 32

        rows = []
        for index in range(record_count):
            record = data[header_length + index * record_length : header_length + (index + 1) * record_length]
            if not record or record[0:1] == b"*":
                continue
            row = {}
            for name, field_type, size, pos in fields:
                text = record[pos : pos + size].decode("cp949", "ignore").strip()
                if field_type in ("N", "F"):
                    try:
                        row[name] = float(text) if "." in text else int(text)
                    except ValueError:
                        row[name] = text
                else:
                    row[name] = text
            rows.append(row)
        return rows

    @staticmethod
    def _read_shp(shp_path: str):
        with open(shp_path, "rb") as f:
            data = f.read()

        records = []
        offset = 100
        while offset < len(data):
            if offset + 8 > len(data):
                break
            _, content_words = struct.unpack(">2i", data[offset : offset + 8])
            offset += 8
            content = data[offset : offset + content_words * 2]
            offset += content_words * 2
            if len(content) < 4:
                records.append([])
                continue
            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type in (SimpleShapefile.SHAPE_POINT, SimpleShapefile.SHAPE_POINT_Z):
                records.append(SimpleShapefile._parse_point(content, has_z=shape_type == SimpleShapefile.SHAPE_POINT_Z))
            elif shape_type in (
                SimpleShapefile.SHAPE_POLYLINE,
                SimpleShapefile.SHAPE_POLYLINE_Z,
                SimpleShapefile.SHAPE_POLYGON_Z,
            ):
                records.append(SimpleShapefile._parse_parts(content, has_z=shape_type != SimpleShapefile.SHAPE_POLYLINE))
            else:
                records.append([])
        return records

    @staticmethod
    def _parse_point(content: bytes, has_z: bool):
        if len(content) < 20:
            return None
        x, y = struct.unpack("<2d", content[4:20])
        z = struct.unpack("<d", content[20:28])[0] if has_z and len(content) >= 28 else 0.0
        return np.array([x, y, z], dtype=float)

    @staticmethod
    def _parse_parts(content: bytes, has_z: bool):
        del has_z
        if len(content) < 44:
            return []
        num_parts, num_points = struct.unpack("<2i", content[36:44])
        parts = list(struct.unpack("<" + "i" * num_parts, content[44 : 44 + 4 * num_parts]))
        xy_start = 44 + 4 * num_parts
        points_xy = [
            struct.unpack("<2d", content[xy_start + i * 16 : xy_start + (i + 1) * 16])
            for i in range(num_points)
        ]
        ranges = parts + [num_points]
        return [
            [(points_xy[i][0], points_xy[i][1]) for i in range(ranges[j], ranges[j + 1])]
            for j in range(num_parts)
        ]


class TrafficLightClassifier:
    CLASSES = ["red", "yellow", "green", "greenleft", "redleft"]

    def __init__(self, config: Dict):
        self.enabled = bool(config.get("enable_classifier", True))
        self.status = "disabled"
        self.model = None
        self.transform = None
        if self.enabled:
            self._load(config)

    def _load(self, config: Dict):
        model_dir = config.get("model_dir", "/home/yeoh/Police13/src/TrafficLight/trafficlight")
        ckpt_path = config.get("checkpoint", os.path.join(model_dir, "epoch=5-step=113.ckpt"))
        if not os.path.isfile(ckpt_path):
            self.status = "checkpoint not found: {}".format(ckpt_path)
            rospy.logwarn("Traffic light classifier unavailable: %s", self.status)
            return
        try:
            sys.path.insert(0, model_dir)
            os.environ.setdefault("MPLBACKEND", "Agg")
            try:
                import torch
                from PIL import Image
                from torchvision import transforms
                import torchvision.models as tv_models
                import matplotlib

                matplotlib.use("Agg", force=True)
            except ImportError as exc:
                self.status = "missing python dependency: {}".format(exc)
                rospy.logwarn("Traffic light classifier unavailable: %s", self.status)
                return

            original_mobilenet_v2 = tv_models.mobilenet_v2

            def mobilenet_v2_no_download(*args, **kwargs):
                kwargs.pop("pretrained", None)
                kwargs.pop("weights", None)
                return original_mobilenet_v2(*args, **kwargs)

            tv_models.mobilenet_v2 = mobilenet_v2_no_download
            try:
                from module import NIA_SEGNet_module

                self.model = NIA_SEGNet_module.load_from_checkpoint(checkpoint_path=ckpt_path)
            finally:
                tv_models.mobilenet_v2 = original_mobilenet_v2
            self.torch = torch
            self.Image = Image
            self.model.eval()
            self.transform = transforms.Compose([
                transforms.Resize((20, 70)),
                transforms.ToTensor(),
            ])
            self.status = "loaded"
            rospy.loginfo("Traffic light classifier loaded: %s", ckpt_path)
        except Exception as exc:
            self.status = "load failed: {}".format(exc)
            rospy.logwarn("Traffic light classifier unavailable: %s", self.status)

    def predict(self, bgr_roi: Optional[np.ndarray]):
        if self.model is None or self.transform is None or bgr_roi is None or bgr_roi.size == 0:
            return None
        try:
            rgb = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2RGB)
            pil = self.Image.fromarray(rgb)
            x = self.transform(pil).unsqueeze(0)
            with self.torch.no_grad():
                logits = self.model(x)
                pred_idx = int(self.torch.argmax(logits, dim=1).item())
                prob = float(self.torch.softmax(logits, dim=1)[0, pred_idx].item())
            return {"label": self.CLASSES[pred_idx], "prob": prob}
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "Traffic light inference failed: %s", exc)
            return None


class HDMapTrafficLightIndex:
    def __init__(self, hd_map_path: str, config: Dict):
        self.hd_map_path = hd_map_path
        self.config = config
        self.origin = np.asarray(config.get("local_origin_in_global", [0.0, 0.0, 0.0]), dtype=float)
        self.lights: List[TrafficLight] = []
        self.surface_lines: List[MapLine] = []

    def load(self):
        self.lights = self._load_traffic_lights()
        self.surface_lines = self._load_surface_lines()
        rospy.loginfo(
            "Tailgating stage1 loaded %d traffic lights and %d surface lines from %s",
            len(self.lights),
            len(self.surface_lines),
            self.hd_map_path,
        )

    def _load_traffic_lights(self) -> List[TrafficLight]:
        shp_path = self._find_file(self.config.get("traffic_light_file", "C1_TRAFFICLIGHT.shp"))
        if not shp_path:
            rospy.logwarn("Traffic light SHP not found under %s", self.hd_map_path)
            return []
        lights = []
        id_field = str(self.config.get("traffic_light_id_field", "ID"))
        for attrs, point_global in SimpleShapefile(shp_path).read():
            if point_global is None or not isinstance(point_global, np.ndarray):
                continue
            point_local = self._map_point_to_local(point_global)
            lights.append(
                TrafficLight(
                    light_id=str(attrs.get(id_field, attrs.get("ID", ""))),
                    point_local=point_local,
                    point_global=point_global.astype(float),
                    attrs=attrs,
                )
            )
        return lights

    def _load_surface_lines(self) -> List[MapLine]:
        shp_path = self._find_file(self.config.get("surface_line_file", "B2_SURFACELINEMARK.shp"))
        if not shp_path:
            return []
        lines = []
        id_field = str(self.config.get("surface_line_id_field", "ID"))
        for attrs, parts in SimpleShapefile(shp_path).read():
            if not isinstance(parts, list):
                continue
            for part in parts:
                if len(part) < 2:
                    continue
                lines.append(
                    MapLine(
                        line_id=str(attrs.get(id_field, attrs.get("ID", ""))),
                        points=[self._xy_to_local(x, y) for x, y in part],
                        attrs=attrs,
                    )
                )
        return lines

    def _map_point_to_local(self, point_global: np.ndarray) -> np.ndarray:
        if bool(self.config.get("convert_utm_to_local", True)):
            return point_global.astype(float) - self.origin
        return point_global.astype(float)

    def _xy_to_local(self, x: float, y: float) -> Point2D:
        if bool(self.config.get("convert_utm_to_local", True)):
            return float(x) - float(self.origin[0]), float(y) - float(self.origin[1])
        return float(x), float(y)

    def _find_file(self, basename: str) -> Optional[str]:
        direct = os.path.join(self.hd_map_path, basename)
        if os.path.isfile(direct):
            return direct
        for root, _, files in os.walk(self.hd_map_path):
            if basename in files:
                return os.path.join(root, basename)
        return None


class TailgatingStage1DebugNode:
    def __init__(self):
        rospy.init_node("tailgating_stage1_debug_node")
        self.load_params()
        self.tf_edges = {}
        self.latest_image_msg = None
        self.latest_projection = None
        self.image_count = 0
        self.tf_count = 0
        self.html_save_count = 0

        self.hdmap = HDMapTrafficLightIndex(self.hd_map_path, self.hd_map_config)
        self.hdmap.load()
        self.classifier = TrafficLightClassifier(self.classifier_config)
        self.save_debug_html(None, None)

        self.roi_pub = rospy.Publisher(self.debug_topics.get("roi_image", "/debug/tailgating/traffic_light_roi/compressed"), CompressedImage, queue_size=1)
        self.overlay_pub = rospy.Publisher(
            self.debug_topics.get("roi_overlay_image", "/debug/tailgating/traffic_light_roi_overlay/compressed"),
            CompressedImage,
            queue_size=1,
        )
        self.result_pub = rospy.Publisher(
            self.debug_topics.get("classifier_result_image", "/debug/tailgating/traffic_light_result/compressed"),
            CompressedImage,
            queue_size=1,
        )

        rospy.Subscriber(self.topics.get("image", "/image_jpeg/compressed"), CompressedImage, self.image_callback, queue_size=1)
        rospy.Subscriber(self.topics.get("tf", "/tf"), TFMessage, self.tf_callback, queue_size=20)

        hz = float(self.debug_config.get("status_print_hz", 1.0))
        if hz > 0.0:
            rospy.Timer(rospy.Duration(1.0 / hz), self.status_timer)

    def load_params(self):
        self.topics = rospy.get_param("~topics", {})
        self.debug_topics = rospy.get_param("~debug_topics", {})
        self.frames = rospy.get_param("~frames", {})
        self.hd_map_config = rospy.get_param("~hd_map", {})
        self.projection_config = rospy.get_param("~projection", {})
        self.roi_config = rospy.get_param("~roi", {})
        self.classifier_config = rospy.get_param("~traffic_light_classifier", {})
        self.debug_config = rospy.get_param("~debug", {})
        self.hd_map_path = self.hd_map_config.get("path", "/home/yeoh/Police13/HD-Map/K-city-20260512T090209Z-3-001/K-city")
        self.map_frame = self.frames.get("map", "map")
        self.base_frame = self.frames.get("base", "base_link")
        self.camera_frame = self.projection_config.get("camera_frame", self.frames.get("camera", "Camera-4"))

    def tf_callback(self, msg: TFMessage):
        self.tf_count += len(getattr(msg, "transforms", []))
        for transform in getattr(msg, "transforms", []):
            parent = strip_slash(transform.header.frame_id)
            child = strip_slash(transform.child_frame_id)
            self.tf_edges[(parent, child)] = transform_to_matrix(transform.transform)

    def image_callback(self, msg: CompressedImage):
        self.latest_image_msg = msg
        self.image_count += 1
        image = decode_compressed_image(msg)
        if image is None:
            rospy.logwarn_throttle(2.0, "Tailgating stage1 could not decode compressed image")
            return

        projection = self.build_current_projection(image)
        self.latest_projection = projection
        if projection.get("error"):
            error_image = image.copy()
            draw_status(error_image, projection["error"], (0, 255, 255))
            encoded = encode_compressed_image(msg, error_image)
            if encoded is not None:
                self.overlay_pub.publish(encoded)
            rospy.logwarn_throttle(2.0, "Tailgating stage1 projection waiting: %s", projection["error"])
            return

        roi = crop_image(image, projection["roi_bbox"])
        prediction = self.classifier.predict(roi)
        projection["prediction"] = prediction
        overlay = self.draw_overlay(image.copy(), projection, prediction)
        result = self.draw_result_image(roi, projection, prediction)

        roi_msg = encode_compressed_image(msg, roi)
        overlay_msg = encode_compressed_image(msg, overlay)
        result_msg = encode_compressed_image(msg, result)
        if roi_msg is not None:
            self.roi_pub.publish(roi_msg)
        if overlay_msg is not None:
            self.overlay_pub.publish(overlay_msg)
        if result_msg is not None:
            self.result_pub.publish(result_msg)

        rospy.loginfo_throttle(
            1.0,
            "tailgating_stage1: selected_light=%s dist=%.1fm vehicle=(%.2f,%.2f,%.2f) pixel=%s roi=%s pred=%s",
            projection["light"].light_id,
            projection["distance"],
            projection["vehicle_point"][0],
            projection["vehicle_point"][1],
            projection["vehicle_point"][2],
            projection["pixel"],
            projection["roi_bbox"],
            "{} {:.2f}".format(prediction["label"], prediction["prob"]) if prediction else self.classifier.status,
        )

        self.maybe_save_html(projection)

    def build_current_projection(self, image: np.ndarray) -> Dict:
        if not self.tf_edges:
            return {"error": "waiting for /tf"}
        map_to_vehicle = self.lookup_transform_matrix(self.map_frame, self.base_frame)
        if map_to_vehicle is None:
            return {"error": "missing TF {} -> {}".format(self.map_frame, self.base_frame)}
        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        height, width = image.shape[:2]
        fx, fy, cx, cy = camera_intrinsics(width, height, self.projection_config)

        candidates = []
        max_forward = float(self.hd_map_config.get("max_forward_distance_m", 120.0))
        max_abs_lateral = float(self.hd_map_config.get("max_abs_lateral_m", 45.0))
        min_forward = float(self.hd_map_config.get("min_forward_distance_m", 0.5))
        light_z_offset = float(self.projection_config.get("traffic_light_z_offset_m", 0.0))
        for light in self.hdmap.lights:
            point_local = np.array([light.point_local[0], light.point_local[1], light.point_local[2] + light_z_offset, 1.0], dtype=float)
            vehicle_point = (map_to_vehicle @ point_local)[:3]
            if vehicle_point[0] < min_forward or vehicle_point[0] > max_forward:
                continue
            if abs(vehicle_point[1]) > max_abs_lateral:
                continue
            debug = project_point_local_to_image(
                point_local,
                map_to_vehicle,
                camera_position,
                vehicle_to_camera_rotation,
                fx,
                fy,
                cx,
                cy,
                width,
                height,
            )
            if debug["pixel"] is None:
                continue
            score = abs(vehicle_point[1]) * 2.0 + vehicle_point[0]
            candidates.append((score, light, vehicle_point, debug))

        if not candidates:
            return {"error": "no forward traffic light candidate"}
        candidates.sort(key=lambda row: row[0])
        _score, light, vehicle_point, debug = candidates[0]
        roi_bbox = make_roi_bbox(debug["pixel"], width, height, self.roi_config)
        vehicle_to_map = np.linalg.inv(map_to_vehicle)
        ego_xy = (float(vehicle_to_map[0, 3]), float(vehicle_to_map[1, 3]))
        ego_yaw = math.degrees(math.atan2(vehicle_to_map[1, 0], vehicle_to_map[0, 0]))
        return {
            "error": "",
            "light": light,
            "vehicle_point": vehicle_point,
            "distance": float(np.linalg.norm(vehicle_point[:2])),
            "pixel": debug["pixel"],
            "roi_bbox": roi_bbox,
            "debug": debug,
            "ego_xy": ego_xy,
            "ego_yaw": ego_yaw,
            "candidate_count": len(candidates),
        }

    def lookup_transform_matrix(self, source_frame: str, target_frame: str):
        source = strip_slash(source_frame)
        target = strip_slash(target_frame)
        if source == target:
            return np.eye(4, dtype=float)
        parent_to_child = self.tf_edges.get((source, target))
        if parent_to_child is not None:
            return np.linalg.inv(parent_to_child)
        child_to_parent = self.tf_edges.get((target, source))
        if child_to_parent is not None:
            return child_to_parent

        base = strip_slash(self.base_frame)
        t_source_base = self.tf_edges.get((source, base))
        t_base_target = self.tf_edges.get((base, target))
        if t_source_base is not None and t_base_target is not None:
            return np.linalg.inv(t_base_target) @ np.linalg.inv(t_source_base)
        t_base_source = self.tf_edges.get((base, source))
        t_target_base = self.tf_edges.get((target, base))
        if t_base_source is not None and t_target_base is not None:
            return t_target_base @ t_base_source
        return None

    def camera_position_in_vehicle(self) -> np.ndarray:
        if bool(self.projection_config.get("use_tf_camera_translation", True)):
            base = strip_slash(self.base_frame)
            camera = strip_slash(self.camera_frame)
            t_base_camera = self.tf_edges.get((base, camera))
            if t_base_camera is not None:
                return t_base_camera[:3, 3].astype(float)
            t_camera_base = self.tf_edges.get((camera, base))
            if t_camera_base is not None:
                return np.linalg.inv(t_camera_base)[:3, 3].astype(float)
        return np.asarray(self.projection_config.get("camera_position_xyz", [1.5, 0.3, 9.4]), dtype=float)

    def vehicle_to_camera_mount_rotation(self) -> np.ndarray:
        if not bool(self.projection_config.get("use_tf_camera_rotation_correction", True)):
            return np.eye(3, dtype=float)
        base = strip_slash(self.base_frame)
        camera = strip_slash(self.camera_frame)
        t_base_camera = self.tf_edges.get((base, camera))
        if t_base_camera is not None:
            return t_base_camera[:3, :3].astype(float).T
        t_camera_base = self.tf_edges.get((camera, base))
        if t_camera_base is not None:
            return t_camera_base[:3, :3].astype(float)
        return np.eye(3, dtype=float)

    def draw_overlay(self, image: np.ndarray, projection: Dict, prediction: Optional[Dict]) -> np.ndarray:
        x1, y1, x2, y2 = projection["roi_bbox"]
        u, v = projection["pixel"]
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 5, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3, cv2.LINE_AA)
        cv2.drawMarker(image, (int(round(u)), int(round(v))), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
        text = "{} {:.1f}m candidates={}".format(
            projection["light"].light_id,
            projection["distance"],
            projection["candidate_count"],
        )
        if prediction:
            text += " {} {:.2f}".format(prediction["label"], prediction["prob"])
        draw_status(image, text, (255, 255, 255))
        return image

    def draw_result_image(self, roi: Optional[np.ndarray], projection: Dict, prediction: Optional[Dict]) -> np.ndarray:
        if roi is None or roi.size == 0:
            canvas = np.zeros((120, 220, 3), dtype=np.uint8)
        else:
            canvas = cv2.resize(roi, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_NEAREST)
        label = "model: {}".format(self.classifier.status)
        color = (0, 255, 255)
        if prediction:
            label = "{} {:.2f}".format(prediction["label"], prediction["prob"])
            color = class_color(prediction["label"])
        draw_status(canvas, "{} | {}".format(label, projection["light"].light_id), color)
        return canvas

    def maybe_save_html(self, projection: Dict):
        save_every = max(1, int(self.debug_config.get("html_save_every_n_frames", 15)))
        max_save = int(self.debug_config.get("html_max_save_count", 0))
        if max_save > 0 and self.html_save_count >= max_save:
            return
        if self.image_count % save_every != 0 and self.html_save_count > 0:
            return
        self.save_debug_html(projection.get("ego_xy"), projection)
        self.html_save_count += 1

    def save_debug_html(self, ego_xy: Optional[Point2D], projection: Optional[Dict]):
        path = self.debug_config.get("html_path", "/home/yeoh/Police13/tailgating_stage1_traffic_light_debug.html")
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(make_debug_html(self.hdmap.surface_lines, self.hdmap.lights, ego_xy, projection, self.hd_map_config))
            rospy.loginfo("Saved tailgating stage1 HTML: %s", path)
        except Exception as exc:
            rospy.logwarn("Failed to save tailgating stage1 HTML: %s", exc)

    def status_timer(self, _event):
        light_id = self.latest_projection["light"].light_id if self.latest_projection and not self.latest_projection.get("error") else ""
        error = self.latest_projection.get("error", "") if self.latest_projection else ""
        rospy.loginfo(
            "tailgating_stage1_status: image_msgs=%d tf_msgs=%d lights=%d selected_light=%s classifier=%s error=%s",
            self.image_count,
            self.tf_count,
            len(self.hdmap.lights),
            light_id,
            self.classifier.status,
            error,
        )


def project_point_local_to_image(point_local_h, map_to_vehicle, camera_position, vehicle_to_camera_rotation,
                                 fx, fy, cx, cy, width, height):
    p_vehicle = (map_to_vehicle @ point_local_h)[:3]
    p_camera_shift = p_vehicle - camera_position
    p_camera_mount = vehicle_to_camera_rotation @ p_camera_shift
    p_optical = camera_mount_to_optical(p_camera_mount)
    in_front = bool(p_optical[2] > 0.2)
    pixel = None
    in_image = False
    if in_front:
        u = fx * p_optical[0] / p_optical[2] + cx
        v = fy * p_optical[1] / p_optical[2] + cy
        pixel = (int(round(u)), int(round(v)))
        in_image = bool(0 <= u < width and 0 <= v < height)
    return {
        "vehicle": p_vehicle,
        "camera_shift": p_camera_shift,
        "camera_mount": p_camera_mount,
        "optical": p_optical,
        "pixel": pixel,
        "in_front": in_front,
        "in_image": in_image,
    }


def camera_mount_to_optical(point: np.ndarray) -> np.ndarray:
    return np.array([-point[1], -point[2], point[0]], dtype=float)


def make_roi_bbox(pixel: Tuple[int, int], width: int, height: int, config: Dict) -> Tuple[int, int, int, int]:
    roi_width = int(config.get("width_px", 120))
    roi_height = int(config.get("height_px", 90))
    u = int(round(pixel[0] + float(config.get("offset_x_px", 0.0))))
    v = int(round(pixel[1] + float(config.get("offset_y_px", 0.0))))
    x1 = int(round(u - roi_width * 0.5))
    y1 = int(round(v - roi_height * 0.5))
    x2 = x1 + roi_width
    y2 = y1 + roi_height
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def crop_image(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def camera_intrinsics(width: int, height: int, config: Dict):
    fx = float(config.get("fx", 0.0))
    fy = float(config.get("fy", 0.0))
    cx = float(config.get("cx", -1.0))
    cy = float(config.get("cy", -1.0))
    if fx <= 0.0:
        hfov = float(config.get("hfov_deg", 90.0))
        fx = width / (2.0 * math.tan(math.radians(hfov) * 0.5))
    if fy <= 0.0:
        vfov = float(config.get("vfov_deg", 0.0))
        fy = height / (2.0 * math.tan(math.radians(vfov) * 0.5)) if vfov > 0.0 else fx
    cx = width * 0.5 if cx < 0.0 else cx
    cy = height * 0.5 if cy < 0.0 else cy
    return fx, fy, cx, cy


def decode_compressed_image(msg) -> Optional[np.ndarray]:
    try:
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def encode_compressed_image(source_msg, image: Optional[np.ndarray]):
    if image is None:
        return None
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return None
    out = CompressedImage()
    out.header = source_msg.header
    out.format = "jpeg"
    out.data = encoded.tobytes()
    return out


def draw_status(image: np.ndarray, text: str, color):
    h, w = image.shape[:2]
    cv2.rectangle(image, (0, 0), (w, min(h, 34)), (0, 0, 0), -1)
    cv2.putText(image, text[:120], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)


def class_color(label: str):
    return {
        "red": (0, 0, 255),
        "yellow": (0, 255, 255),
        "green": (0, 255, 0),
        "greenleft": (0, 200, 0),
        "redleft": (0, 0, 220),
    }.get(label, (255, 255, 255))


def transform_to_matrix(transform) -> np.ndarray:
    t = transform.translation
    q = transform.rotation
    matrix = quaternion_to_matrix(float(q.x), float(q.y), float(q.z), float(q.w))
    matrix[0, 3] = float(t.x)
    matrix[1, 3] = float(t.y)
    matrix[2, 3] = float(t.z)
    return matrix


def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return np.eye(4, dtype=float)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 0.0],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 0.0],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def strip_slash(frame_id: str) -> str:
    return str(frame_id or "").lstrip("/")


def bounds_of(points: Sequence[Point2D]) -> Tuple[float, float, float, float]:
    if not points:
        return 0.0, 0.0, 1.0, 1.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def svg_points(points: Sequence[Point2D]) -> str:
    return " ".join("{:.3f},{:.3f}".format(x, y) for x, y in points)


def escape_html(value: object) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def make_debug_html(surface_lines: Sequence[MapLine], lights: Sequence[TrafficLight], ego_xy: Optional[Point2D],
                    projection: Optional[Dict], config: Dict) -> str:
    selected = projection.get("light") if projection and not projection.get("error") else None
    focus_points = []
    if ego_xy is not None:
        focus_points.append(ego_xy)
    if selected is not None:
        focus_points.append((float(selected.point_local[0]), float(selected.point_local[1])))
    if not focus_points:
        focus_points = [(float(light.point_local[0]), float(light.point_local[1])) for light in lights]
    min_x, min_y, max_x, max_y = bounds_of(focus_points)
    margin = float(config.get("html_context_margin_m", 140.0))
    view_box = "{:.3f} {:.3f} {:.3f} {:.3f}".format(
        min_x - margin,
        -(max_y + margin),
        max(max_x - min_x, 1.0) + margin * 2.0,
        max(max_y - min_y, 1.0) + margin * 2.0,
    )

    line_svg = []
    for line in surface_lines:
        line_svg.append('<polyline class="surface" points="{}"><title>{}</title></polyline>'.format(
            svg_points(line.points),
            escape_html(line.line_id),
        ))

    light_svg = []
    for light in lights:
        x = float(light.point_local[0])
        y = float(light.point_local[1])
        cls = "traffic-light selected" if selected is not None and light.light_id == selected.light_id else "traffic-light"
        title = "ID={} Type={} LinkID={} Ref_Lane={}".format(
            light.light_id,
            light.attrs.get("Type", ""),
            light.attrs.get("LinkID", ""),
            light.attrs.get("Ref_Lane", ""),
        )
        light_svg.append(
            '<circle class="{}" cx="{:.3f}" cy="{:.3f}" r="3.2"><title>{}</title></circle>'.format(
                cls,
                x,
                y,
                escape_html(title),
            )
        )

    ego_svg = ""
    if ego_xy is not None:
        yaw = float(projection.get("ego_yaw", 0.0)) if projection else 0.0
        x, y = ego_xy
        x2 = x + math.cos(math.radians(yaw)) * 18.0
        y2 = y + math.sin(math.radians(yaw)) * 18.0
        ego_svg = (
            '<circle class="ego" cx="{:.3f}" cy="{:.3f}" r="4.5"></circle>'
            '<line class="ego-heading" x1="{:.3f}" y1="{:.3f}" x2="{:.3f}" y2="{:.3f}"></line>'
        ).format(x, y, x, y, x2, y2)

    selected_text = "none"
    if selected is not None:
        selected_text = "{} | dist {:.1f}m | pixel {} | roi {}".format(
            selected.light_id,
            projection["distance"],
            projection["pixel"],
            projection["roi_bbox"],
        )
    elif projection and projection.get("error"):
        selected_text = projection["error"]

    return """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Tailgating Stage1 Traffic Light Debug</title>
  <style>
    html, body { margin: 0; height: 100%; font-family: Arial, sans-serif; background: #0f172a; color: #e5e7eb; }
    .bar { padding: 10px 14px; display: flex; gap: 18px; flex-wrap: wrap; background: #020617; border-bottom: 1px solid #334155; }
    .bar strong { color: #fca5a5; }
    .wrap { height: calc(100% - 48px); padding: 8px; box-sizing: border-box; }
    svg { width: 100%; height: 100%; background: #020617; border: 1px solid #334155; }
    .surface { fill: none; stroke: #94a3b8; stroke-width: 0.5; opacity: 0.28; vector-effect: non-scaling-stroke; }
    .traffic-light { fill: #22c55e; stroke: #ecfeff; stroke-width: 1.2; opacity: 0.86; vector-effect: non-scaling-stroke; }
    .traffic-light.selected { fill: #ef4444; stroke: #ffffff; stroke-width: 4.0; opacity: 1.0; vector-effect: non-scaling-stroke; }
    .ego { fill: #38bdf8; stroke: #ffffff; stroke-width: 2.0; vector-effect: non-scaling-stroke; }
    .ego-heading { stroke: #facc15; stroke-width: 3.0; vector-effect: non-scaling-stroke; }
  </style>
</head>
<body>
  <div class="bar">
    <span>traffic lights: <strong>__LIGHT_COUNT__</strong></span>
    <span>surface lines: <strong>__LINE_COUNT__</strong></span>
    <span>selected: <strong>__SELECTED__</strong></span>
    <span>좌표계: HD map UTM - local_origin = MORAI map</span>
  </div>
  <div class="wrap">
    <svg viewBox="__VIEW_BOX__" xmlns="http://www.w3.org/2000/svg">
      <g transform="scale(1,-1)">
        __LINES__
        __LIGHTS__
        __EGO__
      </g>
    </svg>
  </div>
</body>
</html>
""".replace("__LIGHT_COUNT__", str(len(lights))) \
    .replace("__LINE_COUNT__", str(len(surface_lines))) \
    .replace("__SELECTED__", escape_html(selected_text)) \
    .replace("__VIEW_BOX__", view_box) \
    .replace("__LINES__", "\n        ".join(line_svg)) \
    .replace("__LIGHTS__", "\n        ".join(light_svg)) \
    .replace("__EGO__", ego_svg)


def main():
    try:
        TailgatingStage1DebugNode()
        rospy.spin()
    except Exception as exc:
        rospy.logerr("tailgating_stage1_debug_node crashed: %s\n%s", exc, traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
