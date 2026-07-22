#!/usr/bin/env python3
import math
import traceback
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rospy
from custom_msgs.msg import BoundingBoxArray, VisionDetectObject
from sensor_msgs.msg import CompressedImage
from tf2_msgs.msg import TFMessage

try:
    from morai_msgs.msg import ObjectStatusList
except ImportError:
    ObjectStatusList = None


Point2D = Tuple[float, float]


class MoraiObjectBBoxAdapterNode:
    def __init__(self):
        rospy.init_node("morai_object_bbox_adapter_node")
        self.load_params()
        self.tf_edges = {}
        self.latest_object_msg = None
        self.image_count = 0
        self.object_count = 0
        self.published_bbox_count = 0

        self.bbox_pub = rospy.Publisher(self.output_topic, BoundingBoxArray, queue_size=1)
        self.debug_image_pub = rospy.Publisher(self.debug_image_topic, CompressedImage, queue_size=1)

        if ObjectStatusList is None:
            raise RuntimeError("morai_msgs/ObjectStatusList is unavailable. Source the MORAI workspace first.")
        rospy.Subscriber(self.object_topic, ObjectStatusList, self.object_callback, queue_size=1)
        rospy.Subscriber(self.image_topic, CompressedImage, self.image_callback, queue_size=1)
        rospy.Subscriber(self.tf_topic, TFMessage, self.tf_callback, queue_size=20)

        hz = float(self.debug_config.get("status_print_hz", 1.0))
        if hz > 0.0:
            rospy.Timer(rospy.Duration(1.0 / hz), self.status_timer)

    def load_params(self):
        self.topics = rospy.get_param("~topics", {})
        self.frames = rospy.get_param("~frames", {})
        self.projection_config = rospy.get_param("~projection", {})
        self.object_config = rospy.get_param("~object", {})
        self.debug_config = rospy.get_param("~debug", {})

        self.object_topic = self.topics.get("object", "/Object_topic")
        self.image_topic = self.topics.get("image", "/image_jpeg/compressed")
        self.tf_topic = self.topics.get("tf", "/tf")
        self.output_topic = self.topics.get("output_bbox", "/debug/object_bbox_adapter/bboxes")
        self.debug_image_topic = self.topics.get("debug_image", "/debug/object_bbox_adapter/image/compressed")

        self.map_frame = self.frames.get("map", "map")
        self.base_frame = self.frames.get("base", "base_link")
        self.camera_frame = self.projection_config.get("camera_frame", self.frames.get("camera", "Camera-4"))

    def object_callback(self, msg):
        self.latest_object_msg = msg
        self.object_count = len(read_morai_objects(msg, self.object_config))

    def tf_callback(self, msg):
        for transform in getattr(msg, "transforms", []):
            parent = strip_slash(transform.header.frame_id)
            child = strip_slash(transform.child_frame_id)
            self.tf_edges[(parent, child)] = transform_to_matrix(transform.transform)

    def image_callback(self, msg):
        self.image_count += 1
        image = decode_compressed_image(msg)
        if image is None:
            rospy.logwarn_throttle(2.0, "Object bbox adapter failed to decode compressed image")
            return

        if self.latest_object_msg is None:
            self.publish_debug_image(msg, image, "waiting for object topic")
            return

        map_to_vehicle = self.lookup_transform_matrix(self.map_frame, self.base_frame)
        if map_to_vehicle is None:
            self.publish_debug_image(msg, image, "waiting for TF {} -> {}".format(self.map_frame, self.base_frame))
            return

        try:
            objects = read_morai_objects(self.latest_object_msg, self.object_config)
            projected = self.project_objects(objects, image.shape[1], image.shape[0], map_to_vehicle)
            bbox_msg = self.make_bbox_array_msg(msg, projected)
            self.bbox_pub.publish(bbox_msg)
            self.published_bbox_count = len(bbox_msg.boxes)
            self.draw_debug_image(image, projected)
            self.publish_debug_image(msg, image, "published_bboxes={}".format(len(bbox_msg.boxes)))
        except Exception as exc:
            rospy.logerr_throttle(1.0, "Object bbox adapter failed: %s\n%s", exc, traceback.format_exc())
            self.publish_debug_image(msg, image, "exception")

    def project_objects(self, objects: Sequence[Dict], width: int, height: int, map_to_vehicle: np.ndarray) -> List[Dict]:
        fx, fy, cx, cy = camera_intrinsics(width, height, self.projection_config)
        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        min_area = float(self.projection_config.get("min_bbox_area_px", 80.0))
        projected = []
        for obj in objects:
            corner_debugs = [
                project_map_point_to_image(
                    corner,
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
                for corner in object_box_corners_map(obj, self.projection_config)
            ]
            bbox = projected_2d_bbox(corner_debugs, width, height)
            if bbox is None or bbox_area(bbox) < min_area:
                continue
            center_debug = project_map_point_to_image(
                obj["point"],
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
            projected.append({
                **obj,
                "bbox": bbox,
                "center_debug": center_debug,
            })
        return projected

    def make_bbox_array_msg(self, image_msg, projected_objects: Sequence[Dict]) -> BoundingBoxArray:
        out = BoundingBoxArray()
        out.header = image_msg.header
        for index, obj in enumerate(projected_objects[:255]):
            x1, y1, x2, y2 = obj["bbox"]
            item = VisionDetectObject()
            set_first_existing_attr(item, ("bVehId", "vehId"), int(obj.get("numeric_id", index + 1)) % 256)
            set_first_existing_attr(item, ("bVehType", "vehType"), object_type_id(obj))
            set_first_existing_attr(item, ("bVehConfidence", "vehConfidence"), 100)
            bbox = getattr(item, "stBBox", getattr(item, "bbox", None))
            if bbox is not None:
                set_first_existing_attr(bbox, ("nPosX", "posX"), int(x1))
                set_first_existing_attr(bbox, ("nPosY", "posY"), int(y1))
                set_first_existing_attr(bbox, ("nWidth", "width"), int(max(0, x2 - x1)))
                set_first_existing_attr(bbox, ("nHeight", "height"), int(max(0, y2 - y1)))
            out.boxes.append(item)
        return out

    def draw_debug_image(self, image: np.ndarray, projected_objects: Sequence[Dict]):
        for obj in projected_objects:
            x1, y1, x2, y2 = obj["bbox"]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 0), 2, cv2.LINE_AA)
        cv2.rectangle(image, (0, 0), (min(image.shape[1], 520), 34), (0, 0, 0), -1)
        cv2.putText(
            image,
            "Object bbox adapter | input_objects={} image_bboxes={}".format(self.object_count, len(projected_objects)),
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def publish_debug_image(self, source_msg, image: np.ndarray, text: str):
        cv2.putText(image, text[:80], (10, min(image.shape[0] - 10, 56)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        out = encode_compressed_image(source_msg, image)
        if out is not None:
            self.debug_image_pub.publish(out)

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

    def status_timer(self, _event):
        rospy.loginfo(
            "object_bbox_adapter_status: image_msgs=%d object_msgs_seen=%s input_objects=%d published_bboxes=%d tf_edges=%d",
            self.image_count,
            self.latest_object_msg is not None,
            self.object_count,
            self.published_bbox_count,
            len(self.tf_edges),
        )


def read_morai_objects(msg, config: Dict) -> List[Dict]:
    objects = []
    for group_name, group in (
        ("npc", getattr(msg, "npc_list", [])),
        ("obstacle", getattr(msg, "obstacle_list", [])),
        ("pedestrian", getattr(msg, "pedestrian_list", [])),
    ):
        for index, obj in enumerate(group):
            pos = getattr(obj, "position", None)
            if pos is None:
                continue
            obj_id_raw = getattr(obj, "unique_id", index + 1)
            obj_id = str(obj_id_raw)
            size = getattr(obj, "size", None)
            objects.append({
                "id": obj_id,
                "numeric_id": to_int(obj_id_raw, index + 1),
                "name": read_object_name(obj, obj_id),
                "group": group_name,
                "type": str(getattr(obj, "type", group_name)),
                "heading": to_float(getattr(obj, "heading", 0.0), 0.0),
                "size": [
                    to_float(getattr(size, "x", 0.0), 0.0) if size is not None else 0.0,
                    to_float(getattr(size, "y", 0.0), 0.0) if size is not None else 0.0,
                    to_float(getattr(size, "z", 0.0), 0.0) if size is not None else 0.0,
                ],
                "point": (float(pos.x), float(pos.y), float(pos.z)),
            })
    return object_points_to_map_frame(objects, config)


def read_object_name(obj, fallback: str = "") -> str:
    for attr in ("name", "object_name", "class_name", "model_name", "npc_name"):
        value = getattr(obj, attr, None)
        if value not in (None, ""):
            return str(value)
    return str(fallback)


def object_type_id(obj: Dict) -> int:
    group = obj.get("group", "")
    if group == "npc":
        return 1
    if group == "pedestrian":
        return 2
    if group == "obstacle":
        return 3
    return 0


def object_points_to_map_frame(objects: Sequence[Dict], config: Dict) -> List[Dict]:
    if not bool(config.get("convert_utm_to_local", False)):
        return list(objects)
    origin = config.get("local_origin_in_global", [0.0, 0.0, 0.0])
    origin_x = float(origin[0])
    origin_y = float(origin[1])
    converted = []
    for obj in objects:
        x, y, z = obj["point"]
        new_obj = dict(obj)
        if abs(x) > 100000.0 or abs(y) > 100000.0:
            new_obj["point"] = (x - origin_x, y - origin_y, z)
        converted.append(new_obj)
    return converted


def object_box_corners_map(obj: Dict, config: Dict) -> List[Tuple[float, float, float]]:
    default_size = config.get("object_default_size_xyz", [4.5, 2.0, 1.7])
    size = obj.get("size", default_size)
    length = positive_or_default(size[0] if len(size) > 0 else 0.0, float(default_size[0]))
    width = positive_or_default(size[1] if len(size) > 1 else 0.0, float(default_size[1]))
    height = positive_or_default(size[2] if len(size) > 2 else 0.0, float(default_size[2]))
    cx, cy, cz = obj["point"]
    yaw = math.radians(float(obj.get("heading", 0.0)))
    forward = (math.cos(yaw), math.sin(yaw))
    left = (-math.sin(yaw), math.cos(yaw))
    corners = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            x = cx + forward[0] * length * sx + left[0] * width * sy
            y = cy + forward[1] * length * sx + left[1] * width * sy
            corners.append((x, y, cz))
            corners.append((x, y, cz + height))
    return corners


def project_map_point_to_image(point_map, map_to_vehicle, camera_position, vehicle_to_camera_rotation, fx, fy, cx, cy, width, height):
    p_map = np.array([float(point_map[0]), float(point_map[1]), float(point_map[2]), 1.0], dtype=float)
    p_vehicle = (map_to_vehicle @ p_map)[:3]
    p_camera_shift = p_vehicle - camera_position
    p_camera_mount = vehicle_to_camera_rotation @ p_camera_shift
    p_optical = np.array([-p_camera_mount[1], -p_camera_mount[2], p_camera_mount[0]], dtype=float)
    pixel = None
    in_front = bool(p_optical[2] > 0.2)
    in_image = False
    if in_front:
        u = fx * p_optical[0] / p_optical[2] + cx
        v = fy * p_optical[1] / p_optical[2] + cy
        pixel = (float(u), float(v))
        in_image = bool(0.0 <= u < width and 0.0 <= v < height)
    return {"vehicle": p_vehicle, "optical": p_optical, "pixel": pixel, "in_front": in_front, "in_image": in_image}


def projected_2d_bbox(corner_debugs: Sequence[Dict], width: int, height: int):
    pixels = [debug["pixel"] for debug in corner_debugs if debug["pixel"] is not None and debug.get("in_front", False)]
    if not pixels:
        return None
    xs = [pixel[0] for pixel in pixels]
    ys = [pixel[1] for pixel in pixels]
    x1 = max(0, min(width - 1, min(xs)))
    y1 = max(0, min(height - 1, min(ys)))
    x2 = max(0, min(width - 1, max(xs)))
    y2 = max(0, min(height - 1, max(ys)))
    if x2 <= x1 or y2 <= y1:
        return None
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def bbox_area(bbox) -> float:
    if bbox is None:
        return 0.0
    x1, y1, x2, y2 = bbox
    return float(max(0, x2 - x1) * max(0, y2 - y1))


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


def encode_compressed_image(source_msg, image: np.ndarray):
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return None
    out = CompressedImage()
    out.header = source_msg.header
    out.format = "jpeg"
    out.data = encoded.tobytes()
    return out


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


def positive_or_default(value: float, default: float) -> float:
    value = to_float(value, default)
    return value if value > 0.05 else default


def to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def set_first_existing_attr(obj, names, value) -> bool:
    for name in names:
        if hasattr(obj, name):
            setattr(obj, name, value)
            return True
    return False


def main():
    MoraiObjectBBoxAdapterNode()
    rospy.spin()


if __name__ == "__main__":
    main()
