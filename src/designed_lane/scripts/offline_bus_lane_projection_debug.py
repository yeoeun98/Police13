#!/usr/bin/env python3
import argparse
import math
import os
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None


Point2D = Tuple[float, float]


@dataclass
class BusLaneGeometry:
    lane_id: str
    polygon: List[Point2D]
    centerline: List[Point2D]
    source_attrs: Dict[str, str]


@dataclass
class MapLinkGeometry:
    link_id: str
    points: List[Point2D]
    source_attrs: Dict[str, str]


class SimpleShapefile:
    SHAPE_POLYLINE = 3
    SHAPE_POLYLINE_Z = 13
    SHAPE_POLYGON_Z = 15

    def __init__(self, shp_path: str):
        self.shp_path = shp_path
        base, _ = os.path.splitext(shp_path)
        self.dbf_path = base + ".dbf"

    def read(self):
        attrs = self._read_dbf(self.dbf_path)
        shapes = self._read_shp(self.shp_path)
        return list(zip(attrs, shapes))

    @staticmethod
    def _read_dbf(dbf_path: str) -> List[Dict[str, str]]:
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
            size = raw[16]
            fields.append((name, size, field_pos))
            field_pos += size
            offset += 32

        rows = []
        for index in range(record_count):
            record = data[header_length + index * record_length : header_length + (index + 1) * record_length]
            if not record or record[0:1] == b"*":
                continue
            row = {}
            for name, size, pos in fields:
                row[name] = record[pos : pos + size].decode("cp949", "ignore").strip()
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
            if len(content) < 44:
                records.append([])
                continue
            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type not in (
                SimpleShapefile.SHAPE_POLYLINE,
                SimpleShapefile.SHAPE_POLYLINE_Z,
                SimpleShapefile.SHAPE_POLYGON_Z,
            ):
                records.append([])
                continue
            records.append(SimpleShapefile._parse_parts(content))
        return records

    @staticmethod
    def _parse_parts(content: bytes):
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


class HDMapBusLaneLoader:
    def __init__(self, hd_map_path: str, config: Dict):
        self.hd_map_path = hd_map_path
        self.config = config
        self.all_links: List[MapLinkGeometry] = []
        self.bus_lanes: List[BusLaneGeometry] = []
        self.source_file = ""

    def load(self):
        link_file = self.config.get("link_file", "A2_LINK.shp")
        shp_path = self._find_file(link_file)
        if not shp_path:
            raise RuntimeError("HD map link file not found: {} under {}".format(link_file, self.hd_map_path))
        self.source_file = shp_path
        self.all_links = self.load_link_geometries(shp_path)
        self.bus_lanes = self.extract_bus_lane_geometries()

    def _find_file(self, basename: str) -> Optional[str]:
        direct = os.path.join(self.hd_map_path, basename)
        if os.path.isfile(direct):
            return direct
        for root, _, files in os.walk(self.hd_map_path):
            if basename in files:
                return os.path.join(root, basename)
        return None

    def load_link_geometries(self, shp_path: str) -> List[MapLinkGeometry]:
        links = []
        for attrs, parts in SimpleShapefile(shp_path).read():
            link_id = attrs.get("ID", "")
            for part in parts:
                if len(part) >= 2:
                    links.append(MapLinkGeometry(link_id=link_id, points=self.map_points_to_tf_frame(part), source_attrs=attrs))
        return links

    def map_points_to_tf_frame(self, points: Sequence[Point2D]) -> List[Point2D]:
        if not bool(self.config.get("convert_utm_to_local", False)):
            return list(points)
        origin = self.config.get("local_origin_in_global", [0.0, 0.0, 0.0])
        origin_x = float(origin[0])
        origin_y = float(origin[1])
        return [(float(x) - origin_x, float(y) - origin_y) for x, y in points]

    def extract_bus_lane_geometries(self) -> List[BusLaneGeometry]:
        link_types = {str(v) for v in self.config.get("bus_lane_link_types", [])}
        link_ids = {str(v) for v in self.config.get("bus_lane_link_ids", [])}
        lane_width_m = float(self.config.get("lane_width_m", 3.5))
        lanes = []
        for link in self.all_links:
            attrs = link.source_attrs
            lane_id = attrs.get("ID", "")
            link_type = attrs.get("LinkType", attrs.get("link_type", ""))
            if lane_id not in link_ids and link_type not in link_types:
                continue
            polygon = buffered_centerline_polygon(link.points, lane_width_m * 0.5)
            if len(polygon) >= 3:
                lanes.append(BusLaneGeometry(lane_id=lane_id, polygon=polygon, centerline=link.points, source_attrs=attrs))
        return lanes


def load_config(path: str) -> Dict:
    if yaml is None:
        raise RuntimeError("PyYAML is required to read config: {}".format(path))
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_bag_frame(bag_path: str, image_topic: str, tf_topic: str, object_topic: str, frame_index: int):
    try:
        import rosbag
    except ImportError as exc:
        raise RuntimeError("rosbag import failed. Run this inside the sourced ROS/MORAI environment.") from exc

    image_msg = None
    image_stamp = None
    image_count = 0
    tf_edges = {}
    tf_msg_count = 0
    object_msg = None
    object_stamp = None
    object_msg_count = 0

    with rosbag.Bag(bag_path, "r") as bag:
        for topic, msg, _bag_time in bag.read_messages(topics=[tf_topic, image_topic, object_topic]):
            if topic == tf_topic:
                tf_msg_count += 1
                update_tf_edges(tf_edges, msg)
                continue
            if topic == object_topic:
                object_msg = msg
                object_msg_count += 1
                object_stamp = msg.header.stamp.to_sec() if hasattr(msg, "header") else None
                continue
            if topic == image_topic:
                if image_count == frame_index:
                    image_msg = msg
                    image_stamp = msg.header.stamp.to_sec() if hasattr(msg, "header") else None
                    break
                image_count += 1

    if image_msg is None:
        raise RuntimeError("Could not find frame_index={} on topic {}".format(frame_index, image_topic))
    image = decode_compressed_image(image_msg)
    if image is None:
        raise RuntimeError("Failed to decode compressed image from {}".format(image_topic))
    return image, image_stamp, tf_edges, tf_msg_count, object_msg, object_stamp, object_msg_count


def update_tf_edges(tf_edges: Dict[Tuple[str, str], np.ndarray], tf_msg):
    for transform in getattr(tf_msg, "transforms", []):
        parent = strip_slash(transform.header.frame_id)
        child = strip_slash(transform.child_frame_id)
        tf_edges[(parent, child)] = transform_to_matrix(transform.transform)


def strip_slash(frame_id: str) -> str:
    return str(frame_id or "").lstrip("/")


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


def lookup_transform_matrix(tf_edges: Dict[Tuple[str, str], np.ndarray], source_frame: str, target_frame: str, base_frame: str):
    source = strip_slash(source_frame)
    target = strip_slash(target_frame)
    base = strip_slash(base_frame)
    if source == target:
        return np.eye(4, dtype=float)
    t_source_target = tf_edges.get((source, target))
    if t_source_target is not None:
        return np.linalg.inv(t_source_target)
    t_target_source = tf_edges.get((target, source))
    if t_target_source is not None:
        return t_target_source
    t_source_base = tf_edges.get((source, base))
    t_base_target = tf_edges.get((base, target))
    if t_source_base is not None and t_base_target is not None:
        return np.linalg.inv(t_base_target) @ np.linalg.inv(t_source_base)
    t_base_source = tf_edges.get((base, source))
    t_target_base = tf_edges.get((target, base))
    if t_base_source is not None and t_target_base is not None:
        return t_target_base @ t_base_source
    return None


def camera_position_in_vehicle(tf_edges: Dict[Tuple[str, str], np.ndarray], base_frame: str, camera_frame: str, config: Dict):
    if bool(config.get("use_tf_camera_translation", True)):
        base = strip_slash(base_frame)
        camera = strip_slash(camera_frame)
        t_base_camera = tf_edges.get((base, camera))
        if t_base_camera is not None:
            return t_base_camera[:3, 3].astype(float), "tf:{}->{}".format(base, camera)
        t_camera_base = tf_edges.get((camera, base))
        if t_camera_base is not None:
            return np.linalg.inv(t_camera_base)[:3, 3].astype(float), "tf:{}->{} inverted".format(camera, base)
    return np.asarray(config.get("camera_position_xyz", [0.0, 0.0, 0.0]), dtype=float), "config:camera_position_xyz"


def vehicle_to_camera_mount_rotation(tf_edges: Dict[Tuple[str, str], np.ndarray], base_frame: str, camera_frame: str, config: Dict):
    if not bool(config.get("use_tf_camera_rotation_correction", True)):
        return np.eye(3, dtype=float), "identity:disabled"
    base = strip_slash(base_frame)
    camera = strip_slash(camera_frame)
    t_base_camera = tf_edges.get((base, camera))
    if t_base_camera is not None:
        # TF stores T_base_camera, so R_base_camera maps camera-frame vectors
        # into base-frame vectors. Projection needs base/vehicle -> camera.
        return t_base_camera[:3, :3].astype(float).T, "tf:{}->{} vehicle_to_camera".format(base, camera)
    t_camera_base = tf_edges.get((camera, base))
    if t_camera_base is not None:
        return t_camera_base[:3, :3].astype(float), "tf:{}->{} vehicle_to_camera".format(camera, base)
    return np.eye(3, dtype=float), "identity:no camera TF"


def decode_compressed_image(msg) -> Optional[np.ndarray]:
    try:
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def eul2rotm_zyx_deg(z_deg: float, y_deg: float, x_deg: float) -> np.ndarray:
    return rot_z(math.radians(float(z_deg))) @ rot_y(math.radians(float(y_deg))) @ rot_x(math.radians(float(x_deg)))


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


def project_point(point: Point2D, z_map: float, map_to_vehicle: np.ndarray, camera_position: np.ndarray,
                  vehicle_to_camera_rotation: np.ndarray,
                  fx: float, fy: float, cx: float, cy: float, width: int, height: int):
    p_map = np.array([float(point[0]), float(point[1]), z_map, 1.0], dtype=float)
    p_vehicle = (map_to_vehicle @ p_map)[:3]
    p_camera_shift = p_vehicle - camera_position
    p_camera_mount = vehicle_to_camera_rotation @ p_camera_shift
    p_optical = camera_mount_to_optical(p_camera_mount)
    pixel = None
    in_front = bool(p_optical[2] > 0.2)
    in_image = False
    if in_front:
        u = fx * p_optical[0] / p_optical[2] + cx
        v = fy * p_optical[1] / p_optical[2] + cy
        pixel = (int(round(u)), int(round(v)))
        in_image = bool(0 <= u < width and 0 <= v < height)
    return {
        "map": p_map[:3],
        "vehicle": p_vehicle,
        "camera_shift": p_camera_shift,
        "camera_mount": p_camera_mount,
        "camera": p_camera_mount,
        "optical": p_optical,
        "pixel": pixel,
        "in_front": in_front,
        "in_image": in_image,
    }


def project_polyline(points: Sequence[Point2D], z_map: float, map_to_vehicle: np.ndarray,
                     camera_position: np.ndarray, vehicle_to_camera_rotation: np.ndarray, fx: float, fy: float,
                     cx: float, cy: float, width: int, height: int):
    return [
        project_point(point, z_map, map_to_vehicle, camera_position, vehicle_to_camera_rotation, fx, fy, cx, cy, width, height)["pixel"]
        for point in points
    ]


def camera_mount_to_optical(point: np.ndarray) -> np.ndarray:
    # MORAI/ROS vehicle frame convention used here: x-forward, y-left, z-up.
    # Pinhole optical frame convention: x-right, y-down, z-forward.
    return np.array([-point[1], -point[2], point[0]], dtype=float)


def draw_projected_segments(image: np.ndarray, pixels: Sequence[Optional[Tuple[int, int]]], color, thickness: int):
    last = None
    for pixel in pixels:
        if pixel is None:
            last = None
            continue
        if last is not None:
            cv2.line(image, last, pixel, color, thickness, cv2.LINE_AA)
        last = pixel


def bbox_corners(points: Sequence[Point2D]) -> List[Point2D]:
    min_x, min_y, max_x, max_y = bounds_of(points)
    return [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y), (min_x, min_y)]


def bounds_of(points: Sequence[Point2D]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def lane_distance_in_vehicle(lane: BusLaneGeometry, map_to_vehicle: np.ndarray, z_map: float) -> float:
    corners = bbox_corners(lane.polygon)
    xs = [point[0] for point in corners[:-1]]
    ys = [point[1] for point in corners[:-1]]
    center_map = np.array([sum(xs) / len(xs), sum(ys) / len(ys), z_map, 1.0], dtype=float)
    center_vehicle = (map_to_vehicle @ center_map)[:3]
    return float(np.linalg.norm(center_vehicle[:2]))


def draw_projection(image: np.ndarray, lanes: Sequence[BusLaneGeometry], map_to_vehicle: np.ndarray,
                    camera_position: np.ndarray, vehicle_to_camera_rotation: np.ndarray, projection_config: Dict):
    out = image.copy()
    height, width = out.shape[:2]
    fx, fy, cx, cy = camera_intrinsics(width, height, projection_config)
    lane_z = float(projection_config.get("lane_z_m", 0.0))
    max_distance = float(projection_config.get("max_projection_distance_m", 120.0))
    max_lanes = int(projection_config.get("max_lanes", 80))
    outline_thickness = int(projection_config.get("lane_outline_thickness", 4))
    fill_alpha = float(projection_config.get("lane_fill_alpha", 0.22))
    draw_labels = bool(projection_config.get("draw_projection_labels", True))
    label_lanes = int(projection_config.get("projection_label_lanes", 5))
    drawn = 0
    selected_lanes = []
    for lane_index, lane in enumerate(sorted(lanes, key=lambda item: lane_distance_in_vehicle(item, map_to_vehicle, lane_z))):
        distance = lane_distance_in_vehicle(lane, map_to_vehicle, lane_z)
        if distance > max_distance:
            continue
        bbox = bbox_corners(lane.polygon)
        corner_debugs = [
            project_point(corner, lane_z, map_to_vehicle, camera_position, vehicle_to_camera_rotation, fx, fy, cx, cy, width, height)
            for corner in bbox
        ]
        pixels = [debug["pixel"] for debug in corner_debugs]
        draw_projected_polygon_overlay(out, pixels, fill_alpha, outline_thickness)
        if draw_labels and len(selected_lanes) < label_lanes:
            draw_projected_corner_labels(out, lane_index, corner_debugs)
        if any(pixel is not None for pixel in pixels):
            drawn += 1
        selected_lanes.append((lane, distance, bbox, pixels, corner_debugs))
        if len(selected_lanes) >= max_lanes:
            break
    cv2.rectangle(out, (0, 0), (min(width, 640), 34), (0, 0, 0), -1)
    cv2.putText(out, "offline bus lane bbox projection | lanes={} drawn={}".format(len(selected_lanes), drawn),
                (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return out, selected_lanes


def draw_projected_corner_labels(image: np.ndarray, lane_index: int, corner_debugs: Sequence[Dict]):
    height, width = image.shape[:2]
    for corner_index, debug in enumerate(corner_debugs):
        pixel = debug["pixel"]
        if pixel is None:
            continue
        x, y = pixel
        if x < -width or x > width * 2 or y < -height or y > height * 2:
            continue
        clipped_x = max(0, min(width - 1, int(x)))
        clipped_y = max(0, min(height - 1, int(y)))
        cv2.circle(image, (clipped_x, clipped_y), 7, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, (clipped_x, clipped_y), 9, (0, 0, 0), 2, cv2.LINE_AA)
        label = "L{}C{} ({},{})".format(lane_index, corner_index, int(x), int(y))
        text_x = max(4, min(width - 170, clipped_x + 10))
        text_y = max(18, min(height - 6, clipped_y - 10))
        cv2.putText(image, label, (text_x + 1, text_y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)


def draw_projected_polygon_overlay(image: np.ndarray, pixels: Sequence[Optional[Tuple[int, int]]], fill_alpha: float, outline_thickness: int):
    valid_pixels = [pixel for pixel in pixels if pixel is not None]
    if len(valid_pixels) >= 3:
        height, width = image.shape[:2]
        clipped = np.array([
            [max(0, min(width - 1, int(x))), max(0, min(height - 1, int(y)))]
            for x, y in valid_pixels
        ], dtype=np.int32)
        overlay = image.copy()
        cv2.fillPoly(overlay, [clipped], (0, 0, 255), cv2.LINE_AA)
        alpha = max(0.0, min(1.0, float(fill_alpha)))
        cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0, image)
    draw_projected_segments(image, pixels, (255, 255, 255), max(1, outline_thickness + 3))
    draw_projected_segments(image, pixels, (0, 0, 255), max(1, outline_thickness))


def read_morai_object_points(msg) -> List[Dict]:
    if msg is None:
        return []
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
            obj_id = str(getattr(obj, "unique_id", "{}_{}".format(group_name, index)))
            obj_type = str(getattr(obj, "type", group_name))
            heading = to_float(getattr(obj, "heading", 0.0), 0.0)
            velocity = vector_magnitude(getattr(obj, "velocity", 0.0))
            size = getattr(obj, "size", None)
            objects.append({
                "id": obj_id,
                "group": group_name,
                "type": obj_type,
                "heading": heading,
                "velocity": velocity,
                "size": [
                    float(getattr(size, "x", 0.0)) if size is not None else 0.0,
                    float(getattr(size, "y", 0.0)) if size is not None else 0.0,
                    float(getattr(size, "z", 0.0)) if size is not None else 0.0,
                ],
                "point": (float(pos.x), float(pos.y), float(pos.z)),
            })
    return objects


def to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def vector_magnitude(value) -> float:
    if hasattr(value, "x") or hasattr(value, "y") or hasattr(value, "z"):
        x = to_float(getattr(value, "x", 0.0), 0.0)
        y = to_float(getattr(value, "y", 0.0), 0.0)
        z = to_float(getattr(value, "z", 0.0), 0.0)
        return float(math.sqrt(x * x + y * y + z * z))
    return to_float(value, 0.0)


def object_points_to_map_frame(objects: Sequence[Dict], hd_map_config: Dict) -> List[Dict]:
    if not bool(hd_map_config.get("convert_utm_to_local", False)):
        return list(objects)
    origin = hd_map_config.get("local_origin_in_global", [0.0, 0.0, 0.0])
    origin_x = float(origin[0])
    origin_y = float(origin[1])
    converted = []
    for obj in objects:
        x, y, z = obj["point"]
        # MORAI ObjectStatusList is usually already in local map coordinates.
        # If it is UTM-sized, bring it into the same local frame as the HD map.
        if abs(x) > 100000.0 or abs(y) > 100000.0:
            new_obj = dict(obj)
            new_obj["raw_point"] = obj["point"]
            new_obj["point"] = (x - origin_x, y - origin_y, z)
            new_obj["point_frame_note"] = "utm_to_local"
        else:
            new_obj = dict(obj)
            new_obj["raw_point"] = obj["point"]
            new_obj["point_frame_note"] = "local_as_is"
        converted.append(new_obj)
    return converted


def project_objects(objects: Sequence[Dict], map_to_vehicle: np.ndarray, camera_position: np.ndarray,
                    vehicle_to_camera_rotation: np.ndarray, projection_config: Dict, width: int, height: int):
    fx, fy, cx, cy = camera_intrinsics(width, height, projection_config)
    projected = []
    for obj in objects:
        x, y, z = obj["point"]
        debug = project_point((x, y), z, map_to_vehicle, camera_position, vehicle_to_camera_rotation,
                              fx, fy, cx, cy, width, height)
        bbox_debugs = [
            project_point((corner[0], corner[1]), corner[2], map_to_vehicle, camera_position, vehicle_to_camera_rotation,
                          fx, fy, cx, cy, width, height)
            for corner in object_box_corners_map(obj, projection_config)
        ]
        bbox_2d = projected_2d_bbox(bbox_debugs, width, height)
        vehicle_distance = float(np.linalg.norm(debug["vehicle"][:2]))
        projected.append({
            **obj,
            "debug": debug,
            "bbox_corner_debugs": bbox_debugs,
            "bbox_2d": bbox_2d,
            "vehicle_distance_xy": vehicle_distance,
        })
    return projected


def draw_projected_objects(image: np.ndarray, projected_objects: Sequence[Dict], projection_config: Dict):
    height, width = image.shape[:2]
    visible = 0
    draw_bbox = bool(projection_config.get("draw_object_2d_bbox", True))
    for index, item in enumerate(projected_objects):
        if not bool(item.get("visible_for_judgement", True)):
            continue
        debug = item["debug"]
        pixel = debug["pixel"]
        bbox = item.get("bbox_2d")
        if draw_bbox and bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 0), 2, cv2.LINE_AA)
            visible += 1
        if bbox is None:
            pixel = debug["pixel"]
            if pixel is not None:
                visible += 1
    return visible


def apply_object_visibility_filter(projected_objects: Sequence[Dict], config: Dict):
    min_area = float(config.get("min_visible_bbox_area_px", 80.0))
    for item in projected_objects:
        bbox = item.get("bbox_2d")
        debug = item.get("debug", {})
        item["visible_for_judgement"] = bool(
            bbox is not None
            and debug.get("in_front", False)
            and bbox_area(bbox) >= min_area
        )
        item["occluded_by"] = ""

    if not bool(config.get("enable_object_occlusion_filter", True)):
        return

    threshold = float(config.get("occlusion_overlap_threshold", 0.55))
    candidates = [item for item in projected_objects if item.get("visible_for_judgement", False)]
    candidates.sort(key=lambda item: optical_depth(item))
    for far_index, far_item in enumerate(candidates):
        far_bbox = far_item.get("bbox_2d")
        far_area = bbox_area(far_bbox)
        if far_bbox is None or far_area <= 0.0:
            continue
        for near_item in candidates[:far_index]:
            near_bbox = near_item.get("bbox_2d")
            if near_bbox is None:
                continue
            overlap_ratio = bbox_intersection_area(far_bbox, near_bbox) / far_area
            if overlap_ratio >= threshold:
                far_item["visible_for_judgement"] = False
                far_item["occluded_by"] = near_item.get("id", "")
                break


def optical_depth(item: Dict) -> float:
    debug = item.get("debug", {})
    optical = debug.get("optical")
    if optical is None:
        return float("inf")
    return float(optical[2])


def bbox_area(bbox) -> float:
    if bbox is None:
        return 0.0
    x1, y1, x2, y2 = bbox
    return float(max(0, x2 - x1) * max(0, y2 - y1))


def bbox_intersection_area(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    return float(max(0, ix2 - ix1) * max(0, iy2 - iy1))


def object_box_corners_map(obj: Dict, projection_config: Dict) -> List[Tuple[float, float, float]]:
    default_size = projection_config.get("object_default_size_xyz", [4.5, 2.0, 1.7])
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


def positive_or_default(value: float, default: float) -> float:
    value = to_float(value, default)
    return value if value > 0.05 else default


def projected_2d_bbox(corner_debugs: Sequence[Dict], width: int, height: int):
    pixels = [debug["pixel"] for debug in corner_debugs if debug["pixel"] is not None and debug["in_front"]]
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
    return int(x1), int(y1), int(x2), int(y2)


def build_log(args, cfg, loader, image, image_stamp, tf_msg_count, tf_edges, map_to_vehicle,
              vehicle_to_map, camera_position, camera_position_source,
              vehicle_to_camera_rotation, vehicle_to_camera_source,
              selected_lanes, projected_objects, object_stamp, object_msg_count, projection_config):
    height, width = image.shape[:2]
    fx, fy, cx, cy = camera_intrinsics(width, height, projection_config)
    vehicle_xyz_map = vehicle_to_map[:3, 3]
    vehicle_yaw_map_deg = math.degrees(math.atan2(vehicle_to_map[1, 0], vehicle_to_map[0, 0]))
    lane_z = float(projection_config.get("lane_z_m", 0.0))
    lines = []
    lines.append("==== offline bus lane projection debug ====")
    lines.append("bag_path: {}".format(args.bag))
    lines.append("frame_index: {}".format(args.frame_index))
    lines.append("image_topic: {}".format(args.image_topic))
    lines.append("tf_topic: {}".format(args.tf_topic))
    lines.append("image_stamp: {}".format(image_stamp))
    lines.append("image_size: width={}, height={}".format(width, height))
    lines.append("tf_messages_read_before_image: {}".format(tf_msg_count))
    lines.append("object_messages_read_before_image: {}".format(object_msg_count))
    lines.append("object_stamp: {}".format(object_stamp))
    lines.append("tf_edges: {}".format(sorted(["{}->{}".format(a, b) for a, b in tf_edges.keys()])))
    lines.append("")
    lines.append("[HD map]")
    hd_cfg = cfg["hd_map"]
    lines.append("hd_map_path: {}".format(hd_cfg.get("path", "")))
    lines.append("link_file: {}".format(loader.source_file))
    lines.append("convert_utm_to_local: {}".format(hd_cfg.get("convert_utm_to_local", False)))
    lines.append("local_origin_in_global: {}".format(hd_cfg.get("local_origin_in_global", [])))
    lines.append("bus_lane_link_types: {}".format(hd_cfg.get("bus_lane_link_types", [])))
    lines.append("loaded_bus_lanes: {}".format(len(loader.bus_lanes)))
    lines.append("")
    lines.append("[vehicle pose from TF]")
    lines.append("vehicle_xyz_map_local: [{:.6f}, {:.6f}, {:.6f}]".format(*vehicle_xyz_map))
    lines.append("vehicle_yaw_map_deg: {:.6f}".format(vehicle_yaw_map_deg))
    lines.append("map_to_vehicle_matrix:")
    lines.extend(format_matrix(map_to_vehicle))
    lines.append("vehicle_to_map_matrix:")
    lines.extend(format_matrix(vehicle_to_map))
    lines.append("")
    lines.append("[camera calibration/extrinsic]")
    lines.append("camera_position_vehicle_xyz: [{:.6f}, {:.6f}, {:.6f}]".format(*camera_position))
    lines.append("camera_position_source: {}".format(camera_position_source))
    lines.append("vehicle_to_camera_mount_rotation_source: {}".format(vehicle_to_camera_source))
    lines.append("vehicle_to_camera_mount_rotation_matrix:")
    lines.extend(format_matrix(vehicle_to_camera_rotation))
    lines.append("mount_to_optical: optical_x=-mount_y, optical_y=-mount_z, optical_z=mount_x")
    lines.append("camera_intrinsic: fx={:.6f}, fy={:.6f}, cx={:.6f}, cy={:.6f}".format(fx, fy, cx, cy))
    lines.append("")
    lines.append("[projected bus lane bbox samples]")
    for lane_index, (lane, distance, bbox, pixels, corner_debugs) in enumerate(selected_lanes[: int(args.log_lanes)]):
        attrs = lane.source_attrs
        min_x, min_y, max_x, max_y = bounds_of(lane.polygon)
        lines.append("")
        lines.append(
            "lane[{}]: id={} LinkType={} LaneNo={} distance_vehicle_xy={:.3f} bbox_local=[{:.3f},{:.3f},{:.3f},{:.3f}] pixels={}".format(
                lane_index, lane.lane_id, attrs.get("LinkType", ""), attrs.get("LaneNo", ""),
                distance, min_x, min_y, max_x, max_y, pixels
            )
        )
        for corner_index, dbg in enumerate(corner_debugs):
            lines.append(
                "  corner[{}] map_local=[{:.3f},{:.3f},{:.3f}] vehicle=[{:.3f},{:.3f},{:.3f}] "
                "camera_shift=[{:.3f},{:.3f},{:.3f}] camera_mount=[{:.3f},{:.3f},{:.3f}] "
                "optical=[{:.3f},{:.3f},{:.3f}] "
                "pixel={} in_front={} in_image={}".format(
                    corner_index,
                    dbg["map"][0], dbg["map"][1], dbg["map"][2],
                    dbg["vehicle"][0], dbg["vehicle"][1], dbg["vehicle"][2],
                    dbg["camera_shift"][0], dbg["camera_shift"][1], dbg["camera_shift"][2],
                    dbg["camera_mount"][0], dbg["camera_mount"][1], dbg["camera_mount"][2],
                    dbg["optical"][0], dbg["optical"][1], dbg["optical"][2],
                    dbg["pixel"], dbg["in_front"], dbg["in_image"],
                )
            )
    lines.append("")
    lines.append("[projected object samples]")
    lines.append("object_count: {}".format(len(projected_objects)))
    for obj_index, item in enumerate(projected_objects[: int(args.log_objects)]):
        dbg = item["debug"]
        x, y, z = item["point"]
        rx, ry, rz = item.get("raw_point", item["point"])
        lines.append(
            "object[{}]: id={} group={} type={} point_frame_note={} raw=[{:.3f},{:.3f},{:.3f}] map_local=[{:.3f},{:.3f},{:.3f}] "
            "vehicle=[{:.3f},{:.3f},{:.3f}] dist_xy={:.3f} camera_mount=[{:.3f},{:.3f},{:.3f}] "
            "optical=[{:.3f},{:.3f},{:.3f}] pixel={} bbox_2d={} visible_for_judgement={} occluded_by={} in_front={} in_image={}".format(
                obj_index,
                item["id"],
                item["group"],
                item["type"],
                item.get("point_frame_note", ""),
                rx,
                ry,
                rz,
                x,
                y,
                z,
                dbg["vehicle"][0], dbg["vehicle"][1], dbg["vehicle"][2],
                item["vehicle_distance_xy"],
                dbg["camera_mount"][0], dbg["camera_mount"][1], dbg["camera_mount"][2],
                dbg["optical"][0], dbg["optical"][1], dbg["optical"][2],
                dbg["pixel"], item.get("bbox_2d"), item.get("visible_for_judgement", True),
                item.get("occluded_by", ""), dbg["in_front"], dbg["in_image"],
            )
        )
    return "\n".join(lines)


def format_matrix(matrix: np.ndarray) -> List[str]:
    return ["  " + " ".join("{: .6f}".format(float(value)) for value in row) for row in matrix]


def buffered_centerline_polygon(points: Sequence[Point2D], half_width: float) -> List[Point2D]:
    left = []
    right = []
    for i, (x, y) in enumerate(points):
        if i == 0:
            dx = points[1][0] - x
            dy = points[1][1] - y
        elif i == len(points) - 1:
            dx = x - points[i - 1][0]
            dy = y - points[i - 1][1]
        else:
            dx = points[i + 1][0] - points[i - 1][0]
            dy = points[i + 1][1] - points[i - 1][1]
        length = math.hypot(dx, dy) or 1.0
        nx = -dy / length * half_width
        ny = dx / length * half_width
        left.append((x + nx, y + ny))
        right.append((x - nx, y - ny))
    polygon = left + list(reversed(right))
    return polygon + [polygon[0]]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read one bag image frame, load K-City HD-map bus lane candidates, project lane bboxes onto the image, and write debug logs."
    )
    parser.add_argument("--bag", default="/home/yeoh/Police13/bag/scene/designedLane/2026-06-23-05-49-38.bag")
    parser.add_argument("--config", default="/home/yeoh/Police13/src/designed_lane/config/bus_lane_violation.yaml")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--output-dir", default="/home/yeoh/Police13/offline_bus_lane_projection_debug")
    parser.add_argument("--image-topic", default="")
    parser.add_argument("--tf-topic", default="")
    parser.add_argument("--object-topic", default="")
    parser.add_argument("--log-lanes", type=int, default=10)
    parser.add_argument("--log-objects", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    topics = cfg.get("topics", {})
    frames = cfg.get("frames", {})
    projection_config = cfg.get("projection", {})
    args.image_topic = args.image_topic or topics.get("image", "/image_jpeg/compressed")
    args.tf_topic = args.tf_topic or topics.get("tf", "/tf")
    args.object_topic = args.object_topic or topics.get("object", "/Object_topic")
    map_frame = frames.get("map", "map")
    base_frame = frames.get("base", "base_link")
    camera_frame = projection_config.get("camera_frame", frames.get("camera", "Camera-4"))

    loader = HDMapBusLaneLoader(cfg["hd_map"]["path"], cfg["hd_map"])
    loader.load()
    image, image_stamp, tf_edges, tf_msg_count, object_msg, object_stamp, object_msg_count = read_bag_frame(
        args.bag, args.image_topic, args.tf_topic, args.object_topic, args.frame_index
    )
    map_to_vehicle = lookup_transform_matrix(tf_edges, map_frame, base_frame, base_frame)
    if map_to_vehicle is None:
        raise RuntimeError("No TF path from {} to {} in bag before selected image".format(map_frame, base_frame))
    vehicle_to_map = np.linalg.inv(map_to_vehicle)
    camera_position, camera_position_source = camera_position_in_vehicle(tf_edges, base_frame, camera_frame, projection_config)
    vehicle_to_camera_rotation, vehicle_to_camera_source = vehicle_to_camera_mount_rotation(tf_edges, base_frame, camera_frame, projection_config)

    projected, selected_lanes = draw_projection(
        image, loader.bus_lanes, map_to_vehicle, camera_position, vehicle_to_camera_rotation, projection_config
    )
    raw_objects = read_morai_object_points(object_msg)
    map_objects = object_points_to_map_frame(raw_objects, cfg["hd_map"])
    projected_objects = project_objects(map_objects, map_to_vehicle, camera_position, vehicle_to_camera_rotation,
                                        projection_config, image.shape[1], image.shape[0])
    apply_object_visibility_filter(projected_objects, projection_config)
    visible_objects = draw_projected_objects(projected, projected_objects, projection_config)
    cv2.putText(projected, "objects={} visible={}".format(len(projected_objects), visible_objects),
                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 1, cv2.LINE_AA)

    os.makedirs(args.output_dir, exist_ok=True)
    raw_path = os.path.join(args.output_dir, "frame_{:04d}_raw.jpg".format(args.frame_index))
    projection_path = os.path.join(args.output_dir, "frame_{:04d}_bus_lane_projection.png".format(args.frame_index))
    log_path = os.path.join(args.output_dir, "frame_{:04d}_projection_debug.txt".format(args.frame_index))
    cv2.imwrite(raw_path, image)
    cv2.imwrite(projection_path, projected)
    log_text = build_log(args, cfg, loader, image, image_stamp, tf_msg_count, tf_edges, map_to_vehicle,
                         vehicle_to_map, camera_position, camera_position_source,
                         vehicle_to_camera_rotation, vehicle_to_camera_source, selected_lanes,
                         projected_objects, object_stamp, object_msg_count, projection_config)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log_text)
        f.write("\n")

    print(log_text)
    print("")
    print("Wrote raw image: {}".format(raw_path))
    print("Wrote projected plot: {}".format(projection_path))
    print("Wrote debug log: {}".format(log_path))


if __name__ == "__main__":
    main()
