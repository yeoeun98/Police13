#!/usr/bin/env python3
import math
import os
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import rospy
    from cv_bridge import CvBridge
    from custom_msgs.msg import BoundingBoxArray
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, PointCloud2
    import sensor_msgs.point_cloud2 as pc2
    from std_msgs.msg import Bool, String
except ImportError:
    rospy = None


Point2D = Tuple[float, float]
Point3D = Tuple[float, float, float]


@dataclass
class BoundingBox2D:
    x: int
    y: int
    width: int
    height: int
    obj_id: int = 0
    obj_type: int = 0
    confidence: float = 0.0

    def contains(self, u: float, v: float) -> bool:
        return self.x <= u <= self.x + self.width and self.y <= v <= self.y + self.height


@dataclass
class DetectedVehicle:
    bbox: BoundingBox2D
    lidar_position: Point3D
    global_position: Optional[Point3D] = None


@dataclass
class EgoPose:
    x: float
    y: float
    z: float
    yaw: float


@dataclass
class IntersectionArea:
    area_id: str
    polygon: List[Point2D]
    source: str

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return min(xs), min(ys), max(xs), max(ys)

    def contains(self, point: Point2D) -> bool:
        return point_in_polygon(point, self.polygon)

    def distance_to(self, point: Point2D) -> float:
        if self.contains(point):
            return 0.0
        cx = sum(p[0] for p in self.polygon) / len(self.polygon)
        cy = sum(p[1] for p in self.polygon) / len(self.polygon)
        return math.hypot(point[0] - cx, point[1] - cy)


class SimpleShapefile:
    SHAPE_POINT_Z = 11
    SHAPE_POLYLINE = 3
    SHAPE_POLYLINE_Z = 13
    SHAPE_POLYGON_Z = 15

    def __init__(self, shp_path: str):
        self.shp_path = shp_path
        base, _ = os.path.splitext(shp_path)
        self.dbf_path = base + ".dbf"

    def read(self) -> List[Tuple[Dict[str, str], List[List[Point3D]]]]:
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
        for i in range(record_count):
            record = data[header_length + i * record_length : header_length + (i + 1) * record_length]
            if not record or record[0:1] == b"*":
                continue
            row = {}
            for name, size, pos in fields:
                row[name] = record[pos : pos + size].decode("cp949", "ignore").strip()
            rows.append(row)
        return rows

    @staticmethod
    def _read_shp(shp_path: str) -> List[List[List[Point3D]]]:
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
                continue

            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type == SimpleShapefile.SHAPE_POINT_Z:
                records.append([SimpleShapefile._parse_point_z(content)])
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
    def _parse_point_z(content: bytes) -> List[Point3D]:
        x, y, z = struct.unpack("<3d", content[4:28])
        return [(x, y, z)]

    @staticmethod
    def _parse_parts(content: bytes, has_z: bool) -> List[List[Point3D]]:
        num_parts, num_points = struct.unpack("<2i", content[36:44])
        parts = list(struct.unpack("<" + "i" * num_parts, content[44 : 44 + 4 * num_parts]))
        xy_start = 44 + 4 * num_parts
        points_xy = [
            struct.unpack("<2d", content[xy_start + i * 16 : xy_start + (i + 1) * 16])
            for i in range(num_points)
        ]

        z_values = [0.0] * num_points
        if has_z:
            z_start = xy_start + 16 * num_points + 16
            z_values = [
                struct.unpack("<d", content[z_start + i * 8 : z_start + (i + 1) * 8])[0]
                for i in range(num_points)
            ]

        part_ranges = parts + [num_points]
        return [
            [(points_xy[i][0], points_xy[i][1], z_values[i]) for i in range(part_ranges[j], part_ranges[j + 1])]
            for j in range(num_parts)
        ]


class HDMapIntersectionIndex:
    def __init__(self, map_root: str, baegok_buffer_m: float = 4.0):
        self.map_root = map_root
        self.baegok_buffer_m = baegok_buffer_m
        self.intersections = self._load_intersections()

    def find_current_intersection(self, ego_xy: Point2D, max_distance_m: float) -> Optional[IntersectionArea]:
        candidates = [
            area for area in self.intersections
            if area.distance_to(ego_xy) <= max_distance_m
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda area: area.distance_to(ego_xy))

    def _load_intersections(self) -> List[IntersectionArea]:
        areas = []
        areas.extend(self._load_k_city_intersections())
        areas.extend(self._load_baegok_intersections())
        return areas

    def _load_k_city_intersections(self) -> List[IntersectionArea]:
        shp_path = self._find_file("A3_DRIVEWAYSECTION.shp")
        if not shp_path:
            return []

        areas = []
        for attrs, parts in SimpleShapefile(shp_path).read():
            if attrs.get("Kind") != "1":
                continue
            for part_index, part in enumerate(parts):
                polygon = [(x, y) for x, y, _ in part]
                if len(polygon) >= 3:
                    areas.append(IntersectionArea(attrs.get("ID", f"kcity_{part_index}"), polygon, "k-city:A3_DRIVEWAYSECTION"))
        return areas

    def _load_baegok_intersections(self) -> List[IntersectionArea]:
        shp_path = self._find_file("baegok.shp")
        if not shp_path:
            return []

        points_by_junction: Dict[str, List[Point2D]] = {}
        for attrs, parts in SimpleShapefile(shp_path).read():
            edge_id = attrs.get("id", "")
            if attrs.get("element") != "edge" or not edge_id.startswith(":"):
                continue
            points = [(lonlat_to_utm52n(x, y)[0], lonlat_to_utm52n(x, y)[1]) for part in parts for x, y, _ in part]
            if len(points) < 2:
                continue
            junction_id = baegok_junction_id(edge_id)
            points_by_junction.setdefault(junction_id, []).extend(points)

        areas = []
        for junction_id, points in points_by_junction.items():
            polygon = compact_intersection_polygon(points, self.baegok_buffer_m)
            if len(polygon) >= 3:
                areas.append(IntersectionArea(junction_id, polygon, "baegok:junction_internal_edges"))
        return areas

    def _find_file(self, basename: str) -> Optional[str]:
        for root, _, files in os.walk(self.map_root):
            if basename in files:
                return os.path.join(root, basename)
        return None


class TailgatingDetectorNode:
    def __init__(self):
        self.bridge = CvBridge()
        self.latest_image = None
        self.latest_pointcloud = None
        self.latest_objects = None
        self.latest_pose = None
        self.latest_light_msg = None
        self.sent_object_keys = {}

        self.map_index = HDMapIntersectionIndex(rospy.get_param("~map_root", "/home/yeoh/Police13/HD-Map"))
        self.camera_matrix = np.array(rospy.get_param("~camera_matrix", [1000.0, 0.0, 640.0, 0.0, 1000.0, 360.0, 0.0, 0.0, 1.0])).reshape(3, 3)
        self.lidar_to_camera = matrix4(rospy.get_param("~lidar_to_camera", identity4()))
        self.lidar_to_base = matrix4(rospy.get_param("~lidar_to_base", identity4()))
        self.min_points_in_box = int(rospy.get_param("~min_points_in_box", 5))
        self.max_intersection_distance_m = float(rospy.get_param("~max_intersection_distance_m", 80.0))
        self.object_publish_cooldown_sec = float(rospy.get_param("~object_publish_cooldown_sec", 3.0))
        self.save_dir = rospy.get_param("~save_dir", "/tmp/tailgating_evidence")

        self.violation_pub = rospy.Publisher(rospy.get_param("~violation_image_topic", "/tailgating/image"), Image, queue_size=3)

        rospy.Subscriber(rospy.get_param("~image_topic", "/image"), Image, self.image_callback, queue_size=1)
        rospy.Subscriber(rospy.get_param("~pointcloud_topic", "/points_raw"), PointCloud2, self.pointcloud_callback, queue_size=1)
        rospy.Subscriber(rospy.get_param("~object_topic", "/2dObject"), BoundingBoxArray, self.object_callback, queue_size=1)
        rospy.Subscriber(rospy.get_param("~ego_pose_topic", "/ego_pose"), Odometry, self.ego_pose_callback, queue_size=1)

        light_type = rospy.get_param("~traffic_light_msg_type", "String")
        light_cls = Bool if light_type.lower() == "bool" else String
        rospy.Subscriber(rospy.get_param("~traffic_light_topic", "/traffic_light_state"), light_cls, self.traffic_light_callback, queue_size=1)

    def image_callback(self, msg):
        self.latest_image = msg
        self.process_frame()

    def pointcloud_callback(self, msg):
        self.latest_pointcloud = msg

    def object_callback(self, msg):
        self.latest_objects = msg

    def ego_pose_callback(self, msg):
        self.latest_pose = extract_ego_pose(msg)

    def traffic_light_callback(self, msg):
        self.latest_light_msg = msg

    def process_frame(self):
        if not self.has_required_inputs():
            return

        if not self.check_red_light(self.latest_light_msg):
            return

        boxes = self.read_2d_objects(self.latest_objects)
        vehicles = self.estimate_object_positions_lidar(boxes, self.latest_pointcloud)
        vehicles = self.to_global_positions(vehicles, self.latest_pose)
        intersection = self.find_current_intersection(self.latest_pose)
        vehicles_in_intersection = self.select_vehicles_in_intersection(vehicles, intersection)

        if vehicles_in_intersection:
            self.publish_violation_image(self.latest_image, vehicles_in_intersection, intersection)

    def has_required_inputs(self) -> bool:
        return all([self.latest_image, self.latest_pointcloud, self.latest_objects, self.latest_pose, self.latest_light_msg])

    def check_red_light(self, light_msg) -> bool:
        if hasattr(light_msg, "data") and isinstance(light_msg.data, bool):
            return light_msg.data
        text = str(getattr(light_msg, "data", light_msg)).strip().lower()
        return text in {"red", "r", "1", "true", "stop", "red_light"}

    def read_2d_objects(self, msg) -> List[BoundingBox2D]:
        raw_objects = getattr(msg, "boxes", getattr(msg, "objects", []))
        boxes = []
        for obj in raw_objects:
            bbox = getattr(obj, "stBBox", obj)
            width = int(getattr(bbox, "nWidth", 0))
            height = int(getattr(bbox, "nHeight", 0))
            if width <= 0 or height <= 0:
                continue
            boxes.append(BoundingBox2D(
                x=int(getattr(bbox, "nPosX", 0)),
                y=int(getattr(bbox, "nPosY", 0)),
                width=width,
                height=height,
                obj_id=int(getattr(obj, "bVehId", 0)),
                obj_type=int(getattr(obj, "bVehType", 0)),
                confidence=float(getattr(obj, "bVehConfidence", 0.0)),
            ))
        return boxes

    def estimate_object_positions_lidar(self, boxes: Sequence[BoundingBox2D], cloud_msg) -> List[DetectedVehicle]:
        if not boxes:
            return []

        points_by_box = [[] for _ in boxes]
        for point in pc2.read_points(cloud_msg, field_names=("x", "y", "z"), skip_nans=True):
            lidar_point = np.array([point[0], point[1], point[2], 1.0], dtype=float)
            uv = self.project_lidar_point(lidar_point)
            if uv is None:
                continue
            for index, box in enumerate(boxes):
                if box.contains(uv[0], uv[1]):
                    points_by_box[index].append((point[0], point[1], point[2]))

        vehicles = []
        for box, points in zip(boxes, points_by_box):
            if len(points) < self.min_points_in_box:
                continue
            mean = np.mean(np.array(points, dtype=float), axis=0)
            vehicles.append(DetectedVehicle(box=box, lidar_position=(float(mean[0]), float(mean[1]), float(mean[2]))))
        return vehicles

    def project_lidar_point(self, lidar_point: np.ndarray) -> Optional[Tuple[float, float]]:
        camera_point = self.lidar_to_camera @ lidar_point
        if camera_point[2] <= 0.1:
            return None
        image_point = self.camera_matrix @ camera_point[:3]
        return float(image_point[0] / image_point[2]), float(image_point[1] / image_point[2])

    def to_global_positions(self, vehicles: Sequence[DetectedVehicle], ego_pose: EgoPose) -> List[DetectedVehicle]:
        base_to_map = make_base_to_map_matrix(ego_pose)
        for vehicle in vehicles:
            lidar_point = np.array([*vehicle.lidar_position, 1.0], dtype=float)
            map_point = base_to_map @ self.lidar_to_base @ lidar_point
            vehicle.global_position = (float(map_point[0]), float(map_point[1]), float(map_point[2]))
        return list(vehicles)

    def find_current_intersection(self, ego_pose: EgoPose) -> Optional[IntersectionArea]:
        return self.map_index.find_current_intersection((ego_pose.x, ego_pose.y), self.max_intersection_distance_m)

    def select_vehicles_in_intersection(
        self,
        vehicles: Sequence[DetectedVehicle],
        intersection: Optional[IntersectionArea],
    ) -> List[DetectedVehicle]:
        if intersection is None:
            return []
        return [
            vehicle for vehicle in vehicles
            if vehicle.global_position and intersection.contains((vehicle.global_position[0], vehicle.global_position[1]))
        ]

    def publish_violation_image(
        self,
        image_msg,
        vehicles: Sequence[DetectedVehicle],
        intersection: IntersectionArea,
    ):
        now = rospy.Time.now()
        if not self.should_publish(now, vehicles, intersection):
            return
        out = Image()
        out.header = image_msg.header
        out.height = image_msg.height
        out.width = image_msg.width
        out.encoding = image_msg.encoding
        out.is_bigendian = image_msg.is_bigendian
        out.step = image_msg.step
        out.data = image_msg.data
        self.violation_pub.publish(out)
        self.save_violation_image(image_msg, vehicles, intersection, now)
        rospy.loginfo("Published tailgating image: %d vehicle(s), intersection=%s", len(vehicles), intersection.area_id)

    def save_violation_image(self, image_msg, vehicles: Sequence[DetectedVehicle], intersection: IntersectionArea, stamp):
        if not self.save_dir:
            return
        os.makedirs(self.save_dir, exist_ok=True)
        try:
            import cv2
            cv_image = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="bgr8")
            name = "tailgating_{:.3f}_{}_{}vehicles.jpg".format(
                stamp.to_sec(),
                safe_filename(intersection.area_id),
                len(vehicles),
            )
            cv2.imwrite(os.path.join(self.save_dir, name), cv_image)
        except Exception as exc:
            rospy.logwarn("Failed to save tailgating evidence image: %s", exc)

    def should_publish(self, now, vehicles: Sequence[DetectedVehicle], intersection: IntersectionArea) -> bool:
        published = False
        for vehicle in vehicles:
            key = (intersection.area_id, vehicle.bbox.obj_id, round(vehicle.global_position[0], 1), round(vehicle.global_position[1], 1))
            last = self.sent_object_keys.get(key)
            if last is None or (now - last).to_sec() >= self.object_publish_cooldown_sec:
                self.sent_object_keys[key] = now
                published = True
        return published


def matrix4(values: Sequence[float]) -> np.ndarray:
    arr = np.array(values, dtype=float)
    if arr.size != 16:
        raise ValueError("4x4 matrix parameter must have 16 numbers")
    return arr.reshape(4, 4)


def identity4() -> List[float]:
    return [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def extract_ego_pose(msg) -> EgoPose:
    pose = msg.pose.pose
    q = pose.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return EgoPose(pose.position.x, pose.position.y, pose.position.z, yaw)


def make_base_to_map_matrix(ego_pose: EgoPose) -> np.ndarray:
    c = math.cos(ego_pose.yaw)
    s = math.sin(ego_pose.yaw)
    return np.array([
        [c, -s, 0.0, ego_pose.x],
        [s, c, 0.0, ego_pose.y],
        [0.0, 0.0, 1.0, ego_pose.z],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)


def point_in_polygon(point: Point2D, polygon: Sequence[Point2D]) -> bool:
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = (yi > y) != (yj > y)
        if crosses:
            x_intersect = (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
            if x < x_intersect:
                inside = not inside
        j = i
    return inside


def buffered_bbox_polygon(points: Sequence[Point2D], buffer_m: float) -> List[Point2D]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs) - buffer_m, max(xs) + buffer_m
    min_y, max_y = min(ys) - buffer_m, max(ys) + buffer_m
    return [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y), (min_x, min_y)]


def baegok_junction_id(edge_id: str) -> str:
    return edge_id.rsplit("_", 1)[0]


def compact_intersection_polygon(points: Sequence[Point2D], buffer_m: float) -> List[Point2D]:
    hull = convex_hull(points)
    if len(hull) < 3:
        return buffered_bbox_polygon(points, buffer_m)
    return expand_polygon_from_centroid(hull, buffer_m)


def convex_hull(points: Sequence[Point2D]) -> List[Point2D]:
    unique_points = sorted(set(points))
    if len(unique_points) <= 1:
        return list(unique_points)

    def cross(origin: Point2D, a: Point2D, b: Point2D) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower: List[Point2D] = []
    for point in unique_points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)

    upper: List[Point2D] = []
    for point in reversed(unique_points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)

    hull = lower[:-1] + upper[:-1]
    return hull + [hull[0]]


def expand_polygon_from_centroid(polygon: Sequence[Point2D], buffer_m: float) -> List[Point2D]:
    open_polygon = list(polygon[:-1] if polygon and polygon[0] == polygon[-1] else polygon)
    cx = sum(point[0] for point in open_polygon) / len(open_polygon)
    cy = sum(point[1] for point in open_polygon) / len(open_polygon)
    expanded = []
    for x, y in open_polygon:
        dx = x - cx
        dy = y - cy
        length = math.hypot(dx, dy)
        if length < 1e-6:
            expanded.append((x, y))
        else:
            expanded.append((x + buffer_m * dx / length, y + buffer_m * dy / length))
    return expanded + [expanded[0]]


def merge_overlapping_bbox_areas(areas: Sequence[IntersectionArea]) -> List[IntersectionArea]:
    merged = list(areas)
    changed = True
    while changed:
        changed = False
        next_round: List[IntersectionArea] = []
        for area in merged:
            for index, existing in enumerate(next_round):
                if bboxes_overlap(existing.bbox, area.bbox):
                    next_round[index] = union_bbox_area(existing, area)
                    changed = True
                    break
            else:
                next_round.append(area)
        merged = next_round
    return merged


def bboxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def union_bbox_area(a: IntersectionArea, b: IntersectionArea) -> IntersectionArea:
    min_x = min(a.bbox[0], b.bbox[0])
    min_y = min(a.bbox[1], b.bbox[1])
    max_x = max(a.bbox[2], b.bbox[2])
    max_y = max(a.bbox[3], b.bbox[3])
    polygon = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y), (min_x, min_y)]
    return IntersectionArea(f"{a.area_id}+{b.area_id}"[:80], polygon, "baegok:merged_internal_edges")


def safe_filename(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)[:80]


def lonlat_to_utm52n(lon: float, lat: float) -> Point2D:
    return lonlat_to_utm(lon, lat, zone=52, northern=True)


def lonlat_to_utm(lon: float, lat: float, zone: int, northern: bool = True) -> Point2D:
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)

    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)

    n = a / math.sqrt(1.0 - e2 * math.sin(lat_rad) ** 2)
    t = math.tan(lat_rad) ** 2
    c = ep2 * math.cos(lat_rad) ** 2
    a_term = math.cos(lat_rad) * (lon_rad - lon0)

    m = a * (
        (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat_rad
        - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * lat_rad)
        + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * lat_rad)
        - (35 * e2 ** 3 / 3072) * math.sin(6 * lat_rad)
    )

    easting = k0 * n * (
        a_term + (1 - t + c) * a_term ** 3 / 6
        + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * a_term ** 5 / 120
    ) + 500000.0
    northing = k0 * (
        m + n * math.tan(lat_rad) * (
            a_term ** 2 / 2
            + (5 - t + 9 * c + 4 * c ** 2) * a_term ** 4 / 24
            + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * a_term ** 6 / 720
        )
    )
    if not northern:
        northing += 10000000.0
    return easting, northing


def main():
    rospy.init_node("tailgating_detector")
    node = TailgatingDetectorNode()
    rospy.loginfo("Loaded %d HD-map intersection areas", len(node.map_index.intersections))
    rospy.spin()


if __name__ == "__main__":
    if rospy is None:
        raise RuntimeError("This node must run in a ROS Python environment. Source devel/setup.bash first.")
    main()
