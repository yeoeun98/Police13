#!/usr/bin/env python3
import datetime
import math
import os
import random
import struct
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
import message_filters
from geometry_msgs.msg import Point
from sensor_msgs.msg import CompressedImage, PointCloud2
from std_msgs.msg import ColorRGBA
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray

try:
    from morai_msgs.msg import ObjectStatusList
except ImportError:
    ObjectStatusList = None

try:
    from custom_msgs.msg import BoundingBoxArray, DesignatedLaneViolationsEnforcementData
except ImportError:
    BoundingBoxArray = None
    DesignatedLaneViolationsEnforcementData = None

try:
    from shapely.geometry import LineString
except ImportError:
    LineString = None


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
            if shape_type not in (SimpleShapefile.SHAPE_POLYLINE, SimpleShapefile.SHAPE_POLYLINE_Z, SimpleShapefile.SHAPE_POLYGON_Z):
                records.append([])
                continue
            records.append(SimpleShapefile._parse_parts(content, has_z=shape_type != SimpleShapefile.SHAPE_POLYLINE))
        return records

    @staticmethod
    def _parse_parts(content: bytes, has_z: bool):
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
        self.bus_lanes: List[BusLaneGeometry] = []
        self.all_links: List[MapLinkGeometry] = []
        self.surface_lines: List[MapLinkGeometry] = []
        self.source_file = ""
        self.surface_source_file = ""

    def load(self):
        link_file = self.config.get("link_file", "A2_LINK.shp")
        shp_path = self._find_file(link_file)
        if not shp_path:
            rospy.logwarn("HD map link file not found: %s under %s", link_file, self.hd_map_path)
            return

        self.source_file = shp_path
        self.all_links = self.load_link_geometries(shp_path)
        surface_file = self.config.get("surface_line_file", "B2_SURFACELINEMARK.shp")
        surface_path = self._find_file(surface_file)
        if surface_path:
            self.surface_source_file = surface_path
            self.surface_lines = self.load_link_geometries(surface_path)
        else:
            rospy.logwarn("HD map surface line file not found: %s under %s", surface_file, self.hd_map_path)
            self.surface_lines = self.all_links
        self.bus_lanes = self.extract_bus_lane_geometries()
        if bool(self.config.get("convert_utm_to_local", False)):
            rospy.loginfo(
                "HD map UTM coordinates converted to MORAI local map frame using local_origin_in_global=%s",
                self.config.get("local_origin_in_global", [0.0, 0.0, 0.0]),
            )

    def load_link_geometries(self, shp_path: str) -> List[MapLinkGeometry]:
        links = []
        id_field = str(self.config.get("link_id_field", "ID"))
        for attrs, parts in SimpleShapefile(shp_path).read():
            link_id = str(attrs.get(id_field, attrs.get("ID", "")))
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
        type_names = {str(v).lower() for v in self.config.get("bus_lane_type_names", [])}
        lane_width_m = float(self.config.get("lane_width_m", 3.5))

        lanes = []
        id_field = str(self.config.get("link_id_field", "ID"))
        type_field = str(self.config.get("link_type_field", "LinkType"))
        allow_text_match = bool(self.config.get("allow_attribute_text_match", True))
        for link in self.all_links:
            attrs = link.source_attrs
            lane_id = str(attrs.get(id_field, link.link_id))
            link_type = str(attrs.get(type_field, attrs.get("LinkType", attrs.get("link_type", ""))))
            # TODO(Stage 1): K-city의 정확한 버스전용/지정차로 속성 정의 확인 후 후보 필드를 조정한다.
            attr_text = " ".join(str(v).lower() for v in attrs.values())
            text_match = allow_text_match and any(name in attr_text for name in type_names)
            if lane_id not in link_ids and link_type not in link_types and not text_match:
                continue
            polygon = self._centerline_to_polygon(link.points, lane_width_m)
            if len(polygon) >= 3:
                lanes.append(BusLaneGeometry(lane_id=lane_id, polygon=polygon, centerline=link.points, source_attrs=attrs))
        return lanes

    def make_bus_lane_marker_array(self, frame_id: str) -> MarkerArray:
        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = frame_id
        clear.header.stamp = rospy.Time.now()
        clear.ns = "stage1_hdmap_bus_lane"
        clear.id = 0
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        color = ColorRGBA(0.0, 1.0, 0.2, 0.85)
        for index, lane in enumerate(self.bus_lanes, start=1):
            marker = Marker()
            marker.header.frame_id = frame_id
            marker.header.stamp = rospy.Time.now()
            marker.ns = "stage1_hdmap_bus_lane"
            marker.id = index
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.25
            marker.color = color
            marker.points = [Point(x=float(x), y=float(y), z=0.2) for x, y in lane.polygon]
            if marker.points and not same_xy(marker.points[0], marker.points[-1]):
                marker.points.append(marker.points[0])
            markers.markers.append(marker)
        return markers

    def save_debug_plot(self, save_path: str):
        if not save_path:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig, ax = plt.subplots(figsize=(10, 10))
            for link in self.surface_lines or self.all_links:
                xs = [p[0] for p in link.points]
                ys = [p[1] for p in link.points]
                ax.plot(xs, ys, color="#94a3b8", linewidth=0.25, alpha=0.35)
            for lane in self.bus_lanes:
                xs = [p[0] for p in lane.polygon]
                ys = [p[1] for p in lane.polygon]
                ax.fill(xs, ys, color="#ef4444", alpha=0.6)
                ax.plot(xs, ys, color="white", linewidth=0.8)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title("Stage 1 A2_LINK LinkType bus/designated lane candidates")
            ax.grid(True, linewidth=0.2)
            fig.tight_layout()
            fig.savefig(save_path, dpi=180)
            plt.close(fig)
            rospy.loginfo("Saved HD map debug plot: %s", save_path)
        except Exception as exc:
            rospy.logwarn("Failed to save HD map debug plot: %s", exc)

    def save_debug_html(self, save_path: str):
        if not save_path:
            return
        try:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(self._make_debug_html())
            rospy.loginfo("Saved HD map debug HTML: %s", save_path)
        except Exception as exc:
            rospy.logwarn("Failed to save HD map debug HTML: %s", exc)

    def point_in_bus_lane(self, _x: float, _y: float):
        # TODO(Stage 4): implement point-in-polygon violation judgement.
        return False, None

    def _find_file(self, basename: str) -> Optional[str]:
        direct = os.path.join(self.hd_map_path, basename)
        if os.path.isfile(direct):
            return direct
        for root, _, files in os.walk(self.hd_map_path):
            if basename in files:
                return os.path.join(root, basename)
        return None

    def _centerline_to_polygon(self, points: Sequence[Point2D], width_m: float) -> List[Point2D]:
        if len(points) < 2:
            return []
        if LineString is not None:
            try:
                poly = LineString(points).buffer(width_m * 0.5, cap_style=2, join_style=2)
                return [(float(x), float(y)) for x, y in poly.exterior.coords]
            except Exception:
                pass
        return buffered_centerline_polygon(points, width_m * 0.5)

    def _make_debug_html(self) -> str:
        background_lines = self.surface_lines or self.all_links
        bus_points = [point for lane in self.bus_lanes for point in lane.polygon]
        background_points = [point for line in background_lines for point in line.points]
        # 테스트베드처럼 아직 지정차로가 등록되지 않은 지도도 디버그 HTML을 생성한다.
        focus_points = bus_points or background_points or [(0.0, 0.0), (1.0, 1.0)]
        bus_min_x, bus_min_y, bus_max_x, bus_max_y = bounds_of(focus_points)
        bus_width = max(bus_max_x - bus_min_x, 1.0)
        bus_height = max(bus_max_y - bus_min_y, 1.0)
        context_pad = float(self.config.get("html_context_margin_m", 80.0))
        view_box = f"{bus_min_x - context_pad:.3f} {-bus_max_y - context_pad:.3f} {bus_width + context_pad * 2:.3f} {bus_height + context_pad * 2:.3f}"
        bus_pad = max(bus_width, bus_height) * 0.08
        bus_view_box = f"{bus_min_x - bus_pad:.3f} {-bus_max_y - bus_pad:.3f} {bus_width + bus_pad * 2:.3f} {bus_height + bus_pad * 2:.3f}"

        all_link_svg = []
        for link in background_lines:
            all_link_svg.append(
                f'<polyline class="all-link" points="{svg_points(link.points)}"><title>{escape_html(link.link_id)}</title></polyline>'
            )

        bus_lane_svg = []
        bus_link_svg = []
        for lane in self.bus_lanes:
            attrs = lane.source_attrs
            title = " | ".join([
                f"ID={attrs.get('ID', lane.lane_id)}",
                f"LinkType={attrs.get('LinkType', '')}",
                f"LaneNo={attrs.get('LaneNo', '')}",
            ])
            bus_lane_svg.append(
                f'<polygon class="bus-lane" points="{svg_points(lane.polygon)}"><title>{escape_html(title)}</title></polygon>'
            )
        bus_lane_ids = {lane.lane_id for lane in self.bus_lanes}
        for link in self.all_links:
            if link.link_id in bus_lane_ids:
                bus_link_svg.append(
                    f'<polyline class="bus-link" points="{svg_points(link.points)}"><title>{escape_html(link.link_id)}</title></polyline>'
                )

        return """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Bus Lane HD Map Debug</title>
  <style>
    html, body { margin: 0; height: 100%; font-family: Arial, sans-serif; background: #111827; color: #e5e7eb; }
    .bar { padding: 10px 14px; background: #0f172a; border-bottom: 1px solid #334155; display: flex; gap: 18px; align-items: center; flex-wrap: wrap; }
    .bar strong { color: #fca5a5; }
    .grid { height: calc(100% - 54px); display: grid; grid-template-rows: 1fr 1fr; gap: 8px; padding: 8px; box-sizing: border-box; }
    .panel { min-height: 0; border: 1px solid #334155; background: #020617; position: relative; }
    .label { position: absolute; top: 8px; left: 10px; z-index: 1; background: rgba(15,23,42,0.88); padding: 4px 8px; border-radius: 4px; font-size: 13px; }
    svg { width: 100%; height: 100%; background: #020617; }
    .all-link { fill: none; stroke: #94a3b8; stroke-width: 0.4; opacity: 0.22; vector-effect: non-scaling-stroke; }
    .bus-lane { fill: #ef4444; fill-opacity: 0.72; stroke: #ffffff; stroke-width: 2.6; opacity: 1.0; vector-effect: non-scaling-stroke; }
    .bus-link { fill: none; stroke: #fde047; stroke-width: 5.0; opacity: 1.0; vector-effect: non-scaling-stroke; }
    .bus-lane:hover { fill: #facc15; fill-opacity: 0.9; stroke: #ffffff; stroke-width: 4.0; }
  </style>
</head>
<body>
  <div class="bar">
    <span>전체 SURFACELINEMARK: <strong>__ALL_COUNT__</strong></span>
    <span>지정차로 후보: <strong>__BUS_COUNT__</strong></span>
    <span>후보 조건: <strong>A2_LINK LinkType in __LINK_TYPES__</strong></span>
    <span>마우스를 영역 위에 올리면 ID/LinkType/LaneNo 확인</span>
  </div>
  <div class="grid">
    <div class="panel">
      <div class="label">SURFACELINEMARK + A2_LINK LinkType 후보 차로영역 빨간색 강조</div>
      <svg viewBox="__VIEW_BOX__" xmlns="http://www.w3.org/2000/svg">
        <g transform="scale(1,-1)">
          __ALL_LINKS__
          __BUS_LANES__
          __BUS_LINKS__
        </g>
      </svg>
    </div>
    <div class="panel">
      <div class="label">지정차로 후보 영역 확대</div>
      <svg viewBox="__BUS_VIEW_BOX__" xmlns="http://www.w3.org/2000/svg">
        <g transform="scale(1,-1)">
          __BUS_LANES__
          __BUS_LINKS__
        </g>
      </svg>
    </div>
  </div>
</body>
</html>
""".replace("__ALL_COUNT__", str(len(background_lines))) \
    .replace("__BUS_COUNT__", str(len(self.bus_lanes))) \
    .replace("__LINK_TYPES__", escape_html(str(self.config.get("bus_lane_link_types", [])))) \
    .replace("__VIEW_BOX__", view_box) \
    .replace("__BUS_VIEW_BOX__", bus_view_box) \
    .replace("__ALL_LINKS__", "\n        ".join(all_link_svg)) \
    .replace("__BUS_LANES__", "\n        ".join(bus_lane_svg)) \
    .replace("__BUS_LINKS__", "\n        ".join(bus_link_svg))


class BusLaneViolationNode:
    def __init__(self):
        rospy.init_node("bus_lane_violation_node")
        self.load_params()

        self.latest_raw_lidar_msg = None
        self.latest_lidar_msg = None
        self.latest_image_msg = None
        self.latest_object_msg = None
        self.latest_bbox_msg = None
        self.latest_tf_msg = None
        self.object_count = 0
        self.bbox_count = 0
        self.lidar_bbox_object_count = 0
        self.projection_frame_count = 0
        self.projection_debug_write_count = 0
        self.lidar_input_count = 0
        self.lidar_output_count = 0
        self.lidar_error_count = 0
        self.lidar_first_cloud_logged = False
        self.lidar_last_input_points = 0
        self.lidar_last_output_points = 0
        self.lidar_last_ground_removed = 0
        self.lidar_last_ground_method = "disabled"
        self.lidar_last_z_stats = "n/a"
        self.lidar_projection_calib_logged = False
        self.enforcement_msg_count = 0
        self.violation_confirmations = {}
        self.active_violation_object_ids = set()
        self.violation_last_publish_time = {}

        self.hdmap_loader = HDMapBusLaneLoader(self.hd_map_path, self.hd_map_config)
        self.hdmap_loader.load()
        if self.debug.get("print_loaded_bus_lane_count", True):
            rospy.loginfo(
                "Stage 1 loaded bus/designated lane candidates: %d from %s",
                len(self.hdmap_loader.bus_lanes),
                self.hdmap_loader.source_file,
            )
        if self.debug.get("enable_hdmap_plot", True):
            self.hdmap_loader.save_debug_plot(self.hd_map_config.get("debug_plot_path", "/tmp/bus_lane_hdmap_debug.png"))
        if self.debug.get("enable_hdmap_html", True):
            self.hdmap_loader.save_debug_html(self.hd_map_config.get("debug_html_path", "/tmp/bus_lane_hdmap_debug.html"))

        self.setup_publishers()
        self.setup_subscribers()
        self.setup_timers()

    def load_params(self):
        self.topics = rospy.get_param("~topics", rospy.get_param("/topics", {}))
        self.debug_topics = rospy.get_param("~debug_topics", rospy.get_param("/debug_topics", {}))
        self.frames = rospy.get_param("~frames", rospy.get_param("/frames", {}))
        self.hd_map_config = rospy.get_param("~hd_map", rospy.get_param("/hd_map", {}))
        self.object_config = rospy.get_param("~object", rospy.get_param("/object", {}))
        self.bbox_object_config = rospy.get_param("~bbox_object", rospy.get_param("/bbox_object", {}))
        self.violation_config = rospy.get_param("~violation", rospy.get_param("/violation", {}))
        self.debug = rospy.get_param("~debug", rospy.get_param("/debug", {}))
        self.projection_config = rospy.get_param("~projection", rospy.get_param("/projection", {}))
        self.lidar_extrinsic_config = rospy.get_param("~lidar_extrinsic", rospy.get_param("/lidar_extrinsic", {}))
        self.lidar_projection_config = rospy.get_param("~lidar_projection", rospy.get_param("/lidar_projection", {}))
        self.lidar_preprocess_config = rospy.get_param("~lidar_preprocess", rospy.get_param("/lidar_preprocess", {}))
        self.sync_config = rospy.get_param("~sync", rospy.get_param("/sync", {}))
        self.hd_map_path = self.hd_map_config.get("path", "/home/yeoh/Police13/HD-Map/K-city-20260512T090209Z-3-001/K-city")
        self.map_frame = self.frames.get("map", "map")
        self.camera_frame = self.projection_config.get("camera_frame", self.frames.get("camera", "Camera-4"))
        self.sync_enabled = bool(self.sync_config.get("enabled", True))
        self.sync_slop_sec = float(self.sync_config.get("slop_sec", 0.10))
        self.sync_queue_size = int(self.sync_config.get("queue_size", 20))
        self.load_lidar_preprocess_params()

    def load_lidar_preprocess_params(self):
        cfg = self.lidar_preprocess_config
        self.lidar_preprocess_enabled = bool(cfg.get("enabled", True))
        self.lidar_forward_axis = str(cfg.get("forward_axis", "x")).lower()
        self.lidar_min_forward_m = float(cfg.get("min_forward_m", 0.0))
        self.lidar_skip_nans = bool(cfg.get("skip_nans", True))

        ground_cfg = cfg.get("ground_filter", {})
        self.lidar_ground_enabled = bool(ground_cfg.get("enabled", True))
        self.lidar_ground_method = str(ground_cfg.get("method", "height")).lower()
        self.lidar_height_min_z_m = float(ground_cfg.get("height_min_z_m", 0.35))
        self.lidar_use_mount_correction = bool(ground_cfg.get("use_mount_correction", True))
        self.lidar_mount_roll_rad = math.radians(float(ground_cfg.get("mount_roll_deg", 0.0)))
        self.lidar_mount_pitch_rad = math.radians(float(ground_cfg.get("mount_pitch_deg", 0.0)))
        self.lidar_mount_yaw_rad = math.radians(float(ground_cfg.get("mount_yaw_deg", 0.0)))
        self.lidar_ground_distance_m = float(ground_cfg.get("plane_distance_m", 0.18))
        self.lidar_ground_ransac_iterations = int(ground_cfg.get("ransac_iterations", 80))
        self.lidar_ground_min_inliers = int(ground_cfg.get("min_inliers", 120))
        self.lidar_ground_max_plane_tilt_deg = float(ground_cfg.get("max_plane_tilt_deg", 12.0))
        self.lidar_ground_candidate_min_z = float(ground_cfg.get("candidate_min_z_m", -3.0))
        self.lidar_ground_candidate_max_z = float(ground_cfg.get("candidate_max_z_m", 0.6))
        self.lidar_ground_fallback_max_z = float(ground_cfg.get("fallback_max_z_m", -1.25))

    def setup_publishers(self):
        self.debug_lidar_pub = rospy.Publisher(self.debug_topics.get("lidar", "/debug/bus_lane/input_lidar"), PointCloud2, queue_size=1)
        self.debug_image_pub = rospy.Publisher(self.debug_topics.get("image_compressed", "/debug/bus_lane/input_image/compressed"), CompressedImage, queue_size=1)
        self.image_object_bboxes_pub = rospy.Publisher(
            self.debug_topics.get("image_object_bboxes_compressed", "/debug/bus_lane/image_object_bboxes/compressed"),
            CompressedImage,
            queue_size=1,
        )
        self.image_bbox_lidar_points_pub = rospy.Publisher(
            self.debug_topics.get("image_bbox_lidar_points_compressed", "/debug/bus_lane/image_bbox_lidar_points/compressed"),
            CompressedImage,
            queue_size=1,
        )
        self.image_lane_projection_pub = rospy.Publisher(
            self.debug_topics.get("image_lane_projection_compressed", "/debug/bus_lane/image_lane_projection/compressed"),
            CompressedImage,
            queue_size=1,
        )
        self.image_lidar_projection_pub = rospy.Publisher(
            self.debug_topics.get("image_lidar_projection_compressed", "/debug/bus_lane/image_lidar_projection/compressed"),
            CompressedImage,
            queue_size=1,
        )
        self.object_marker_pub = rospy.Publisher(self.debug_topics.get("object_marker", "/debug/bus_lane/input_objects_marker"), MarkerArray, queue_size=1)
        self.hdmap_marker_pub = rospy.Publisher(self.debug_topics.get("hdmap_bus_lane_marker", "/debug/bus_lane/hdmap_bus_lane_marker"), MarkerArray, queue_size=1, latch=True)
        self.enforcement_pub = None
        if DesignatedLaneViolationsEnforcementData is not None:
            self.enforcement_pub = rospy.Publisher(
                self.topics.get("enforcement_output", "/enforcement/designated_lane"),
                DesignatedLaneViolationsEnforcementData,
                queue_size=10,
            )
        else:
            rospy.logwarn("Designated-lane enforcement message is unavailable; enforcement output disabled")

    def setup_subscribers(self):
        object_msg_type = self.object_config.get("message_type", "morai_msgs/ObjectStatusList")
        object_source = str(self.bbox_object_config.get("object_source", "bbox_lidar")).lower()
        object_cls = None
        try:
            object_cls = self._resolve_object_message_type(object_msg_type)
        except RuntimeError:
            if object_source != "bbox_lidar":
                raise
            rospy.logwarn("MORAI object message is unavailable; continuing with bbox+lidar object source")
        if object_cls is not None:
            rospy.loginfo("Stage 1 object topic type: %s", getattr(object_cls, "_type", object_cls.__name__))
        rospy.loginfo(
            "Bus lane lidar preprocess: input=%s enabled=%s forward_rule=%s>=%.2fm ground_enabled=%s ground_method=%s",
            self.topics.get("lidar", "/velodyne_points"),
            self.lidar_preprocess_enabled,
            self.lidar_forward_axis,
            self.lidar_min_forward_m,
            self.lidar_ground_enabled,
            self.lidar_ground_method,
        )

        if object_cls is not None:
            rospy.Subscriber(self.topics.get("object", "/Object_topic"), object_cls, self.object_callback, queue_size=1)
        if self.sync_enabled and bool(self.bbox_object_config.get("enabled", True)) and BoundingBoxArray is not None:
            self.setup_synchronized_subscribers()
        else:
            rospy.Subscriber(self.topics.get("lidar", "/velodyne_points"), PointCloud2, self.lidar_callback, queue_size=1)
            rospy.Subscriber(self.topics.get("image", "/image_jpeg/compressed"), CompressedImage, self.image_callback, queue_size=1)
            if BoundingBoxArray is None:
                rospy.logwarn("custom_msgs/BoundingBoxArray is unavailable; bbox+lidar object mode disabled")
            else:
                rospy.Subscriber(
                    self.topics.get("bbox", "/perception/object_bboxes"),
                    BoundingBoxArray,
                    self.bbox_callback,
                    queue_size=1,
                )
        rospy.Subscriber(self.topics.get("tf", "/tf"), TFMessage, self.tf_callback, queue_size=10)

    def setup_synchronized_subscribers(self):
        image_topic = self.topics.get("image", "/image_jpeg/compressed")
        lidar_topic = self.topics.get("lidar", "/velodyne_points")
        bbox_topic = self.topics.get("bbox", "/perception/object_bboxes")
        self.sync_image_sub = message_filters.Subscriber(image_topic, CompressedImage)
        self.sync_lidar_sub = message_filters.Subscriber(lidar_topic, PointCloud2)
        self.sync_bbox_sub = message_filters.Subscriber(bbox_topic, BoundingBoxArray)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.sync_image_sub, self.sync_lidar_sub, self.sync_bbox_sub],
            queue_size=self.sync_queue_size,
            slop=self.sync_slop_sec,
            allow_headerless=False,
        )
        self.sync.registerCallback(self.synced_sensor_callback)
        rospy.loginfo(
            "Bus lane synchronized input enabled: image=%s lidar=%s bbox=%s slop=%.3fs queue=%d",
            image_topic,
            lidar_topic,
            bbox_topic,
            self.sync_slop_sec,
            self.sync_queue_size,
        )

    def setup_timers(self):
        status_hz = float(self.debug.get("status_print_hz", 1.0))
        if status_hz > 0.0:
            rospy.Timer(rospy.Duration(1.0 / status_hz), self.publish_status_timer)
        if self.debug.get("enable_hdmap_marker", True):
            rospy.Timer(rospy.Duration(1.0), self.publish_hdmap_marker_timer)

    def lidar_callback(self, msg):
        self.latest_raw_lidar_msg = msg
        try:
            self.latest_lidar_msg = self.preprocess_lidar_msg(msg) if self.lidar_preprocess_enabled else msg
        except Exception as exc:
            self.lidar_error_count += 1
            self.latest_lidar_msg = msg
            rospy.logerr_throttle(1.0, "Bus lane lidar preprocess failed; using raw cloud: %s\n%s", exc, traceback.format_exc())
        if self.debug.get("enable_republish", True):
            self.debug_lidar_pub.publish(self.latest_lidar_msg)

    def synced_sensor_callback(self, image_msg, lidar_msg, bbox_msg):
        self.latest_raw_lidar_msg = lidar_msg
        self.latest_bbox_msg = bbox_msg
        self.bbox_count = len(read_bbox_objects(bbox_msg))
        try:
            self.latest_lidar_msg = self.preprocess_lidar_msg(lidar_msg) if self.lidar_preprocess_enabled else lidar_msg
        except Exception as exc:
            self.lidar_error_count += 1
            self.latest_lidar_msg = lidar_msg
            rospy.logerr_throttle(1.0, "Bus lane synced lidar preprocess failed; using raw cloud: %s\n%s", exc, traceback.format_exc())
        if self.debug.get("enable_republish", True):
            self.debug_lidar_pub.publish(self.latest_lidar_msg)

        dt_lidar = abs((image_msg.header.stamp - lidar_msg.header.stamp).to_sec())
        dt_bbox = abs((image_msg.header.stamp - bbox_msg.header.stamp).to_sec())
        rospy.loginfo_throttle(
            2.0,
            "synced_sensor_set: dt_image_lidar=%.3fs dt_image_bbox=%.3fs slop=%.3fs bbox_count=%d",
            dt_lidar,
            dt_bbox,
            self.sync_slop_sec,
            self.bbox_count,
        )
        self.image_callback(image_msg)

    def image_callback(self, msg):
        self.latest_image_msg = msg
        if self.debug.get("enable_republish", True):
            self.debug_image_pub.publish(msg)
        if self.debug.get("enable_image_object_bboxes", True):
            try:
                bbox_image = self.make_object_bbox_debug_image(msg)
            except Exception as exc:
                rospy.logerr_throttle(1.0, "Object bbox image callback failed: %s\n%s", exc, traceback.format_exc())
                bbox_image = self.make_projection_error_image(msg, "bbox image exception")
            if bbox_image is not None:
                self.image_object_bboxes_pub.publish(bbox_image)
                rospy.loginfo_throttle(2.0, "Published object bbox image: %s", self.image_object_bboxes_pub.resolved_name)
        if self.debug.get("enable_image_bbox_lidar_points", True):
            try:
                bbox_lidar_image = self.make_bbox_lidar_points_debug_image(msg)
            except Exception as exc:
                rospy.logerr_throttle(1.0, "BBox lidar points image callback failed: %s\n%s", exc, traceback.format_exc())
                bbox_lidar_image = self.make_projection_error_image(msg, "bbox lidar points exception")
            if bbox_lidar_image is not None:
                self.image_bbox_lidar_points_pub.publish(bbox_lidar_image)
                rospy.loginfo_throttle(2.0, "Published bbox lidar points image: %s", self.image_bbox_lidar_points_pub.resolved_name)
        if self.debug.get("enable_image_lane_projection", True):
            try:
                projected = self.make_lane_projection_image(msg)
            except Exception as exc:
                rospy.logerr_throttle(1.0, "Lane projection image callback failed: %s\n%s", exc, traceback.format_exc())
                projected = self.make_projection_error_image(msg, "projection exception")
            if projected is not None:
                self.image_lane_projection_pub.publish(projected)
                rospy.loginfo_throttle(2.0, "Published lane projection image: %s", self.image_lane_projection_pub.resolved_name)
            else:
                rospy.logwarn_throttle(1.0, "Lane projection returned None; no projected image published")
        if self.debug.get("enable_image_lidar_projection", True):
            try:
                lidar_projected = self.make_lidar_projection_image(msg)
            except Exception as exc:
                rospy.logerr_throttle(1.0, "Lidar projection image callback failed: %s\n%s", exc, traceback.format_exc())
                lidar_projected = self.make_projection_error_image(msg, "lidar projection exception")
            if lidar_projected is not None:
                self.image_lidar_projection_pub.publish(lidar_projected)
                rospy.loginfo_throttle(2.0, "Published lidar projection image: %s", self.image_lidar_projection_pub.resolved_name)

    def object_callback(self, msg):
        self.latest_object_msg = msg
        self.object_count = len(self.read_morai_object_points(msg))
        if self.debug.get("enable_object_marker", True):
            self.object_marker_pub.publish(self.make_object_marker_array(msg))

    def bbox_callback(self, msg):
        self.latest_bbox_msg = msg
        self.bbox_count = len(read_bbox_objects(msg))

    def tf_callback(self, msg):
        self.latest_tf_msg = msg
        if not hasattr(self, "tf_edges"):
            self.tf_edges = {}
        for transform in getattr(msg, "transforms", []):
            parent = strip_slash(transform.header.frame_id)
            child = strip_slash(transform.child_frame_id)
            self.tf_edges[(parent, child)] = transform_to_matrix(transform.transform)

    def publish_hdmap_marker_timer(self, _event):
        self.hdmap_marker_pub.publish(self.hdmap_loader.make_bus_lane_marker_array(self.map_frame))

    def publish_status_timer(self, _event):
        rospy.loginfo(
            "Stage1 status | lidar received=%s raw_lidar_msgs=%d lidar_points=%d->%d lidar_ground_removed=%d lidar_ground_method=%s lidar_z_stats=%s lidar_errors=%d image received=%s object received=%s bbox received=%s bbox_count=%d lidar_bbox_objects=%d tf received=%s object_count=%d loaded_bus_lane_count=%d",
            self.latest_lidar_msg is not None,
            self.lidar_input_count,
            self.lidar_last_input_points,
            self.lidar_last_output_points,
            self.lidar_last_ground_removed,
            self.lidar_last_ground_method,
            self.lidar_last_z_stats,
            self.lidar_error_count,
            self.latest_image_msg is not None,
            self.latest_object_msg is not None,
            self.latest_bbox_msg is not None,
            self.bbox_count,
            self.lidar_bbox_object_count,
            self.latest_tf_msg is not None,
            self.object_count,
            len(self.hdmap_loader.bus_lanes),
        )

    def publish_debug_inputs(self):
        # Stage 1 republish is performed directly in callbacks.
        pass

    def preprocess_lidar_msg(self, msg: PointCloud2) -> PointCloud2:
        self.lidar_input_count += 1
        field_names = [field.name for field in msg.fields]
        if not self.lidar_first_cloud_logged:
            self.lidar_first_cloud_logged = True
            rospy.loginfo(
                "Bus lane first lidar cloud: frame_id=%s stamp=%.6f width=%d height=%d point_step=%d fields=%s",
                msg.header.frame_id,
                msg.header.stamp.to_sec(),
                msg.width,
                msg.height,
                msg.point_step,
                field_names,
            )

        if self.lidar_forward_axis not in field_names:
            rospy.logwarn_throttle(
                2.0,
                "Bus lane lidar preprocess skipped: forward_axis=%s not found in fields=%s",
                self.lidar_forward_axis,
                field_names,
            )
            self.lidar_last_input_points = 0
            self.lidar_last_output_points = 0
            self.lidar_last_ground_removed = 0
            self.lidar_last_ground_method = "missing_forward_axis"
            return msg

        axis_index = field_names.index(self.lidar_forward_axis)
        points_out = []
        input_points = 0
        for point in pc2.read_points(msg, field_names=field_names, skip_nans=self.lidar_skip_nans):
            input_points += 1
            if float(point[axis_index]) >= self.lidar_min_forward_m:
                points_out.append(point)

        rear_filtered_count = len(points_out)
        can_remove_ground = self.lidar_ground_enabled and all(name in field_names for name in ("x", "y", "z"))
        if can_remove_ground:
            if self.lidar_ground_method == "height":
                points_out, method = self.remove_lidar_ground_by_height(points_out, field_names)
            else:
                points_out, method = self.remove_lidar_ground_by_ransac(points_out, field_names)
            self.lidar_last_ground_method = method
            self.lidar_last_ground_removed = rear_filtered_count - len(points_out)
        else:
            if self.lidar_ground_enabled:
                rospy.logwarn_throttle(
                    2.0,
                    "Bus lane lidar ground removal skipped: x/y/z fields are required, fields=%s",
                    field_names,
                )
            self.lidar_last_ground_method = "disabled"
            self.lidar_last_ground_removed = 0

        out = pc2.create_cloud(msg.header, msg.fields, points_out)
        out.is_dense = msg.is_dense and self.lidar_skip_nans
        self.lidar_output_count += 1
        self.lidar_last_input_points = input_points
        self.lidar_last_output_points = len(points_out)
        return out

    def remove_lidar_ground_by_height(self, points, field_names):
        if not points:
            return points, "height_empty"
        x_index = field_names.index("x")
        y_index = field_names.index("y")
        z_index = field_names.index("z")
        filtered = []
        leveled_z_values = []
        for point in points:
            _, _, leveled_z = self.rotate_lidar_to_level_frame(
                float(point[x_index]),
                float(point[y_index]),
                float(point[z_index]),
            )
            leveled_z_values.append(leveled_z)
            if leveled_z > self.lidar_height_min_z_m:
                filtered.append(point)
        method = "height_leveled(z>%.2f)" if self.lidar_use_mount_correction else "height_raw(z>%.2f)"
        self.lidar_last_z_stats = summarize_values(leveled_z_values)
        return filtered, method % self.lidar_height_min_z_m

    def remove_lidar_ground_by_ransac(self, points, field_names):
        if not points:
            return points, "ransac_empty"
        x_index = field_names.index("x")
        y_index = field_names.index("y")
        z_index = field_names.index("z")
        leveled = []
        candidates = []
        for idx, point in enumerate(points):
            xyz = self.rotate_lidar_to_level_frame(
                float(point[x_index]),
                float(point[y_index]),
                float(point[z_index]),
            )
            leveled.append(xyz)
            if self.lidar_ground_candidate_min_z <= xyz[2] <= self.lidar_ground_candidate_max_z:
                candidates.append((idx, xyz))
        self.lidar_last_z_stats = summarize_values([xyz[2] for xyz in leveled])

        best_plane = None
        best_inliers = 0
        min_normal_z = math.cos(math.radians(self.lidar_ground_max_plane_tilt_deg))
        if len(candidates) >= 3:
            rng = random.Random(17)
            for _ in range(max(1, self.lidar_ground_ransac_iterations)):
                sample = rng.sample(candidates, 3)
                plane = fit_plane_from_three(sample[0][1], sample[1][1], sample[2][1])
                if plane is None or plane[2] < min_normal_z:
                    continue
                inliers = 0
                for _, xyz in candidates:
                    if plane_distance(plane, xyz) <= self.lidar_ground_distance_m:
                        inliers += 1
                if inliers > best_inliers:
                    best_inliers = inliers
                    best_plane = plane

        if best_plane is not None and best_inliers >= self.lidar_ground_min_inliers:
            filtered = [
                point
                for point, xyz in zip(points, leveled)
                if plane_distance(best_plane, xyz) > self.lidar_ground_distance_m
            ]
            return filtered, "ransac_plane(inliers=%d)" % best_inliers

        filtered = [point for point, xyz in zip(points, leveled) if xyz[2] > self.lidar_ground_fallback_max_z]
        return filtered, "ransac_fallback_z(inliers=%d)" % best_inliers

    def rotate_lidar_to_level_frame(self, x: float, y: float, z: float):
        if not self.lidar_use_mount_correction:
            return x, y, z
        cr = math.cos(self.lidar_mount_roll_rad)
        sr = math.sin(self.lidar_mount_roll_rad)
        cp = math.cos(self.lidar_mount_pitch_rad)
        sp = math.sin(self.lidar_mount_pitch_rad)
        cy = math.cos(self.lidar_mount_yaw_rad)
        sy = math.sin(self.lidar_mount_yaw_rad)

        x1 = x
        y1 = cr * y - sr * z
        z1 = sr * y + cr * z

        x2 = cp * x1 + sp * z1
        y2 = y1
        z2 = -sp * x1 + cp * z1

        return cy * x2 - sy * y2, sy * x2 + cy * y2, z2

    def make_object_marker_array(self, msg) -> MarkerArray:
        markers = MarkerArray()
        clear = Marker()
        clear.header.frame_id = self.map_frame
        clear.header.stamp = rospy.Time.now()
        clear.ns = "stage1_objects"
        clear.id = 0
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        color = ColorRGBA(1.0, 0.3, 0.1, 0.9)
        for index, (_obj_id, x, y, z) in enumerate(self.read_morai_object_points(msg), start=1):
            marker = Marker()
            marker.header.frame_id = self.map_frame
            marker.header.stamp = rospy.Time.now()
            marker.ns = "stage1_objects"
            marker.id = index
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = x
            marker.pose.position.y = y
            marker.pose.position.z = z + 0.8
            marker.pose.orientation.w = 1.0
            marker.scale.x = 1.2
            marker.scale.y = 1.2
            marker.scale.z = 1.2
            marker.color = color
            markers.markers.append(marker)
        return markers

    def read_morai_object_points(self, msg):
        points = []
        for obj in self.read_morai_objects(msg):
            x, y, z = obj["point"]
            points.append((obj["id"], x, y, z))
        return points

    def read_morai_objects(self, msg):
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
                obj_id = str(getattr(obj, "unique_id", f"{group_name}_{index}"))
                size = getattr(obj, "size", None)
                name = read_object_name(obj, fallback=obj_id)
                objects.append({
                    "id": obj_id,
                    "name": name,
                    "group": group_name,
                    "type": str(getattr(obj, "type", group_name)),
                    "heading": to_float(getattr(obj, "heading", 0.0), 0.0),
                    "velocity": vector_magnitude(getattr(obj, "velocity", 0.0)),
                    "size": [
                        to_float(getattr(size, "x", 0.0), 0.0) if size is not None else 0.0,
                        to_float(getattr(size, "y", 0.0), 0.0) if size is not None else 0.0,
                        to_float(getattr(size, "z", 0.0), 0.0) if size is not None else 0.0,
                    ],
                    "point": (float(pos.x), float(pos.y), float(pos.z)),
                })
        return object_points_to_map_frame(objects, self.hd_map_config)

    def TODO_stage2_visualize_ego_and_bus_lane(self):
        # TODO(Stage 2): visualize ego pose/heading with bus lane geometries.
        pass

    def TODO_stage3_project_objects_to_image(self):
        # TODO(Stage 3): project object global positions to camera image.
        pass

    def make_lane_projection_image(self, image_msg):
        image = decode_compressed_image(image_msg)
        if image is None:
            rospy.logwarn_throttle(2.0, "Lane projection failed to decode image")
            return None
        if not hasattr(self, "tf_edges"):
            rospy.logwarn_throttle(2.0, "Lane projection waiting for /tf")
            return encode_debug_image(image_msg, image, "waiting for /tf")
        map_to_vehicle = self.lookup_transform_matrix(self.map_frame, self.frames.get("base", "base_link"))
        if map_to_vehicle is None:
            rospy.logwarn_throttle(2.0, "Lane projection needs TF path %s -> %s", self.map_frame, self.frames.get("base", "base_link"))
            return encode_debug_image(image_msg, image, "missing TF {} -> {}".format(self.map_frame, self.frames.get("base", "base_link")))
        camera_position = self.camera_position_in_vehicle()

        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        self.maybe_save_projection_debug_text(image_msg, image, map_to_vehicle, camera_position, vehicle_to_camera_rotation)
        draw_lane_projection(
            image,
            self.hdmap_loader.bus_lanes,
            map_to_vehicle,
            camera_position,
            vehicle_to_camera_rotation,
            self.projection_config,
        )
        object_count = 0
        visible_objects = 0
        projected_objects = []
        object_source = str(self.bbox_object_config.get("object_source", "bbox_lidar")).lower()
        if object_source == "bbox_lidar":
            objects = self.estimate_bbox_objects_from_lidar(image.shape[1], image.shape[0], map_to_vehicle)
            object_count = len(objects)
            self.lidar_bbox_object_count = object_count
            projected_objects = objects
            apply_object_visibility_filter(projected_objects, self.projection_config)
            if bool(self.violation_config.get("judge_in_image_projection", False)):
                mark_bus_lane_violations_by_image_projection(
                    projected_objects,
                    self.hdmap_loader.bus_lanes,
                    self.violation_config,
                    map_to_vehicle,
                    camera_position,
                    vehicle_to_camera_rotation,
                    self.projection_config,
                    image.shape[1],
                    image.shape[0],
                )
            else:
                mark_bus_lane_violations(projected_objects, self.hdmap_loader.bus_lanes, self.violation_config, map_to_vehicle)
            violation_count = sum(1 for obj in projected_objects if obj.get("bus_lane_violation", False))
            visible_objects = draw_projected_objects(image, projected_objects, self.projection_config)
            if violation_count:
                draw_violation_banner(image, violation_count)
                rospy.logwarn_throttle(1.0, "BUS LANE VIOLATION: %d lidar-bbox object(s) on bus lane", violation_count)
        elif self.latest_object_msg is not None:
            objects = self.read_morai_objects(self.latest_object_msg)
            object_count = len(objects)
            projected_objects = project_objects(
                objects,
                map_to_vehicle,
                camera_position,
                vehicle_to_camera_rotation,
                self.projection_config,
                image.shape[1],
                image.shape[0],
            )
            apply_object_visibility_filter(projected_objects, self.projection_config)
            if bool(self.violation_config.get("judge_in_image_projection", False)):
                mark_bus_lane_violations_by_image_projection(
                    projected_objects,
                    self.hdmap_loader.bus_lanes,
                    self.violation_config,
                    map_to_vehicle,
                    camera_position,
                    vehicle_to_camera_rotation,
                    self.projection_config,
                    image.shape[1],
                    image.shape[0],
                )
            else:
                mark_bus_lane_violations(projected_objects, self.hdmap_loader.bus_lanes, self.violation_config, map_to_vehicle)
            violation_count = sum(1 for obj in projected_objects if obj.get("bus_lane_violation", False))
            visible_objects = draw_projected_objects(image, projected_objects, self.projection_config)
            if violation_count:
                draw_violation_banner(image, violation_count)
                rospy.logwarn_throttle(1.0, "BUS LANE VIOLATION: %d target object(s) on bus lane", violation_count)
        else:
            violation_count = 0
        self.publish_designated_lane_enforcement_events(projected_objects, image_msg.header.stamp)
        cv2.putText(
            image,
            "objects={} visible={} violations={}".format(object_count, visible_objects, violation_count),
            (10, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        out = CompressedImage()
        out.header = image_msg.header
        out.format = "jpeg"
        out.data = encoded.tobytes()
        return out

    def publish_designated_lane_enforcement_events(self, objects, stamp):
        if self.enforcement_pub is None:
            return
        now = stamp if stamp is not None and not stamp.is_zero() else rospy.Time.now()
        confirm_count = max(1, int(self.violation_config.get("confirm_count", 3)))
        cooldown = max(0.0, float(self.violation_config.get("cooldown_time", 3.0)))
        violating_ids = set()
        for obj in objects:
            if not bool(obj.get("bus_lane_violation", False)):
                continue
            object_id = str(obj.get("id", "unknown"))
            violating_ids.add(object_id)
            count = self.violation_confirmations.get(object_id, 0) + 1
            self.violation_confirmations[object_id] = count
            if count < confirm_count or object_id in self.active_violation_object_ids:
                continue
            last = self.violation_last_publish_time.get(object_id)
            if last is not None and (now - last).to_sec() < cooldown:
                continue
            msg = make_designated_lane_enforcement_message(
                obj,
                now,
                self.enforcement_msg_count,
                self.violation_config.get("message", {}),
            )
            self.enforcement_pub.publish(msg)
            self.enforcement_msg_count = (self.enforcement_msg_count + 1) % 1000000001
            self.violation_last_publish_time[object_id] = now
            self.active_violation_object_ids.add(object_id)
            rospy.logwarn("Published designated-lane enforcement event: object=%s topic=%s", object_id, self.enforcement_pub.resolved_name)

        cleared_ids = self.active_violation_object_ids - violating_ids
        self.active_violation_object_ids.difference_update(cleared_ids)
        for object_id in list(self.violation_confirmations):
            if object_id not in violating_ids:
                self.violation_confirmations.pop(object_id, None)

    def make_projection_error_image(self, image_msg, text: str):
        image = decode_compressed_image(image_msg)
        if image is None:
            return None
        return encode_debug_image(image_msg, image, text)

    def make_object_bbox_debug_image(self, image_msg):
        image = decode_compressed_image(image_msg)
        if image is None:
            rospy.logwarn_throttle(2.0, "Object bbox debug failed to decode image")
            return None
        if self.latest_bbox_msg is None:
            return encode_debug_image(image_msg, image, "waiting for {}".format(self.topics.get("bbox", "/perception/object_bboxes")))

        boxes = read_bbox_objects(self.latest_bbox_msg)
        draw_bbox_debug_image(image, boxes)
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        out = CompressedImage()
        out.header = image_msg.header
        out.format = "jpeg"
        out.data = encoded.tobytes()
        return out

    def make_bbox_lidar_points_debug_image(self, image_msg):
        image = decode_compressed_image(image_msg)
        if image is None:
            rospy.logwarn_throttle(2.0, "BBox lidar points debug failed to decode image")
            return None
        if self.latest_bbox_msg is None:
            return encode_debug_image(image_msg, image, "waiting for {}".format(self.topics.get("bbox", "/perception/object_bboxes")))
        if self.latest_lidar_msg is None:
            return encode_debug_image(image_msg, image, "waiting for preprocessed lidar")

        boxes = read_bbox_objects(self.latest_bbox_msg)
        if not boxes:
            draw_bbox_lidar_points_debug_image(image, [], [], "boxes=0 matched_points=0")
            return encode_plain_debug_image(image_msg, image)

        lidar_frame = strip_slash(self.latest_lidar_msg.header.frame_id)
        base_frame = strip_slash(self.frames.get("base", "base_link"))
        lidar_to_vehicle, _source = self.lidar_to_vehicle_matrix(lidar_frame, base_frame)
        if lidar_to_vehicle is None:
            return encode_debug_image(image_msg, image, "missing lidar extrinsic {} -> {}".format(lidar_frame, base_frame))

        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        fx, fy, cx, cy = camera_intrinsics(image.shape[1], image.shape[0], self.projection_config)
        min_depth = float(self.lidar_projection_config.get("min_depth_m", 0.2))
        max_depth = float(self.lidar_projection_config.get("max_depth_m", 120.0))
        bbox_padding = int(self.bbox_object_config.get("bbox_padding_px", 0))
        max_points = max(1, int(self.bbox_object_config.get("max_lidar_points", 50000)))

        matches_by_box, projected_count, sampled_count = collect_lidar_points_inside_bboxes(
            cloud_msg=self.latest_lidar_msg,
            boxes=boxes,
            image_width=image.shape[1],
            image_height=image.shape[0],
            lidar_to_vehicle=lidar_to_vehicle,
            camera_position=camera_position,
            vehicle_to_camera_rotation=vehicle_to_camera_rotation,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            min_depth=min_depth,
            max_depth=max_depth,
            bbox_padding=bbox_padding,
            max_points=max_points,
        )
        title = "bbox lidar points | boxes={} projected={} sampled={} matched={}".format(
            len(boxes),
            projected_count,
            sampled_count,
            sum(len(points) for points in matches_by_box),
        )
        draw_bbox_lidar_points_debug_image(image, boxes, matches_by_box, title)
        return encode_plain_debug_image(image_msg, image)

    def make_lidar_projection_image(self, image_msg):
        image = decode_compressed_image(image_msg)
        if image is None:
            rospy.logwarn_throttle(2.0, "Lidar projection failed to decode image")
            return None
        if self.latest_lidar_msg is None:
            return encode_debug_image(image_msg, image, "waiting for preprocessed lidar")
        if not hasattr(self, "tf_edges"):
            return encode_debug_image(image_msg, image, "waiting for /tf")

        lidar_frame = strip_slash(self.latest_lidar_msg.header.frame_id)
        base_frame = strip_slash(self.frames.get("base", "base_link"))
        lidar_to_vehicle, lidar_calib_source = self.lidar_to_vehicle_matrix(lidar_frame, base_frame)
        if lidar_to_vehicle is None:
            rospy.logwarn_throttle(2.0, "Lidar projection needs lidar extrinsic or TF path %s -> %s", lidar_frame, base_frame)
            return encode_debug_image(image_msg, image, "missing lidar extrinsic {} -> {}".format(lidar_frame, base_frame))

        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        if not self.lidar_projection_calib_logged:
            self.lidar_projection_calib_logged = True
            fx, fy, cx, cy = camera_intrinsics(image.shape[1], image.shape[0], self.projection_config)
            rospy.loginfo(
                "Lidar projection calibration | lidar_frame=%s base_frame=%s camera_frame=%s image=%dx%d fx=%.3f fy=%.3f cx=%.3f cy=%.3f camera_position_vehicle=[%.3f, %.3f, %.3f] lidar_to_vehicle=%s vehicle_to_camera_rotation=%s optical_axis='x=-mount_y,y=-mount_z,z=mount_x'",
                lidar_frame,
                base_frame,
                self.camera_frame,
                image.shape[1],
                image.shape[0],
                fx,
                fy,
                cx,
                cy,
                float(camera_position[0]),
                float(camera_position[1]),
                float(camera_position[2]),
                "{} {}".format(lidar_calib_source, np.array2string(lidar_to_vehicle, precision=3, suppress_small=True)),
                np.array2string(vehicle_to_camera_rotation, precision=3, suppress_small=True),
            )
        stats = draw_lidar_projection(
            image=image,
            cloud_msg=self.latest_lidar_msg,
            lidar_to_vehicle=lidar_to_vehicle,
            camera_position=camera_position,
            vehicle_to_camera_rotation=vehicle_to_camera_rotation,
            projection_config=self.projection_config,
            lidar_projection_config=self.lidar_projection_config,
        )
        cv2.rectangle(image, (0, 34), (min(image.shape[1], 720), 68), (0, 0, 0), -1)
        cv2.putText(
            image,
            "lidar projected={projected}/{sampled} frame={frame}".format(
                projected=stats["projected"],
                sampled=stats["sampled"],
                frame=lidar_frame or "unknown",
            ),
            (10, 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        out = CompressedImage()
        out.header = image_msg.header
        out.format = "jpeg"
        out.data = encoded.tobytes()
        return out

    def estimate_bbox_objects_from_lidar(self, width: int, height: int, map_to_vehicle: np.ndarray):
        if self.latest_bbox_msg is None or self.latest_lidar_msg is None:
            return []
        boxes = read_bbox_objects(self.latest_bbox_msg)
        if not boxes:
            return []

        lidar_frame = strip_slash(self.latest_lidar_msg.header.frame_id)
        base_frame = strip_slash(self.frames.get("base", "base_link"))
        lidar_to_vehicle, _source = self.lidar_to_vehicle_matrix(lidar_frame, base_frame)
        if lidar_to_vehicle is None:
            rospy.logwarn_throttle(2.0, "Cannot estimate bbox object positions: missing lidar extrinsic")
            return []

        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        fx, fy, cx, cy = camera_intrinsics(width, height, self.projection_config)
        min_depth = float(self.lidar_projection_config.get("min_depth_m", 0.2))
        max_depth = float(self.lidar_projection_config.get("max_depth_m", 120.0))
        min_points = int(self.bbox_object_config.get("min_lidar_points_in_bbox", 5))
        bbox_padding = int(self.bbox_object_config.get("bbox_padding_px", 0))
        max_points = max(1, int(self.bbox_object_config.get("max_lidar_points", 50000)))

        matches_by_box, _projected_count, _sampled_count = collect_lidar_points_inside_bboxes(
            cloud_msg=self.latest_lidar_msg,
            boxes=boxes,
            image_width=width,
            image_height=height,
            lidar_to_vehicle=lidar_to_vehicle,
            camera_position=camera_position,
            vehicle_to_camera_rotation=vehicle_to_camera_rotation,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            min_depth=min_depth,
            max_depth=max_depth,
            bbox_padding=bbox_padding,
            max_points=max_points,
        )

        vehicle_to_map = np.linalg.inv(map_to_vehicle)
        objects = []
        for box, matches in zip(boxes, matches_by_box):
            if len(matches) < min_points:
                continue
            points = [match["vehicle"] for match in matches]
            pixels = [match["pixel"] for match in matches]
            vehicle_point = np.median(np.asarray(points, dtype=float), axis=0)
            map_point = (vehicle_to_map @ np.array([vehicle_point[0], vehicle_point[1], vehicle_point[2], 1.0], dtype=float))[:3]
            center_pixel = np.median(np.asarray([[p[0], p[1]] for p in pixels], dtype=float), axis=0) if pixels else None
            vehicle_point_pixel, vehicle_point_optical = project_vehicle_point_to_pixel(
                vehicle_point,
                camera_position,
                vehicle_to_camera_rotation,
                fx,
                fy,
                cx,
                cy,
                width,
                height,
                min_depth,
                max_depth,
            )
            debug = {
                "vehicle": vehicle_point,
                "pixel": [float(center_pixel[0]), float(center_pixel[1])] if center_pixel is not None else None,
                "optical": vehicle_point_optical,
                "in_front": vehicle_point_pixel is not None or float(vehicle_point_optical[2]) > min_depth,
                "in_image": vehicle_point_pixel is not None,
            }
            obj = {
                "id": str(box["id"]),
                "name": self.bbox_object_config.get("default_name", "vehicle"),
                "group": "bbox_lidar",
                "type": str(box.get("type", 0)),
                "heading": 0.0,
                "velocity": 0.0,
                "size": self.projection_config.get("object_default_size_xyz", [4.5, 2.0, 1.7]),
                "point": (float(map_point[0]), float(map_point[1]), float(map_point[2])),
                "vehicle_point": (float(vehicle_point[0]), float(vehicle_point[1]), float(vehicle_point[2])),
                "vehicle_point_pixel": (
                    (float(vehicle_point_pixel[0]), float(vehicle_point_pixel[1])) if vehicle_point_pixel is not None else None
                ),
                "bbox_2d": box["bbox_2d"],
                "debug": debug,
                "vehicle_distance_xy": float(np.linalg.norm(vehicle_point[:2])),
                "lidar_points_in_bbox": len(points),
                "visible_for_judgement": True,
            }
            objects.append(obj)

        rospy.loginfo_throttle(
            1.0,
            "bbox_lidar_objects: boxes=%d valid=%d min_points=%d lidar_frame=%s",
            len(boxes),
            len(objects),
            min_points,
            lidar_frame,
        )
        if objects:
            sample = objects[0]
            rospy.loginfo_throttle(
                1.0,
                "bbox_lidar_object_sample: id=%s bbox=%s vehicle_xyz=(%.2f, %.2f, %.2f) map_xyz=(%.2f, %.2f, %.2f) lidar_points=%d",
                sample.get("id", ""),
                sample.get("bbox_2d"),
                sample["vehicle_point"][0],
                sample["vehicle_point"][1],
                sample["vehicle_point"][2],
                sample["point"][0],
                sample["point"][1],
                sample["point"][2],
                sample.get("lidar_points_in_bbox", 0),
            )
        return objects

    def lidar_to_vehicle_matrix(self, lidar_frame: str, base_frame: str):
        if not bool(self.lidar_extrinsic_config.get("use_tf_lidar_transform", True)):
            return self.manual_lidar_to_vehicle_matrix(), "manual_lidar_extrinsic"

        lidar_to_vehicle = self.lookup_transform_matrix(lidar_frame, base_frame)
        if lidar_to_vehicle is not None:
            return lidar_to_vehicle, "tf"
        if lidar_frame == base_frame or not lidar_frame:
            return np.eye(4, dtype=float), "identity_same_frame"
        if self.lidar_extrinsic_config:
            return self.manual_lidar_to_vehicle_matrix(), "manual_lidar_extrinsic_fallback"
        return None, "missing"

    def manual_lidar_to_vehicle_matrix(self):
        xyz = self.lidar_extrinsic_config.get("position_xyz", [0.0, 0.0, 0.0])
        rot_zyx = self.lidar_extrinsic_config.get("rotation_zyx_deg", [0.0, 0.0, 0.0])
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = eul2rotm_zyx_deg(
            float(rot_zyx[0]),
            float(rot_zyx[1]),
            float(rot_zyx[2]),
        )
        matrix[:3, 3] = np.asarray(xyz, dtype=float)
        return matrix

    def maybe_save_projection_debug_text(
        self,
        image_msg,
        image: np.ndarray,
        map_to_vehicle: np.ndarray,
        camera_position: np.ndarray,
        vehicle_to_camera_rotation: np.ndarray,
    ):
        self.projection_frame_count += 1
        path = self.projection_config.get("debug_text_path", "")
        max_count = int(self.projection_config.get("debug_text_save_count", 0))
        stride = max(1, int(self.projection_config.get("debug_text_frame_stride", 1)))
        if not path or max_count <= 0:
            return
        if self.projection_debug_write_count >= max_count:
            return
        if (self.projection_frame_count - 1) % stride != 0:
            return

        text = build_projection_debug_text(
            image_msg=image_msg,
            image=image,
            lanes=self.hdmap_loader.bus_lanes,
            map_to_vehicle=map_to_vehicle,
            camera_position=camera_position,
            vehicle_to_camera_rotation=vehicle_to_camera_rotation,
            config=self.projection_config,
            map_frame=self.map_frame,
            base_frame=self.frames.get("base", "base_link"),
            camera_frame=self.camera_frame,
            frame_index=self.projection_frame_count,
        )
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        mode = "w" if self.projection_debug_write_count == 0 else "a"
        with open(path, mode, encoding="utf-8") as f:
            f.write(text)
            f.write("\n\n")
        self.projection_debug_write_count += 1
        rospy.loginfo("Saved projection debug text sample %d/%d: %s", self.projection_debug_write_count, max_count, path)

    def lookup_transform_matrix(self, source_frame: str, target_frame: str):
        source = strip_slash(source_frame)
        target = strip_slash(target_frame)
        if source == target:
            return np.eye(4, dtype=float)
        # Stored TF matrix is T_parent_child: point_child -> point_parent.
        parent_to_child = self.tf_edges.get((source, target))
        if parent_to_child is not None:
            return np.linalg.inv(parent_to_child)
        child_to_parent = self.tf_edges.get((target, source))
        if child_to_parent is not None:
            return child_to_parent

        # The current bag has map -> base_link -> Camera-4. Keep this small and explicit for Stage 3 debug.
        base = strip_slash(self.frames.get("base", "base_link"))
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
        if bool(self.projection_config.get("use_tf_camera_translation", True)) and hasattr(self, "tf_edges"):
            base = strip_slash(self.frames.get("base", "base_link"))
            camera = strip_slash(self.camera_frame)
            t_base_camera = self.tf_edges.get((base, camera))
            if t_base_camera is not None:
                return t_base_camera[:3, 3].astype(float)
            t_camera_base = self.tf_edges.get((camera, base))
            if t_camera_base is not None:
                return np.linalg.inv(t_camera_base)[:3, 3].astype(float)
        return np.asarray(self.projection_config.get("camera_position_xyz", [0.0, 0.0, 0.0]), dtype=float)

    def vehicle_to_camera_mount_rotation(self) -> np.ndarray:
        if not bool(self.projection_config.get("use_tf_camera_rotation_correction", True)) or not hasattr(self, "tf_edges"):
            return np.eye(3, dtype=float)
        base = strip_slash(self.frames.get("base", "base_link"))
        camera = strip_slash(self.camera_frame)
        t_base_camera = self.tf_edges.get((base, camera))
        if t_base_camera is not None:
            return t_base_camera[:3, :3].astype(float).T
        t_camera_base = self.tf_edges.get((camera, base))
        if t_camera_base is not None:
            return t_camera_base[:3, :3].astype(float)
        return np.eye(3, dtype=float)

    def TODO_stage4_check_bus_lane_violation(self):
        # TODO(Stage 4): implement bus/designated lane violation judgement.
        pass

    def _resolve_object_message_type(self, msg_type: str):
        if msg_type.endswith("ObjectStatusList"):
            if ObjectStatusList is None:
                raise RuntimeError("morai_msgs/ObjectStatusList is unavailable. Source MORAI ROS workspace first.")
            return ObjectStatusList
        raise RuntimeError("Stage 1 currently supports morai_msgs/ObjectStatusList only")


def same_xy(a: Point, b: Point) -> bool:
    return abs(a.x - b.x) < 1e-6 and abs(a.y - b.y) < 1e-6


def bounds_of(points: Sequence[Point2D]) -> Tuple[float, float, float, float]:
    if not points:
        return 0.0, 0.0, 1.0, 1.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def svg_points(points: Sequence[Point2D]) -> str:
    return " ".join(f"{x:.3f},{y:.3f}" for x, y in points)


def escape_html(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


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


def decode_compressed_image(msg) -> Optional[np.ndarray]:
    try:
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def encode_debug_image(image_msg, image: np.ndarray, text: str):
    height, width = image.shape[:2]
    cv2.rectangle(image, (0, 0), (min(width, 640), 34), (0, 0, 0), -1)
    cv2.putText(
        image,
        "bus_lane_projection: {}".format(text),
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    out = CompressedImage()
    out.header = image_msg.header
    out.format = "jpeg"
    out.data = encoded.tobytes()
    return out


def encode_plain_debug_image(image_msg, image: np.ndarray):
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    out = CompressedImage()
    out.header = image_msg.header
    out.format = "jpeg"
    out.data = encoded.tobytes()
    return out


def draw_lane_projection(
    image: np.ndarray,
    lanes: Sequence[BusLaneGeometry],
    map_to_vehicle: np.ndarray,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    config: Dict,
):
    height, width = image.shape[:2]
    fx, fy, cx, cy = camera_intrinsics(width, height, config)
    lane_z = float(config.get("lane_z_m", 0.0))
    max_lanes = int(config.get("max_lanes", 80))
    outline_thickness = int(config.get("lane_outline_thickness", 4))
    fill_alpha = float(config.get("lane_fill_alpha", 0.22))
    polygon_thickness = int(config.get("polygon_thickness", 8))
    centerline_thickness = int(config.get("centerline_thickness", 12))
    draw_lane_vehicle_vertices = bool(config.get("draw_lane_vehicle_vertices", False))
    lane_label_lanes = int(config.get("lane_vehicle_label_lanes", 3))
    lane_label_points = int(config.get("lane_vehicle_label_points", 4))
    projection_mode = str(config.get("projection_mode", "bbox")).lower()
    draw_centerline = bool(config.get("draw_centerline", False))
    max_projection_distance = float(config.get("max_projection_distance_m", 120.0))
    drawn = 0
    lane_vehicle_lines = []
    for lane in sorted(lanes, key=lambda item: lane_distance_in_vehicle(item, map_to_vehicle, lane_z)):
        if lane_distance_in_vehicle(lane, map_to_vehicle, lane_z) > max_projection_distance:
            continue
        lane_polygon_vehicle = map_points_to_vehicle_points(lane.polygon, lane_z, map_to_vehicle)
        lane_bbox_vehicle = map_points_to_vehicle_points(bbox_corners(lane.polygon), lane_z, map_to_vehicle)
        lane_centerline_vehicle = map_points_to_vehicle_points(lane.centerline, lane_z, map_to_vehicle)
        bbox_pixels = project_vehicle_polyline(
            lane_bbox_vehicle,
            lane_z,
            camera_position,
            vehicle_to_camera_rotation,
            fx,
            fy,
            cx,
            cy,
            width,
            height,
        )
        lane_drawn = False
        if len(bbox_pixels) >= 2:
            draw_projected_polygon_overlay(image, bbox_pixels, fill_alpha, outline_thickness)
            lane_drawn = any(pixel is not None for pixel in bbox_pixels)
        if projection_mode == "polygon":
            polygon_pixels = project_vehicle_polyline(
                lane_polygon_vehicle,
                lane_z,
                camera_position,
                vehicle_to_camera_rotation,
                fx,
                fy,
                cx,
                cy,
                width,
                height,
            )
            if len(polygon_pixels) >= 2:
                draw_projected_segments(image, polygon_pixels, (255, 255, 255), polygon_thickness + 4)
                draw_projected_segments(image, polygon_pixels, (0, 0, 255), polygon_thickness)
                lane_drawn = any(pixel is not None for pixel in polygon_pixels) or lane_drawn
        if draw_centerline:
            center_pixels = project_vehicle_polyline(
                lane_centerline_vehicle,
                lane_z,
                camera_position,
                vehicle_to_camera_rotation,
                fx,
                fy,
                cx,
                cy,
                width,
                height,
            )
            draw_projected_segments(image, center_pixels, (255, 255, 255), centerline_thickness + 4)
            draw_projected_segments(image, center_pixels, (0, 0, 255), centerline_thickness)
            lane_drawn = any(pixel is not None for pixel in center_pixels) or lane_drawn
        if lane_drawn:
            if draw_lane_vehicle_vertices and len(lane_vehicle_lines) < lane_label_lanes:
                label_points = lane.polygon if projection_mode == "polygon" else bbox_corners(lane.polygon)
                lane_vehicle_lines.append(
                    format_lane_vehicle_vertex_line(lane, label_points, lane_z, map_to_vehicle, lane_label_points)
                )
            drawn += 1
            if drawn >= max_lanes:
                break
    header_height = 34 + (22 * len(lane_vehicle_lines) if lane_vehicle_lines else 0)
    cv2.rectangle(image, (0, 0), (min(width, 900), min(height, header_height)), (0, 0, 0), -1)
    cv2.putText(
        image,
        "vehicle-frame HD polygon projection | drawn {} | cam_pos {:.1f},{:.1f},{:.1f}".format(
            drawn,
            float(camera_position[0]),
            float(camera_position[1]),
            float(camera_position[2]),
        ),
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for index, text in enumerate(lane_vehicle_lines):
        cv2.putText(
            image,
            text[:145],
            (10, 48 + index * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


def draw_lidar_projection(
    image: np.ndarray,
    cloud_msg: PointCloud2,
    lidar_to_vehicle: np.ndarray,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    projection_config: Dict,
    lidar_projection_config: Dict,
):
    height, width = image.shape[:2]
    fx, fy, cx, cy = camera_intrinsics(width, height, projection_config)
    field_names = [field.name for field in cloud_msg.fields]
    stats = {"sampled": 0, "projected": 0}
    if not all(name in field_names for name in ("x", "y", "z")):
        return stats

    x_index = field_names.index("x")
    y_index = field_names.index("y")
    z_index = field_names.index("z")
    max_points = max(1, int(lidar_projection_config.get("max_points", 12000)))
    point_radius = max(1, int(lidar_projection_config.get("point_radius", 2)))
    min_depth = float(lidar_projection_config.get("min_depth_m", 0.2))
    max_depth = float(lidar_projection_config.get("max_depth_m", 120.0))
    color_mode = str(lidar_projection_config.get("color_mode", "depth")).lower()

    total_points = int(cloud_msg.width) * int(cloud_msg.height)
    step = max(1, int(math.ceil(total_points / float(max_points)))) if total_points > 0 else 1
    for index, point in enumerate(pc2.read_points(cloud_msg, field_names=field_names, skip_nans=True)):
        if index % step != 0:
            continue
        stats["sampled"] += 1
        p_lidar = np.array([float(point[x_index]), float(point[y_index]), float(point[z_index]), 1.0], dtype=float)
        p_vehicle = (lidar_to_vehicle @ p_lidar)[:3]
        p_camera_shift = p_vehicle - camera_position
        p_camera_mount = vehicle_to_camera_rotation @ p_camera_shift
        p_optical = camera_mount_to_optical(p_camera_mount)
        x_opt, y_opt, z_opt = p_optical
        if z_opt <= min_depth or z_opt > max_depth:
            continue
        u = fx * x_opt / z_opt + cx
        v = fy * y_opt / z_opt + cy
        if not (0 <= u < width and 0 <= v < height):
            continue
        cv2.circle(
            image,
            (int(round(u)), int(round(v))),
            point_radius,
            lidar_projection_color(z_opt, min_depth, max_depth, color_mode),
            -1,
            cv2.LINE_AA,
        )
        stats["projected"] += 1
    return stats


def format_lane_vehicle_vertex_line(
    lane: BusLaneGeometry,
    map_points: Sequence[Point2D],
    z_map: float,
    map_to_vehicle: np.ndarray,
    max_points: int,
) -> str:
    if max_points <= 0:
        return "lane {} vehicle:".format(lane.lane_id)
    points = list(map_points)
    if len(points) > max_points:
        indexes = [round(i * (len(points) - 1) / float(max_points - 1)) for i in range(max_points)] if max_points > 1 else [0]
        points = [points[int(index)] for index in indexes]
    values = []
    for point in points:
        p_map = np.array([float(point[0]), float(point[1]), z_map, 1.0], dtype=float)
        p_vehicle = (map_to_vehicle @ p_map)[:3]
        values.append("({:.1f},{:.1f})".format(float(p_vehicle[0]), float(p_vehicle[1])))
    return "lane {} vehicle vertices: {}".format(lane.lane_id, " ".join(values))


def lidar_projection_color(depth: float, min_depth: float, max_depth: float, color_mode: str):
    if color_mode != "depth":
        return (0, 255, 255)
    ratio = max(0.0, min(1.0, (depth - min_depth) / max(1e-6, max_depth - min_depth)))
    near = np.array([0, 0, 255], dtype=float)
    mid = np.array([0, 255, 255], dtype=float)
    far = np.array([255, 80, 0], dtype=float)
    if ratio < 0.5:
        alpha = ratio / 0.5
        color = near * (1.0 - alpha) + mid * alpha
    else:
        alpha = (ratio - 0.5) / 0.5
        color = mid * (1.0 - alpha) + far * alpha
    return tuple(int(v) for v in color)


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


def build_projection_debug_text(
    image_msg,
    image: np.ndarray,
    lanes: Sequence[BusLaneGeometry],
    map_to_vehicle: np.ndarray,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    config: Dict,
    map_frame: str,
    base_frame: str,
    camera_frame: str,
    frame_index: int,
) -> str:
    height, width = image.shape[:2]
    fx, fy, cx, cy = camera_intrinsics(width, height, config)
    lane_z = float(config.get("lane_z_m", 0.0))
    vehicle_to_map = np.linalg.inv(map_to_vehicle)
    vehicle_xyz_map = vehicle_to_map[:3, 3]
    vehicle_yaw_map_deg = math.degrees(math.atan2(vehicle_to_map[1, 0], vehicle_to_map[0, 0]))

    sample_lane_count = int(config.get("debug_sample_lanes", 5))
    sample_points_per_lane = max(2, int(config.get("debug_sample_points_per_lane", 6)))

    lines = []
    lines.append("==== bus lane projection debug ====")
    lines.append(f"frame_index: {frame_index}")
    stamp = getattr(getattr(image_msg, "header", None), "stamp", None)
    lines.append(f"image_stamp: {stamp.to_sec() if stamp is not None and hasattr(stamp, 'to_sec') else 'n/a'}")
    lines.append(f"image_size: width={width}, height={height}")
    lines.append(f"frames: map={map_frame}, base={base_frame}, camera={camera_frame}")
    lines.append(f"lane_z_m: {lane_z}")
    lines.append(
        "hd_map_coordinate_note: lane map xy is expected to be in the same local map frame as TF after HD-map loading"
    )
    lines.append("")
    lines.append("[vehicle global pose from TF]")
    lines.append("vehicle_xyz_map: [{:.6f}, {:.6f}, {:.6f}]".format(*vehicle_xyz_map))
    lines.append("vehicle_yaw_map_deg: {:.6f}".format(vehicle_yaw_map_deg))
    lines.append("map_to_vehicle_matrix:")
    lines.extend(format_matrix(map_to_vehicle))
    lines.append("vehicle_to_map_matrix:")
    lines.extend(format_matrix(vehicle_to_map))
    lines.append("")
    lines.append("[camera calibration/extrinsic used]")
    lines.append("camera_position_vehicle_xyz: [{:.6f}, {:.6f}, {:.6f}]".format(*camera_position))
    lines.append("vehicle_to_camera_mount_rotation_matrix:")
    lines.extend(format_matrix3(vehicle_to_camera_rotation))
    lines.append("camera_intrinsic: fx={:.6f}, fy={:.6f}, cx={:.6f}, cy={:.6f}".format(fx, fy, cx, cy))
    lines.append("mount_to_optical: optical_x=-mount_y, optical_y=-mount_z, optical_z=mount_x")
    lines.append("")
    lines.append("[sample bus/designated lane bbox corners]")
    lines.append(f"total_lanes: {len(lanes)}, sampled_lanes: {min(len(lanes), sample_lane_count)}")

    for lane_index, lane in enumerate(lanes[:sample_lane_count]):
        attrs = lane.source_attrs
        bbox = bbox_corners(lane.polygon)
        min_x, min_y, max_x, max_y = bounds_of(lane.polygon)
        lines.append("")
        lines.append(
            "lane[{}]: id={} LinkType={} LaneNo={} centerline_points={} polygon_points={} bbox=[{:.3f},{:.3f},{:.3f},{:.3f}]".format(
                lane_index,
                lane.lane_id,
                attrs.get("LinkType", ""),
                attrs.get("LaneNo", ""),
                len(lane.centerline),
                len(lane.polygon),
                min_x,
                min_y,
                max_x,
                max_y,
            )
        )
        for point_index, point in enumerate(sample_points(bbox, min(sample_points_per_lane, len(bbox)))):
            debug = project_point_debug(
                point,
                lane_z,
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
            lines.append(
                "  bbox_corner[{}] map=[{:.3f},{:.3f},{:.3f}] vehicle=[{:.3f},{:.3f},{:.3f}] "
                "camera_shift=[{:.3f},{:.3f},{:.3f}] camera_mount=[{:.3f},{:.3f},{:.3f}] "
                "optical=[{:.3f},{:.3f},{:.3f}] "
                "pixel={} in_front={} in_image={}".format(
                    point_index,
                    debug["map"][0], debug["map"][1], debug["map"][2],
                    debug["vehicle"][0], debug["vehicle"][1], debug["vehicle"][2],
                    debug["camera_shift"][0], debug["camera_shift"][1], debug["camera_shift"][2],
                    debug["camera_mount"][0], debug["camera_mount"][1], debug["camera_mount"][2],
                    debug["optical"][0], debug["optical"][1], debug["optical"][2],
                    debug["pixel"],
                    debug["in_front"],
                    debug["in_image"],
                )
            )
    return "\n".join(lines)


def sample_points(points: Sequence[Point2D], count: int) -> List[Point2D]:
    if len(points) <= count:
        return list(points)
    if count <= 1:
        return [points[0]]
    indexes = [round(i * (len(points) - 1) / float(count - 1)) for i in range(count)]
    return [points[int(index)] for index in indexes]


def project_point_debug(
    point: Point2D,
    z_map: float,
    map_to_vehicle: np.ndarray,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
):
    p_map = np.array([float(point[0]), float(point[1]), z_map, 1.0], dtype=float)
    p_vehicle = (map_to_vehicle @ p_map)[:3]
    p_camera_shift = p_vehicle - camera_position
    p_camera_mount = vehicle_to_camera_rotation @ p_camera_shift
    p_optical = camera_mount_to_optical(p_camera_mount)
    in_front = bool(p_optical[2] > 0.2)
    pixel = None
    in_image = False
    if in_front:
        u = fx * p_optical[0] / p_optical[2] + cx
        v = fy * p_optical[1] / p_optical[2] + cy
        pixel = [float(u), float(v)]
        in_image = bool(0.0 <= u < width and 0.0 <= v < height)
    return {
        "map": p_map[:3],
        "vehicle": p_vehicle,
        "camera_shift": p_camera_shift,
        "camera_mount": p_camera_mount,
        "optical": p_optical,
        "pixel": pixel,
        "in_front": in_front,
        "in_image": in_image,
    }


def format_matrix(matrix: np.ndarray) -> List[str]:
    return ["  " + " ".join("{: .6f}".format(float(value)) for value in row) for row in matrix]


def format_matrix3(matrix: np.ndarray) -> List[str]:
    return ["  " + " ".join("{: .6f}".format(float(value)) for value in row) for row in matrix]


def project_polyline(
    points: Sequence[Point2D],
    z_map: float,
    map_to_vehicle: np.ndarray,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
):
    pixels = []
    for x, y in points:
        p_map = np.array([float(x), float(y), z_map, 1.0], dtype=float)
        p_vehicle = (map_to_vehicle @ p_map)[:3]
        p_camera_shift = p_vehicle - camera_position
        p_camera_mount = vehicle_to_camera_rotation @ p_camera_shift
        p_optical = camera_mount_to_optical(p_camera_mount)
        x_opt, y_opt, z_opt = p_optical
        if z_opt <= 0.2:
            pixels.append(None)
            continue
        u = fx * x_opt / z_opt + cx
        v = fy * y_opt / z_opt + cy
        if -width <= u <= width * 2 and -height <= v <= height * 2:
            pixels.append((int(round(u)), int(round(v))))
        else:
            pixels.append(None)
    return pixels


def map_points_to_vehicle_points(points: Sequence[Point2D], z_map: float, map_to_vehicle: np.ndarray) -> List[np.ndarray]:
    vehicle_points = []
    for x, y in points:
        p_map = np.array([float(x), float(y), z_map, 1.0], dtype=float)
        vehicle_points.append((map_to_vehicle @ p_map)[:3])
    return vehicle_points


def project_vehicle_polyline(
    vehicle_points: Sequence[np.ndarray],
    _z_vehicle_unused: float,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
):
    pixels = []
    for p_vehicle in vehicle_points:
        p_camera_shift = np.asarray(p_vehicle, dtype=float) - camera_position
        p_camera_mount = vehicle_to_camera_rotation @ p_camera_shift
        p_optical = camera_mount_to_optical(p_camera_mount)
        x_opt, y_opt, z_opt = p_optical
        if z_opt <= 0.2:
            pixels.append(None)
            continue
        u = fx * x_opt / z_opt + cx
        v = fy * y_opt / z_opt + cy
        if -width <= u <= width * 2 and -height <= v <= height * 2:
            pixels.append((int(round(u)), int(round(v))))
        else:
            pixels.append(None)
    return pixels


def camera_mount_to_optical(point: np.ndarray) -> np.ndarray:
    return np.array([-point[1], -point[2], point[0]], dtype=float)


def project_objects(objects: Sequence[Dict], map_to_vehicle: np.ndarray, camera_position: np.ndarray,
                    vehicle_to_camera_rotation: np.ndarray, config: Dict, width: int, height: int):
    fx, fy, cx, cy = camera_intrinsics(width, height, config)
    projected = []
    for obj in objects:
        x, y, z = obj["point"]
        debug = project_point_debug((x, y), z, map_to_vehicle, camera_position, vehicle_to_camera_rotation, fx, fy, cx, cy, width, height)
        bbox_debugs = [
            project_point_debug((corner[0], corner[1]), corner[2], map_to_vehicle, camera_position, vehicle_to_camera_rotation, fx, fy, cx, cy, width, height)
            for corner in object_box_corners_map(obj, config)
        ]
        projected.append({
            **obj,
            "debug": debug,
            "bbox_2d": projected_2d_bbox(bbox_debugs, width, height),
            "vehicle_distance_xy": float(np.linalg.norm(debug["vehicle"][:2])),
        })
    return projected


def draw_projected_objects(image: np.ndarray, projected_objects: Sequence[Dict], config: Dict) -> int:
    height, width = image.shape[:2]
    draw_bbox = bool(config.get("draw_object_2d_bbox", True))
    draw_position = bool(config.get("draw_object_vehicle_position", True)) or bool(config.get("draw_object_global_position", False))
    draw_vehicle_point_projection = bool(config.get("draw_object_vehicle_point_projection", True))
    position_precision = max(0, int(config.get("object_global_position_precision", 2)))
    visible = 0
    for index, item in enumerate(projected_objects):
        if not bool(item.get("visible_for_judgement", True)):
            continue
        debug = item["debug"]
        bbox = item.get("bbox_2d")
        is_violation = bool(item.get("bus_lane_violation", False))
        box_color = (0, 0, 255) if is_violation else (255, 255, 0)
        if draw_bbox and bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
            cv2.rectangle(image, (x1, y1), (x2, y2), box_color, 3 if is_violation else 2, cv2.LINE_AA)
            if draw_position and not draw_vehicle_point_projection:
                draw_object_position_label(image, item, (x1, y1), position_precision)
            visible += 1
        if bbox is None:
            pixel = debug["pixel"]
            if pixel is not None:
                if draw_position and not draw_vehicle_point_projection:
                    draw_object_position_label(image, item, (int(pixel[0]), int(pixel[1])), position_precision)
                visible += 1
        if draw_vehicle_point_projection:
            if draw_vehicle_point_marker(image, item, config, position_precision):
                visible += 1 if bbox is None else 0
    return visible


def draw_vehicle_point_marker(image: np.ndarray, item: Dict, config: Dict, precision: int) -> bool:
    pixel = item.get("vehicle_point_pixel")
    if pixel is None:
        debug = item.get("debug", {})
        vehicle_point = item.get("vehicle_point")
        if vehicle_point is None:
            vehicle_point = debug.get("vehicle")
        pixel = debug.get("pixel") if vehicle_point is not None else None
    if pixel is None or len(pixel) < 2:
        return False

    height, width = image.shape[:2]
    u = int(round(float(pixel[0])))
    v = int(round(float(pixel[1])))
    if not (0 <= u < width and 0 <= v < height):
        return False

    is_violation = bool(item.get("bus_lane_violation", False))
    color = (0, 0, 255) if is_violation else (0, 255, 255)
    radius = max(4, int(config.get("object_vehicle_point_radius_px", 7)))
    cv2.circle(image, (u, v), radius + 3, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(image, (u, v), radius, color, 2, cv2.LINE_AA)
    cv2.line(image, (u - radius - 4, v), (u + radius + 4, v), color, 2, cv2.LINE_AA)
    cv2.line(image, (u, v - radius - 4), (u, v + radius + 4), color, 2, cv2.LINE_AA)
    if bool(config.get("draw_object_vehicle_position", True)):
        draw_object_position_label(image, item, (u + radius + 8, v + radius + 8), precision)
    return True


def draw_object_position_label(image: np.ndarray, item: Dict, anchor: Tuple[int, int], precision: int):
    vehicle_point = item.get("vehicle_point")
    if vehicle_point is None:
        vehicle_point = item.get("debug", {}).get("vehicle")
    if vehicle_point is None or len(vehicle_point) < 3:
        return
    fmt = "{:." + str(precision) + "f}"
    text = "veh=({},{},{})".format(
        fmt.format(float(vehicle_point[0])),
        fmt.format(float(vehicle_point[1])),
        fmt.format(float(vehicle_point[2])),
    )
    judgement_point = item.get("judgement_point_xy")
    if judgement_point is not None and len(judgement_point) >= 2:
        text += " judge=({},{})".format(fmt.format(float(judgement_point[0])), fmt.format(float(judgement_point[1])))
    if "lidar_points_in_bbox" in item:
        text += " pts={}".format(item.get("lidar_points_in_bbox", 0))

    x, y = anchor
    x = max(4, min(image.shape[1] - 4, int(x)))
    y = max(18, int(y) - 8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x2 = min(image.shape[1] - 2, x + tw + 8)
    if x2 - x < tw + 8:
        x = max(2, image.shape[1] - tw - 10)
        x2 = image.shape[1] - 2
    y1 = max(2, y - th - baseline - 4)
    y2 = min(image.shape[0] - 2, y + baseline + 4)
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0.0, image)
    cv2.putText(image, text, (x + 4, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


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


def draw_violation_banner(image: np.ndarray, violation_count: int):
    height, width = image.shape[:2]
    cv2.rectangle(image, (0, height - 44), (width, height), (0, 0, 180), -1)
    cv2.putText(
        image,
        "BUS LANE VIOLATION: 2016_Hyundai_Ioniq on designated lane ({})".format(violation_count),
        (10, height - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def mark_bus_lane_violations(
    objects: Sequence[Dict],
    bus_lanes: Sequence[BusLaneGeometry],
    violation_config: Dict,
    map_to_vehicle: Optional[np.ndarray] = None,
):
    use_vehicle_frame = bool(violation_config.get("judge_in_vehicle_frame", True)) and map_to_vehicle is not None
    for obj in objects:
        obj["bus_lane_violation"] = False
        obj["bus_lane_violation_lane_id"] = ""
        obj["bus_lane_violation_frame"] = "vehicle" if use_vehicle_frame else "map"
        if not bool(obj.get("visible_for_judgement", True)):
            continue
        if not is_designated_lane_target(obj, violation_config):
            continue
        x, y, _z = obj["point"]
        if use_vehicle_frame:
            vehicle_point = obj.get("vehicle_point")
            if vehicle_point is not None and len(vehicle_point) >= 2:
                object_xy = (float(vehicle_point[0]), float(vehicle_point[1]))
            else:
                object_xy = transform_map_xy_to_vehicle_xy((x, y), map_to_vehicle)
        else:
            object_xy = (x, y)
        obj["judgement_point_xy"] = object_xy
        for lane in bus_lanes:
            if use_vehicle_frame:
                lane_polygon = transform_map_polygon_to_vehicle(lane.polygon, map_to_vehicle)
            else:
                lane_polygon = lane.polygon
            if point_in_polygon(object_xy, lane_polygon):
                obj["bus_lane_violation"] = True
                obj["bus_lane_violation_lane_id"] = lane.lane_id
                break


def mark_bus_lane_violations_by_image_projection(
    objects: Sequence[Dict],
    bus_lanes: Sequence[BusLaneGeometry],
    violation_config: Dict,
    map_to_vehicle: np.ndarray,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    projection_config: Dict,
    width: int,
    height: int,
):
    fx, fy, cx, cy = camera_intrinsics(width, height, projection_config)
    lane_z = float(projection_config.get("lane_z_m", 0.0))
    min_depth = float(projection_config.get("image_judge_min_depth_m", 0.2))
    max_depth = float(projection_config.get("image_judge_max_depth_m", projection_config.get("max_projection_distance_m", 120.0)))
    max_lane_distance = float(projection_config.get("max_projection_distance_m", 120.0))

    projected_lane_polygons = []
    for lane in bus_lanes:
        if lane_distance_in_vehicle(lane, map_to_vehicle, lane_z) > max_lane_distance:
            continue
        lane_polygon_vehicle = map_points_to_vehicle_points(lane.polygon, lane_z, map_to_vehicle)
        lane_pixels = project_vehicle_polyline(
            lane_polygon_vehicle,
            lane_z,
            camera_position,
            vehicle_to_camera_rotation,
            fx,
            fy,
            cx,
            cy,
            width,
            height,
        )
        polygon_pixels = [(float(pixel[0]), float(pixel[1])) for pixel in lane_pixels if pixel is not None]
        if len(polygon_pixels) >= 3:
            projected_lane_polygons.append((lane, polygon_pixels))

    for obj in objects:
        obj["bus_lane_violation"] = False
        obj["bus_lane_violation_lane_id"] = ""
        obj["bus_lane_violation_frame"] = "image_projection"
        obj["judgement_point_pixel"] = None
        if not bool(obj.get("visible_for_judgement", True)):
            continue
        if not is_designated_lane_target(obj, violation_config):
            continue

        object_pixel = obj.get("vehicle_point_pixel")
        if object_pixel is None:
            vehicle_point = obj.get("vehicle_point")
            if vehicle_point is None:
                debug = obj.get("debug", {})
                vehicle_point = debug.get("vehicle")
            if vehicle_point is not None and len(vehicle_point) >= 3:
                object_pixel, _optical = project_vehicle_point_to_pixel(
                    np.asarray(vehicle_point, dtype=float),
                    camera_position,
                    vehicle_to_camera_rotation,
                    fx,
                    fy,
                    cx,
                    cy,
                    width,
                    height,
                    min_depth,
                    max_depth,
                )
        if object_pixel is None or len(object_pixel) < 2:
            continue

        object_pixel_xy = (float(object_pixel[0]), float(object_pixel[1]))
        obj["judgement_point_pixel"] = object_pixel_xy
        vehicle_point = obj.get("vehicle_point")
        if vehicle_point is not None and len(vehicle_point) >= 2:
            obj["judgement_point_xy"] = (float(vehicle_point[0]), float(vehicle_point[1]))

        for lane, lane_polygon_pixels in projected_lane_polygons:
            if point_in_polygon(object_pixel_xy, lane_polygon_pixels):
                obj["bus_lane_violation"] = True
                obj["bus_lane_violation_lane_id"] = lane.lane_id
                break


def transform_map_xy_to_vehicle_xy(point: Point2D, map_to_vehicle: np.ndarray) -> Point2D:
    p_map = np.array([float(point[0]), float(point[1]), 0.0, 1.0], dtype=float)
    p_vehicle = map_to_vehicle @ p_map
    return float(p_vehicle[0]), float(p_vehicle[1])


def transform_map_polygon_to_vehicle(polygon: Sequence[Point2D], map_to_vehicle: np.ndarray) -> List[Point2D]:
    return [transform_map_xy_to_vehicle_xy(point, map_to_vehicle) for point in polygon]


def read_object_name(obj, fallback: str = "") -> str:
    for attr in ("name", "object_name", "class_name", "model_name", "npc_name"):
        value = getattr(obj, attr, None)
        if value not in (None, ""):
            return str(value)
    return str(fallback)


def is_designated_lane_target(obj: Dict, violation_config: Dict) -> bool:
    """Filter field-vision vehicle classes before designated-lane judgement."""
    target_names = {str(name) for name in violation_config.get("target_object_names", ["2016_Hyundai_Ioniq"])}
    target_types = {int(value) for value in violation_config.get("target_vehicle_types", [])}
    try:
        object_type = int(obj.get("type", 0))
    except (TypeError, ValueError):
        object_type = 0
    if target_types and object_type in target_types:
        return True
    if str(obj.get("name", "")) in target_names:
        return True
    return bool(violation_config.get("check_all_bbox_lidar_objects", True)) and obj.get("group") == "bbox_lidar"


def read_bbox_objects(msg) -> List[Dict]:
    boxes = []
    raw_objects = getattr(msg, "boxes", getattr(msg, "objects", []))
    for index, obj in enumerate(raw_objects):
        bbox = getattr(obj, "stBBox", getattr(obj, "bbox", obj))
        x = int(getattr(bbox, "nPosX", getattr(bbox, "posX", 0)))
        y = int(getattr(bbox, "nPosY", getattr(bbox, "posY", 0)))
        width = int(getattr(bbox, "nWidth", getattr(bbox, "width", 0)))
        height = int(getattr(bbox, "nHeight", getattr(bbox, "height", 0)))
        if width <= 0 or height <= 0:
            continue
        boxes.append({
            "id": int(getattr(obj, "bVehId", getattr(obj, "vehId", index + 1))),
            "type": int(getattr(obj, "bVehType", getattr(obj, "vehType", 0))),
            "confidence": float(getattr(obj, "bVehConfidence", getattr(obj, "vehConfidence", 0.0))),
            "bbox_2d": (x, y, x + width, y + height),
        })
    return boxes


def draw_bbox_debug_image(image: np.ndarray, boxes: Sequence[Dict]):
    height, width = image.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = expand_bbox(box["bbox_2d"], 0, width, height)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2, cv2.LINE_AA)
        label = "id={} type={} conf={:.0f}".format(box.get("id", 0), box.get("type", 0), box.get("confidence", 0.0))
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
        label_x = max(2, min(width - tw - 8, x1))
        label_y = max(th + baseline + 4, y1 - 5)
        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (label_x, label_y - th - baseline - 4),
            (label_x + tw + 8, label_y + baseline + 3),
            (0, 0, 0),
            -1,
        )
        cv2.addWeighted(overlay, 0.55, image, 0.45, 0.0, image)
        cv2.putText(image, label, (label_x + 4, label_y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    cv2.rectangle(image, (0, 0), (min(width, 620), 34), (0, 0, 0), -1)
    cv2.putText(
        image,
        "/perception/object_bboxes | boxes={}".format(len(boxes)),
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def collect_lidar_points_inside_bboxes(
    cloud_msg: PointCloud2,
    boxes: Sequence[Dict],
    image_width: int,
    image_height: int,
    lidar_to_vehicle: np.ndarray,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    min_depth: float,
    max_depth: float,
    bbox_padding: int,
    max_points: int,
):
    matches_by_box = [[] for _ in boxes]
    field_names = [field.name for field in cloud_msg.fields]
    if not all(name in field_names for name in ("x", "y", "z")):
        return matches_by_box, 0, 0

    expanded_boxes = [expand_bbox(box["bbox_2d"], bbox_padding, image_width, image_height) for box in boxes]
    x_index = field_names.index("x")
    y_index = field_names.index("y")
    z_index = field_names.index("z")
    total_points = int(cloud_msg.width) * int(cloud_msg.height)
    step = max(1, int(math.ceil(total_points / float(max_points)))) if total_points > 0 else 1
    sampled_count = 0
    projected_count = 0

    for index, point in enumerate(pc2.read_points(cloud_msg, field_names=field_names, skip_nans=True)):
        if index % step != 0:
            continue
        sampled_count += 1
        p_lidar = np.array([float(point[x_index]), float(point[y_index]), float(point[z_index]), 1.0], dtype=float)
        p_vehicle = (lidar_to_vehicle @ p_lidar)[:3]
        pixel, optical = project_vehicle_point_to_pixel(
            p_vehicle,
            camera_position,
            vehicle_to_camera_rotation,
            fx,
            fy,
            cx,
            cy,
            image_width,
            image_height,
            min_depth,
            max_depth,
        )
        if pixel is None:
            continue
        projected_count += 1
        px, py = pixel
        for box_index, bbox in enumerate(expanded_boxes):
            if bbox_contains(bbox, px, py):
                matches_by_box[box_index].append({
                    "pixel": (float(px), float(py)),
                    "vehicle": p_vehicle,
                    "depth": float(optical[2]),
                })
    return matches_by_box, projected_count, sampled_count


def draw_bbox_lidar_points_debug_image(
    image: np.ndarray,
    boxes: Sequence[Dict],
    matches_by_box: Sequence[Sequence[Dict]],
    title: str,
):
    height, width = image.shape[:2]
    for box, matches in zip(boxes, matches_by_box):
        x1, y1, x2, y2 = expand_bbox(box["bbox_2d"], 0, width, height)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2, cv2.LINE_AA)
        for match in matches:
            px, py = match["pixel"]
            cv2.circle(image, (int(round(px)), int(round(py))), 3, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(image, (int(round(px)), int(round(py))), 1, (255, 255, 255), -1, cv2.LINE_AA)
        label = "id={} pts={}".format(box.get("id", 0), len(matches))
        draw_small_label(image, label, (x1, y1))

        if matches:
            vehicle_points = np.asarray([match["vehicle"] for match in matches], dtype=float)
            median = np.median(vehicle_points, axis=0)
            draw_small_label(
                image,
                "veh=({:.1f},{:.1f},{:.1f})".format(float(median[0]), float(median[1]), float(median[2])),
                (x1, min(height - 4, y2 + 18)),
            )

    cv2.rectangle(image, (0, 0), (min(width, 760), 34), (0, 0, 0), -1)
    cv2.putText(image, title[:110], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def draw_small_label(image: np.ndarray, text: str, anchor: Tuple[int, int]):
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.43
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(2, min(width - tw - 8, int(anchor[0])))
    y = max(th + baseline + 4, min(height - 4, int(anchor[1]) - 5))
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y - th - baseline - 4), (x + tw + 8, y + baseline + 3), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0.0, image)
    cv2.putText(image, text, (x + 4, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def expand_bbox(bbox, padding: int, width: int, height: int):
    x1, y1, x2, y2 = bbox
    return (
        max(0, int(x1) - padding),
        max(0, int(y1) - padding),
        min(width - 1, int(x2) + padding),
        min(height - 1, int(y2) + padding),
    )


def bbox_contains(bbox, x: float, y: float) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def project_vehicle_point_to_pixel(
    p_vehicle: np.ndarray,
    camera_position: np.ndarray,
    vehicle_to_camera_rotation: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    min_depth: float,
    max_depth: float,
):
    p_camera_shift = p_vehicle - camera_position
    p_camera_mount = vehicle_to_camera_rotation @ p_camera_shift
    p_optical = camera_mount_to_optical(p_camera_mount)
    x_opt, y_opt, z_opt = p_optical
    if z_opt <= min_depth or z_opt > max_depth:
        return None, p_optical
    u = fx * x_opt / z_opt + cx
    v = fy * y_opt / z_opt + cy
    if not (0 <= u < width and 0 <= v < height):
        return None, p_optical
    return (float(u), float(v)), p_optical


def point_in_polygon(point: Point2D, polygon: Sequence[Point2D]) -> bool:
    x, y = point
    inside = False
    if len(polygon) < 3:
        return False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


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


def object_points_to_map_frame(objects: Sequence[Dict], hd_map_config: Dict) -> List[Dict]:
    if not bool(hd_map_config.get("convert_utm_to_local", False)):
        return list(objects)
    origin = hd_map_config.get("local_origin_in_global", [0.0, 0.0, 0.0])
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


def positive_or_default(value: float, default: float) -> float:
    value = to_float(value, default)
    return value if value > 0.05 else default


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


def summarize_values(values: Sequence[float]) -> str:
    if not values:
        return "empty"
    arr = np.asarray(values, dtype=float)
    return "min=%.2f p10=%.2f med=%.2f p90=%.2f max=%.2f" % (
        float(np.min(arr)),
        float(np.percentile(arr, 10)),
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 90)),
        float(np.max(arr)),
    )


def fit_plane_from_three(p0, p1, p2):
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm < 1e-6:
        return None
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    if nz < 0.0:
        nx, ny, nz = -nx, -ny, -nz
    d = -(nx * p0[0] + ny * p0[1] + nz * p0[2])
    return nx, ny, nz, d


def plane_distance(plane, point):
    nx, ny, nz, d = plane
    return abs(nx * point[0] + ny * point[1] + nz * point[2] + d)


def bbox_corners(points: Sequence[Point2D]) -> List[Point2D]:
    if not points:
        return []
    min_x, min_y, max_x, max_y = bounds_of(points)
    return [
        (min_x, min_y),
        (max_x, min_y),
        (max_x, max_y),
        (min_x, max_y),
        (min_x, min_y),
    ]


def lane_distance_in_vehicle(lane: BusLaneGeometry, map_to_vehicle: np.ndarray, z_map: float) -> float:
    corners = bbox_corners(lane.polygon)
    if not corners:
        return float("inf")
    xs = [point[0] for point in corners[:-1]]
    ys = [point[1] for point in corners[:-1]]
    center_map = np.array([sum(xs) / len(xs), sum(ys) / len(ys), z_map, 1.0], dtype=float)
    center_vehicle = (map_to_vehicle @ center_map)[:3]
    return float(np.linalg.norm(center_vehicle[:2]))


def fill_standard_datetime(target, stamp):
    value = stamp if stamp is not None and not stamp.is_zero() else rospy.Time.now()
    utc = datetime.datetime.fromtimestamp(value.to_sec(), tz=datetime.timezone.utc)
    target.dyear = utc.year
    target.dmonth = utc.month
    target.dday = utc.day
    target.dhour = utc.hour
    target.dminute = utc.minute
    target.dsecond = utc.second * 1000 + utc.microsecond // 1000
    target.doffset = 0


def make_designated_lane_enforcement_message(obj, stamp, msg_count: int, config: Dict):
    msg = DesignatedLaneViolationsEnforcementData()
    msg.msgCnt = int(msg_count)
    fill_standard_datetime(msg.timeStamp, stamp)
    msg.missionInfo.missionId = str(config.get("mission_id", "UNKNOWN"))[:36]
    msg.missionInfo.missionAsignmentId = str(config.get("mission_assignment_id", "UNKNOWN"))[:36]
    msg.missionInfo.vehicleId = str(config.get("vehicle_id", "UNKNOWN"))[:255]
    msg.missionInfo.serviceType = 2
    msg.missionInfo.missionType = 9

    msg.enfInfo.lat = 900000001
    msg.enfInfo.lon = 1800000001
    msg.enfInfo.elev = -4096
    msg.enfInfo.hasElev = False
    msg.enfInfo.enfCode = int(config.get("enforcement_code", 0))
    msg.enfInfo.fileVersion = int(config.get("file_version", 1))
    msg.enfInfo.vehType = 6
    msg.enfInfo.hasVehNumber = False
    msg.enfInfo.hasLane = False
    fill_standard_datetime(msg.enfInfo.enfTime, stamp)
    msg.enfInfo.plateFind = 0
    msg.enfInfo.hasPlatePosition = False
    msg.enfInfo.hasVehImage = False
    msg.enfInfo.hasPlateImage = False

    velocity = float(obj.get("velocity", 0.0))
    msg.hasVehSpeed = obj.get("group") != "bbox_lidar" and velocity >= 0.0
    msg.vehSpeed = int(max(0, min(300, round(velocity)))) if msg.hasVehSpeed else 0
    msg.signalState = 0
    msg.vehMoveType = 0
    msg.signalType = 0
    return msg


def draw_projected_segments(image: np.ndarray, pixels: Sequence[Optional[Tuple[int, int]]], color, thickness: int):
    last = None
    for pixel in pixels:
        if pixel is None:
            last = None
            continue
        if last is not None:
            cv2.line(image, last, pixel, color, thickness, cv2.LINE_AA)
        last = pixel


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


def main():
    BusLaneViolationNode()
    rospy.spin()


if __name__ == "__main__":
    main()
