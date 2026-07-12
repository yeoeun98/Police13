#!/usr/bin/env python3
import math
import os
import struct
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import rospy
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
        type_names = {str(v).lower() for v in self.config.get("bus_lane_type_names", [])}
        lane_width_m = float(self.config.get("lane_width_m", 3.5))

        lanes = []
        for link in self.all_links:
            attrs = link.source_attrs
            lane_id = attrs.get("ID", "")
            link_type = attrs.get("LinkType", attrs.get("link_type", ""))
            # TODO(Stage 1): K-city의 정확한 버스전용/지정차로 속성 정의 확인 후 후보 필드를 조정한다.
            attr_text = " ".join(str(v).lower() for v in attrs.values())
            if lane_id not in link_ids and link_type not in link_types and not any(name in attr_text for name in type_names):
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
        bus_min_x, bus_min_y, bus_max_x, bus_max_y = bounds_of(bus_points)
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

        self.latest_lidar_msg = None
        self.latest_image_msg = None
        self.latest_object_msg = None
        self.latest_tf_msg = None
        self.object_count = 0
        self.projection_frame_count = 0
        self.projection_debug_write_count = 0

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
        self.violation_config = rospy.get_param("~violation", rospy.get_param("/violation", {}))
        self.debug = rospy.get_param("~debug", rospy.get_param("/debug", {}))
        self.projection_config = rospy.get_param("~projection", rospy.get_param("/projection", {}))
        self.hd_map_path = self.hd_map_config.get("path", "/home/yeoh/Police13/HD-Map/K-city-20260512T090209Z-3-001/K-city")
        self.map_frame = self.frames.get("map", "map")
        self.camera_frame = self.projection_config.get("camera_frame", self.frames.get("camera", "Camera-4"))

    def setup_publishers(self):
        self.debug_lidar_pub = rospy.Publisher(self.debug_topics.get("lidar", "/debug/bus_lane/input_lidar"), PointCloud2, queue_size=1)
        self.debug_image_pub = rospy.Publisher(self.debug_topics.get("image_compressed", "/debug/bus_lane/input_image/compressed"), CompressedImage, queue_size=1)
        self.image_lane_projection_pub = rospy.Publisher(
            self.debug_topics.get("image_lane_projection_compressed", "/debug/bus_lane/image_lane_projection/compressed"),
            CompressedImage,
            queue_size=1,
        )
        self.object_marker_pub = rospy.Publisher(self.debug_topics.get("object_marker", "/debug/bus_lane/input_objects_marker"), MarkerArray, queue_size=1)
        self.hdmap_marker_pub = rospy.Publisher(self.debug_topics.get("hdmap_bus_lane_marker", "/debug/bus_lane/hdmap_bus_lane_marker"), MarkerArray, queue_size=1, latch=True)

    def setup_subscribers(self):
        object_msg_type = self.object_config.get("message_type", "morai_msgs/ObjectStatusList")
        object_cls = self._resolve_object_message_type(object_msg_type)
        rospy.loginfo("Stage 1 object topic type: %s", getattr(object_cls, "_type", object_cls.__name__))

        rospy.Subscriber(self.topics.get("lidar", "/lidar3D"), PointCloud2, self.lidar_callback, queue_size=1)
        rospy.Subscriber(self.topics.get("image", "/image_jpeg/compressed"), CompressedImage, self.image_callback, queue_size=1)
        rospy.Subscriber(self.topics.get("object", "/Object_topic"), object_cls, self.object_callback, queue_size=1)
        rospy.Subscriber(self.topics.get("tf", "/tf"), TFMessage, self.tf_callback, queue_size=10)

    def setup_timers(self):
        status_hz = float(self.debug.get("status_print_hz", 1.0))
        if status_hz > 0.0:
            rospy.Timer(rospy.Duration(1.0 / status_hz), self.publish_status_timer)
        if self.debug.get("enable_hdmap_marker", True):
            rospy.Timer(rospy.Duration(1.0), self.publish_hdmap_marker_timer)

    def lidar_callback(self, msg):
        self.latest_lidar_msg = msg
        if self.debug.get("enable_republish", True):
            self.debug_lidar_pub.publish(msg)

    def image_callback(self, msg):
        self.latest_image_msg = msg
        if self.debug.get("enable_republish", True):
            self.debug_image_pub.publish(msg)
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

    def object_callback(self, msg):
        self.latest_object_msg = msg
        self.object_count = len(self.read_morai_object_points(msg))
        if self.debug.get("enable_object_marker", True):
            self.object_marker_pub.publish(self.make_object_marker_array(msg))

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
            "Stage1 status | lidar received=%s image received=%s object received=%s tf received=%s object_count=%d loaded_bus_lane_count=%d",
            self.latest_lidar_msg is not None,
            self.latest_image_msg is not None,
            self.latest_object_msg is not None,
            self.latest_tf_msg is not None,
            self.object_count,
            len(self.hdmap_loader.bus_lanes),
        )

    def publish_debug_inputs(self):
        # Stage 1 republish is performed directly in callbacks.
        pass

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
        if self.latest_object_msg is not None:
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
            mark_bus_lane_violations(projected_objects, self.hdmap_loader.bus_lanes, self.violation_config, map_to_vehicle)
            violation_count = sum(1 for obj in projected_objects if obj.get("bus_lane_violation", False))
            visible_objects = draw_projected_objects(image, projected_objects, self.projection_config)
            if violation_count:
                draw_violation_banner(image, violation_count)
                rospy.logwarn_throttle(1.0, "BUS LANE VIOLATION: %d target object(s) on bus lane", violation_count)
        else:
            violation_count = 0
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

    def make_projection_error_image(self, image_msg, text: str):
        image = decode_compressed_image(image_msg)
        if image is None:
            return None
        return encode_debug_image(image_msg, image, text)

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
    projection_mode = str(config.get("projection_mode", "bbox")).lower()
    draw_centerline = bool(config.get("draw_centerline", False))
    max_projection_distance = float(config.get("max_projection_distance_m", 120.0))
    drawn = 0
    for lane in sorted(lanes, key=lambda item: lane_distance_in_vehicle(item, map_to_vehicle, lane_z)):
        if lane_distance_in_vehicle(lane, map_to_vehicle, lane_z) > max_projection_distance:
            continue
        bbox_pixels = project_polyline(
            bbox_corners(lane.polygon),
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
        lane_drawn = False
        if len(bbox_pixels) >= 2:
            draw_projected_polygon_overlay(image, bbox_pixels, fill_alpha, outline_thickness)
            lane_drawn = any(pixel is not None for pixel in bbox_pixels)
        if projection_mode == "polygon":
            polygon_pixels = project_polyline(
                lane.polygon,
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
            if len(polygon_pixels) >= 2:
                draw_projected_segments(image, polygon_pixels, (255, 255, 255), polygon_thickness + 4)
                draw_projected_segments(image, polygon_pixels, (0, 0, 255), polygon_thickness)
                lane_drawn = any(pixel is not None for pixel in polygon_pixels) or lane_drawn
        if draw_centerline:
            center_pixels = project_polyline(
                lane.centerline,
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
            draw_projected_segments(image, center_pixels, (255, 255, 255), centerline_thickness + 4)
            draw_projected_segments(image, center_pixels, (0, 0, 255), centerline_thickness)
            lane_drawn = any(pixel is not None for pixel in center_pixels) or lane_drawn
        if lane_drawn:
            drawn += 1
            if drawn >= max_lanes:
                break
    cv2.rectangle(image, (0, 0), (min(width, 520), 34), (0, 0, 0), -1)
    cv2.putText(
        image,
        "HD map bbox projection | drawn {} | cam_pos {:.1f},{:.1f},{:.1f}".format(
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


def draw_violation_banner(image: np.ndarray, violation_count: int):
    height, width = image.shape[:2]
    cv2.rectangle(image, (0, height - 44), (width, height), (0, 0, 180), -1)
    cv2.putText(
        image,
        "BUS LANE VIOLATION: 2015_Kia_K5 on designated lane ({})".format(violation_count),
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
    target_names = {str(name) for name in violation_config.get("target_object_names", ["2015_Kia_K5"])}
    use_vehicle_frame = bool(violation_config.get("judge_in_vehicle_frame", True)) and map_to_vehicle is not None
    for obj in objects:
        obj["bus_lane_violation"] = False
        obj["bus_lane_violation_lane_id"] = ""
        obj["bus_lane_violation_frame"] = "vehicle" if use_vehicle_frame else "map"
        if not bool(obj.get("visible_for_judgement", True)):
            continue
        if obj.get("name", "") not in target_names:
            continue
        x, y, _z = obj["point"]
        if use_vehicle_frame:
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
