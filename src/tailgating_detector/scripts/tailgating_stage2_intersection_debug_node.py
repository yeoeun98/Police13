#!/usr/bin/env python3
import datetime
import math
import os
import sys
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import message_filters
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import CompressedImage, PointCloud2
from tf2_msgs.msg import TFMessage

try:
    from morai_msgs.msg import ObjectStatusList
except ImportError:
    ObjectStatusList = None

try:
    from custom_msgs.msg import BoundingBoxArray, GridlockViolationEnforcementData
except ImportError:
    BoundingBoxArray = None
    GridlockViolationEnforcementData = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

DESIGNED_LANE_SCRIPT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "designed_lane", "scripts"))
if DESIGNED_LANE_SCRIPT_DIR not in sys.path:
    sys.path.append(DESIGNED_LANE_SCRIPT_DIR)

from tailgating_stage1_debug_node import (
    HDMapTrafficLightIndex,
    MapLine,
    SimpleShapefile,
    TrafficLightClassifier,
    bounds_of,
    camera_intrinsics,
    class_color,
    crop_image,
    decode_compressed_image,
    encode_compressed_image,
    escape_html,
    make_roi_bbox,
    project_point_local_to_image,
    strip_slash,
    svg_points,
    transform_to_matrix,
)

from bus_lane_violation_node import (  # noqa: E402
    collect_lidar_points_inside_bboxes,
    draw_bbox_lidar_points_debug_image,
    eul2rotm_zyx_deg,
    project_vehicle_point_to_pixel,
    read_bbox_objects,
)


Point2D = Tuple[float, float]


@dataclass
class IntersectionArea:
    area_id: str
    polygon: List[Point2D]
    attrs: Dict[str, object]


class HDMapIntersectionIndex:
    def __init__(self, hd_map_path: str, config: Dict):
        self.hd_map_path = hd_map_path
        self.config = config
        self.origin = np.asarray(config.get("local_origin_in_global", [0.0, 0.0, 0.0]), dtype=float)
        self.intersections: List[IntersectionArea] = []
        self.surface_lines: List[MapLine] = []
        self.surface_intersection_lines: List[MapLine] = []
        self.a2_intersection_links: List[MapLine] = []

    def load(self):
        self.intersections = self._load_intersections()
        self.surface_intersection_lines = self._load_surface_intersection_lines()
        self.a2_intersection_links = self._load_a2_intersection_links()
        self.surface_lines = self._load_surface_lines()
        rospy.loginfo(
            "Tailgating stage2 loaded %d static intersection areas, %d surface intersection lines, %d A2 intersection links, and %d surface lines from %s",
            len(self.intersections),
            len(self.surface_intersection_lines),
            len(self.a2_intersection_links),
            len(self.surface_lines),
            self.hd_map_path,
        )

    def _load_intersections(self) -> List[IntersectionArea]:
        source = str(self.config.get("intersection_source", "surface_line_endpoints")).lower()
        if source == "a3_drivewaysection":
            return self._load_a3_drivewaysection_intersections()
        if source == "testbed_intersection_belt":
            return self._load_testbed_intersections()
        return []

    def _load_testbed_intersections(self) -> List[IntersectionArea]:
        shp_path = self._find_file(self.config.get("intersection_file", "IntersectionBeltTerminalLine.shp"))
        if not shp_path:
            rospy.logwarn("Testbed intersection terminal-line SHP not found under %s", self.hd_map_path)
            return []
        id_field = str(self.config.get("intersection_id_field", "ib_id"))
        grouped = {}
        attrs_by_id = {}
        for attrs, parts in SimpleShapefile(shp_path).read():
            area_id = str(attrs.get(id_field, ""))
            if not area_id or not isinstance(parts, list):
                continue
            attrs_by_id[area_id] = attrs
            for part in parts:
                grouped.setdefault(area_id, []).extend(self._xy_to_local(x, y) for x, y in part)
        terminal_areas = []
        buffer_m = float(self.config.get("intersection_hull_buffer_m", 0.0))
        for area_id, points in grouped.items():
            polygon = convex_hull(points)
            if len(polygon) < 3:
                continue
            if abs(buffer_m) > 1e-6:
                polygon = offset_polygon_from_centroid(polygon, buffer_m)
            if polygon[0] != polygon[-1]:
                polygon.append(polygon[0])
            attrs = dict(attrs_by_id[area_id])
            attrs["Source"] = "IntersectionBeltTerminalLine"
            terminal_areas.append(IntersectionArea(area_id=area_id, polygon=polygon, attrs=attrs))

        method = str(self.config.get("testbed_polygon_method", "terminal_line_hull")).lower()
        if method != "icp_inner_hull":
            return terminal_areas
        return self._build_testbed_icp_areas(terminal_areas)

    def _build_testbed_icp_areas(self, fallback_areas: List[IntersectionArea]) -> List[IntersectionArea]:
        center_path = self._find_file(self.config.get("intersection_center_file", "IntersectionBelt.shp"))
        icp_path = self._find_file(self.config.get("intersection_connection_file", "IntersectionConnectionPoint.shp"))
        if not center_path or not icp_path:
            rospy.logwarn("Testbed ICP files missing; using TerminalLine polygons")
            return fallback_areas
        centers = {}
        for attrs, point in SimpleShapefile(center_path).read():
            if isinstance(point, np.ndarray):
                centers[str(attrs.get("ib_id", ""))] = self._xy_to_local(point[0], point[1])
        fallback = {area.area_id: area for area in fallback_areas}
        assigned = {area_id: [] for area_id in centers}
        seen_ids = set()
        for attrs, point in SimpleShapefile(icp_path).read():
            icp_id = str(attrs.get("icp_id", ""))
            if not icp_id or icp_id in seen_ids or not isinstance(point, np.ndarray):
                continue
            seen_ids.add(icp_id)
            local = self._xy_to_local(point[0], point[1])
            area_id = min(centers, key=lambda key: distance_xy(local, centers[key]))
            assigned[area_id].append((local, attrs))

        margin = float(self.config.get("icp_terminal_radius_margin_m", 5.0))
        angle_tolerance = math.radians(float(self.config.get("icp_same_direction_tolerance_deg", 5.0)))
        areas = []
        for area_id, center in centers.items():
            fallback_area = fallback.get(area_id)
            if fallback_area is None:
                continue
            terminal_radius = max(distance_xy(point, center) for point in fallback_area.polygon)
            candidates = [(point, attrs) for point, attrs in assigned.get(area_id, [])
                          if distance_xy(point, center) <= terminal_radius + margin]
            # For nearly identical bearings keep the point closest to the
            # intersection centre, rejecting the far companion on an approach.
            chosen = []
            for point, attrs in sorted(candidates, key=lambda row: distance_xy(row[0], center)):
                angle = math.atan2(point[1]-center[1], point[0]-center[0])
                if any(abs(math.atan2(math.sin(angle-existing[2]), math.cos(angle-existing[2]))) <= angle_tolerance
                       for existing in chosen):
                    continue
                chosen.append((point, attrs, angle))
            polygon = convex_hull([row[0] for row in chosen])
            if len(polygon) < 3:
                areas.append(fallback_area)
                continue
            if polygon[0] != polygon[-1]:
                polygon.append(polygon[0])
            attrs = dict(fallback_area.attrs)
            attrs.update({"Source": "IntersectionConnectionPoint", "PointCount": len(chosen),
                          "Fallback": "IntersectionBeltTerminalLine"})
            areas.append(IntersectionArea(area_id=area_id, polygon=polygon, attrs=attrs))
        if bool(self.config.get("enable_lane_crossing_fallback", True)):
            areas.extend(self._build_lane_crossing_fallback_areas(areas, [point for rows in assigned.values() for point, _ in rows]))
        rospy.loginfo("Built %d testbed ICP inner-hull intersection areas (fallback available)", len(areas))
        return areas

    def _build_lane_crossing_fallback_areas(self, existing: List[IntersectionArea], icp_points: List[Point2D]):
        link_path = self._find_file(self.config.get("lane_crossing_link_file", "LaneBeltElementLink.shp"))
        if not link_path:
            return []
        cell_size = float(self.config.get("lane_crossing_grid_m", 25.0))
        min_angle = math.radians(float(self.config.get("lane_crossing_min_angle_deg", 25.0)))
        segments = []
        grid = {}
        for _attrs, parts in SimpleShapefile(link_path).read():
            if not isinstance(parts, list):
                continue
            for part in parts:
                local = [self._xy_to_local(x, y) for x, y in part]
                for start, end in zip(local, local[1:]):
                    if distance_xy(start, end) < 0.5:
                        continue
                    angle = math.atan2(end[1]-start[1], end[0]-start[0]) % math.pi
                    index = len(segments)
                    segments.append((start, end, angle))
                    min_x, max_x = sorted((start[0], end[0])); min_y, max_y = sorted((start[1], end[1]))
                    for gx in range(int(math.floor(min_x/cell_size)), int(math.floor(max_x/cell_size))+1):
                        for gy in range(int(math.floor(min_y/cell_size)), int(math.floor(max_y/cell_size))+1):
                            grid.setdefault((gx, gy), []).append(index)
        crossings = []
        checked = set()
        for indexes in grid.values():
            for pos, first in enumerate(indexes):
                for second in indexes[pos+1:]:
                    pair = (min(first, second), max(first, second))
                    if first == second or pair in checked:
                        continue
                    checked.add(pair)
                    a1, a2, angle_a = segments[first]; b1, b2, angle_b = segments[second]
                    angle_diff = abs(math.atan2(math.sin(angle_a-angle_b), math.cos(angle_a-angle_b)))
                    angle_diff = min(angle_diff, math.pi-angle_diff)
                    if angle_diff < min_angle:
                        continue
                    point = segment_intersection(a1, a2, b1, b2)
                    if point is not None:
                        crossings.append(point)
        clusters = cluster_points(crossings, float(self.config.get("lane_crossing_cluster_m", 18.0)))
        min_crossings = int(self.config.get("lane_crossing_min_count", 6))
        icp_radius = float(self.config.get("lane_crossing_icp_radius_m", 60.0))
        min_area = float(self.config.get("min_intersection_area_m2", 50.0))
        max_elongation = float(self.config.get("max_intersection_elongation", 4.0))
        generated = []
        for cluster_index, cluster in enumerate(clusters):
            if len(cluster) < min_crossings:
                continue
            center = tuple(np.mean(np.asarray(cluster, dtype=float), axis=0))
            if any(distance_xy(center, polygon_centroid(area.polygon)) < 35.0 and
                   polygon_area(area.polygon) >= min_area and polygon_elongation(area.polygon) <= max_elongation
                   for area in existing):
                continue
            nearby = [point for point in icp_points if distance_xy(point, center) <= icp_radius]
            polygon = convex_hull(nearby)
            if len(polygon) < 3:
                continue
            if polygon[0] != polygon[-1]:
                polygon.append(polygon[0])
            if polygon_area(polygon) < min_area or polygon_elongation(polygon) > max_elongation:
                continue
            generated.append(IntersectionArea(
                area_id="lane_crossing_{:03d}".format(cluster_index), polygon=polygon,
                attrs={"Source": "LaneCrossing+IntersectionConnectionPoint", "PointCount": len(nearby),
                       "CrossingCount": len(cluster)},
            ))
        rospy.loginfo("Generated %d lane-crossing ICP fallback intersection areas", len(generated))
        return generated

    def _load_a3_drivewaysection_intersections(self) -> List[IntersectionArea]:
        shp_path = self._find_file(self.config.get("intersection_file", "A3_DRIVEWAYSECTION.shp"))
        if not shp_path:
            rospy.logwarn("Intersection SHP not found under %s", self.hd_map_path)
            return []
        target_kinds = {str(v) for v in self.config.get("intersection_kinds", ["1"])}
        areas = []
        for attrs, parts in SimpleShapefile(shp_path).read():
            if str(attrs.get("Kind", "")) not in target_kinds:
                continue
            if not isinstance(parts, list):
                continue
            for part_index, part in enumerate(parts):
                polygon = [self._xy_to_local(point[0], point[1]) for point in part]
                if len(polygon) >= 3:
                    if polygon[0] != polygon[-1]:
                        polygon.append(polygon[0])
                    areas.append(
                        IntersectionArea(
                            area_id=str(attrs.get("ID", "intersection_{}".format(part_index))),
                            polygon=polygon,
                            attrs=attrs,
                        )
                    )
        return areas

    def _load_surface_intersection_lines(self) -> List[MapLine]:
        source = str(self.config.get("intersection_source", "surface_line_endpoints")).lower()
        if source in ("a3_drivewaysection", "testbed_intersection_belt"):
            return []
        if source == "a2_link_type":
            return []
        shp_path = self._find_file(self.config.get("surface_line_file", "B2_SURFACELINEMARK.shp"))
        if not shp_path:
            rospy.logwarn("Surface line SHP not found under %s", self.hd_map_path)
            return []

        surface_field = str(self.config.get("surface_attribute_field", "Kind"))
        target_values = {str(v) for v in self.config.get("intersection_surface_values", self.config.get("intersection_surface_types", ["505"]))}

        lines = []
        for attrs, parts in SimpleShapefile(shp_path).read():
            if str(attrs.get(surface_field, "")) not in target_values:
                continue
            if not isinstance(parts, list):
                continue
            for part_index, part in enumerate(parts):
                if len(part) < 2:
                    continue
                lines.append(
                    MapLine(
                        line_id=str(attrs.get("ID", "B2_{}".format(part_index))),
                        points=[self._xy_to_local(point[0], point[1]) for point in part],
                        attrs=attrs,
                    )
                )

        rospy.loginfo(
            "Loaded %d B2_SURFACELINEMARK lines for dynamic intersection from %s in %s",
            len(lines),
            surface_field,
            sorted(target_values),
        )
        return lines

    def _load_a2_intersection_links(self) -> List[MapLine]:
        source = str(self.config.get("intersection_source", "surface_line_endpoints")).lower()
        if source != "a2_link_type":
            return []
        shp_path = self._find_file(self.config.get("a2_link_file", "A2_LINK.shp"))
        if not shp_path:
            rospy.logwarn("A2 link SHP not found under %s", self.hd_map_path)
            return []

        target_types = {str(v) for v in self.config.get("a2_link_types", ["1"])}
        links = []
        for attrs, parts in SimpleShapefile(shp_path).read():
            if str(attrs.get("LinkType", "")) not in target_types:
                continue
            if not isinstance(parts, list):
                continue
            for part_index, part in enumerate(parts):
                if len(part) < 2:
                    continue
                links.append(
                    MapLine(
                        line_id=str(attrs.get("ID", "A2_{}".format(part_index))),
                        points=[self._xy_to_local(point[0], point[1]) for point in part],
                        attrs=attrs,
                    )
                )

        rospy.loginfo("Loaded %d A2_LINK lines for dynamic intersection from LinkType in %s", len(links), sorted(target_types))
        return links

    def build_dynamic_intersections(self, map_to_vehicle: np.ndarray) -> List[IntersectionArea]:
        source = str(self.config.get("intersection_source", "surface_line_endpoints")).lower()
        if source in ("a3_drivewaysection", "testbed_intersection_belt"):
            return list(self.intersections)
        if source == "a2_link_type":
            return self._build_dynamic_a2_link_intersections(map_to_vehicle)

        endpoint_mode = str(self.config.get("surface_endpoint_mode", "endpoints")).lower()
        x_min = float(self.config.get("dynamic_front_min_m", -5.0))
        x_max = float(self.config.get("dynamic_front_max_m", 90.0))
        y_abs = float(self.config.get("dynamic_abs_lateral_m", 45.0))
        cluster_distance = float(self.config.get("endpoint_cluster_distance_m", 35.0))
        min_points = int(self.config.get("endpoint_cluster_min_points", 3))
        hull_scale = float(self.config.get("endpoint_hull_scale", 1.0))
        buffer_m = float(self.config.get("endpoint_hull_buffer_m", 0.0))
        max_area = float(self.config.get("dynamic_max_polygon_area_m2", 5000.0))

        points = []
        source_line_ids = []
        for line in self.surface_intersection_lines:
            vehicle_points = [map_xy_to_vehicle(point, map_to_vehicle) for point in line.points]
            center = np.mean(np.asarray(vehicle_points, dtype=float), axis=0)
            if not (x_min <= float(center[0]) <= x_max):
                continue
            if abs(float(center[1])) > y_abs:
                continue
            if endpoint_mode == "all_points":
                chosen = list(line.points)
            else:
                chosen = [line.points[0], line.points[-1]]
            points.extend(chosen)
            source_line_ids.append(line.line_id)

        clusters = cluster_points(points, cluster_distance)
        areas = []
        for cluster_index, cluster in enumerate(clusters):
            if len(cluster) < min_points:
                continue
            polygon = convex_hull(cluster)
            if len(polygon) < 3:
                continue
            polygon = scale_polygon_from_centroid(polygon, hull_scale)
            if abs(buffer_m) > 1e-6:
                polygon = offset_polygon_from_centroid(polygon, buffer_m)
            if polygon[0] != polygon[-1]:
                polygon.append(polygon[0])
            area = polygon_area(polygon)
            if max_area > 0.0 and area > max_area:
                continue
            areas.append(
                IntersectionArea(
                    area_id="B2_Kind505_front_cluster{:02d}".format(cluster_index),
                    polygon=polygon,
                    attrs={
                        "Kind": "B2_SURFACELINEMARK",
                        "RoadType": "",
                        "Type": ",".join(str(v) for v in self.config.get("intersection_surface_values", ["505"])),
                        "SurfaceField": self.config.get("surface_attribute_field", "Kind"),
                        "Source": "dynamic_front_surface_line_endpoints",
                        "PointCount": len(cluster),
                        "AreaM2": round(area, 2),
                        "SourceLineCount": len(source_line_ids),
                    },
                )
            )
        return areas

    def _build_dynamic_a2_link_intersections(self, map_to_vehicle: np.ndarray) -> List[IntersectionArea]:
        x_min = float(self.config.get("dynamic_front_min_m", -5.0))
        x_max = float(self.config.get("dynamic_front_max_m", 80.0))
        y_abs = float(self.config.get("dynamic_abs_lateral_m", 45.0))
        cluster_distance = float(self.config.get("link_cluster_distance_m", 18.0))
        buffer_width = float(self.config.get("link_buffer_width_m", 4.0))
        min_links = int(self.config.get("link_cluster_min_links", 1))
        hull_scale = float(self.config.get("intersection_hull_scale", self.config.get("endpoint_hull_scale", 1.0)))
        hull_buffer = float(self.config.get("intersection_hull_buffer_m", self.config.get("endpoint_hull_buffer_m", 0.0)))
        max_area = float(self.config.get("dynamic_max_polygon_area_m2", 5000.0))

        selected_links = []
        for link in self.a2_intersection_links:
            vehicle_points = [map_xy_to_vehicle(point, map_to_vehicle) for point in link.points]
            xs = [float(point[0]) for point in vehicle_points]
            ys = [float(point[1]) for point in vehicle_points]
            if max(xs) < x_min or min(xs) > x_max:
                continue
            if min(abs(y) for y in ys) > y_abs and abs(float(np.mean(ys))) > y_abs:
                continue
            selected_links.append(link)

        clusters = cluster_lines(selected_links, cluster_distance)
        areas = []
        for cluster_index, cluster in enumerate(clusters):
            if len(cluster) < min_links:
                continue
            buffered_points = []
            source_ids = []
            for link in cluster:
                buffered_points.extend(buffered_centerline_polygon(link.points, buffer_width * 0.5))
                source_ids.append(link.line_id)
            polygon = convex_hull(buffered_points)
            if len(polygon) < 3:
                continue
            polygon = scale_polygon_from_centroid(polygon, hull_scale)
            if abs(hull_buffer) > 1e-6:
                polygon = offset_polygon_from_centroid(polygon, hull_buffer)
            if polygon[0] != polygon[-1]:
                polygon.append(polygon[0])
            area = polygon_area(polygon)
            if max_area > 0.0 and area > max_area:
                continue
            areas.append(
                IntersectionArea(
                    area_id="A2_LinkType{}_front_cluster{:02d}".format(
                        "_".join(str(v) for v in self.config.get("a2_link_types", ["1"])),
                        cluster_index,
                    ),
                    polygon=polygon,
                    attrs={
                        "Kind": "A2_LINK",
                        "RoadType": "",
                        "Type": ",".join(str(v) for v in self.config.get("a2_link_types", ["1"])),
                        "SurfaceField": "LinkType",
                        "Source": "dynamic_front_a2_link_type",
                        "PointCount": sum(len(link.points) for link in cluster),
                        "AreaM2": round(area, 2),
                        "SourceLineCount": len(source_ids),
                        "SourceIDs": ",".join(source_ids[:8]),
                    },
                )
            )
        return areas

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
                        points=[self._xy_to_local(point[0], point[1]) for point in part],
                        attrs=attrs,
                    )
                )
        return lines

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


class TailgatingStage2IntersectionDebugNode:
    def __init__(self):
        rospy.init_node("tailgating_stage2_intersection_debug_node")
        self.load_params()
        self.tf_edges = {}
        self.tf_count = 0
        self.selected = None
        self.nearest = None
        self.current_intersections: List[IntersectionArea] = []
        self.ego_xy = None
        self.ego_yaw = 0.0
        self.html_saved_once = False
        self.latest_object_msg = None
        self.latest_lidar_msg = None
        self.latest_bbox_msg = None
        self.lidar_input_count = 0
        self.lidar_output_count = 0
        self.bbox_count = 0
        self.bbox_lidar_object_count = 0
        self.last_light_label = ""
        self.monitor_active = False
        self.monitor_start_time = None
        self.clear_start_time = None
        self.violation_active = False
        self.monitor_reason = "idle"
        self.enforcement_msg_count = 0

        self.hdmap = HDMapIntersectionIndex(self.hd_map_path, self.hd_map_config)
        self.hdmap.load()
        self.traffic_light_index = HDMapTrafficLightIndex(self.hd_map_path, self.traffic_light_map_config())
        self.traffic_light_index.load()
        self.traffic_light_classifier = TrafficLightClassifier(self.classifier_config)
        self.current_intersections = list(self.hdmap.intersections)
        self.save_debug_html("waiting for /tf")

        rospy.Subscriber(self.topics.get("tf", "/tf"), TFMessage, self.tf_callback, queue_size=20)
        self.setup_image_io()
        self.setup_object_io()
        self.setup_bbox_lidar_io()
        hz = float(self.debug_config.get("status_print_hz", 1.0))
        if hz > 0.0:
            rospy.Timer(rospy.Duration(1.0 / hz), self.status_timer)

    def load_params(self):
        self.topics = rospy.get_param("~topics", {})
        self.frames = rospy.get_param("~frames", {})
        self.hd_map_config = rospy.get_param("~hd_map", {})
        self.projection_config = rospy.get_param("~projection", {})
        self.traffic_light_config = rospy.get_param("~traffic_light", {})
        self.roi_config = rospy.get_param("~roi", {})
        self.classifier_config = rospy.get_param("~traffic_light_classifier", {})
        self.enforcement_config = rospy.get_param("~enforcement", {})
        self.debug_config = rospy.get_param("~debug", {})
        self.bbox_object_config = rospy.get_param("~bbox_object", {})
        self.lidar_preprocess_config = rospy.get_param("~lidar_preprocess", {})
        self.lidar_extrinsic_config = rospy.get_param("~lidar_extrinsic", {})
        self.lidar_projection_config = rospy.get_param("~lidar_projection", {})
        self.sync_config = rospy.get_param("~sync", {})
        self.hd_map_path = self.hd_map_config.get("path", "/home/yeoh/Police13/HD-Map/K-city-20260512T090209Z-3-001/K-city")
        self.map_frame = self.frames.get("map", "map")
        self.base_frame = self.frames.get("base", "base_link")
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
        self.lidar_height_min_z_m = float(ground_cfg.get("height_min_z_m", -15.0))
        self.lidar_use_mount_correction = bool(ground_cfg.get("use_mount_correction", True))
        self.lidar_mount_roll_rad = math.radians(float(ground_cfg.get("mount_roll_deg", 0.0)))
        self.lidar_mount_pitch_rad = math.radians(float(ground_cfg.get("mount_pitch_deg", 16.0)))
        self.lidar_mount_yaw_rad = math.radians(float(ground_cfg.get("mount_yaw_deg", 0.0)))

    def traffic_light_map_config(self) -> Dict:
        config = dict(self.hd_map_config)
        config.update(self.traffic_light_config)
        config.setdefault("traffic_light_file", "C1_TRAFFICLIGHT.shp")
        return config

    def tf_callback(self, msg: TFMessage):
        self.tf_count += len(getattr(msg, "transforms", []))
        for transform in getattr(msg, "transforms", []):
            parent = strip_slash(transform.header.frame_id)
            child = strip_slash(transform.child_frame_id)
            self.tf_edges[(parent, child)] = transform_to_matrix(transform.transform)
        self.update_selection()

    def setup_image_io(self):
        self.projection_pub = rospy.Publisher(
            self.debug_config.get("intersection_projection_topic", "/debug/tailgating/intersection_projection/compressed"),
            CompressedImage,
            queue_size=1,
        )
        self.bbox_lidar_points_pub = rospy.Publisher(
            self.debug_config.get("bbox_lidar_points_topic", "/debug/tailgating/image_bbox_lidar_points/compressed"),
            CompressedImage,
            queue_size=1,
        )
        self.enforcement_pub = None
        if GridlockViolationEnforcementData is not None:
            self.enforcement_pub = rospy.Publisher(
                self.topics.get("enforcement_output", "/enforcement/gridlock"),
                GridlockViolationEnforcementData,
                queue_size=10,
            )
        else:
            rospy.logwarn("Gridlock enforcement message is unavailable; enforcement output disabled")
        if not self.sync_enabled:
            rospy.Subscriber(self.topics.get("image", "/image_jpeg/compressed"), CompressedImage, self.image_callback, queue_size=1)

    def setup_object_io(self):
        if ObjectStatusList is None:
            rospy.logwarn("morai_msgs/ObjectStatusList unavailable; tailgating object check disabled")
            return
        rospy.Subscriber(self.topics.get("object", "/Object_topic"), ObjectStatusList, self.object_callback, queue_size=1)

    def setup_bbox_lidar_io(self):
        if self.sync_enabled and BoundingBoxArray is not None:
            self.setup_synchronized_sensor_io()
        elif BoundingBoxArray is None:
            rospy.logwarn("custom_msgs/BoundingBoxArray unavailable; tailgating bbox+lidar object mode disabled")
        else:
            rospy.Subscriber(self.topics.get("bbox", "/perception/object_bboxes"), BoundingBoxArray, self.bbox_callback, queue_size=1)
        if not self.sync_enabled:
            rospy.Subscriber(self.topics.get("lidar", "/velodyne_points"), PointCloud2, self.lidar_callback, queue_size=1)

    def setup_synchronized_sensor_io(self):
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
            "Tailgating synchronized input enabled: image=%s lidar=%s bbox=%s slop=%.3fs queue=%d",
            image_topic,
            lidar_topic,
            bbox_topic,
            self.sync_slop_sec,
            self.sync_queue_size,
        )

    def object_callback(self, msg):
        self.latest_object_msg = msg

    def bbox_callback(self, msg):
        self.latest_bbox_msg = msg
        self.bbox_count = len(read_bbox_objects(msg))

    def lidar_callback(self, msg: PointCloud2):
        self.latest_lidar_msg = self.preprocess_lidar_msg(msg) if self.lidar_preprocess_enabled else msg

    def synced_sensor_callback(self, image_msg: CompressedImage, lidar_msg: PointCloud2, bbox_msg):
        self.latest_bbox_msg = bbox_msg
        self.bbox_count = len(read_bbox_objects(bbox_msg))
        self.latest_lidar_msg = self.preprocess_lidar_msg(lidar_msg) if self.lidar_preprocess_enabled else lidar_msg
        dt_lidar = abs((image_msg.header.stamp - lidar_msg.header.stamp).to_sec())
        dt_bbox = abs((image_msg.header.stamp - bbox_msg.header.stamp).to_sec())
        rospy.loginfo_throttle(
            2.0,
            "tailgating_synced_sensor_set: dt_image_lidar=%.3fs dt_image_bbox=%.3fs slop=%.3fs bbox_count=%d",
            dt_lidar,
            dt_bbox,
            self.sync_slop_sec,
            self.bbox_count,
        )
        self.image_callback(image_msg)

    def preprocess_lidar_msg(self, msg: PointCloud2) -> PointCloud2:
        self.lidar_input_count += 1
        field_names = [field.name for field in msg.fields]
        if self.lidar_forward_axis not in field_names:
            rospy.logwarn_throttle(2.0, "Tailgating lidar preprocess skipped: missing forward_axis=%s", self.lidar_forward_axis)
            return msg

        axis_index = field_names.index(self.lidar_forward_axis)
        points_out = []
        for point in pc2.read_points(msg, field_names=field_names, skip_nans=self.lidar_skip_nans):
            if float(point[axis_index]) >= self.lidar_min_forward_m:
                points_out.append(point)

        if self.lidar_ground_enabled and all(name in field_names for name in ("x", "y", "z")):
            x_index = field_names.index("x")
            y_index = field_names.index("y")
            z_index = field_names.index("z")
            points_out = [
                point for point in points_out
                if self.rotate_lidar_to_level_frame(
                    float(point[x_index]),
                    float(point[y_index]),
                    float(point[z_index]),
                )[2] > self.lidar_height_min_z_m
            ]

        out = pc2.create_cloud(msg.header, msg.fields, points_out)
        out.is_dense = msg.is_dense and self.lidar_skip_nans
        self.lidar_output_count += 1
        return out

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

    def image_callback(self, msg: CompressedImage):
        image = decode_compressed_image(msg)
        if image is None:
            rospy.logwarn_throttle(2.0, "Stage2 intersection projection could not decode image")
            return
        map_to_vehicle = self.lookup_transform_matrix(self.map_frame, self.base_frame)
        if map_to_vehicle is None:
            draw_image_status(image, "waiting for TF {} -> {}".format(self.map_frame, self.base_frame), (0, 255, 255))
            out = encode_compressed_image(msg, image)
            if out is not None:
                self.projection_pub.publish(out)
            return
        if not self.current_intersections:
            self.current_intersections = self.hdmap.build_dynamic_intersections(map_to_vehicle)
        raw_image = image.copy()
        traffic_light_projection = self.run_traffic_light_detection(raw_image, map_to_vehicle)
        light_label = traffic_light_label(traffic_light_projection)
        height, width = image.shape[:2]
        self.publish_bbox_lidar_points_debug(msg, raw_image, map_to_vehicle, width, height)
        inside_objects = self.objects_in_projected_intersection(map_to_vehicle, width, height)
        violation_started = self.update_tailgating_monitor(light_label, len(inside_objects))
        if violation_started:
            self.publish_gridlock_enforcement_events(inside_objects, image_msg=msg, light_label=light_label)
        overlay = self.draw_intersection_projection(image, map_to_vehicle)
        self.draw_projected_inside_objects(overlay, inside_objects)
        self.draw_traffic_light_detection(overlay, traffic_light_projection)
        self.draw_tailgating_monitor_status(overlay, inside_objects)
        out = encode_compressed_image(msg, overlay)
        if out is not None:
            self.projection_pub.publish(out)

    def update_tailgating_monitor(self, light_label: str, inside_count: int):
        now = rospy.Time.now()
        violation_started = False
        previous = self.last_light_label
        red_labels = {"red", "redleft"}
        yellow_labels = {"yellow"}
        if previous in yellow_labels and light_label in red_labels and not self.monitor_active:
            self.monitor_active = True
            self.monitor_start_time = now
            self.clear_start_time = None
            self.violation_active = False
            self.monitor_reason = "YELLOW_TO_RED"
            rospy.logwarn("TAILGATING MONITOR START: yellow -> red")

        if self.monitor_active:
            elapsed = (now - self.monitor_start_time).to_sec() if self.monitor_start_time is not None else 0.0
            max_sec = float(self.debug_config.get("red_monitor_max_sec", 8.0))
            clear_hold_sec = float(self.debug_config.get("clear_hold_sec", 1.0))
            if light_label not in red_labels:
                self.monitor_active = False
                self.violation_active = False
                self.monitor_reason = "red_ended"
                rospy.loginfo("TAILGATING MONITOR END: red ended (%s)", light_label or "unknown")
            elif inside_count > 0:
                violation_started = not self.violation_active
                self.violation_active = True
                self.clear_start_time = None
                rospy.logwarn_throttle(1.0, "TAILGATING VIOLATION: red light and vehicle inside intersection")
            else:
                if self.clear_start_time is None:
                    self.clear_start_time = now
                clear_elapsed = (now - self.clear_start_time).to_sec()
                if clear_elapsed >= clear_hold_sec:
                    self.monitor_active = False
                    self.violation_active = False
                    self.monitor_reason = "clear_hold_elapsed"
                    rospy.loginfo("TAILGATING MONITOR END: clear for %.1fs", clear_elapsed)
            if self.monitor_active and elapsed >= max_sec:
                self.monitor_active = False
                self.violation_active = False
                self.monitor_reason = "red_monitor_timeout"
                rospy.loginfo("TAILGATING MONITOR END: max red monitor %.1fs", max_sec)

        if light_label:
            self.last_light_label = light_label
        return violation_started

    def publish_gridlock_enforcement_events(self, objects, image_msg, light_label: str):
        if self.enforcement_pub is None:
            return
        stamp = image_msg.header.stamp
        if stamp is None or stamp.is_zero():
            stamp = rospy.Time.now()
        for obj in objects:
            msg = make_gridlock_enforcement_message(
                obj,
                stamp,
                self.enforcement_msg_count,
                light_label,
                self.enforcement_config,
            )
            self.enforcement_pub.publish(msg)
            self.enforcement_msg_count = (self.enforcement_msg_count + 1) % 1000000001
            rospy.logwarn(
                "Published gridlock enforcement event: object=%s topic=%s",
                obj.get("id", "unknown"),
                self.enforcement_pub.resolved_name,
            )

    def run_traffic_light_detection(self, raw_image: np.ndarray, map_to_vehicle: np.ndarray) -> Dict:
        projection = self.build_traffic_light_projection(raw_image, map_to_vehicle)
        if projection.get("error"):
            return projection
        roi = crop_image(raw_image, projection["roi_bbox"])
        projection["roi"] = roi
        projection["prediction"] = self.traffic_light_classifier.predict(roi)
        return projection

    def draw_traffic_light_detection(self, image: np.ndarray, projection: Dict):
        if projection.get("error"):
            draw_second_status(image, "traffic light: {}".format(projection["error"]), (0, 255, 255))
            return
        prediction = projection.get("prediction")
        roi = projection.get("roi")
        x1, y1, x2, y2 = projection["roi_bbox"]
        color = class_color(prediction["label"]) if prediction else (0, 255, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 5, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        u, v = projection["pixel"]
        cv2.drawMarker(image, (int(round(u)), int(round(v))), color, cv2.MARKER_CROSS, 20, 2)
        badge_box = self.draw_traffic_light_state_badge(image, prediction)
        self.draw_roi_thumbnail(image, roi, prediction, badge_box)

    def draw_traffic_light_state_badge(self, image: np.ndarray, prediction: Optional[Dict]):
        if prediction:
            state = traffic_light_display_name(prediction["label"])
            text = state
            color = class_color(prediction["label"])
        else:
            text = "TL UNKNOWN"
            color = (0, 255, 255)

        height, width = image.shape[:2]
        del height
        x1 = max(0, width - int(self.debug_config.get("traffic_light_badge_width_px", 230)) - 12)
        y1 = 82
        x2 = width - 12
        y2 = y1 + 36
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
        cv2.putText(image, text, (x1 + 10, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        return x1, y1, x2, y2

    def build_traffic_light_projection(self, image: np.ndarray, map_to_vehicle: np.ndarray) -> Dict:
        height, width = image.shape[:2]
        fx, fy, cx, cy = camera_intrinsics(width, height, self.projection_config)
        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        max_forward = float(self.traffic_light_config.get("max_forward_distance_m", self.hd_map_config.get("max_forward_distance_m", 120.0)))
        min_forward = float(self.traffic_light_config.get("min_forward_distance_m", 0.5))
        max_abs_lateral = float(self.traffic_light_config.get("max_abs_lateral_m", 45.0))
        z_offset = float(self.projection_config.get("traffic_light_z_offset_m", 0.0))

        candidates = []
        for light in self.traffic_light_index.lights:
            p_map = np.array([light.point_local[0], light.point_local[1], light.point_local[2] + z_offset, 1.0], dtype=float)
            vehicle_point = (map_to_vehicle @ p_map)[:3]
            if vehicle_point[0] < min_forward or vehicle_point[0] > max_forward:
                continue
            if abs(float(vehicle_point[1])) > max_abs_lateral:
                continue
            debug = project_point_local_to_image(
                p_map,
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
            score = float(vehicle_point[0]) + abs(float(vehicle_point[1])) * 2.0
            candidates.append((score, light, vehicle_point, debug))
        if not candidates:
            return {"error": "no forward traffic light candidate"}
        candidates.sort(key=lambda row: row[0])
        _score, light, vehicle_point, debug = candidates[0]
        return {
            "error": "",
            "light": light,
            "vehicle_point": vehicle_point,
            "distance": float(np.linalg.norm(vehicle_point[:2])),
            "pixel": debug["pixel"],
            "roi_bbox": make_roi_bbox(debug["pixel"], width, height, self.roi_config),
            "debug": debug,
            "candidate_count": len(candidates),
        }

    def draw_roi_thumbnail(self, image: np.ndarray, roi: Optional[np.ndarray], prediction: Optional[Dict], badge_box=None):
        if roi is None or roi.size == 0:
            return
        thumb_w = int(self.debug_config.get("traffic_light_thumb_width_px", 180))
        if thumb_w <= 0:
            return
        scale = thumb_w / float(max(1, roi.shape[1]))
        thumb_h = max(1, int(round(roi.shape[0] * scale)))
        thumb = cv2.resize(roi, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)
        if badge_box is not None:
            x1 = badge_box[0]
            y1 = badge_box[3] + 8
        else:
            x1 = max(0, image.shape[1] - thumb_w - 12)
            y1 = 126
        x2 = min(image.shape[1], x1 + thumb.shape[1])
        y2 = min(image.shape[0], y1 + thumb.shape[0])
        image[y1:y2, x1:x2] = thumb[: y2 - y1, : x2 - x1]
        color = class_color(prediction["label"]) if prediction else (0, 255, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    def active_intersection_area(self) -> Optional[IntersectionArea]:
        if self.selected:
            return self.selected["area"]
        if self.nearest:
            return self.nearest["area"]
        if self.current_intersections:
            return self.current_intersections[0]
        return None

    def objects_in_current_intersection(self) -> List[Dict]:
        area = self.active_intersection_area()
        if area is None or self.latest_object_msg is None:
            return []
        objects = read_morai_objects(self.latest_object_msg, self.hd_map_config)
        return [obj for obj in objects if point_in_polygon((obj["point"][0], obj["point"][1]), area.polygon)]

    def objects_in_projected_intersection(self, map_to_vehicle: np.ndarray, width: int, height: int) -> List[Dict]:
        area = self.active_intersection_area()
        if area is None:
            return []
        fx, fy, cx, cy = camera_intrinsics(width, height, self.projection_config)
        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        intersection_z = float(self.projection_config.get("intersection_z_m", 0.0))

        intersection_pixels = []
        for x, y in area.polygon:
            p_map = np.array([float(x), float(y), intersection_z, 1.0], dtype=float)
            debug = project_point_local_to_image(
                p_map,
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
            if debug["pixel"] is not None:
                intersection_pixels.append((float(debug["pixel"][0]), float(debug["pixel"][1])))
        if len(intersection_pixels) < 3:
            return []

        inside = []
        objects = self.estimate_bbox_lidar_objects(width, height, fx, fy, cx, cy, camera_position, vehicle_to_camera_rotation)
        if not objects and self.latest_object_msg is not None:
            objects = read_morai_objects(self.latest_object_msg, self.hd_map_config)
        for obj in objects:
            pixel = obj.get("pixel")
            debug = obj.get("projection_debug")
            if pixel is None:
                x, y, z = obj["point"]
                p_map = np.array([float(x), float(y), float(z), 1.0], dtype=float)
                debug = project_point_local_to_image(
                    p_map,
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
                pixel = debug["pixel"]
            if pixel is None:
                continue
            obj_with_projection = dict(obj)
            obj_with_projection["projection_debug"] = debug
            obj_with_projection["pixel"] = (float(pixel[0]), float(pixel[1]))
            obj_with_projection["inside_frame"] = "image_projection"
            if point_in_polygon(obj_with_projection["pixel"], intersection_pixels):
                inside.append(obj_with_projection)
        return inside

    def estimate_bbox_lidar_objects(
        self,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        camera_position: np.ndarray,
        vehicle_to_camera_rotation: np.ndarray,
    ) -> List[Dict]:
        if self.latest_bbox_msg is None or self.latest_lidar_msg is None:
            self.bbox_lidar_object_count = 0
            return []
        boxes = read_bbox_objects(self.latest_bbox_msg)
        if not boxes:
            self.bbox_lidar_object_count = 0
            return []

        lidar_frame = strip_slash(self.latest_lidar_msg.header.frame_id)
        lidar_to_vehicle, source = self.lidar_to_vehicle_matrix(lidar_frame, self.base_frame)
        if lidar_to_vehicle is None:
            rospy.logwarn_throttle(2.0, "Tailgating bbox+lidar skipped: missing lidar extrinsic for %s", lidar_frame)
            self.bbox_lidar_object_count = 0
            return []

        min_depth = float(self.lidar_projection_config.get("min_depth_m", 0.2))
        max_depth = float(self.lidar_projection_config.get("max_depth_m", 120.0))
        min_points = int(self.bbox_object_config.get("min_lidar_points_in_bbox", 5))
        bbox_padding = int(self.bbox_object_config.get("bbox_padding_px", 0))
        max_points = max(1, int(self.bbox_object_config.get("max_lidar_points", 50000)))
        matches_by_box, projected_count, sampled_count = collect_lidar_points_inside_bboxes(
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

        objects = []
        for box, matches in zip(boxes, matches_by_box):
            if len(matches) < min_points:
                continue
            vehicle_points = np.asarray([match["vehicle"] for match in matches], dtype=float)
            vehicle_point = np.median(vehicle_points, axis=0)
            pixel, optical = project_vehicle_point_to_pixel(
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
            if pixel is None:
                continue
            objects.append({
                "id": str(box.get("id", "")),
                "name": "bbox_lidar",
                "group": "bbox_lidar",
                "point": (float(vehicle_point[0]), float(vehicle_point[1]), float(vehicle_point[2])),
                "vehicle_point": (float(vehicle_point[0]), float(vehicle_point[1]), float(vehicle_point[2])),
                "pixel": (float(pixel[0]), float(pixel[1])),
                "projection_debug": {"vehicle": vehicle_point, "optical": optical, "pixel": pixel},
                "bbox_2d": box.get("bbox_2d"),
                "lidar_points_in_bbox": len(matches),
            })
        self.bbox_lidar_object_count = len(objects)
        rospy.loginfo_throttle(
            1.0,
            "tailgating_bbox_lidar: boxes=%d sampled=%d projected=%d objects=%d extrinsic=%s",
            len(boxes),
            sampled_count,
            projected_count,
            len(objects),
            source,
        )
        return objects

    def publish_bbox_lidar_points_debug(
        self,
        image_msg: CompressedImage,
        raw_image: np.ndarray,
        map_to_vehicle: np.ndarray,
        width: int,
        height: int,
    ):
        del map_to_vehicle
        if self.bbox_lidar_points_pub.get_num_connections() <= 0:
            return
        if self.latest_bbox_msg is None or self.latest_lidar_msg is None:
            return
        boxes = read_bbox_objects(self.latest_bbox_msg)
        if not boxes:
            debug_image = raw_image.copy()
            draw_bbox_lidar_points_debug_image(debug_image, [], [], "tailgating bbox+lidar | boxes=0")
            out = encode_compressed_image(image_msg, debug_image)
            if out is not None:
                self.bbox_lidar_points_pub.publish(out)
            return

        lidar_frame = strip_slash(self.latest_lidar_msg.header.frame_id)
        lidar_to_vehicle, source = self.lidar_to_vehicle_matrix(lidar_frame, self.base_frame)
        if lidar_to_vehicle is None:
            return

        fx, fy, cx, cy = camera_intrinsics(width, height, self.projection_config)
        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        min_depth = float(self.lidar_projection_config.get("min_depth_m", 0.2))
        max_depth = float(self.lidar_projection_config.get("max_depth_m", 120.0))
        bbox_padding = int(self.bbox_object_config.get("bbox_padding_px", 0))
        max_points = max(1, int(self.bbox_object_config.get("max_lidar_points", 50000)))
        matches_by_box, projected_count, sampled_count = collect_lidar_points_inside_bboxes(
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
        matched = sum(len(matches) for matches in matches_by_box)
        debug_image = raw_image.copy()
        draw_bbox_lidar_points_debug_image(
            debug_image,
            boxes,
            matches_by_box,
            "tailgating bbox+lidar | boxes={} sampled={} projected={} matched={} extrinsic={}".format(
                len(boxes),
                sampled_count,
                projected_count,
                matched,
                source,
            ),
        )
        out = encode_compressed_image(image_msg, debug_image)
        if out is not None:
            self.bbox_lidar_points_pub.publish(out)

    def draw_projected_inside_objects(self, image: np.ndarray, inside_objects: Sequence[Dict]):
        for obj in inside_objects:
            pixel = obj.get("pixel")
            if pixel is None:
                continue
            u = int(round(float(pixel[0])))
            v = int(round(float(pixel[1])))
            if not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]):
                continue
            cv2.circle(image, (u, v), 9, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(image, (u, v), 7, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.line(image, (u - 12, v), (u + 12, v), (0, 0, 255), 2, cv2.LINE_AA)
            cv2.line(image, (u, v - 12), (u, v + 12), (0, 0, 255), 2, cv2.LINE_AA)

    def lidar_to_vehicle_matrix(self, lidar_frame: str, base_frame: str):
        if not bool(self.lidar_extrinsic_config.get("use_tf_lidar_transform", False)):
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
        matrix[:3, :3] = eul2rotm_zyx_deg(float(rot_zyx[0]), float(rot_zyx[1]), float(rot_zyx[2]))
        matrix[:3, 3] = np.asarray(xyz, dtype=float)
        return matrix

    def draw_tailgating_monitor_status(self, image: np.ndarray, inside_objects: Sequence[Dict]):
        height, width = image.shape[:2]
        del width
        state = "MONITOR" if self.monitor_active else "IDLE"
        color = (0, 0, 255) if self.violation_active and self.monitor_active else (0, 255, 255) if self.monitor_active else (180, 180, 180)
        elapsed = 0.0
        if self.monitor_active and self.monitor_start_time is not None:
            elapsed = (rospy.Time.now() - self.monitor_start_time).to_sec()
        text = "tailgating={} light={} inside={} elapsed={:.1f}s end={}".format(
            state,
            self.last_light_label or "unknown",
            len(inside_objects),
            elapsed,
            self.monitor_reason,
        )
        y1 = max(0, height - 42)
        cv2.rectangle(image, (0, y1), (image.shape[1], height), (0, 0, 0), -1)
        cv2.putText(image, text[:150], (10, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        if self.monitor_active and inside_objects:
            cv2.putText(image, "TAILGATING VIOLATION CANDIDATE", (10, height - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 255), 2, cv2.LINE_AA)

    def draw_intersection_projection(self, image: np.ndarray, map_to_vehicle: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        fx, fy, cx, cy = camera_intrinsics(width, height, self.projection_config)
        camera_position = self.camera_position_in_vehicle()
        vehicle_to_camera_rotation = self.vehicle_to_camera_mount_rotation()
        z_map = float(self.projection_config.get("intersection_z_m", 0.0))
        fill_alpha = float(self.projection_config.get("intersection_fill_alpha", 0.28))
        outline_thickness = int(self.projection_config.get("intersection_outline_thickness", 5))

        drawn = 0
        selected_id = self.selected["area"].area_id if self.selected else ""
        nearest_id = self.nearest["area"].area_id if self.nearest else ""
        for area in self.current_intersections:
            pixels = []
            for x, y in area.polygon:
                p_map = np.array([float(x), float(y), z_map, 1.0], dtype=float)
                debug = project_point_local_to_image(
                    p_map,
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
                pixels.append(debug["pixel"])
            color = (0, 0, 255) if area.area_id == selected_id else (0, 255, 255) if area.area_id == nearest_id else (255, 255, 0)
            if draw_projected_polygon(image, pixels, color, fill_alpha, outline_thickness):
                drawn += 1

        draw_image_status(
            image,
            "A2 LinkType intersection projection | areas={} drawn={} selected={}".format(
                len(self.current_intersections),
                drawn,
                selected_id or nearest_id or "none",
            ),
            (255, 255, 255),
        )
        return image

    def update_selection(self):
        map_to_vehicle = self.lookup_transform_matrix(self.map_frame, self.base_frame)
        if map_to_vehicle is None:
            return
        vehicle_to_map = np.linalg.inv(map_to_vehicle)
        self.ego_xy = (float(vehicle_to_map[0, 3]), float(vehicle_to_map[1, 3]))
        self.ego_yaw = math.degrees(math.atan2(vehicle_to_map[1, 0], vehicle_to_map[0, 0]))
        self.current_intersections = self.hdmap.build_dynamic_intersections(map_to_vehicle)
        self.selected, self.nearest = select_intersection_for_vehicle(
            self.current_intersections, map_to_vehicle, self.hd_map_config
        )

        if self.selected is None:
            if self.nearest:
                rospy.loginfo_throttle(
                    2.0,
                    "No forward intersection candidate. nearest=%s dist=%.1fm vehicle_center=(%.1f,%.1f) x_range=(%.1f,%.1f) y_range=(%.1f,%.1f)",
                    self.nearest["area"].area_id,
                    self.nearest["distance_xy"],
                    self.nearest["center_vehicle"][0],
                    self.nearest["center_vehicle"][1],
                    self.nearest["min_x"],
                    self.nearest["max_x"],
                    self.nearest["min_y"],
                    self.nearest["max_y"],
                )
            self.save_debug_html("no forward intersection candidate")
            return
        self.save_debug_html("")

    def map_xy_to_vehicle(self, point: Point2D, map_to_vehicle: np.ndarray) -> np.ndarray:
        p_map = np.array([float(point[0]), float(point[1]), 0.0, 1.0], dtype=float)
        return (map_to_vehicle @ p_map)[:3]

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

    def save_debug_html(self, status: str):
        if self.html_saved_once and bool(self.debug_config.get("save_html_once", False)):
            return
        if status == "waiting for /tf" and bool(self.debug_config.get("save_after_first_tf_only", True)):
            return
        path = self.debug_config.get("html_path", "/home/yeoh/Police13/tailgating_stage2_intersection_debug.html")
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(make_debug_html(
                    surface_lines=self.hdmap.surface_lines,
                    intersections=self.current_intersections,
                    selected=self.selected,
                    nearest=self.nearest,
                    ego_xy=self.ego_xy,
                    ego_yaw=self.ego_yaw,
                    config=self.hd_map_config,
                    status=status,
                ))
            rospy.loginfo_throttle(2.0, "Saved tailgating stage2 HTML: %s", path)
            if status != "waiting for /tf":
                self.html_saved_once = True
        except Exception as exc:
            rospy.logwarn("Failed to save tailgating stage2 HTML: %s", exc)

    def status_timer(self, _event):
        selected_id = self.selected["area"].area_id if self.selected else ""
        nearest_id = self.nearest["area"].area_id if self.nearest else ""
        gap = self.selected["forward_gap"] if self.selected else -1.0
        lateral = self.selected["center_vehicle"][1] if self.selected else 0.0
        rospy.loginfo(
            "tailgating_stage2_status: tf_msgs=%d intersections=%d selected=%s nearest=%s forward_gap=%.1fm lateral=%.1fm ego=%s lidar_msgs=%d bbox_count=%d bbox_lidar_objects=%d",
            self.tf_count,
            len(self.current_intersections),
            selected_id,
            nearest_id,
            gap,
            lateral,
            self.ego_xy,
            self.lidar_input_count,
            self.bbox_count,
            self.bbox_lidar_object_count,
        )


def make_debug_html(surface_lines: Sequence[MapLine], intersections: Sequence[IntersectionArea], selected: Optional[Dict],
                    nearest: Optional[Dict], ego_xy: Optional[Point2D], ego_yaw: Optional[float], config: Dict, status: str) -> str:
    selected_area = selected["area"] if selected else None
    nearest_area = nearest["area"] if nearest else None
    focus_points = []
    if selected_area is not None:
        focus_points.extend(selected_area.polygon)
    elif intersections:
        for area in intersections:
            focus_points.extend(area.polygon)
    if ego_xy is not None:
        focus_points.append(ego_xy)
    if not focus_points:
        for area in intersections:
            focus_points.extend(area.polygon)
    min_x, min_y, max_x, max_y = bounds_of(focus_points)
    margin = float(config.get("html_context_margin_m", 120.0))
    view_box = "{:.3f} {:.3f} {:.3f} {:.3f}".format(
        min_x - margin,
        -(max_y + margin),
        max(max_x - min_x, 1.0) + margin * 2.0,
        max(max_y - min_y, 1.0) + margin * 2.0,
    )

    line_svg = [
        '<polyline class="surface" points="{}"><title>{}</title></polyline>'.format(svg_points(line.points), escape_html(line.line_id))
        for line in surface_lines
    ]
    area_svg = []
    for area in intersections:
        if selected_area is not None and area.area_id == selected_area.area_id:
            cls = "intersection selected"
        elif nearest_area is not None and area.area_id == nearest_area.area_id:
            cls = "intersection nearest"
        else:
            cls = "intersection"
        title = "ID={} Source={} Type={} PointCount={} Kind={} RoadType={}".format(
            area.area_id,
            area.attrs.get("Source", area.attrs.get("Kind", "")),
            area.attrs.get("Type", ""),
            area.attrs.get("PointCount", ""),
            area.attrs.get("Kind", ""),
            area.attrs.get("RoadType", ""),
        )
        area_svg.append('<polygon class="{}" points="{}"><title>{}</title></polygon>'.format(cls, svg_points(area.polygon), escape_html(title)))

    ego_svg = ""
    if ego_xy is not None:
        x, y = ego_xy
        ego_svg = '<circle class="ego" cx="{:.3f}" cy="{:.3f}" r="4.5"><title>vehicle position</title></circle>'.format(x, y)
        if ego_yaw is not None:
            x2 = x + math.cos(math.radians(ego_yaw)) * 20.0
            y2 = y + math.sin(math.radians(ego_yaw)) * 20.0
            ego_svg += (
                '<line class="ego-heading" x1="{:.3f}" y1="{:.3f}" x2="{:.3f}" y2="{:.3f}">'
                '<title>vehicle heading {:.1f} deg</title></line>'
            ).format(x, y, x2, y2, ego_yaw)

    selected_text = status or "none"
    if selected:
        selected_text = "{} | forward_gap={:.1f}m | lateral={:.1f}m | candidates={}".format(
            selected_area.area_id,
            selected["forward_gap"],
            selected["center_vehicle"][1],
            selected["candidate_count"],
        )
    elif nearest:
        selected_text = "{} | nearest={} dist={:.1f}m center_vehicle=({:.1f},{:.1f}) x_range=({:.1f},{:.1f})".format(
            status or "no forward intersection candidate",
            nearest_area.area_id,
            nearest["distance_xy"],
            nearest["center_vehicle"][0],
            nearest["center_vehicle"][1],
            nearest["min_x"],
            nearest["max_x"],
        )
    source_label = "A2_LINK LinkType={} buffered links".format(config.get("a2_link_types", ["1"]))
    if str(config.get("intersection_source", "")).lower() == "testbed_intersection_belt":
        source_label = "Testbed IntersectionBeltTerminalLine polygon + LaneBeltElementLink map"
    elif str(config.get("intersection_source", "")).lower() != "a2_link_type":
        source_label = "B2_SURFACELINEMARK {}={} endpoints".format(
            config.get("surface_attribute_field", "Kind"),
            config.get("intersection_surface_values", ["505"]),
        )

    return """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Tailgating Stage2 Intersection Debug</title>
  <style>
    html, body { margin: 0; height: 100%; font-family: Arial, sans-serif; background: #0f172a; color: #e5e7eb; }
    .bar { padding: 10px 14px; display: flex; gap: 18px; flex-wrap: wrap; background: #020617; border-bottom: 1px solid #334155; }
    .bar strong { color: #fca5a5; }
    .wrap { height: calc(100% - 48px); padding: 8px; box-sizing: border-box; }
    svg { width: 100%; height: 100%; background: #020617; border: 1px solid #334155; }
    .surface { fill: none; stroke: #94a3b8; stroke-width: 1.0; opacity: 0.62; vector-effect: non-scaling-stroke; }
    .intersection { fill: #64748b; fill-opacity: 0.20; stroke: #f8fafc; stroke-width: 2.0; vector-effect: non-scaling-stroke; }
    .intersection.nearest { fill: #facc15; fill-opacity: 0.44; stroke: #ffffff; stroke-width: 3.5; vector-effect: non-scaling-stroke; }
    .intersection.selected { fill: #ef4444; fill-opacity: 0.62; stroke: #ffffff; stroke-width: 4.5; vector-effect: non-scaling-stroke; }
    .ego { fill: #38bdf8; stroke: #ffffff; stroke-width: 3.0; vector-effect: non-scaling-stroke; }
    .ego-heading { stroke: #facc15; stroke-width: 3.0; vector-effect: non-scaling-stroke; }
  </style>
</head>
<body>
  <div class="bar">
    <span>intersection areas: <strong>__AREA_COUNT__</strong></span>
    <span>surface lines: <strong>__LINE_COUNT__</strong></span>
    <span>selected: <strong>__SELECTED__</strong></span>
    <span>__SOURCE_LABEL__, HD map UTM - local_origin = MORAI map</span>
  </div>
  <div class="wrap">
    <svg viewBox="__VIEW_BOX__" xmlns="http://www.w3.org/2000/svg">
      <g transform="scale(1,-1)">
        __LINES__
        __AREAS__
        __EGO__
      </g>
    </svg>
  </div>
</body>
</html>
""".replace("__AREA_COUNT__", str(len(intersections))) \
    .replace("__LINE_COUNT__", str(len(surface_lines))) \
    .replace("__SELECTED__", escape_html(selected_text)) \
    .replace("__SOURCE_LABEL__", escape_html(source_label)) \
    .replace("__VIEW_BOX__", view_box) \
    .replace("__LINES__", "\n        ".join(line_svg)) \
    .replace("__AREAS__", "\n        ".join(area_svg)) \
    .replace("__EGO__", ego_svg)


def cluster_points(points: Sequence[Point2D], max_distance_m: float) -> List[List[Point2D]]:
    clusters: List[List[Point2D]] = []
    for point in points:
        matching_indexes = []
        for index, cluster in enumerate(clusters):
            if any(distance_xy(point, existing) <= max_distance_m for existing in cluster):
                matching_indexes.append(index)
        if not matching_indexes:
            clusters.append([point])
            continue
        first_index = matching_indexes[0]
        clusters[first_index].append(point)
        for merge_index in reversed(matching_indexes[1:]):
            clusters[first_index].extend(clusters[merge_index])
            del clusters[merge_index]
    return clusters


def cluster_lines(lines: Sequence[MapLine], max_distance_m: float) -> List[List[MapLine]]:
    clusters: List[List[MapLine]] = []
    for line in lines:
        matching_indexes = []
        for index, cluster in enumerate(clusters):
            if any(line_distance(line, existing) <= max_distance_m for existing in cluster):
                matching_indexes.append(index)
        if not matching_indexes:
            clusters.append([line])
            continue
        first_index = matching_indexes[0]
        clusters[first_index].append(line)
        for merge_index in reversed(matching_indexes[1:]):
            clusters[first_index].extend(clusters[merge_index])
            del clusters[merge_index]
    return clusters


def line_distance(a: MapLine, b: MapLine) -> float:
    if not a.points or not b.points:
        return float("inf")
    sample_a = sample_line_points(a.points, 8)
    sample_b = sample_line_points(b.points, 8)
    return min(distance_xy(pa, pb) for pa in sample_a for pb in sample_b)


def sample_line_points(points: Sequence[Point2D], max_count: int) -> List[Point2D]:
    if len(points) <= max_count:
        return list(points)
    if max_count <= 1:
        return [points[0]]
    return [points[int(round(i * (len(points) - 1) / float(max_count - 1)))] for i in range(max_count)]


def map_xy_to_vehicle(point: Point2D, map_to_vehicle: np.ndarray) -> np.ndarray:
    p_map = np.array([float(point[0]), float(point[1]), 0.0, 1.0], dtype=float)
    return (map_to_vehicle @ p_map)[:3]


def select_intersection_for_vehicle(intersections: Sequence[IntersectionArea], map_to_vehicle: np.ndarray,
                                    config: Dict):
    """Shared production/debug selection: nearest area plus best forward area."""
    candidates = []
    nearest_rows = []
    max_distance = float(config.get("max_forward_distance_m", 160.0))
    min_forward_overlap = float(config.get("min_forward_overlap_m", -10.0))
    max_abs_lateral = float(config.get("max_abs_lateral_m", 80.0))
    min_area = float(config.get("min_intersection_area_m2", 0.0))
    max_elongation = float(config.get("max_intersection_elongation", float("inf")))
    for area in intersections:
        # Some testbed IntersectionBelt records are approach-side line/point
        # fragments rather than a drivable intersection area. Never rank these
        # degenerate polygons as nearest/forward enforcement candidates.
        if polygon_area(area.polygon) < min_area or polygon_elongation(area.polygon) > max_elongation:
            continue
        vehicle_points = [map_xy_to_vehicle(point, map_to_vehicle) for point in area.polygon]
        xs = [point[0] for point in vehicle_points]
        ys = [point[1] for point in vehicle_points]
        center = np.mean(np.asarray(vehicle_points, dtype=float), axis=0)
        distance = float(np.linalg.norm(center[:2]))
        nearest_rows.append((distance, area, center, vehicle_points, min(xs), max(xs), min(ys), max(ys), min(xs, key=abs)))
        if max(xs) < min_forward_overlap or abs(float(center[1])) > max_abs_lateral or distance > max_distance:
            continue
        forward_gap = max(0.0, min(x for x in xs if x >= min_forward_overlap))
        candidates.append((forward_gap + abs(float(center[1])) * 1.2, area, center, vehicle_points, forward_gap, distance))
    nearest = None
    if nearest_rows:
        distance, area, center, points, min_x, max_x, min_y, max_y, gap = min(nearest_rows, key=lambda row: row[0])
        nearest = {"area": area, "center_vehicle": center, "vehicle_points": points, "distance_xy": distance,
                   "min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y, "forward_gap_any": gap}
    selected = None
    if candidates:
        _, area, center, points, gap, distance = min(candidates, key=lambda row: row[0])
        selected = {"area": area, "center_vehicle": center, "vehicle_points": points, "forward_gap": gap,
                    "distance_xy": distance, "candidate_count": len(candidates)}
    return selected, nearest


def distance_xy(a: Point2D, b: Point2D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def segment_intersection(a: Point2D, b: Point2D, c: Point2D, d: Point2D):
    r = (b[0]-a[0], b[1]-a[1]); s = (d[0]-c[0], d[1]-c[1])
    denominator = r[0]*s[1] - r[1]*s[0]
    if abs(denominator) < 1e-9:
        return None
    q = (c[0]-a[0], c[1]-a[1])
    t = (q[0]*s[1] - q[1]*s[0]) / denominator
    u = (q[0]*r[1] - q[1]*r[0]) / denominator
    if -1e-7 <= t <= 1.0000001 and -1e-7 <= u <= 1.0000001:
        return a[0]+t*r[0], a[1]+t*r[1]
    return None


def polygon_centroid(polygon: Sequence[Point2D]):
    points = polygon[:-1] if len(polygon) > 1 and polygon[0] == polygon[-1] else polygon
    return tuple(np.mean(np.asarray(points, dtype=float), axis=0))


def polygon_elongation(polygon: Sequence[Point2D]):
    points = polygon[:-1] if len(polygon) > 1 and polygon[0] == polygon[-1] else polygon
    if len(points) < 3:
        return float("inf")
    eigenvalues = np.linalg.eigvalsh(np.cov(np.asarray(points, dtype=float).T))
    return math.sqrt(float(max(eigenvalues)) / max(float(min(eigenvalues)), 1e-9))


def convex_hull(points: Sequence[Point2D]) -> List[Point2D]:
    unique_points = sorted(set((round(float(x), 6), round(float(y), 6)) for x, y in points))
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


def scale_polygon_from_centroid(polygon: Sequence[Point2D], scale: float) -> List[Point2D]:
    open_polygon = list(polygon[:-1] if polygon and polygon[0] == polygon[-1] else polygon)
    if not open_polygon:
        return []
    cx = sum(point[0] for point in open_polygon) / len(open_polygon)
    cy = sum(point[1] for point in open_polygon) / len(open_polygon)
    return [(cx + (x - cx) * scale, cy + (y - cy) * scale) for x, y in open_polygon]


def offset_polygon_from_centroid(polygon: Sequence[Point2D], offset_m: float) -> List[Point2D]:
    open_polygon = list(polygon[:-1] if polygon and polygon[0] == polygon[-1] else polygon)
    if not open_polygon:
        return []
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
            expanded.append((x + offset_m * dx / length, y + offset_m * dy / length))
    return expanded


def buffered_centerline_polygon(points: Sequence[Point2D], half_width: float) -> List[Point2D]:
    if len(points) < 2:
        return []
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


def polygon_area(polygon: Sequence[Point2D]) -> float:
    if len(polygon) < 3:
        return 0.0
    area = 0.0
    for index in range(len(polygon)):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % len(polygon)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def draw_projected_polygon(image: np.ndarray, pixels: Sequence[Optional[Tuple[int, int]]], color, fill_alpha: float, outline_thickness: int) -> bool:
    valid = [pixel for pixel in pixels if pixel is not None]
    if len(valid) < 2:
        return False
    height, width = image.shape[:2]
    clipped = np.array([
        [max(0, min(width - 1, int(x))), max(0, min(height - 1, int(y)))]
        for x, y in valid
    ], dtype=np.int32)
    if len(clipped) >= 3:
        overlay = image.copy()
        cv2.fillPoly(overlay, [clipped], color, cv2.LINE_AA)
        alpha = max(0.0, min(1.0, float(fill_alpha)))
        cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0, image)
    last = None
    for pixel in pixels:
        if pixel is None:
            last = None
            continue
        if last is not None:
            cv2.line(image, last, pixel, (255, 255, 255), max(1, outline_thickness + 3), cv2.LINE_AA)
            cv2.line(image, last, pixel, color, max(1, outline_thickness), cv2.LINE_AA)
        last = pixel
    return True


def draw_image_status(image: np.ndarray, text: str, color):
    height, width = image.shape[:2]
    del height
    cv2.rectangle(image, (0, 0), (width, 36), (0, 0, 0), -1)
    cv2.putText(image, text[:140], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)


def draw_second_status(image: np.ndarray, text: str, color):
    height, width = image.shape[:2]
    del height
    cv2.rectangle(image, (0, 36), (width, 72), (0, 0, 0), -1)
    cv2.putText(image, text[:140], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)


def traffic_light_display_name(label: str) -> str:
    return {
        "red": "RED",
        "yellow": "YELLOW",
        "green": "GREEN",
        "greenleft": "GREEN LEFT",
        "redleft": "RED LEFT",
    }.get(str(label), str(label).upper())


def traffic_light_label(projection: Dict) -> str:
    if projection.get("error"):
        return ""
    prediction = projection.get("prediction")
    if not prediction:
        return ""
    return str(prediction.get("label", "")).lower()


def read_morai_objects(msg, hd_map_config: Dict) -> List[Dict]:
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
            objects.append({
                "id": obj_id,
                "name": read_object_name(obj, obj_id),
                "group": group_name,
                "point": (float(pos.x), float(pos.y), float(pos.z)),
            })
    return object_points_to_map_frame(objects, hd_map_config)


def read_object_name(obj, fallback: str = "") -> str:
    for attr in ("name", "object_name", "class_name", "model_name", "npc_name"):
        value = getattr(obj, attr, None)
        if value not in (None, ""):
            return str(value)
    return str(fallback)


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


def fill_enforcement_datetime(target, stamp):
    value = stamp if stamp is not None and not stamp.is_zero() else rospy.Time.now()
    utc = datetime.datetime.fromtimestamp(value.to_sec(), tz=datetime.timezone.utc)
    target.dyear = utc.year
    target.dmonth = utc.month
    target.dday = utc.day
    target.dhour = utc.hour
    target.dminute = utc.minute
    target.dsecond = utc.second * 1000 + utc.microsecond // 1000
    target.doffset = 0


def make_gridlock_enforcement_message(obj, stamp, msg_count: int, light_label: str, config: Dict):
    msg = GridlockViolationEnforcementData()
    msg.msgCnt = int(msg_count)
    fill_enforcement_datetime(msg.timeStamp, stamp)
    msg.missionInfo.missionId = str(config.get("mission_id", "UNKNOWN"))[:36]
    msg.missionInfo.missionAsignmentId = str(config.get("mission_assignment_id", "UNKNOWN"))[:36]
    msg.missionInfo.vehicleId = str(config.get("vehicle_id", "UNKNOWN"))[:255]
    msg.missionInfo.serviceType = 2
    msg.missionInfo.missionType = 12

    msg.enfInfo.lat = 900000001
    msg.enfInfo.lon = 1800000001
    msg.enfInfo.elev = -4096
    msg.enfInfo.hasElev = False
    msg.enfInfo.enfCode = int(config.get("enforcement_code", 0))
    msg.enfInfo.fileVersion = int(config.get("file_version", 1))
    msg.enfInfo.vehType = 6
    msg.enfInfo.hasVehNumber = False
    msg.enfInfo.hasLane = False
    fill_enforcement_datetime(msg.enfInfo.enfTime, stamp)
    msg.enfInfo.plateFind = 0
    msg.enfInfo.hasPlatePosition = False
    msg.enfInfo.hasVehImage = False
    msg.enfInfo.hasPlateImage = False

    msg.hasVehSpeed = False
    msg.vehSpeed = 0
    msg.signalState = {
        "green": 1,
        "yellow": 2,
        "greenleft": 3,
        "red": 5,
        "redleft": 5,
    }.get(str(light_label).lower(), 0)
    msg.vehMoveType = 0
    msg.signalType = 0
    return msg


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


def main():
    try:
        TailgatingStage2IntersectionDebugNode()
        rospy.spin()
    except Exception as exc:
        rospy.logerr("tailgating_stage2_intersection_debug_node crashed: %s\n%s", exc, traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
