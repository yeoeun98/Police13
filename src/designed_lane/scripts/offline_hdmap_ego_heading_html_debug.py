#!/usr/bin/env python3
import argparse
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from offline_bus_lane_projection_debug import (  # noqa: E402
    BusLaneGeometry,
    HDMapBusLaneLoader,
    MapLinkGeometry,
    bounds_of,
    load_config,
    lookup_transform_matrix,
    read_bag_frame,
)


Point2D = Tuple[float, float]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Write an HTML debug map showing nearby K-City HD map, ego position, and ego heading from bag TF."
    )
    parser.add_argument("--bag", required=True)
    parser.add_argument("--config", default="/home/yeoh/Police13/src/designed_lane/config/bus_lane_violation.yaml")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--output-html", default="/home/yeoh/Police13/hdmap_ego_heading_debug.html")
    parser.add_argument("--output-log", default="/home/yeoh/Police13/hdmap_ego_heading_debug.txt")
    parser.add_argument("--image-topic", default="")
    parser.add_argument("--tf-topic", default="")
    parser.add_argument("--view-radius-m", type=float, default=120.0)
    parser.add_argument("--arrow-length-m", type=float, default=25.0)
    parser.add_argument(
        "--plot-frame",
        choices=["vehicle", "map"],
        default="vehicle",
        help="Draw the HTML in vehicle coordinates or HD-map local coordinates.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    topics = cfg.get("topics", {})
    frames = cfg.get("frames", {})
    image_topic = args.image_topic or topics.get("image", "/image_jpeg/compressed")
    tf_topic = args.tf_topic or topics.get("tf", "/tf")
    object_topic = topics.get("object", "/Object_topic")
    map_frame = frames.get("map", "map")
    base_frame = frames.get("base", "base_link")

    loader = HDMapBusLaneLoader(cfg["hd_map"]["path"], cfg["hd_map"])
    loader.load()

    _image, image_stamp, tf_edges, tf_count, _object_msg, _object_stamp, _object_count = read_bag_frame(
        args.bag,
        image_topic,
        tf_topic,
        object_topic,
        args.frame_index,
    )
    map_to_vehicle = lookup_transform_matrix(tf_edges, map_frame, base_frame, base_frame)
    if map_to_vehicle is None:
        raise RuntimeError("No TF path {} -> {} before selected frame".format(map_frame, base_frame))

    vehicle_to_map = np.linalg.inv(map_to_vehicle)
    ego_xyz = vehicle_to_map[:3, 3].astype(float)
    yaw_deg = math.degrees(math.atan2(vehicle_to_map[1, 0], vehicle_to_map[0, 0]))

    background_links = getattr(loader, "surface_lines", None) or loader.all_links
    nearby_links = links_near_ego(background_links, ego_xyz[:2], float(args.view_radius_m))
    nearby_bus_lanes = lanes_near_ego(loader.bus_lanes, ego_xyz[:2], float(args.view_radius_m))

    plot_links = nearby_links
    plot_bus_lanes = nearby_bus_lanes
    plot_ego_xyz = ego_xyz
    plot_yaw_deg = yaw_deg
    if args.plot_frame == "vehicle":
        plot_links = transform_links_to_vehicle(nearby_links, map_to_vehicle)
        plot_bus_lanes = transform_lanes_to_vehicle(nearby_bus_lanes, map_to_vehicle)
        plot_ego_xyz = np.array([0.0, 0.0, 0.0], dtype=float)
        plot_yaw_deg = 0.0

    html = build_html(
        args,
        cfg,
        plot_links,
        plot_bus_lanes,
        plot_ego_xyz,
        plot_yaw_deg,
        image_stamp,
        tf_count,
        vehicle_to_map,
        map_to_vehicle,
        ego_xyz,
        yaw_deg,
    )
    log = build_log(
        args,
        cfg,
        nearby_links,
        nearby_bus_lanes,
        ego_xyz,
        yaw_deg,
        image_stamp,
        tf_count,
        vehicle_to_map,
        map_to_vehicle,
        plot_bus_lanes,
    )

    os.makedirs(os.path.dirname(args.output_html) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_log) or ".", exist_ok=True)
    with open(args.output_html, "w", encoding="utf-8") as f:
        f.write(html)
    with open(args.output_log, "w", encoding="utf-8") as f:
        f.write(log)
        f.write("\n")

    print(log)
    print("")
    print("Wrote HTML: {}".format(args.output_html))
    print("Wrote log: {}".format(args.output_log))


def links_near_ego(links, ego_xy: Sequence[float], radius: float):
    result = []
    for link in links:
        if any(distance_xy(point, ego_xy) <= radius for point in link.points):
            result.append(link)
    return result


def lanes_near_ego(lanes, ego_xy: Sequence[float], radius: float):
    result = []
    for lane in lanes:
        if any(distance_xy(point, ego_xy) <= radius for point in lane.polygon):
            result.append(lane)
    return result


def distance_xy(point: Sequence[float], ego_xy: Sequence[float]) -> float:
    return math.hypot(float(point[0]) - float(ego_xy[0]), float(point[1]) - float(ego_xy[1]))


def transform_links_to_vehicle(links, map_to_vehicle: np.ndarray):
    transformed = []
    for link in links:
        transformed.append(
            MapLinkGeometry(
                link_id=link.link_id,
                points=transform_points_to_vehicle(link.points, map_to_vehicle),
                source_attrs=link.source_attrs,
            )
        )
    return transformed


def transform_lanes_to_vehicle(lanes, map_to_vehicle: np.ndarray):
    transformed = []
    for lane in lanes:
        transformed.append(
            BusLaneGeometry(
                lane_id=lane.lane_id,
                polygon=transform_points_to_vehicle(lane.polygon, map_to_vehicle),
                centerline=transform_points_to_vehicle(lane.centerline, map_to_vehicle),
                source_attrs=lane.source_attrs,
            )
        )
    return transformed


def transform_points_to_vehicle(points: Sequence[Point2D], map_to_vehicle: np.ndarray) -> List[Point2D]:
    result = []
    for x, y in points:
        p_map = np.array([float(x), float(y), 0.0, 1.0], dtype=float)
        p_vehicle = map_to_vehicle @ p_map
        result.append((float(p_vehicle[0]), float(p_vehicle[1])))
    return result


def build_html(args, cfg: Dict, links, bus_lanes, ego_xyz: np.ndarray, yaw_deg: float, image_stamp,
               tf_count: int, vehicle_to_map: np.ndarray, map_to_vehicle: np.ndarray,
               ego_map_xyz: np.ndarray, ego_map_yaw_deg: float) -> str:
    radius = float(args.view_radius_m)
    if args.plot_frame == "vehicle":
        min_x, min_y, max_x, max_y = -radius * 0.35, -radius, radius, radius
    else:
        min_x, min_y, max_x, max_y = ego_xyz[0] - radius, ego_xyz[1] - radius, ego_xyz[0] + radius, ego_xyz[1] + radius
    view_box = make_view_box(min_x, min_y, max_x, max_y)

    link_svg = [
        '<polyline class="surface" points="{}"><title>{}</title></polyline>'.format(svg_points(link.points), escape_html(link.link_id))
        for link in links
    ]
    bus_svg = []
    for lane in bus_lanes:
        title = "ID={} LinkType={} LaneNo={}".format(
            lane.source_attrs.get("ID", lane.lane_id),
            lane.source_attrs.get("LinkType", ""),
            lane.source_attrs.get("LaneNo", ""),
        )
        bus_svg.append('<polygon class="bus" points="{}"><title>{}</title></polygon>'.format(svg_points(lane.polygon), escape_html(title)))

    ego_svg = make_ego_svg(ego_xyz, yaw_deg, float(args.arrow_length_m))
    axes_svg = make_vehicle_axes_svg(ego_xyz, yaw_deg, float(args.arrow_length_m) * 0.8)
    hd_cfg = cfg.get("hd_map", {})

    return """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>HD Map Ego Heading Debug</title>
  <style>
    html, body { margin: 0; height: 100%; font-family: Arial, sans-serif; background: #0b1020; color: #e5e7eb; }
    .bar { padding: 10px 14px; background: #111827; border-bottom: 1px solid #334155; display: flex; gap: 18px; flex-wrap: wrap; align-items: center; }
    .bar strong { color: #fde68a; }
    .wrap { height: calc(100% - 58px); padding: 8px; box-sizing: border-box; }
    svg { width: 100%; height: 100%; background: #020617; border: 1px solid #334155; }
    .surface { fill: none; stroke: #94a3b8; stroke-width: 0.55; opacity: 0.35; vector-effect: non-scaling-stroke; }
    .bus { fill: #ef4444; fill-opacity: 0.42; stroke: #ffffff; stroke-width: 2.5; vector-effect: non-scaling-stroke; }
    .ego { fill: #38bdf8; stroke: #ffffff; stroke-width: 3; vector-effect: non-scaling-stroke; }
    .heading { fill: none; stroke: #facc15; stroke-width: 6; stroke-linecap: round; stroke-linejoin: round; vector-effect: non-scaling-stroke; }
    .xaxis { fill: none; stroke: #22c55e; stroke-width: 4; stroke-linecap: round; vector-effect: non-scaling-stroke; }
    .yaxis { fill: none; stroke: #fb7185; stroke-width: 4; stroke-linecap: round; vector-effect: non-scaling-stroke; }
    .label { fill: #ffffff; font-size: 12px; paint-order: stroke; stroke: #020617; stroke-width: 3px; vector-effect: non-scaling-stroke; }
  </style>
</head>
<body>
  <div class="bar">
    <span>bag: <strong>__BAG__</strong></span>
    <span>frame: <strong>__FRAME__</strong></span>
    <span>stamp: <strong>__STAMP__</strong></span>
    <span>plot frame: <strong>__PLOT_FRAME__</strong></span>
    <span>ego plot xyz: <strong>__EGO__</strong></span>
    <span>ego map xyz: <strong>__EGO_MAP__</strong></span>
    <span>yaw map deg: <strong>__YAW_MAP__</strong></span>
    <span>origin: <strong>__ORIGIN__</strong></span>
    <span>near links/bus: <strong>__COUNTS__</strong></span>
  </div>
  <div class="wrap">
    <svg viewBox="__VIEW_BOX__" xmlns="http://www.w3.org/2000/svg">
      <g transform="scale(1,-1)">
        __LINKS__
        __BUS__
        __AXES__
        __EGO_SHAPE__
      </g>
      <text class="label" x="12" y="24">vehicle plot: ego=(0,0), +X=forward, +Y=left | yellow/green: +X, pink: +Y</text>
    </svg>
  </div>
</body>
</html>
""".replace("__BAG__", escape_html(os.path.basename(args.bag))) \
        .replace("__FRAME__", str(args.frame_index)) \
        .replace("__STAMP__", escape_html(str(image_stamp))) \
        .replace("__PLOT_FRAME__", escape_html(args.plot_frame)) \
        .replace("__EGO__", "{:.3f}, {:.3f}, {:.3f}".format(float(ego_xyz[0]), float(ego_xyz[1]), float(ego_xyz[2]))) \
        .replace("__EGO_MAP__", "{:.3f}, {:.3f}, {:.3f}".format(float(ego_map_xyz[0]), float(ego_map_xyz[1]), float(ego_map_xyz[2]))) \
        .replace("__YAW_MAP__", "{:.3f}".format(ego_map_yaw_deg)) \
        .replace("__ORIGIN__", escape_html(str(hd_cfg.get("local_origin_in_global", [])))) \
        .replace("__COUNTS__", "{}/{}".format(len(links), len(bus_lanes))) \
        .replace("__VIEW_BOX__", view_box) \
        .replace("__LINKS__", "\n        ".join(link_svg)) \
        .replace("__BUS__", "\n        ".join(bus_svg)) \
        .replace("__AXES__", axes_svg) \
        .replace("__EGO_SHAPE__", ego_svg)


def make_ego_svg(ego_xyz: np.ndarray, yaw_deg: float, length: float) -> str:
    x, y = float(ego_xyz[0]), float(ego_xyz[1])
    yaw = math.radians(yaw_deg)
    tip = (x + math.cos(yaw) * length, y + math.sin(yaw) * length)
    head = max(4.0, length * 0.25)
    left = (tip[0] - math.cos(yaw - 0.55) * head, tip[1] - math.sin(yaw - 0.55) * head)
    right = (tip[0] - math.cos(yaw + 0.55) * head, tip[1] - math.sin(yaw + 0.55) * head)
    return """
        <circle class="ego" cx="{x:.3f}" cy="{y:.3f}" r="5.5"><title>ego local x={x:.3f} y={y:.3f} yaw={yaw:.3f}</title></circle>
        <path class="heading" d="M {x:.3f},{y:.3f} L {tx:.3f},{ty:.3f} M {tx:.3f},{ty:.3f} L {lx:.3f},{ly:.3f} M {tx:.3f},{ty:.3f} L {rx:.3f},{ry:.3f}" />
""".format(x=x, y=y, yaw=yaw_deg, tx=tip[0], ty=tip[1], lx=left[0], ly=left[1], rx=right[0], ry=right[1])


def make_vehicle_axes_svg(ego_xyz: np.ndarray, yaw_deg: float, length: float) -> str:
    x, y = float(ego_xyz[0]), float(ego_xyz[1])
    yaw = math.radians(yaw_deg)
    x_tip = (x + math.cos(yaw) * length, y + math.sin(yaw) * length)
    y_tip = (x + math.cos(yaw + math.pi * 0.5) * length, y + math.sin(yaw + math.pi * 0.5) * length)
    return """
        <path class="xaxis" d="M {x:.3f},{y:.3f} L {xx:.3f},{xy:.3f}" />
        <path class="yaxis" d="M {x:.3f},{y:.3f} L {yx:.3f},{yy:.3f}" />
""".format(x=x, y=y, xx=x_tip[0], xy=x_tip[1], yx=y_tip[0], yy=y_tip[1])


def build_log(args, cfg: Dict, links, bus_lanes, ego_xyz: np.ndarray, yaw_deg: float, image_stamp,
              tf_count: int, vehicle_to_map: np.ndarray, map_to_vehicle: np.ndarray,
              plot_bus_lanes=None) -> str:
    hd_cfg = cfg.get("hd_map", {})
    origin = hd_cfg.get("local_origin_in_global", [0.0, 0.0, 0.0])
    ego_utm = [
        float(ego_xyz[0]) + float(origin[0]),
        float(ego_xyz[1]) + float(origin[1]),
        float(ego_xyz[2]) + float(origin[2]),
    ]
    lines = [
        "==== offline HD map ego heading debug ====",
        "bag_path: {}".format(args.bag),
        "frame_index: {}".format(args.frame_index),
        "image_stamp: {}".format(image_stamp),
        "tf_messages_read_before_image: {}".format(tf_count),
        "plot_frame: {}".format(args.plot_frame),
        "view_radius_m: {:.3f}".format(float(args.view_radius_m)),
        "nearby_surface_or_links: {}".format(len(links)),
        "nearby_bus_lanes: {}".format(len(bus_lanes)),
        "",
        "[ego pose]",
        "ego_local_xyz: [{:.6f}, {:.6f}, {:.6f}]".format(float(ego_xyz[0]), float(ego_xyz[1]), float(ego_xyz[2])),
        "ego_utm52n_estimated_xyz: [{:.6f}, {:.6f}, {:.6f}]".format(*ego_utm),
        "ego_yaw_map_deg: {:.6f}".format(yaw_deg),
        "ego_plot_xyz: [0.000000, 0.000000, 0.000000]" if args.plot_frame == "vehicle" else
        "ego_plot_xyz: [{:.6f}, {:.6f}, {:.6f}]".format(float(ego_xyz[0]), float(ego_xyz[1]), float(ego_xyz[2])),
        "ego_plot_yaw_deg: 0.000000" if args.plot_frame == "vehicle" else "ego_plot_yaw_deg: {:.6f}".format(yaw_deg),
        "",
        "vehicle_to_map_matrix:",
    ]
    lines.extend(format_matrix(vehicle_to_map))
    lines.append("map_to_vehicle_matrix:")
    lines.extend(format_matrix(map_to_vehicle))
    if args.plot_frame == "vehicle" and plot_bus_lanes:
        lines.append("")
        lines.append("[nearby bus lane polygons in vehicle frame]")
        for lane in plot_bus_lanes[:10]:
            vertices = ", ".join("({:.3f},{:.3f})".format(float(x), float(y)) for x, y in lane.polygon[:8])
            if len(lane.polygon) > 8:
                vertices += ", ..."
            lines.append("{}: {}".format(lane.lane_id, vertices))
    return "\n".join(lines)


def make_view_box(min_x: float, min_y: float, max_x: float, max_y: float) -> str:
    width = max(max_x - min_x, 1.0)
    height = max(max_y - min_y, 1.0)
    return "{:.3f} {:.3f} {:.3f} {:.3f}".format(min_x, -max_y, width, height)


def svg_points(points: Sequence[Point2D]) -> str:
    return " ".join("{:.3f},{:.3f}".format(float(x), float(y)) for x, y in points)


def escape_html(value) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def format_matrix(matrix: np.ndarray) -> List[str]:
    return ["  " + " ".join("{: .6f}".format(float(value)) for value in row) for row in matrix]


if __name__ == "__main__":
    main()
