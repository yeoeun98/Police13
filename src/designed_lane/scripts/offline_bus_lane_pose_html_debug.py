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
    HDMapBusLaneLoader,
    bounds_of,
    load_config,
    lookup_transform_matrix,
    read_bag_frame,
)


Point2D = Tuple[float, float]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot K-City HD map bus-lane candidates and ego TF pose into one standalone HTML file."
    )
    parser.add_argument("--bag", default="/home/yeoh/Police13/bag/scene/designedLane/2026-06-23-05-49-38.bag")
    parser.add_argument("--config", default="/home/yeoh/Police13/src/designed_lane/config/bus_lane_violation.yaml")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--output-html", default="/home/yeoh/Police13/bus_lane_ego_pose_debug.html")
    parser.add_argument("--output-log", default="/home/yeoh/Police13/bus_lane_ego_pose_debug.txt")
    parser.add_argument("--image-topic", default="")
    parser.add_argument("--tf-topic", default="")
    parser.add_argument("--context-margin-m", type=float, default=180.0)
    parser.add_argument("--ego-zoom-m", type=float, default=90.0)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    topics = cfg.get("topics", {})
    frames = cfg.get("frames", {})
    args.image_topic = args.image_topic or topics.get("image", "/image_jpeg/compressed")
    args.tf_topic = args.tf_topic or topics.get("tf", "/tf")
    map_frame = frames.get("map", "map")
    base_frame = frames.get("base", "base_link")

    loader = HDMapBusLaneLoader(cfg["hd_map"]["path"], cfg["hd_map"])
    loader.load()

    _image, image_stamp, tf_edges, tf_msg_count = read_bag_frame(
        args.bag,
        args.image_topic,
        args.tf_topic,
        args.frame_index,
    )
    map_to_vehicle = lookup_transform_matrix(tf_edges, map_frame, base_frame, base_frame)
    if map_to_vehicle is None:
        raise RuntimeError("No TF path from {} to {} in bag before selected image".format(map_frame, base_frame))
    vehicle_to_map = np.linalg.inv(map_to_vehicle)
    ego_xy = (float(vehicle_to_map[0, 3]), float(vehicle_to_map[1, 3]))
    ego_z = float(vehicle_to_map[2, 3])
    ego_yaw_deg = math.degrees(math.atan2(vehicle_to_map[1, 0], vehicle_to_map[0, 0]))

    html = make_html(args, cfg, loader, ego_xy, ego_z, ego_yaw_deg, image_stamp, tf_msg_count, map_to_vehicle, vehicle_to_map)
    log = make_log(args, cfg, loader, ego_xy, ego_z, ego_yaw_deg, image_stamp, tf_msg_count, map_to_vehicle, vehicle_to_map)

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


def make_html(args, cfg: Dict, loader: HDMapBusLaneLoader, ego_xy: Point2D, ego_z: float, ego_yaw_deg: float,
              image_stamp, tf_msg_count: int, map_to_vehicle: np.ndarray, vehicle_to_map: np.ndarray) -> str:
    background_lines = loader.all_links
    bus_points = [point for lane in loader.bus_lanes for point in lane.polygon]
    ego_points = [ego_xy]
    min_x, min_y, max_x, max_y = bounds_of(bus_points + ego_points)
    pad = float(args.context_margin_m)
    view_box = make_view_box(min_x - pad, min_y - pad, max_x + pad, max_y + pad)
    ego_zoom = float(args.ego_zoom_m)
    ego_view_box = make_view_box(ego_xy[0] - ego_zoom, ego_xy[1] - ego_zoom, ego_xy[0] + ego_zoom, ego_xy[1] + ego_zoom)

    all_link_svg = []
    for link in background_lines:
        all_link_svg.append(
            '<polyline class="all-link" points="{}"><title>{}</title></polyline>'.format(
                svg_points(link.points), escape_html(link.link_id)
            )
        )

    bus_lane_svg = []
    for lane in loader.bus_lanes:
        attrs = lane.source_attrs
        title = "ID={} | LinkType={} | LaneNo={}".format(
            attrs.get("ID", lane.lane_id),
            attrs.get("LinkType", ""),
            attrs.get("LaneNo", ""),
        )
        bus_lane_svg.append(
            '<polygon class="bus-lane" points="{}"><title>{}</title></polygon>'.format(
                svg_points(lane.polygon), escape_html(title)
            )
        )

    ego_svg = make_ego_svg(ego_xy, ego_yaw_deg)
    hd_cfg = cfg.get("hd_map", {})
    return """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Bus Lane Ego Pose Debug</title>
  <style>
    html, body { margin: 0; height: 100%; font-family: Arial, sans-serif; background: #111827; color: #e5e7eb; }
    .bar { padding: 10px 14px; background: #0f172a; border-bottom: 1px solid #334155; display: flex; gap: 18px; align-items: center; flex-wrap: wrap; }
    .bar strong { color: #fca5a5; }
    .grid { height: calc(100% - 58px); display: grid; grid-template-rows: 1fr 1fr; gap: 8px; padding: 8px; box-sizing: border-box; }
    .panel { min-height: 0; border: 1px solid #334155; background: #020617; position: relative; }
    .label { position: absolute; top: 8px; left: 10px; z-index: 1; background: rgba(15,23,42,0.88); padding: 4px 8px; border-radius: 4px; font-size: 13px; }
    svg { width: 100%; height: 100%; background: #020617; }
    .all-link { fill: none; stroke: #94a3b8; stroke-width: 0.45; opacity: 0.24; vector-effect: non-scaling-stroke; }
    .bus-lane { fill: #ef4444; fill-opacity: 0.72; stroke: #ffffff; stroke-width: 2.8; opacity: 1.0; vector-effect: non-scaling-stroke; }
    .ego-dot { fill: #22c55e; stroke: #ffffff; stroke-width: 3.0; vector-effect: non-scaling-stroke; }
    .ego-arrow { fill: none; stroke: #22c55e; stroke-width: 6.0; stroke-linecap: round; stroke-linejoin: round; vector-effect: non-scaling-stroke; }
    .ego-ring { fill: none; stroke: #facc15; stroke-width: 3.0; stroke-dasharray: 8 6; vector-effect: non-scaling-stroke; }
  </style>
</head>
<body>
  <div class="bar">
    <span>HD map 좌표 변환: <strong>UTM -> MORAI local</strong></span>
    <span>origin: <strong>__ORIGIN__</strong></span>
    <span>ego local: <strong>__EGO__</strong></span>
    <span>yaw: <strong>__YAW__ deg</strong></span>
    <span>image stamp: <strong>__STAMP__</strong></span>
  </div>
  <div class="grid">
    <div class="panel">
      <div class="label">SURFACELINEMARK/A2_LINK local map + 지정차로 후보 + ego pose</div>
      <svg viewBox="__VIEW_BOX__" xmlns="http://www.w3.org/2000/svg">
        <g transform="scale(1,-1)">
          __ALL_LINKS__
          __BUS_LANES__
          __EGO__
        </g>
      </svg>
    </div>
    <div class="panel">
      <div class="label">ego 주변 확대</div>
      <svg viewBox="__EGO_VIEW_BOX__" xmlns="http://www.w3.org/2000/svg">
        <g transform="scale(1,-1)">
          __ALL_LINKS__
          __BUS_LANES__
          __EGO__
        </g>
      </svg>
    </div>
  </div>
</body>
</html>
""".replace("__ORIGIN__", escape_html(str(hd_cfg.get("local_origin_in_global", [])))) \
    .replace("__EGO__", "{:.3f}, {:.3f}, z={:.3f}".format(ego_xy[0], ego_xy[1], ego_z), 1) \
    .replace("__YAW__", "{:.3f}".format(ego_yaw_deg)) \
    .replace("__STAMP__", escape_html(str(image_stamp))) \
    .replace("__VIEW_BOX__", view_box) \
    .replace("__EGO_VIEW_BOX__", ego_view_box) \
    .replace("__ALL_LINKS__", "\n          ".join(all_link_svg)) \
    .replace("__BUS_LANES__", "\n          ".join(bus_lane_svg)) \
    .replace("__EGO__", ego_svg)


def make_ego_svg(ego_xy: Point2D, yaw_deg: float) -> str:
    x, y = ego_xy
    yaw = math.radians(yaw_deg)
    length = 18.0
    head = 7.0
    tip = (x + math.cos(yaw) * length, y + math.sin(yaw) * length)
    left = (tip[0] - math.cos(yaw - 0.55) * head, tip[1] - math.sin(yaw - 0.55) * head)
    right = (tip[0] - math.cos(yaw + 0.55) * head, tip[1] - math.sin(yaw + 0.55) * head)
    return """
          <circle class="ego-ring" cx="{x:.3f}" cy="{y:.3f}" r="14.0"><title>ego pose</title></circle>
          <circle class="ego-dot" cx="{x:.3f}" cy="{y:.3f}" r="5.0"><title>ego local x={x:.3f}, y={y:.3f}, yaw={yaw:.3f}</title></circle>
          <path class="ego-arrow" d="M {x:.3f},{y:.3f} L {tx:.3f},{ty:.3f} M {tx:.3f},{ty:.3f} L {lx:.3f},{ly:.3f} M {tx:.3f},{ty:.3f} L {rx:.3f},{ry:.3f}" />
""".format(x=x, y=y, yaw=yaw_deg, tx=tip[0], ty=tip[1], lx=left[0], ly=left[1], rx=right[0], ry=right[1])


def make_log(args, cfg: Dict, loader: HDMapBusLaneLoader, ego_xy: Point2D, ego_z: float, ego_yaw_deg: float,
             image_stamp, tf_msg_count: int, map_to_vehicle: np.ndarray, vehicle_to_map: np.ndarray) -> str:
    hd_cfg = cfg.get("hd_map", {})
    origin = hd_cfg.get("local_origin_in_global", [0.0, 0.0, 0.0])
    ego_utm = [ego_xy[0] + float(origin[0]), ego_xy[1] + float(origin[1]), ego_z + float(origin[2])]
    lines = []
    lines.append("==== offline bus lane ego pose HTML debug ====")
    lines.append("bag_path: {}".format(args.bag))
    lines.append("frame_index: {}".format(args.frame_index))
    lines.append("image_topic: {}".format(args.image_topic))
    lines.append("tf_topic: {}".format(args.tf_topic))
    lines.append("image_stamp: {}".format(image_stamp))
    lines.append("tf_messages_read_before_image: {}".format(tf_msg_count))
    lines.append("")
    lines.append("[coordinate]")
    lines.append("hd_map_prj: WGS_1984_UTM_Zone_52N")
    lines.append("convert_utm_to_local: {}".format(hd_cfg.get("convert_utm_to_local", False)))
    lines.append("local_origin_in_global: {}".format(origin))
    lines.append("plot_frame: MORAI local map frame, same frame as TF map")
    lines.append("")
    lines.append("[ego pose]")
    lines.append("ego_local_xyz: [{:.6f}, {:.6f}, {:.6f}]".format(ego_xy[0], ego_xy[1], ego_z))
    lines.append("ego_utm52n_estimated_xyz: [{:.6f}, {:.6f}, {:.6f}]".format(*ego_utm))
    lines.append("ego_yaw_map_deg: {:.6f}".format(ego_yaw_deg))
    lines.append("vehicle_to_map_matrix:")
    lines.extend(format_matrix(vehicle_to_map))
    lines.append("map_to_vehicle_matrix:")
    lines.extend(format_matrix(map_to_vehicle))
    lines.append("")
    lines.append("[HD map bus lane]")
    lines.append("source_file: {}".format(loader.source_file))
    lines.append("bus_lane_link_types: {}".format(hd_cfg.get("bus_lane_link_types", [])))
    lines.append("loaded_bus_lanes: {}".format(len(loader.bus_lanes)))
    for lane_index, lane in enumerate(loader.bus_lanes[:10]):
        min_x, min_y, max_x, max_y = bounds_of(lane.polygon)
        attrs = lane.source_attrs
        lines.append(
            "lane[{}]: id={} LinkType={} LaneNo={} bbox_local=[{:.3f},{:.3f},{:.3f},{:.3f}]".format(
                lane_index,
                lane.lane_id,
                attrs.get("LinkType", ""),
                attrs.get("LaneNo", ""),
                min_x,
                min_y,
                max_x,
                max_y,
            )
        )
    return "\n".join(lines)


def make_view_box(min_x: float, min_y: float, max_x: float, max_y: float) -> str:
    width = max(max_x - min_x, 1.0)
    height = max(max_y - min_y, 1.0)
    return "{:.3f} {:.3f} {:.3f} {:.3f}".format(min_x, -max_y, width, height)


def svg_points(points: Sequence[Point2D]) -> str:
    return " ".join("{:.3f},{:.3f}".format(x, y) for x, y in points)


def escape_html(value: str) -> str:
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
