#!/usr/bin/env python3
import argparse
import html
import os
import sys
from typing import Iterable, List, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from tailgating_detector_node import (  # noqa: E402
    HDMapIntersectionIndex,
    IntersectionArea,
    SimpleShapefile,
    lonlat_to_utm52n,
)


Point2D = Tuple[float, float]


def main():
    args = parse_args()
    index = HDMapIntersectionIndex(args.map_root, baegok_buffer_m=args.baegok_buffer_m)
    baegok_edges = load_baegok_edges(index)
    baegok_drive_edges = load_baegok_drive_edges(index)
    baegok_intersections = [
        area for area in index.intersections
        if area.source.startswith("baegok")
    ]

    if not baegok_intersections:
        raise RuntimeError("No Baegok intersection areas were loaded from the HD map.")

    expected_area = choose_example_intersection(baegok_intersections)
    ego_xy = choose_example_ego_position(
        expected_area,
        baegok_drive_edges,
        index,
        args.max_distance_m,
    )
    selected_area = index.find_current_intersection(ego_xy, args.max_distance_m)

    if selected_area is None:
        raise RuntimeError("find_current_intersection returned None for the generated Baegok test point.")

    html_text = render_html(
        edges=baegok_edges,
        intersections=baegok_intersections,
        expected_area=expected_area,
        selected_area=selected_area,
        ego_xy=ego_xy,
        max_distance_m=args.max_distance_m,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html_text)

    print("Baegok intersection verification map written:")
    print(args.output)
    print()
    print("Example ego UTM52N position:")
    print("x={:.3f}, y={:.3f}".format(ego_xy[0], ego_xy[1]))
    print("ego is outside selected intersection={}".format(not selected_area.contains(ego_xy)))
    print()
    print("find_current_intersection result:")
    print("area_id={}".format(selected_area.area_id))
    print("source={}".format(selected_area.source))
    print("bbox={}".format(tuple(round(v, 3) for v in selected_area.bbox)))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize Baegok HD-map intersection lookup using tailgating_detector_node.py logic."
    )
    parser.add_argument(
        "--map-root",
        default="/home/yeoh/Police13/HD-Map",
        help="Root directory containing the HD-Map folders.",
    )
    parser.add_argument(
        "--output",
        default="/home/yeoh/Police13/src/tailgating_detector/baegok_intersection_verification.html",
        help="Output HTML path.",
    )
    parser.add_argument(
        "--baegok-buffer-m",
        type=float,
        default=4.0,
        help="Small outward buffer used after converting Baegok internal junction edges into compact polygons.",
    )
    parser.add_argument(
        "--max-distance-m",
        type=float,
        default=80.0,
        help="Search radius passed to find_current_intersection().",
    )
    return parser.parse_args()


def load_baegok_edges(index: HDMapIntersectionIndex) -> List[List[Point2D]]:
    shp_path = index._find_file("baegok.shp")
    if not shp_path:
        raise RuntimeError("Could not find baegok.shp under {}".format(index.map_root))

    edges = []
    for attrs, parts in SimpleShapefile(shp_path).read():
        if attrs.get("element") != "edge":
            continue
        for part in parts:
            points = [lonlat_to_utm52n(x, y) for x, y, _ in part]
            if len(points) >= 2:
                edges.append(points)
    return edges


def load_baegok_drive_edges(index: HDMapIntersectionIndex) -> List[List[Point2D]]:
    shp_path = index._find_file("baegok.shp")
    if not shp_path:
        raise RuntimeError("Could not find baegok.shp under {}".format(index.map_root))

    edges = []
    for attrs, parts in SimpleShapefile(shp_path).read():
        edge_id = attrs.get("id", "")
        if attrs.get("element") != "edge" or edge_id.startswith(":"):
            continue
        for part in parts:
            points = [lonlat_to_utm52n(x, y) for x, y, _ in part]
            if len(points) >= 2:
                edges.append(points)
    return edges


def choose_example_intersection(intersections: Sequence[IntersectionArea]) -> IntersectionArea:
    def score(area: IntersectionArea) -> float:
        min_x, min_y, max_x, max_y = area.bbox
        width = max_x - min_x
        height = max_y - min_y
        size_score = abs(width - 28.0) + abs(height - 28.0)
        shape_score = abs(width - height) * 0.2
        return size_score + shape_score

    reasonable = [
        area for area in intersections
        if 8.0 <= area.bbox[2] - area.bbox[0] <= 70.0
        and 8.0 <= area.bbox[3] - area.bbox[1] <= 70.0
    ]
    candidates = reasonable or list(intersections)
    return min(candidates, key=score)


def choose_example_ego_position(
    area: IntersectionArea,
    drive_edges: Sequence[Sequence[Point2D]],
    index: HDMapIntersectionIndex,
    max_distance_m: float,
) -> Point2D:
    center = area_center(area)
    candidate_points = [
        point for edge in drive_edges for point in edge
        if not area.contains(point)
    ]
    if not candidate_points:
        return offset_from_area(area, 35.0)

    def candidate_score(point: Point2D) -> float:
        distance = distance_2d(point, center)
        selected = index.find_current_intersection(point, max_distance_m)
        mismatch_penalty = 10000.0 if selected is None or selected.area_id != area.area_id else 0.0
        inside_penalty = 10000.0 if area.contains(point) else 0.0
        return mismatch_penalty + inside_penalty + abs(distance - 35.0)

    best = min(candidate_points, key=candidate_score)
    selected = index.find_current_intersection(best, max_distance_m)
    if selected is not None and selected.area_id == area.area_id and not area.contains(best):
        return best
    return offset_from_area(area, 35.0)


def area_center(area: IntersectionArea) -> Point2D:
    min_x, min_y, max_x, max_y = area.bbox
    return (min_x + max_x) * 0.5, (min_y + max_y) * 0.5


def offset_from_area(area: IntersectionArea, offset_m: float) -> Point2D:
    min_x, min_y, max_x, max_y = area.bbox
    return (min_x + max_x) * 0.5, max_y + offset_m


def distance_2d(a: Point2D, b: Point2D) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def render_html(
    edges: Sequence[Sequence[Point2D]],
    intersections: Sequence[IntersectionArea],
    expected_area: IntersectionArea,
    selected_area: IntersectionArea,
    ego_xy: Point2D,
    max_distance_m: float,
) -> str:
    full_bbox = padded_bbox(points_bbox(point for edge in edges for point in edge), 30.0)
    selected_bbox = padded_bbox(selected_area.bbox, 80.0)
    full_svg = render_svg(edges, intersections, selected_area, ego_xy, full_bbox, 1000, 760)
    zoom_svg = render_svg(edges, intersections, selected_area, ego_xy, selected_bbox, 1000, 760)
    expected_match = expected_area.area_id == selected_area.area_id

    return """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Baegok Intersection Verification</title>
  <style>
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      color: #172026;
      background: #f5f7f9;
    }}
    main {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 28px;
    }}
    h1 {{
      margin: 0 0 12px;
      font-size: 24px;
    }}
    h2 {{
      margin: 28px 0 10px;
      font-size: 18px;
    }}
    .meta {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin: 16px 0 24px;
    }}
    .item {{
      background: #ffffff;
      border: 1px solid #d8e0e7;
      border-radius: 6px;
      padding: 12px;
      font-size: 14px;
    }}
    .label {{
      display: block;
      margin-bottom: 4px;
      color: #65717c;
      font-size: 12px;
    }}
    svg {{
      width: 100%;
      height: auto;
      background: #ffffff;
      border: 1px solid #d8e0e7;
      border-radius: 6px;
    }}
    .legend {{
      display: flex;
      gap: 18px;
      flex-wrap: wrap;
      margin: 8px 0 16px;
      font-size: 13px;
      color: #49545d;
    }}
    .swatch {{
      display: inline-block;
      width: 12px;
      height: 12px;
      margin-right: 6px;
      vertical-align: -1px;
      border-radius: 2px;
    }}
  </style>
</head>
<body>
<main>
  <h1>Baegok HD Map Intersection Lookup Verification</h1>
  <div class="meta">
    <div class="item"><span class="label">Example ego UTM52N</span>x={ego_x:.3f}, y={ego_y:.3f}</div>
    <div class="item"><span class="label">Search radius</span>{max_distance:.1f} m</div>
    <div class="item"><span class="label">Expected area id</span>{expected_id}</div>
    <div class="item"><span class="label">find_current_intersection result</span>{selected_id}</div>
    <div class="item"><span class="label">Selected source</span>{selected_source}</div>
    <div class="item"><span class="label">Expected equals selected</span>{expected_match}</div>
  </div>

  <h2>Full Baegok Map</h2>
  <div class="legend">
    <span><span class="swatch" style="background:#9aa6b2"></span>HD-map edge</span>
    <span><span class="swatch" style="background:#cde6d0"></span>Baegok intersection candidates</span>
    <span><span class="swatch" style="background:#e85757"></span>Selected intersection</span>
    <span><span class="swatch" style="background:#2374d5"></span>Example ego position</span>
  </div>
  {full_svg}

  <h2>Zoom Around Selected Intersection</h2>
  {zoom_svg}
</main>
</body>
</html>
""".format(
        ego_x=ego_xy[0],
        ego_y=ego_xy[1],
        max_distance=max_distance_m,
        expected_id=html.escape(expected_area.area_id),
        selected_id=html.escape(selected_area.area_id),
        selected_source=html.escape(selected_area.source),
        expected_match=str(expected_match),
        full_svg=full_svg,
        zoom_svg=zoom_svg,
    )


def render_svg(
    edges: Sequence[Sequence[Point2D]],
    intersections: Sequence[IntersectionArea],
    selected_area: IntersectionArea,
    ego_xy: Point2D,
    bbox: Tuple[float, float, float, float],
    width: int,
    height: int,
) -> str:
    transform = SvgTransform(bbox, width, height)
    edge_paths = "\n".join(
        svg_polyline(edge, transform, "#9aa6b2", 0.7, 0.55)
        for edge in edges
        if polyline_intersects_bbox(edge, bbox)
    )
    candidate_polygons = "\n".join(
        svg_polygon(area.polygon, transform, "#80c88a", 0.12, "#65ad70", 0.5)
        for area in intersections
        if bboxes_overlap(area.bbox, bbox)
    )
    selected_polygon = svg_polygon(selected_area.polygon, transform, "#e85757", 0.28, "#c62828", 2.5)
    ego_circle = svg_circle(ego_xy, transform, 6, "#2374d5", "#ffffff", 2)
    label_x, label_y = transform.xy(ego_xy)

    return """<svg viewBox="0 0 {width} {height}" role="img" aria-label="Baegok HD map intersection lookup">
  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
  <g>{edge_paths}</g>
  <g>{candidate_polygons}</g>
  <g>{selected_polygon}</g>
  {ego_circle}
  <text x="{label_x:.1f}" y="{label_y_minus:.1f}" fill="#174d93" font-size="13" text-anchor="middle">ego</text>
</svg>""".format(
        width=width,
        height=height,
        edge_paths=edge_paths,
        candidate_polygons=candidate_polygons,
        selected_polygon=selected_polygon,
        ego_circle=ego_circle,
        label_x=label_x,
        label_y_minus=label_y - 10,
    )


class SvgTransform:
    def __init__(self, bbox: Tuple[float, float, float, float], width: int, height: int):
        self.min_x, self.min_y, self.max_x, self.max_y = bbox
        self.width = width
        self.height = height
        self.pad = 18
        map_width = max(self.max_x - self.min_x, 1.0)
        map_height = max(self.max_y - self.min_y, 1.0)
        self.scale = min((width - self.pad * 2) / map_width, (height - self.pad * 2) / map_height)

    def xy(self, point: Point2D) -> Point2D:
        x = self.pad + (point[0] - self.min_x) * self.scale
        y = self.height - self.pad - (point[1] - self.min_y) * self.scale
        return x, y


def svg_polyline(points: Sequence[Point2D], transform: SvgTransform, color: str, width: float, opacity: float) -> str:
    coords = " ".join("{:.1f},{:.1f}".format(*transform.xy(point)) for point in points)
    return '<polyline points="{}" fill="none" stroke="{}" stroke-width="{}" opacity="{}"/>'.format(
        coords, color, width, opacity
    )


def svg_polygon(
    points: Sequence[Point2D],
    transform: SvgTransform,
    fill: str,
    fill_opacity: float,
    stroke: str,
    stroke_width: float,
) -> str:
    coords = " ".join("{:.1f},{:.1f}".format(*transform.xy(point)) for point in points)
    return '<polygon points="{}" fill="{}" fill-opacity="{}" stroke="{}" stroke-width="{}"/>'.format(
        coords, fill, fill_opacity, stroke, stroke_width
    )


def svg_circle(point: Point2D, transform: SvgTransform, radius: float, fill: str, stroke: str, stroke_width: float) -> str:
    x, y = transform.xy(point)
    return '<circle cx="{:.1f}" cy="{:.1f}" r="{}" fill="{}" stroke="{}" stroke-width="{}"/>'.format(
        x, y, radius, fill, stroke, stroke_width
    )


def points_bbox(points: Iterable[Point2D]) -> Tuple[float, float, float, float]:
    xs = []
    ys = []
    for x, y in points:
        xs.append(x)
        ys.append(y)
    return min(xs), min(ys), max(xs), max(ys)


def padded_bbox(bbox: Tuple[float, float, float, float], padding: float) -> Tuple[float, float, float, float]:
    return bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding


def polyline_intersects_bbox(points: Sequence[Point2D], bbox: Tuple[float, float, float, float]) -> bool:
    return bboxes_overlap(points_bbox(points), bbox)


def bboxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


if __name__ == "__main__":
    main()
