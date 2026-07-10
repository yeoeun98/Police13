#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from tailgating_detector_node import HDMapIntersectionIndex, SimpleShapefile  # noqa: E402


Point2D = Tuple[float, float]
Point3D = Tuple[float, float, float]


def main():
    args = parse_args()
    payload = {
        "baegok": build_baegok_payload(args.map_root),
        "kcity": build_kcity_payload(args.map_root),
    }
    html = render_html(payload, args.client_id)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)

    print("Naver HD Map overlay HTML written:")
    print(args.output)
    print()
    print("Open it in a browser. The NAVER Maps Client ID is embedded in the generated HTML.")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a NAVER Maps HTML overlay for Baegok and K-city HD maps.")
    parser.add_argument("--map-root", default="/home/yeoh/Police13/HD-Map")
    parser.add_argument(
        "--output",
        default="/home/yeoh/Police13/src/tailgating_detector/naver_hdmap_overlay.html",
    )
    parser.add_argument(
        "--client-id",
        default="xjcyjuf592z",
        help="NAVER Maps Client ID to embed in the generated HTML.",
    )
    return parser.parse_args()


def build_baegok_payload(map_root: str) -> Dict:
    shp_path = find_file(map_root, "baegok.shp")
    if not shp_path:
        return empty_map_payload("Baegok")

    edges = []
    internal_edges = []
    for attrs, parts in SimpleShapefile(shp_path).read():
        if attrs.get("element") != "edge":
            continue
        target = internal_edges if attrs.get("id", "").startswith(":") else edges
        for part in parts:
            path = [[y, x] for x, y, _ in part]
            if len(path) >= 2:
                target.append({"id": attrs.get("id", ""), "path": path})

    index = HDMapIntersectionIndex(map_root)
    intersections = [
        {"id": area.area_id, "path": [utm52n_to_latlng(x, y) for x, y in area.polygon]}
        for area in index.intersections
        if area.source.startswith("baegok")
    ]

    return {
        "name": "Baegok",
        "center": center_from_paths(item["path"] for item in edges + internal_edges),
        "zoom": 15,
        "layers": {
            "driveEdges": edges,
            "internalEdges": internal_edges,
            "intersections": intersections,
            "trafficLights": [],
            "safetySigns": [],
        },
    }


def build_kcity_payload(map_root: str) -> Dict:
    kcity_dir = find_dir_containing(map_root, "A2_LINK.shp")
    if not kcity_dir:
        return empty_map_payload("K-city")

    links = read_kcity_polylines(os.path.join(kcity_dir, "A2_LINK.shp"))
    lane_lines = read_kcity_polylines(os.path.join(kcity_dir, "B2_SURFACELINEMARK.shp"))
    intersections = read_kcity_intersections(os.path.join(kcity_dir, "A3_DRIVEWAYSECTION.shp"))
    traffic_lights = read_kcity_points(os.path.join(kcity_dir, "C1_TRAFFICLIGHT.shp"))
    safety_signs = read_kcity_points(os.path.join(kcity_dir, "B1_SAFETYSIGN.shp"))

    return {
        "name": "K-city",
        "center": center_from_paths(item["path"] for item in links),
        "zoom": 16,
        "layers": {
            "driveEdges": links,
            "laneLines": lane_lines,
            "intersections": intersections,
            "trafficLights": traffic_lights,
            "safetySigns": safety_signs,
        },
    }


def read_kcity_polylines(shp_path: str) -> List[Dict]:
    if not os.path.exists(shp_path):
        return []
    items = []
    for attrs, parts in SimpleShapefile(shp_path).read():
        for part in parts:
            path = [utm52n_to_latlng(x, y) for x, y, _ in part]
            if len(path) >= 2:
                items.append({"id": attrs.get("ID", ""), "path": path})
    return items


def read_kcity_intersections(shp_path: str) -> List[Dict]:
    if not os.path.exists(shp_path):
        return []
    items = []
    for attrs, parts in SimpleShapefile(shp_path).read():
        if attrs.get("Kind") != "1":
            continue
        for part in parts:
            path = [utm52n_to_latlng(x, y) for x, y, _ in part]
            if len(path) >= 3:
                items.append({"id": attrs.get("ID", ""), "path": path})
    return items


def read_kcity_points(shp_path: str) -> List[Dict]:
    if not os.path.exists(shp_path):
        return []
    items = []
    for attrs, parts in SimpleShapefile(shp_path).read():
        for part in parts:
            if not part:
                continue
            x, y, _ = part[0]
            items.append({
                "id": attrs.get("ID", ""),
                "type": attrs.get("Type", ""),
                "linkId": attrs.get("LinkID", ""),
                "point": utm52n_to_latlng(x, y),
            })
    return items


def find_file(root: str, basename: str) -> Optional[str]:
    for dirpath, _, files in os.walk(root):
        if basename in files:
            return os.path.join(dirpath, basename)
    return None


def find_dir_containing(root: str, basename: str) -> Optional[str]:
    path = find_file(root, basename)
    return os.path.dirname(path) if path else None


def empty_map_payload(name: str) -> Dict:
    return {
        "name": name,
        "center": [37.0, 127.0],
        "zoom": 12,
        "layers": {
            "driveEdges": [],
            "internalEdges": [],
            "laneLines": [],
            "intersections": [],
            "trafficLights": [],
            "safetySigns": [],
        },
    }


def center_from_paths(paths: Iterable[Sequence[Sequence[float]]]) -> List[float]:
    lat_sum = 0.0
    lng_sum = 0.0
    count = 0
    for path in paths:
        for lat, lng in path:
            lat_sum += lat
            lng_sum += lng
            count += 1
    if count == 0:
        return [37.0, 127.0]
    return [lat_sum / count, lng_sum / count]


def utm52n_to_latlng(easting: float, northing: float) -> List[float]:
    lat, lon = utm_to_latlon(easting, northing, zone=52, northern=True)
    return [lat, lon]


def utm_to_latlon(easting: float, northing: float, zone: int, northern: bool = True) -> Tuple[float, float]:
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))

    x = easting - 500000.0
    y = northing if northern else northing - 10000000.0
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    m = y / k0
    mu = m / (a * (1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0))

    fp = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1 ** 3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1 ** 2 / 16.0 - 55.0 * e1 ** 4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1 ** 3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1 ** 4 / 512.0) * math.sin(8.0 * mu)
    )

    sin_fp = math.sin(fp)
    cos_fp = math.cos(fp)
    tan_fp = math.tan(fp)
    c1 = ep2 * cos_fp ** 2
    t1 = tan_fp ** 2
    n1 = a / math.sqrt(1.0 - e2 * sin_fp ** 2)
    r1 = a * (1.0 - e2) / (1.0 - e2 * sin_fp ** 2) ** 1.5
    d = x / (n1 * k0)

    lat = fp - (n1 * tan_fp / r1) * (
        d ** 2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 ** 2 - 9.0 * ep2) * d ** 4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 ** 2 - 252.0 * ep2 - 3.0 * c1 ** 2) * d ** 6 / 720.0
    )
    lon = lon0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * d ** 3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 ** 2 + 8.0 * ep2 + 24.0 * t1 ** 2) * d ** 5 / 120.0
    ) / cos_fp

    return math.degrees(lat), math.degrees(lon)


def render_html(payload: Dict, client_id: str) -> str:
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Naver HD Map Overlay</title>
  <script src="https://oapi.map.naver.com/openapi/v3/maps.js?ncpKeyId=__CLIENT_ID__"></script>
  <style>
    html, body, #map { width: 100%; height: 100%; margin: 0; }
    #status {
      position: absolute;
      left: 12px;
      top: 12px;
      z-index: 10;
      padding: 8px 10px;
      background: rgba(255, 255, 255, 0.92);
      border: 1px solid #cfd8df;
      border-radius: 4px;
      font: 13px Arial, sans-serif;
      color: #172026;
    }
  </style>
</head>
<body>
<div id="map"></div>
<div id="status">Loading NAVER map...</div>
<script>
const HDMAP_DATA = __DATA__;
const ACTIVE_MAP = 'baegok';

function initMap() {
  if (!window.naver || !naver.maps) {
    document.getElementById('status').textContent = 'NAVER map load failed';
    return;
  }

  const data = HDMAP_DATA[ACTIVE_MAP];
  const map = new naver.maps.Map('map', {
    center: new naver.maps.LatLng(data.center[0], data.center[1]),
    zoom: data.zoom,
    mapTypeControl: true,
    scaleControl: true,
    logoControl: true
  });

  const layers = data.layers;
  drawPolylines(map, layers.driveEdges || [], '#1269d3', 2, 0.75);
  drawPolylines(map, layers.internalEdges || [], '#89939d', 1, 0.55);
  drawPolygons(map, layers.intersections || [], '#159447', '#159447', 0.18, 2);

  document.getElementById('status').textContent =
    data.name + ' loaded: roads=' + (layers.driveEdges || []).length +
    ', junctions=' + (layers.internalEdges || []).length +
    ', intersections=' + (layers.intersections || []).length;
}

function toLatLngPath(path) {
  return path.map(p => new naver.maps.LatLng(p[0], p[1]));
}

function drawPolylines(map, items, color, strokeWeight, opacity) {
  items.forEach(item => {
    new naver.maps.Polyline({
      map,
      path: toLatLngPath(item.path),
      strokeColor: color,
      strokeOpacity: opacity,
      strokeWeight
    });
  });
}

function drawPolygons(map, items, strokeColor, fillColor, fillOpacity, strokeWeight) {
  items.forEach(item => {
    new naver.maps.Polygon({
      map,
      paths: toLatLngPath(item.path),
      strokeColor,
      strokeOpacity: 0.95,
      strokeWeight,
      fillColor,
      fillOpacity
    });
  });
}

window.onload = initMap;
</script>
</body>
</html>
""".replace("__DATA__", data_json).replace("__CLIENT_ID__", client_id)


if __name__ == "__main__":
    main()
