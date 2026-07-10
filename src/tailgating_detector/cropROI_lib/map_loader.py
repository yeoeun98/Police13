import json
import os
import struct

import numpy as np


def read_mgeo_local_origin(mgeo_dir):
    with open(os.path.join(mgeo_dir, "global_info.json"), "r") as f:
        info = json.load(f)
    return np.array(info["local_origin_in_global"], dtype=np.float64)


def load_mgeo_traffic_lights(mgeo_dir, only_car=True):
    with open(os.path.join(mgeo_dir, "traffic_light_set.json"), "r") as f:
        data = json.load(f)

    lights = []
    for item in data:
        if only_car and item.get("type") != "car":
            continue
        lights.append(
            {
                "idx": item.get("idx", ""),
                "point": np.array(item["point"], dtype=np.float64),
                "type": item.get("type", ""),
                "sub_type": item.get("sub_type"),
                "source_record": item,
                "point_global": None,
            }
        )
    return lights


def read_dbf_records(dbf_path):
    # Minimal DBF reader for the HD-map attribute table. This avoids requiring
    # geopandas/GDAL/pyshp in the ROS container.
    with open(dbf_path, "rb") as f:
        header = f.read(32)
        record_count = struct.unpack("<I", header[4:8])[0]
        header_length = struct.unpack("<H", header[8:10])[0]
        record_length = struct.unpack("<H", header[10:12])[0]

        fields = []
        while True:
            desc = f.read(32)
            if desc[0] == 0x0D:
                break
            name = desc[:11].split(b"\x00", 1)[0].decode("ascii", "ignore")
            fields.append((name, chr(desc[11]), desc[16]))

        f.seek(header_length)
        records = []
        for _ in range(record_count):
            raw_record = f.read(record_length)
            if not raw_record or raw_record[0:1] == b"*":
                continue
            offset = 1
            record = {}
            for name, field_type, length in fields:
                raw_value = raw_record[offset : offset + length]
                offset += length
                text = raw_value.decode("cp949", "ignore").strip()
                if field_type in ("N", "F"):
                    try:
                        record[name] = float(text) if "." in text else int(text)
                    except ValueError:
                        record[name] = text
                else:
                    record[name] = text
            records.append(record)
    return records


def read_pointz_shp_points(shp_path):
    # Supports Point and PointZ records, which is enough for C1_TRAFFICLIGHT.shp.
    points = []
    with open(shp_path, "rb") as f:
        f.seek(100)
        while True:
            record_header = f.read(8)
            if not record_header:
                break
            _, content_length_words = struct.unpack(">2i", record_header)
            content = f.read(content_length_words * 2)
            if len(content) < 20:
                continue
            shape_type = struct.unpack("<i", content[:4])[0]
            if shape_type not in (1, 11):
                continue
            x, y = struct.unpack("<2d", content[4:20])
            z = struct.unpack("<d", content[20:28])[0] if len(content) >= 28 else 0.0
            points.append(np.array([x, y, z], dtype=np.float64))
    return points


def load_hdmap_traffic_lights(hdmap_dir, local_origin):
    shp_path = os.path.join(hdmap_dir, "C1_TRAFFICLIGHT.shp")
    dbf_path = os.path.join(hdmap_dir, "C1_TRAFFICLIGHT.dbf")
    points_global = read_pointz_shp_points(shp_path)
    records = read_dbf_records(dbf_path)
    if len(points_global) != len(records):
        raise RuntimeError(
            "SHP/DBF record count mismatch: {} points vs {} records".format(
                len(points_global), len(records)
            )
        )

    lights = []
    for point_global, record in zip(points_global, records):
        lights.append(
            {
                "idx": str(record.get("ID", "")),
                "point": point_global - local_origin,
                "type": "car",
                "sub_type": record.get("Type", ""),
                "source_record": record,
                "point_global": point_global,
            }
        )
    return lights


def load_map(args):
    if args.map_source == "hdmap":
        local_origin = read_mgeo_local_origin(args.mgeo)
        return load_hdmap_traffic_lights(args.hdmap, local_origin), local_origin
    return load_mgeo_traffic_lights(args.mgeo, only_car=True), None


def nearest_lights(lights, reference_xyz, max_distance, max_count):
    rows = []
    for light in lights:
        dist = float(np.linalg.norm(light["point"][:2] - reference_xyz[:2]))
        if max_distance <= 0 or dist <= max_distance:
            rows.append((dist, light))
    rows.sort(key=lambda row: row[0])
    return rows[:max_count]
