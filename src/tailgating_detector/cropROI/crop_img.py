#!/usr/bin/env python3
import argparse
import bisect
import json
import math
import os
import struct

import cv2
import numpy as np


# ---- User-tunable defaults -------------------------------------------------
# Input topics. The script subscribes to these by default. Bag replay is still
# available with --input-source bag for offline checks.
DEFAULT_INPUT_SOURCE = "ros"
DEFAULT_BAG = "/home/yeoh/Police13/bag/2026-06-08-11-45-45.bag"
DEFAULT_EGO_TOPIC = "/Ego_topic"
DEFAULT_IMAGE_TOPIC = "/imag2e_jpeg/compressed"

# HD map SHP coordinates are UTM 52N. They are converted into the same local
# ENU frame as MORAI/MGeo by subtracting local_origin_in_global.
DEFAULT_MAP_SOURCE = "hdmap"
DEFAULT_MGEO = "/home/yeoh/Police13/MoraiLauncher_Lin/map/mgeo_data/R_KR_PG_K-City"
DEFAULT_HDMAP = "/home/yeoh/Police13/HD-Map/K-city-20260512T090209Z-3-001/K-city"

# Camera and projection parameters. Intrinsic is intentionally uncalibrated for
# now, matching the MATLAB scratch code: fx=fy=0 places the projection at cx,cy.
DEFAULT_CAMERA_POSITION = [1.50, 0.30, 9.40]  # vehicle frame: x forward, y left, z up
DEFAULT_CAMERA_ROT_ZYX = [-106.0, 0.0, -90.0]  # MATLAB eul2rotm([z y x])'
DEFAULT_FOCAL_LENGTH = [0.0, 0.0]
DEFAULT_PRINCIPAL_POINT = [None, None]  # None means image center
DEFAULT_ROI_SIZE = [80, 60]  # width, height

# Search/output behavior.
DEFAULT_OUTPUT_DIR = "projected_lights"
DEFAULT_MAX_DISTANCE = 300.0
DEFAULT_MAX_LIGHTS = 1
DEFAULT_NEAREST_REFERENCE = "camera"  # camera or ego
DEFAULT_FRAME_STEP = 1
DEFAULT_MAX_FRAMES = 0  # 0 means unlimited for ROS subscribe
DEFAULT_SAVE_RAW = True
DEFAULT_SAVE_ROI = True

# Ego heading convention. north-clockwise matches the MATLAB expression:
# x_vehicle = sin(h)*east + cos(h)*north
DEFAULT_HEADING_CONVENTION = "north-clockwise"
DEFAULT_HEADING_OFFSET = 0.0


def import_rosbag():
    try:
        import rosbag
    except ImportError as exc:
        raise SystemExit(
            "rosbag import failed. Source a ROS environment first, or use --input-source ros."
        ) from exc
    return rosbag


def import_rospy_messages():
    try:
        import rospy
        from morai_msgs.msg import EgoVehicleStatus
        from sensor_msgs.msg import CompressedImage
    except ImportError as exc:
        raise SystemExit(
            "ROS message import failed. Source ROS and your workspace first, for example:\n"
            "  source /opt/ros/<distro>/setup.bash\n"
            "  source /home/yeoh/Police13/devel/setup.bash"
        ) from exc
    return rospy, EgoVehicleStatus, CompressedImage


def stamp_to_sec(stamp):
    return float(stamp.secs) + float(stamp.nsecs) * 1e-9


def message_time(msg, fallback_time):
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None or (getattr(stamp, "secs", 0) == 0 and getattr(stamp, "nsecs", 0) == 0):
        return fallback_time
    return stamp_to_sec(stamp)


def get_nested(obj, names, default=None):
    cur = obj
    for name in names:
        if not hasattr(cur, name):
            return default
        cur = getattr(cur, name)
    return cur


def read_ego(msg):
    pos = get_nested(msg, ["position"]) or get_nested(msg, ["pose", "position"])
    if pos is None:
        raise AttributeError("Could not find EgoVehicleStatus position field.")

    heading = getattr(msg, "heading", None)
    if heading is None:
        heading = get_nested(msg, ["pose", "heading"], 0.0)

    return np.array([float(pos.x), float(pos.y), float(pos.z)], dtype=np.float64), float(heading)


def decode_compressed_image(msg):
    np_arr = np.frombuffer(msg.data, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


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
        if dist <= max_distance:
            rows.append((dist, light))
    rows.sort(key=lambda row: row[0])
    return rows[:max_count]


def rot_x(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def heading_to_enu_yaw(heading_deg, convention):
    if convention == "enu-yaw":
        return heading_deg
    if convention == "north-clockwise":
        return 90.0 - heading_deg
    raise ValueError("Unknown heading convention: {}".format(convention))


def world_to_ego(point_world, ego_xyz, heading_deg, heading_offset_deg, heading_convention):
    # Input map/ego points are local ENU: x East, y North, z Up.
    # Output vehicle frame is x forward, y left, z up.
    yaw = math.radians(heading_to_enu_yaw(heading_deg, heading_convention) + heading_offset_deg)
    delta = point_world - ego_xyz
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            c * delta[0] + s * delta[1],
            -s * delta[0] + c * delta[1],
            delta[2],
        ],
        dtype=np.float64,
    )


def vehicle_to_world(point_vehicle, ego_xyz, heading_deg, heading_offset_deg, heading_convention):
    yaw = math.radians(heading_to_enu_yaw(heading_deg, heading_convention) + heading_offset_deg)
    s, c = math.sin(yaw), math.cos(yaw)
    return ego_xyz + np.array(
        [
            s * point_vehicle[0] - c * point_vehicle[1],
            c * point_vehicle[0] + s * point_vehicle[1],
            point_vehicle[2],
        ],
        dtype=np.float64,
    )


def eul2rotm_zyx(z_deg, y_deg, x_deg):
    # Matches MATLAB eul2rotm([z y x]) default ZYX convention.
    return rot_z(math.radians(z_deg)) @ rot_y(math.radians(y_deg)) @ rot_x(math.radians(x_deg))


def ego_to_camera_matlab_style(point_ego, camera_position, camera_rot_zyx):
    # MATLAB equivalent:
    #   tf_TL = tl_vehicle' - tr_v2c
    #   tf_TL = eul2rotm([-106 0 -90]*pi/180)' * tf_TL
    point_sensor = point_ego - camera_position
    rot_l2c = eul2rotm_zyx(*camera_rot_zyx).T
    return rot_l2c @ point_sensor


def project_point(point_cam, focal_length, principal_point):
    fx, fy = focal_length
    cx, cy = principal_point
    if point_cam[2] <= 0.01:
        return None
    u = fx * point_cam[0] / point_cam[2] + cx
    v = fy * point_cam[1] / point_cam[2] + cy
    return int(round(u)), int(round(v))


def resolve_principal_point(principal_point, image_width, image_height):
    cx = image_width * 0.5 if principal_point[0] is None else principal_point[0]
    cy = image_height * 0.5 if principal_point[1] is None else principal_point[1]
    return [float(cx), float(cy)]


def save_projection_rois(image, projections, out_dir, frame_idx, roi_size):
    h, w = image.shape[:2]
    roi_width, roi_height = roi_size
    for index, proj in enumerate(projections):
        u, v = proj["uv"]
        x0 = int(round(u - roi_width / 2.0))
        y0 = int(round(v - roi_height / 2.0))
        x1 = x0 + roi_width
        y1 = y0 + roi_height

        clip_x0 = max(0, x0)
        clip_y0 = max(0, y0)
        clip_x1 = min(w, x1)
        clip_y1 = min(h, y1)

        proj["roi_bbox_xyxy"] = [clip_x0, clip_y0, clip_x1, clip_y1]
        proj["roi_path"] = None
        if clip_x1 <= clip_x0 or clip_y1 <= clip_y0:
            continue

        roi_name = "frame_{:05d}_{}_roi_{:02d}.jpg".format(frame_idx, proj["idx"], index)
        roi_path = os.path.join(out_dir, roi_name)
        cv2.imwrite(roi_path, image[clip_y0:clip_y1, clip_x0:clip_x1])
        proj["roi_path"] = roi_path


def draw_projection(image, projections, frame_name):
    out = image.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, min(h, 42 + 24 * max(1, len(projections)))), (0, 0, 0), -1)
    cv2.putText(out, frame_name, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    for row, proj in enumerate(projections, start=1):
        u, v = proj["uv"]
        visible_u = min(max(u, 0), w - 1)
        visible_v = min(max(v, 0), h - 1)

        cv2.circle(out, (visible_u, visible_v), 7, (0, 0, 255), -1)
        cv2.circle(out, (visible_u, visible_v), 12, (255, 255, 255), 2)
        cv2.drawMarker(out, (visible_u, visible_v), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        if not proj["in_image"]:
            cv2.putText(out, "OUT", (max(4, visible_u - 24), max(24, visible_v - 28)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        label_pos = (min(w - 250, max(4, visible_u + 12)), max(24, visible_v - 10))
        label = "{} {:.1f}m".format(proj["idx"], proj["distance"])
        cv2.putText(out, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3)
        cv2.putText(out, label, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        log = "{} uv=({}, {}) depth={:.1f}m ego=({:.1f},{:.1f},{:.1f}) {}".format(
            proj["idx"], u, v, proj["p_cam"][2],
            proj["p_ego"][0], proj["p_ego"][1], proj["p_ego"][2],
            "IN" if proj["in_image"] else "OUT",
        )
        cv2.putText(out, log, (16, 32 + row * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return out


def build_projections(image, ego_xyz, heading, lights, args):
    h, w = image.shape[:2]
    principal_point = resolve_principal_point(args.principal_point, w, h)
    camera_enu = vehicle_to_world(
        args.camera_position,
        ego_xyz,
        heading,
        args.heading_offset,
        args.heading_convention,
    )
    nearest_xyz = camera_enu if args.nearest_reference == "camera" else ego_xyz

    projections = []
    for dist, light in nearest_lights(lights, nearest_xyz, args.max_distance, args.max_lights):
        p_ego = world_to_ego(light["point"], ego_xyz, heading, args.heading_offset, args.heading_convention)
        p_cam = ego_to_camera_matlab_style(p_ego, args.camera_position, args.camera_rotation_zyx)
        uv = project_point(p_cam, args.focal_length, principal_point)
        if uv is None:
            continue
        u, v = uv
        projections.append(
            {
                "idx": light["idx"],
                "distance": dist,
                "uv": uv,
                "p_ego": p_ego,
                "p_cam": p_cam,
                "in_image": 0 <= u < w and 0 <= v < h,
                "source_record": light.get("source_record"),
                "point_global": light.get("point_global"),
            }
        )
    return projections, camera_enu, principal_point


def write_outputs(image, projections, frame_idx, image_time, ego_time, ego_xyz, heading,
                  camera_enu, principal_point, local_origin, args):
    if args.save_roi:
        save_projection_rois(image, projections, args.out_dir, frame_idx, args.roi_size)

    frame_name = "frame={} dt={:.3f}s ego=({:.1f},{:.1f}) h={:.1f}".format(
        frame_idx, image_time - ego_time, ego_xyz[0], ego_xyz[1], heading
    )
    out_path = os.path.join(args.out_dir, "frame_{:05d}.jpg".format(frame_idx))
    cv2.imwrite(out_path, draw_projection(image, projections, frame_name))

    if args.save_raw:
        cv2.imwrite(os.path.join(args.out_dir, "frame_{:05d}_raw.jpg".format(frame_idx)), image)

    meta_path = os.path.join(args.out_dir, "frame_{:05d}.json".format(frame_idx))
    with open(meta_path, "w") as f:
        json.dump(
            {
                "image_time": image_time,
                "ego_time": ego_time,
                "ego_xyz": ego_xyz.tolist(),
                "heading_deg": heading,
                "heading_convention": args.heading_convention,
                "map_source": args.map_source,
                "hdmap": args.hdmap if args.map_source == "hdmap" else None,
                "local_origin_in_global": local_origin.tolist() if local_origin is not None else None,
                "camera_xyz_ego": args.camera_position.tolist(),
                "camera_enu": camera_enu.tolist(),
                "nearest_reference": args.nearest_reference,
                "camera_eul2rotm_zyx_deg": args.camera_rotation_zyx.tolist(),
                "intrinsic": {
                    "fx": args.focal_length[0],
                    "fy": args.focal_length[1],
                    "cx": principal_point[0],
                    "cy": principal_point[1],
                },
                "roi_size": args.roi_size.tolist(),
                "projections": [
                    {
                        "idx": p["idx"],
                        "distance": p["distance"],
                        "uv": list(p["uv"]),
                        "p_ego": p["p_ego"].tolist(),
                        "p_cam": p["p_cam"].tolist(),
                        "in_image": p["in_image"],
                        "roi_bbox_xyxy": p.get("roi_bbox_xyxy"),
                        "roi_path": p.get("roi_path"),
                        "source_record": p.get("source_record"),
                        "point_global": p["point_global"].tolist() if p.get("point_global") is not None else None,
                    }
                    for p in projections
                ],
            },
            f,
            indent=2,
        )
    print("wrote {} with {} projected lights".format(out_path, len(projections)))


def process_image(image, image_time, ego_time, ego_xyz, heading, frame_idx, lights, local_origin, args):
    if image is None:
        return
    projections, camera_enu, principal_point = build_projections(image, ego_xyz, heading, lights, args)
    write_outputs(
        image, projections, frame_idx, image_time, ego_time,
        ego_xyz, heading, camera_enu, principal_point, local_origin, args
    )


def read_egos_from_bag(bag, ego_topic):
    egos = []
    for _, msg, t in bag.read_messages(topics=[ego_topic]):
        xyz, heading = read_ego(msg)
        egos.append((stamp_to_sec(t), xyz, heading))
    if not egos:
        raise RuntimeError("No ego messages found.")
    return egos


def find_nearest_ego(egos, image_time):
    times = [row[0] for row in egos]
    idx = bisect.bisect_left(times, image_time)
    candidates = []
    if idx < len(egos):
        candidates.append(egos[idx])
    if idx > 0:
        candidates.append(egos[idx - 1])
    return min(candidates, key=lambda row: abs(row[0] - image_time))


def run_bag(args, lights, local_origin):
    rosbag = import_rosbag()
    with rosbag.Bag(args.bag, "r") as bag:
        egos = read_egos_from_bag(bag, args.ego_topic)
        written = 0
        seen = 0
        for _, msg, t in bag.read_messages(topics=[args.image_topic]):
            if seen % args.frame_step != 0:
                seen += 1
                continue
            seen += 1

            image_time = stamp_to_sec(t)
            ego_time, ego_xyz, heading = find_nearest_ego(egos, image_time)
            process_image(
                decode_compressed_image(msg), image_time, ego_time,
                ego_xyz, heading, written, lights, local_origin, args
            )

            written += 1
            if args.max_frames and written >= args.max_frames:
                break


class LiveProjector:
    def __init__(self, rospy, lights, local_origin, args):
        self.rospy = rospy
        self.lights = lights
        self.local_origin = local_origin
        self.args = args
        self.latest_ego = None
        self.seen = 0
        self.written = 0

    def ego_callback(self, msg):
        self.latest_ego = (message_time(msg, self.rospy.Time.now().to_sec()),) + read_ego(msg)

    def image_callback(self, msg):
        if self.latest_ego is None:
            self.rospy.logwarn_throttle(2.0, "Waiting for ego topic: {}".format(self.args.ego_topic))
            return
        if self.seen % self.args.frame_step != 0:
            self.seen += 1
            return
        self.seen += 1

        ego_time, ego_xyz, heading = self.latest_ego
        image_time = message_time(msg, self.rospy.Time.now().to_sec())
        process_image(
            decode_compressed_image(msg), image_time, ego_time,
            ego_xyz, heading, self.written, self.lights, self.local_origin, self.args
        )
        self.written += 1
        if self.args.max_frames and self.written >= self.args.max_frames:
            self.rospy.signal_shutdown("Reached --max-frames")


def run_ros(args, lights, local_origin):
    rospy, EgoVehicleStatus, CompressedImage = import_rospy_messages()
    rospy.init_node("project_mgeo_lights", anonymous=True)
    projector = LiveProjector(rospy, lights, local_origin, args)
    rospy.Subscriber(args.ego_topic, EgoVehicleStatus, projector.ego_callback, queue_size=1)
    rospy.Subscriber(args.image_topic, CompressedImage, projector.image_callback, queue_size=1)
    rospy.loginfo("Subscribing ego={} image={}".format(args.ego_topic, args.image_topic))
    rospy.spin()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-source", choices=["ros", "bag"], default=DEFAULT_INPUT_SOURCE)
    parser.add_argument("--bag", default=DEFAULT_BAG)
    parser.add_argument("--ego-topic", default=DEFAULT_EGO_TOPIC)
    parser.add_argument("--image-topic", default=DEFAULT_IMAGE_TOPIC)

    parser.add_argument("--map-source", choices=["mgeo", "hdmap"], default=DEFAULT_MAP_SOURCE)
    parser.add_argument("--mgeo", default=DEFAULT_MGEO)
    parser.add_argument("--hdmap", default=DEFAULT_HDMAP)

    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--save-raw", dest="save_raw", action="store_true", default=DEFAULT_SAVE_RAW)
    parser.add_argument("--no-save-raw", dest="save_raw", action="store_false")
    parser.add_argument("--save-roi", dest="save_roi", action="store_true", default=DEFAULT_SAVE_ROI)
    parser.add_argument("--no-save-roi", dest="save_roi", action="store_false")
    parser.add_argument("--roi-size", type=int, nargs=2, default=DEFAULT_ROI_SIZE, metavar=("WIDTH", "HEIGHT"))

    parser.add_argument("--frame-step", type=int, default=DEFAULT_FRAME_STEP)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE)
    parser.add_argument("--max-lights", type=int, default=DEFAULT_MAX_LIGHTS)
    parser.add_argument("--nearest-reference", choices=["camera", "ego"], default=DEFAULT_NEAREST_REFERENCE)

    parser.add_argument("--focal-length", type=float, nargs=2, default=DEFAULT_FOCAL_LENGTH, metavar=("FX", "FY"))
    parser.add_argument(
        "--principal-point",
        type=float,
        nargs=2,
        default=DEFAULT_PRINCIPAL_POINT,
        metavar=("CX", "CY"),
        help="Use image center when omitted.",
    )
    parser.add_argument("--camera-position", type=float, nargs=3, default=DEFAULT_CAMERA_POSITION, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--camera-rotation-zyx",
        type=float,
        nargs=3,
        default=DEFAULT_CAMERA_ROT_ZYX,
        metavar=("Z", "Y", "X"),
        help="Degrees, matching MATLAB eul2rotm([z y x])'.",
    )
    parser.add_argument(
        "--heading-convention",
        choices=["enu-yaw", "north-clockwise"],
        default=DEFAULT_HEADING_CONVENTION,
    )
    parser.add_argument("--heading-offset", type=float, default=DEFAULT_HEADING_OFFSET)

    args = parser.parse_args()
    args.roi_size = np.array(args.roi_size, dtype=np.int32)
    args.focal_length = np.array(args.focal_length, dtype=np.float64)
    args.camera_position = np.array(args.camera_position, dtype=np.float64)
    args.camera_rotation_zyx = np.array(args.camera_rotation_zyx, dtype=np.float64)
    return args


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    lights, local_origin = load_map(args)
    print("loaded {} traffic lights from {}".format(len(lights), args.map_source))

    if args.input_source == "ros":
        run_ros(args, lights, local_origin)
    else:
        run_bag(args, lights, local_origin)


if __name__ == "__main__":
    main()
