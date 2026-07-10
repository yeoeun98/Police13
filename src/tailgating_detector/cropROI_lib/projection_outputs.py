import json
import os

import cv2

from geometry_projection import (
    ego_to_camera_matlab_style,
    project_point,
    resolve_principal_point,
    vehicle_to_world,
    world_to_ego,
)
from map_loader import nearest_lights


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
        if cv2.imwrite(roi_path, image[clip_y0:clip_y1, clip_x0:clip_x1]):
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
    # Flow: choose closest light -> ENU to vehicle -> vehicle to camera -> pixel projection.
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
    skipped = []
    for dist, light in nearest_lights(lights, nearest_xyz, args.max_distance, args.max_lights):
        p_ego = world_to_ego(light["point"], ego_xyz, heading, args.heading_offset, args.heading_convention)
        p_cam = ego_to_camera_matlab_style(p_ego, args.camera_position, args.camera_rotation_zyx)
        uv = project_point(p_cam, args.focal_length, principal_point)
        if uv is None:
            skipped.append((light["idx"], dist, p_ego, p_cam))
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
    return projections, camera_enu, principal_point, skipped


def write_outputs(image, projections, frame_idx, image_time, ego_time, ego_xyz, heading,
                  camera_enu, principal_point, local_origin, args):
    if args.save_roi:
        save_projection_rois(image, projections, args.out_dir, frame_idx, args.roi_size)

    frame_name = "frame={} dt={:.3f}s ego=({:.1f},{:.1f}) h={:.1f}".format(
        frame_idx, image_time - ego_time, ego_xyz[0], ego_xyz[1], heading
    )
    out_path = os.path.join(args.out_dir, "frame_{:05d}.jpg".format(frame_idx))
    wrote_projection = cv2.imwrite(out_path, draw_projection(image, projections, frame_name))

    if args.save_raw:
        raw_path = os.path.join(args.out_dir, "frame_{:05d}_raw.jpg".format(frame_idx))
        cv2.imwrite(raw_path, image)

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
    roi_paths = [p.get("roi_path") for p in projections if p.get("roi_path")]
    print(
        "wrote={} {} with {} projected lights, {} roi crops".format(
            wrote_projection, out_path, len(projections), len(roi_paths)
        )
    )
    for roi_path in roi_paths:
        print("  roi: {}".format(roi_path))


def process_image(image, image_time, ego_time, ego_xyz, heading, frame_idx, lights, local_origin, args):
    if image is None:
        print("skip frame {}: compressed image decode failed".format(frame_idx))
        return
    projections, camera_enu, principal_point, skipped = build_projections(image, ego_xyz, heading, lights, args)
    if not projections:
        print(
            "frame {}: no projected lights. camera_enu=({:.2f},{:.2f},{:.2f}) skipped_candidates={}".format(
                frame_idx, camera_enu[0], camera_enu[1], camera_enu[2], len(skipped)
            )
        )
        for light_id, dist, p_ego, p_cam in skipped[:3]:
            print(
                "  skipped {} dist={:.1f} p_ego=({:.2f},{:.2f},{:.2f}) p_cam=({:.2f},{:.2f},{:.2f})".format(
                    light_id, dist, p_ego[0], p_ego[1], p_ego[2], p_cam[0], p_cam[1], p_cam[2]
                )
            )
    write_outputs(
        image, projections, frame_idx, image_time, ego_time,
        ego_xyz, heading, camera_enu, principal_point, local_origin, args
    )
