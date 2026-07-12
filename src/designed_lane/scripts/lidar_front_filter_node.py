#!/usr/bin/env python3
import math
import random
from typing import List

import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2


class LidarFrontFilterNode:
    def __init__(self):
        rospy.init_node("lidar_front_filter_node")
        self.load_params()
        self.input_count = 0
        self.output_count = 0
        self.error_count = 0
        self.first_cloud_logged = False
        self.last_input_points = 0
        self.last_output_points = 0
        self.last_ground_removed = 0
        self.last_ground_method = "disabled"

        self.pub = rospy.Publisher(self.output_topic, PointCloud2, queue_size=1)
        rospy.Subscriber(self.input_topic, PointCloud2, self.cloud_callback, queue_size=1)

        rospy.loginfo(
            "lidar_front_filter started: input=%s output=%s rule=%s>=%.2fm skip_nans=%s ground_enabled=%s",
            self.input_topic,
            self.output_topic,
            self.forward_axis,
            self.min_forward_m,
            self.skip_nans,
            self.ground_enabled,
        )

        hz = float(self.debug_config.get("status_print_hz", 1.0))
        if hz > 0.0:
            rospy.Timer(rospy.Duration(1.0 / hz), self.status_timer)

    def load_params(self):
        self.topics = rospy.get_param("~topics", {})
        self.filter_config = rospy.get_param("~filter", {})
        self.debug_config = rospy.get_param("~debug", {})

        self.input_topic = self.topics.get("input", "/lidar3D")
        self.output_topic = self.topics.get("front_filtered", "/debug/lidar/front_filtered")
        self.forward_axis = str(self.filter_config.get("forward_axis", "x")).lower()
        self.min_forward_m = float(self.filter_config.get("min_forward_m", 0.0))
        self.skip_nans = bool(self.filter_config.get("skip_nans", True))
        self.ground_config = rospy.get_param("~ground_filter", {})
        self.ground_enabled = bool(self.ground_config.get("enabled", False))
        self.ground_method = str(self.ground_config.get("method", "height")).lower()
        self.height_min_z_m = float(self.ground_config.get("height_min_z_m", -1.35))
        self.ground_distance_m = float(self.ground_config.get("plane_distance_m", 0.18))
        self.ground_ransac_iterations = int(self.ground_config.get("ransac_iterations", 80))
        self.ground_min_inliers = int(self.ground_config.get("min_inliers", 120))
        self.ground_max_plane_tilt_deg = float(self.ground_config.get("max_plane_tilt_deg", 12.0))
        self.ground_candidate_min_z = float(self.ground_config.get("candidate_min_z_m", -3.0))
        self.ground_candidate_max_z = float(self.ground_config.get("candidate_max_z_m", 0.6))
        self.ground_fallback_max_z = float(self.ground_config.get("fallback_max_z_m", -1.25))
        self.use_mount_correction = bool(self.ground_config.get("use_mount_correction", False))
        self.mount_roll_rad = math.radians(float(self.ground_config.get("mount_roll_deg", 0.0)))
        self.mount_pitch_rad = math.radians(float(self.ground_config.get("mount_pitch_deg", 0.0)))
        self.mount_yaw_rad = math.radians(float(self.ground_config.get("mount_yaw_deg", 0.0)))
        self.last_ground_candidates = 0
        self.last_ground_inliers = 0
        self.last_ground_plane = None

    def cloud_callback(self, msg: PointCloud2):
        try:
            self.input_count += 1
            field_names = [field.name for field in msg.fields]

            if not self.first_cloud_logged:
                self.first_cloud_logged = True
                rospy.loginfo(
                    "lidar_front_filter first cloud: frame_id=%s stamp=%.6f width=%d height=%d point_step=%d row_step=%d fields=%s",
                    msg.header.frame_id,
                    msg.header.stamp.to_sec(),
                    msg.width,
                    msg.height,
                    msg.point_step,
                    msg.row_step,
                    field_names,
                )

            if self.forward_axis not in field_names:
                rospy.logwarn_throttle(
                    2.0,
                    "lidar_front_filter cannot publish: forward_axis=%s not found in fields=%s",
                    self.forward_axis,
                    field_names,
                )
                return

            axis_index = field_names.index(self.forward_axis)
            can_remove_ground = self.ground_enabled and all(name in field_names for name in ("x", "y", "z"))
            if self.ground_enabled and not can_remove_ground:
                rospy.logwarn_throttle(
                    2.0,
                    "lidar_front_filter ground removal skipped: x/y/z fields are required, fields=%s",
                    field_names,
                )

            points_out: List[tuple] = []
            input_points = 0
            for point in pc2.read_points(msg, field_names=field_names, skip_nans=self.skip_nans):
                input_points += 1
                if float(point[axis_index]) >= self.min_forward_m:
                    points_out.append(point)

            rear_filtered_count = len(points_out)
            if can_remove_ground:
                if self.ground_method == "height":
                    points_out = self.remove_ground_by_height(points_out, field_names)
                else:
                    points_out = self.remove_ground_points(points_out, field_names)
            else:
                self.last_ground_removed = 0
                self.last_ground_method = "disabled"

            out = pc2.create_cloud(msg.header, msg.fields, points_out)
            out.is_dense = msg.is_dense and self.skip_nans
            self.pub.publish(out)

            self.output_count += 1
            self.last_input_points = input_points
            self.last_output_points = len(points_out)
            self.last_ground_removed = rear_filtered_count - len(points_out) if can_remove_ground else 0
        except Exception as exc:
            self.error_count += 1
            rospy.logerr_throttle(
                1.0,
                "lidar_front_filter callback failed: %s",
                exc,
            )

    def remove_ground_by_height(self, points, field_names):
        if not points:
            self.last_ground_method = "height_empty"
            self.last_ground_candidates = 0
            self.last_ground_inliers = 0
            self.last_ground_plane = None
            return points

        x_index = field_names.index("x")
        y_index = field_names.index("y")
        z_index = field_names.index("z")
        filtered = []
        removed = 0
        for point in points:
            _, _, leveled_z = self.rotate_to_level_frame(
                float(point[x_index]),
                float(point[y_index]),
                float(point[z_index]),
            )
            if leveled_z > self.height_min_z_m:
                filtered.append(point)
            else:
                removed += 1

        self.last_ground_candidates = len(points)
        self.last_ground_inliers = removed
        self.last_ground_plane = None
        if self.use_mount_correction:
            self.last_ground_method = "height_leveled(z>%.2f)" % self.height_min_z_m
        else:
            self.last_ground_method = "height_raw(z>%.2f)" % self.height_min_z_m
        return filtered

    def rotate_to_level_frame(self, x, y, z):
        if not self.use_mount_correction:
            return x, y, z

        cr = math.cos(self.mount_roll_rad)
        sr = math.sin(self.mount_roll_rad)
        cp = math.cos(self.mount_pitch_rad)
        sp = math.sin(self.mount_pitch_rad)
        cy = math.cos(self.mount_yaw_rad)
        sy = math.sin(self.mount_yaw_rad)

        # Rz(yaw) * Ry(pitch) * Rx(roll), used only for ground estimation.
        x1 = x
        y1 = cr * y - sr * z
        z1 = sr * y + cr * z

        x2 = cp * x1 + sp * z1
        y2 = y1
        z2 = -sp * x1 + cp * z1

        x3 = cy * x2 - sy * y2
        y3 = sy * x2 + cy * y2
        z3 = z2
        return x3, y3, z3

    @staticmethod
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

    @staticmethod
    def plane_distance(plane, point):
        nx, ny, nz, d = plane
        return abs(nx * point[0] + ny * point[1] + nz * point[2] + d)

    def remove_ground_points(self, points, field_names):
        if not points:
            self.last_ground_method = "empty"
            self.last_ground_candidates = 0
            self.last_ground_inliers = 0
            self.last_ground_plane = None
            return points

        x_index = field_names.index("x")
        y_index = field_names.index("y")
        z_index = field_names.index("z")

        leveled = []
        candidates = []
        for idx, point in enumerate(points):
            xyz = self.rotate_to_level_frame(
                float(point[x_index]),
                float(point[y_index]),
                float(point[z_index]),
            )
            leveled.append(xyz)
            if self.ground_candidate_min_z <= xyz[2] <= self.ground_candidate_max_z:
                candidates.append((idx, xyz))

        self.last_ground_candidates = len(candidates)
        best_plane = None
        best_inliers = 0
        min_normal_z = math.cos(math.radians(self.ground_max_plane_tilt_deg))

        if len(candidates) >= 3:
            rng = random.Random(17)
            for _ in range(max(1, self.ground_ransac_iterations)):
                sample = rng.sample(candidates, 3)
                plane = self.fit_plane_from_three(sample[0][1], sample[1][1], sample[2][1])
                if plane is None or plane[2] < min_normal_z:
                    continue
                inliers = 0
                for _, xyz in candidates:
                    if self.plane_distance(plane, xyz) <= self.ground_distance_m:
                        inliers += 1
                if inliers > best_inliers:
                    best_inliers = inliers
                    best_plane = plane

        if best_plane is not None and best_inliers >= self.ground_min_inliers:
            filtered = []
            for point, xyz in zip(points, leveled):
                if self.plane_distance(best_plane, xyz) > self.ground_distance_m:
                    filtered.append(point)
            self.last_ground_inliers = best_inliers
            self.last_ground_plane = best_plane
            self.last_ground_method = "ransac_plane(inliers=%d)" % best_inliers
            return filtered

        filtered = []
        for point, xyz in zip(points, leveled):
            if xyz[2] > self.ground_fallback_max_z:
                filtered.append(point)
        self.last_ground_inliers = best_inliers
        self.last_ground_plane = best_plane
        self.last_ground_method = "fallback_z"
        return filtered

    def status_timer(self, _event):
        removed = self.last_input_points - self.last_output_points
        ratio = 0.0
        if self.last_input_points > 0:
            ratio = removed / float(self.last_input_points) * 100.0
        plane_text = "None"
        if self.last_ground_plane is not None:
            plane_text = "n=(%.3f,%.3f,%.3f),d=%.3f" % self.last_ground_plane
        rospy.loginfo(
            "lidar_front_filter_status: input_msgs=%d output_msgs=%d errors=%d output_subscribers=%d last_points=%d kept=%d removed=%d ground_removed=%d ground_candidates=%d ground_inliers=%d ground_method=%s ground_plane=%s use_mount_correction=%s removed_ratio=%.1f%% rule=%s>=%.2fm input=%s output=%s",
            self.input_count,
            self.output_count,
            self.error_count,
            self.pub.get_num_connections(),
            self.last_input_points,
            self.last_output_points,
            removed,
            self.last_ground_removed,
            self.last_ground_candidates,
            self.last_ground_inliers,
            self.last_ground_method,
            plane_text,
            self.use_mount_correction,
            ratio,
            self.forward_axis,
            self.min_forward_m,
            self.input_topic,
            self.output_topic,
        )


def main():
    LidarFrontFilterNode()
    rospy.spin()


if __name__ == "__main__":
    main()
