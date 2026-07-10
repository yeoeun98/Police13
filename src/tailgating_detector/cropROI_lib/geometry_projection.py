import math

import numpy as np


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
