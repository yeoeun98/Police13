import cv2
import numpy as np


def import_rosbag():
    try:
        import rosbag
    except ImportError as exc:
        raise SystemExit("rosbag import failed. Source a ROS environment first.") from exc
    return rosbag


def import_rospy_messages():
    try:
        import rospy
    except ImportError as exc:
        raise SystemExit(
            "Failed to import rospy. Source ROS first, for example:\n"
            "  source /opt/ros/<distro>/setup.bash\n"
            "If /opt/ros does not exist, this container does not have ROS installed."
        ) from exc

    try:
        from morai_msgs.msg import EgoVehicleStatus
    except ImportError as exc:
        raise SystemExit(
            "Failed to import morai_msgs.msg.EgoVehicleStatus. Source/build the workspace that contains morai_msgs:\n"
            "  source /opt/ros/<distro>/setup.bash\n"
            "  source /home/yeoh/Police13/devel/setup.bash\n"
            "Then check:\n"
            "  python3 -c \"from morai_msgs.msg import EgoVehicleStatus; print('ok')\""
        ) from exc

    try:
        from sensor_msgs.msg import CompressedImage
    except ImportError as exc:
        raise SystemExit(
            "Failed to import sensor_msgs.msg.CompressedImage. Source ROS first:\n"
            "  source /opt/ros/<distro>/setup.bash"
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
