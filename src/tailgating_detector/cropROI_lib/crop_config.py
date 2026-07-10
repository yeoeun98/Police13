import argparse

import numpy as np


DEFAULT_INPUT_SOURCE = "ros"
DEFAULT_BAG = "/home/yeoh/Police13/bag/2026-06-08-11-45-45.bag"
DEFAULT_EGO_TOPIC = "/Ego_topic"
DEFAULT_IMAGE_TOPIC = "/imag2e_jpeg/compressed"

DEFAULT_MAP_SOURCE = "hdmap"
DEFAULT_MGEO = "/home/yeoh/Police13/MoraiLauncher_Lin/map/mgeo_data/R_KR_PG_K-City"
DEFAULT_HDMAP = "/home/yeoh/Police13/HD-Map/K-city-20260512T090209Z-3-001/K-city"

DEFAULT_CAMERA_POSITION = [1.50, 0.30, 9.40]
DEFAULT_CAMERA_ROT_ZYX = [-106.0, 0.0, -90.0]
DEFAULT_FOCAL_LENGTH = [0.0, 0.0]
DEFAULT_PRINCIPAL_POINT = [None, None]
DEFAULT_ROI_SIZE = [80, 60]

DEFAULT_OUTPUT_DIR = "projected_lights"
DEFAULT_MAX_DISTANCE = 0.0
DEFAULT_MAX_LIGHTS = 1
DEFAULT_NEAREST_REFERENCE = "ego"
DEFAULT_FRAME_STEP = 1
DEFAULT_MAX_FRAMES = 0
DEFAULT_SAVE_RAW = True
DEFAULT_SAVE_ROI = True

DEFAULT_HEADING_CONVENTION = "north-clockwise"
DEFAULT_HEADING_OFFSET = 0.0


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
    parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE, help="0 means no distance limit.")
    parser.add_argument("--max-lights", type=int, default=DEFAULT_MAX_LIGHTS)
    parser.add_argument("--nearest-reference", choices=["camera", "ego"], default=DEFAULT_NEAREST_REFERENCE)

    parser.add_argument("--focal-length", type=float, nargs=2, default=DEFAULT_FOCAL_LENGTH, metavar=("FX", "FY"))
    parser.add_argument("--principal-point", type=float, nargs=2, default=DEFAULT_PRINCIPAL_POINT, metavar=("CX", "CY"))
    parser.add_argument("--camera-position", type=float, nargs=3, default=DEFAULT_CAMERA_POSITION, metavar=("X", "Y", "Z"))
    parser.add_argument("--camera-rotation-zyx", type=float, nargs=3, default=DEFAULT_CAMERA_ROT_ZYX, metavar=("Z", "Y", "X"))
    parser.add_argument("--heading-convention", choices=["enu-yaw", "north-clockwise"], default=DEFAULT_HEADING_CONVENTION)
    parser.add_argument("--heading-offset", type=float, default=DEFAULT_HEADING_OFFSET)

    args = parser.parse_args()
    args.roi_size = np.array(args.roi_size, dtype=np.int32)
    args.focal_length = np.array(args.focal_length, dtype=np.float64)
    args.camera_position = np.array(args.camera_position, dtype=np.float64)
    args.camera_rotation_zyx = np.array(args.camera_rotation_zyx, dtype=np.float64)
    return args
