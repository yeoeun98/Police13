import bisect

from projection_outputs import process_image
from ros_image_io import (
    decode_compressed_image,
    import_rosbag,
    import_rospy_messages,
    message_time,
    read_ego,
    stamp_to_sec,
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
        self.got_first_ego = False
        self.got_first_image = False

    def ego_callback(self, msg):
        self.latest_ego = (message_time(msg, self.rospy.Time.now().to_sec()),) + read_ego(msg)
        if not self.got_first_ego:
            self.got_first_ego = True
            _, ego_xyz, heading = self.latest_ego
            self.rospy.loginfo(
                "Received first ego: xyz=({:.2f}, {:.2f}, {:.2f}) heading={:.2f}".format(
                    ego_xyz[0], ego_xyz[1], ego_xyz[2], heading
                )
            )

    def image_callback(self, msg):
        if not self.got_first_image:
            self.got_first_image = True
            self.rospy.loginfo("Received first compressed image message")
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
    rospy.loginfo("Writing projected images/ROIs to {}".format(args.out_dir))
    rospy.spin()
