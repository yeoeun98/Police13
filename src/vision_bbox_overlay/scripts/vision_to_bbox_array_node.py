#!/usr/bin/env python3
"""Adapt field VisionDetectObjectArray messages to the detector BoundingBoxArray."""
import rospy
from custom_msgs.msg import BoundingBoxArray, VisionDetectObjectArray


class VisionToBBoxArray:
    def __init__(self):
        input_topic = rospy.get_param("~input", "/vision/front/data")
        output_topic = rospy.get_param("~output", "/perception/object_bboxes")
        self.publisher = rospy.Publisher(output_topic, BoundingBoxArray, queue_size=5)
        rospy.Subscriber(input_topic, VisionDetectObjectArray, self.callback, queue_size=5)
        rospy.loginfo("Vision bbox adapter: %s -> %s", input_topic, output_topic)

    def callback(self, msg):
        out = BoundingBoxArray()
        out.header = msg.header
        out.boxes = list(msg.objects[:int(msg.count)])
        self.publisher.publish(out)


if __name__ == "__main__":
    rospy.init_node("vision_to_bbox_array")
    VisionToBBoxArray()
    rospy.spin()
