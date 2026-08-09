#!/usr/bin/env python3
"""Convert custom_msgs/GPSInfo WGS84 coordinates to the testbed local map TF."""
import math

import rospy
import tf2_ros
from custom_msgs.msg import GPSInfo
from geometry_msgs.msg import TransformStamped


def lonlat_to_utm52n(lon, lat):
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    phi, lam = math.radians(lat), math.radians(lon)
    lam0 = math.radians(129.0)  # UTM zone 52 central meridian
    n = a / math.sqrt(1.0 - e2 * math.sin(phi) ** 2)
    t = math.tan(phi) ** 2
    c = ep2 * math.cos(phi) ** 2
    aa = math.cos(phi) * (lam - lam0)
    m = a * ((1-e2/4-3*e2**2/64-5*e2**3/256)*phi
             -(3*e2/8+3*e2**2/32+45*e2**3/1024)*math.sin(2*phi)
             +(15*e2**2/256+45*e2**3/1024)*math.sin(4*phi)
             -(35*e2**3/3072)*math.sin(6*phi))
    x = k0*n*(aa+(1-t+c)*aa**3/6+(5-18*t+t*t+72*c-58*ep2)*aa**5/120)+500000.0
    y = k0*(m+n*math.tan(phi)*(aa**2/2+(5-t+9*c+4*c*c)*aa**4/24
                                +(61-58*t+t*t+600*c-330*ep2)*aa**6/720))
    return x, y


class TestbedGpsTfAdapter:
    def __init__(self):
        self.origin = rospy.get_param("~local_origin_in_global", [297500.0, 4136300.0, 0.0])
        self.parent = rospy.get_param("~map_frame", "map")
        self.child = rospy.get_param("~base_frame", "base_link")
        self.use_heading = bool(rospy.get_param("~use_heading", True))
        self.heading_source = str(rospy.get_param("~heading_source", "message")).lower()
        self.course_min_distance = float(rospy.get_param("~course_min_distance_m", 0.5))
        self.map_bounds = rospy.get_param("~map_utm_bounds", [])
        self.reject_outside_map = bool(rospy.get_param("~reject_outside_map", True))
        self.previous_utm = None
        self.last_yaw = None
        self.broadcaster = tf2_ros.TransformBroadcaster()
        topic = rospy.get_param("~gps_topic", "/control/gps/data")
        rospy.Subscriber(topic, GPSInfo, self.callback, queue_size=10)
        rospy.loginfo("GPS WGS84 -> UTM52N/local TF: topic=%s origin=%s", topic, self.origin)

    def callback(self, msg):
        if msg.latitude == 900000001 or msg.longitude == 1800000001:
            rospy.logwarn_throttle(5.0, "GPSInfo latitude/longitude unavailable")
            return
        lat, lon = msg.latitude * 1e-7, msg.longitude * 1e-7
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            rospy.logwarn_throttle(5.0, "Invalid GPS coordinate: %.7f, %.7f", lat, lon)
            return
        utm_x, utm_y = lonlat_to_utm52n(lon, lat)
        if len(self.map_bounds) == 4 and not (
            float(self.map_bounds[0]) <= utm_x <= float(self.map_bounds[2]) and
            float(self.map_bounds[1]) <= utm_y <= float(self.map_bounds[3])
        ):
            rospy.logerr_throttle(5.0, "GPS is outside testbed HD map: lat=%.7f lon=%.7f UTM=(%.1f,%.1f)", lat, lon, utm_x, utm_y)
            if self.reject_outside_map:
                return
        transform = TransformStamped()
        transform.header.stamp = msg.header.stamp if msg.header.stamp != rospy.Time() else rospy.Time.now()
        transform.header.frame_id = self.parent
        transform.child_frame_id = self.child
        transform.transform.translation.x = utm_x - float(self.origin[0])
        transform.transform.translation.y = utm_y - float(self.origin[1])
        transform.transform.translation.z = (msg.elevation * 0.1 - float(self.origin[2])) if msg.elevation != -4096 else 0.0
        yaw = 0.0
        if self.use_heading and self.heading_source == "course_over_ground":
            if self.previous_utm is not None:
                dx, dy = utm_x-self.previous_utm[0], utm_y-self.previous_utm[1]
                if math.hypot(dx, dy) >= self.course_min_distance:
                    self.last_yaw = math.atan2(dy, dx)
            self.previous_utm = (utm_x, utm_y)
            yaw = self.last_yaw if self.last_yaw is not None else 0.0
        elif self.use_heading and msg.heading <= 28800:
            yaw = math.radians(90.0 - msg.heading * 0.0125)
        transform.transform.rotation.z = math.sin(yaw * 0.5)
        transform.transform.rotation.w = math.cos(yaw * 0.5)
        self.broadcaster.sendTransform(transform)
        rospy.loginfo_throttle(2.0, "GPS %.7f,%.7f -> UTM52N %.3f,%.3f -> local %.3f,%.3f",
                               lat, lon, utm_x, utm_y,
                               transform.transform.translation.x, transform.transform.translation.y)


if __name__ == "__main__":
    rospy.init_node("testbed_gps_tf_adapter")
    TestbedGpsTfAdapter()
    rospy.spin()
