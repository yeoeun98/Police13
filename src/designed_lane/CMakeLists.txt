cmake_minimum_required(VERSION 3.0.2)
project(designed_lane)

find_package(catkin REQUIRED COMPONENTS
  custom_msgs
  geometry_msgs
  message_filters
  morai_msgs
  rospy
  sensor_msgs
  std_msgs
  tf2_msgs
  tf2_ros
  visualization_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/bus_lane_violation_node.py
  scripts/morai_object_bbox_adapter_node.py
  scripts/testbed_gps_tf_adapter_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
