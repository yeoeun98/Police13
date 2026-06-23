cmake_minimum_required(VERSION 3.0.2)
project(designed_lane)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  rospy
  sensor_msgs
  std_msgs
  tf2_msgs
  visualization_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/bus_lane_violation_node.py
  scripts/offline_bus_lane_projection_debug.py
  scripts/offline_bus_lane_pose_html_debug.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
