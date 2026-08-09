cmake_minimum_required(VERSION 3.0.2)
project(tailgating_detector)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  message_filters
  morai_msgs
  nav_msgs
  cv_bridge
  custom_msgs
  tf2_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  # Shared runtime helpers imported by the stage2 node.
  scripts/tailgating_stage1_debug_node.py
  scripts/tailgating_stage2_intersection_debug_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
