cmake_minimum_required(VERSION 3.0.2)
project(tailgating_detector)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  cv_bridge
  custom_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/tailgating_detector_node.py
  scripts/tailgating_stage1_debug_node.py
  scripts/tailgating_stage2_intersection_debug_node.py
  scripts/generate_naver_hdmap_overlay.py
  scripts/verify_baegok_intersection.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
