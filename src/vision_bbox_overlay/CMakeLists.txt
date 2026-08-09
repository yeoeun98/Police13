cmake_minimum_required(VERSION 3.0.2)
project(vision_bbox_overlay)

find_package(catkin REQUIRED COMPONENTS
  custom_msgs
  message_filters
  rospy
  sensor_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/vision_to_bbox_array_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
