cmake_minimum_required(VERSION 3.0.2)
project(lying_pedestrian_ros)

find_package(catkin REQUIRED COMPONENTS
  custom_msgs
  cv_bridge
  rospy
  sensor_msgs
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS custom_msgs cv_bridge rospy sensor_msgs std_msgs
)

catkin_install_python(PROGRAMS
  scripts/lying_pedestrian_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
