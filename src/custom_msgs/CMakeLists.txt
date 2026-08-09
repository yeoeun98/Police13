cmake_minimum_required(VERSION 3.0.2)
project(custom_msgs)

find_package(catkin REQUIRED COMPONENTS
  std_msgs
  message_generation
)

add_message_files(
  FILES
  DDateTime.msg
  GPSInfo.msg
  BoundingBox.msg
  MultiMediaFile.msg
  BoundingBoxArray.msg
  VisionDetectObjectArray.msg
  VisionDetectObject.msg
  StandardDDateTime.msg
  MissionInfoRes.msg
  EnforcementInfo.msg
  EventInfo.msg
  PreventivePatrol112Data.msg
  DesignatedLaneViolationsEnforcementData.msg
  GridlockViolationEnforcementData.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS std_msgs message_runtime
)
