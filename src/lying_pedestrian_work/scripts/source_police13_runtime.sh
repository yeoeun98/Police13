#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Run this file with: source ${BASH_SOURCE[0]}" >&2
  exit 1
fi

police13_workspace="${POLICE13_WS:-/home/yeoh/Police13}"
lying_package_dir="${police13_workspace}/src/lying_pedestrian_work"
lying_venv_dir="${LYING_PEDESTRIAN_VENV:-/opt/PoliceLyingPed/.venv_ros}"

if [[ ! -f /opt/ros/noetic/setup.bash ]]; then
  echo "ROS Noetic setup was not found." >&2
  return 1
fi
if [[ ! -f "${police13_workspace}/devel/setup.bash" ]]; then
  echo "Police13 is not built. Run catkin_make in ${police13_workspace}." >&2
  return 1
fi
if [[ ! -x "${lying_venv_dir}/bin/python" ]]; then
  echo "Detector virtual environment was not found at ${lying_venv_dir}." >&2
  return 1
fi

source /opt/ros/noetic/setup.bash
source "${police13_workspace}/devel/setup.bash"

export PATH="${lying_venv_dir}/bin:${PATH}"
export PYTHONPATH="${lying_package_dir}/python${PYTHONPATH:+:${PYTHONPATH}}"
export LYING_PEDESTRIAN_PACKAGE_DIR="${lying_package_dir}"
export LYING_PEDESTRIAN_MODEL="${lying_package_dir}/models/yolo11n-pose.pt"
export LYING_PEDESTRIAN_PERSON_MODEL="${lying_package_dir}/models/yolo11n.pt"

if [[ ! -f "${LYING_PEDESTRIAN_MODEL}" ]]; then
  echo "Pose model was not found at ${LYING_PEDESTRIAN_MODEL}." >&2
  return 1
fi
if [[ ! -f "${LYING_PEDESTRIAN_PERSON_MODEL}" ]]; then
  echo "Person model was not found at ${LYING_PEDESTRIAN_PERSON_MODEL}." >&2
  return 1
fi

unset police13_workspace lying_package_dir lying_venv_dir
