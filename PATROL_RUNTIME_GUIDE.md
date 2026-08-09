# Police13 순찰 모듈 실행 가이드

이 문서는 코드 정리 후 남긴 지정차로 위반, 꼬리물기 위반, 112 예방순찰
(쓰러진 보행자) 모듈의 재실행 절차를 정리한다.

## 공통 준비

호스트에서 컨테이너에 접속한다.

```bash
ssh yeoh
docker exec -it morai bash
```

각 터미널에서 ROS 환경을 준비한다.

```bash
source /opt/ros/noetic/setup.bash
source /home/yeoh/Police13/devel/setup.bash
```

워크스페이스를 다시 빌드할 때는 다음 명령을 사용한다.

```bash
cd /home/yeoh/Police13
catkin_make
```

## 지정차로 위반(K-City)

필수 입력 bag:

```text
/home/yeoh/Police13/bag/scene/designedLane/lidar/2026-07-12-08-45-18.bag
```

필수 지도:

```text
/home/yeoh/Police13/HD-Map/K-city-20260512T090209Z-3-001/K-city
```

터미널 1:

```bash
roslaunch designed_lane morai_object_bbox_adapter.launch
```

터미널 2:

```bash
roslaunch designed_lane bus_lane_violation.launch
```

터미널 3:

```bash
rosbag play /home/yeoh/Police13/bag/scene/designedLane/lidar/2026-07-12-08-45-18.bag --wait-for-subscribers
```

출력 확인:

```bash
rostopic echo /enforcement/designated_lane
```

출력 형식은 `custom_msgs/DesignatedLaneViolationsEnforcementData`이다.

## 꼬리물기 위반(K-City)

필수 입력 bag:

```text
/home/yeoh/Police13/bag/scene/tailgating/lidar/2026-07-12-11-20-08.bag
```

필수 지도와 신호등 분류 모델:

```text
/home/yeoh/Police13/HD-Map/K-city-20260512T090209Z-3-001/K-city
/home/yeoh/Police13/src/TrafficLight/trafficlight/epoch=5-step=113.ckpt
```

터미널 1:

```bash
roslaunch designed_lane morai_object_bbox_adapter.launch
```

터미널 2:

```bash
roslaunch tailgating_detector tailgating_stage2_intersection_debug.launch
```

터미널 3:

```bash
rosbag play /home/yeoh/Police13/bag/scene/tailgating/lidar/2026-07-12-11-20-08.bag --wait-for-subscribers
```

출력 확인:

```bash
rostopic echo /enforcement/gridlock
```

출력 형식은 `custom_msgs/GridlockViolationEnforcementData`이다.

## 112 예방순찰(쓰러진 보행자)

이 모듈의 터미널에서는 전용 Python 환경까지 함께 설정한다.

```bash
source /home/yeoh/Police13/src/lying_pedestrian_work/scripts/source_police13_runtime.sh
```

가장 짧은 양성 검증 bag:

```text
/home/yeoh/Police13/src/lying_pedestrian_work/bag/lying_positive_vru175.bag
```

추가 검증 bag:

```text
/home/yeoh/Police13/src/lying_pedestrian_work/bag/nancy_s3_vehicle_stand_to_fall.bag
/home/yeoh/Police13/src/lying_pedestrian_work/bag/nancy_s3_rsu_stand_to_fall.bag
```

양성 검증 실행:

```bash
roslaunch lying_pedestrian_ros police13_bag_validation.launch \
  bag_path:=/home/yeoh/Police13/src/lying_pedestrian_work/bag/lying_positive_vru175.bag \
  bag_topic:=/camera/image_raw/compressed \
  duration_seconds:=3.0 \
  process_every_n:=1 \
  device:=cpu
```

실차 입력 토픽으로 실행:

```bash
roslaunch lying_pedestrian_ros morai_lying_pedestrian.launch \
  input_topic:=/image_jpeg/compressed \
  input_transport:=compressed \
  device:=cpu
```

출력 확인:

```bash
rostopic echo --noarr /preventive_patrol/fallen_pedestrian
```

출력 형식은 `custom_msgs/PreventivePatrol112Data`이며, 쓰러진 보행자 이벤트 코드는
`eventType=20`이다.

## 현장용 지정차로·꼬리물기 묶음 launch

```bash
roslaunch designed_lane testbed_field_stack.launch
```

이 launch는 다음 네 노드를 한 번에 실행한다.

- `/vision/front/data`를 `/perception/object_bboxes`로 변환하는 어댑터
- GPS를 `map -> base_link` TF로 변환하는 어댑터
- 지정차로 위반 노드
- 꼬리물기 위반 노드

보존한 현장 센서 bag은 다음과 같다.

```text
/home/yeoh/Police13/bag/field_r09degree_c15fps_20260429_cam.bag
```

현재 이 bag의 GPS 좌표(UTM52N 약 330421, 4115727)는
`/home/yeoh/Police13/HD-Map/testbed`의 설정 범위(약 297500, 4136300) 밖이다.
따라서 영상, 라이다, bbox 입력 경로의 기동 확인에는 사용할 수 있지만 지도 기반
판정 검증에는 사용할 수 없다. 지도와 같은 장소에서 취득한 GPS 포함 bag 또는 해당
bag 장소의 HD Map을 확보한 뒤 최종 현장 판정을 검증해야 한다.

## 현재 실행 환경의 GPU 사용

현재 `morai` 컨테이너의 112 전용 Python 환경은 `torch 1.13.1+cpu`이고 세
서비스의 기본 launch는 CPU 경로를 사용한다. 이 환경에서 순찰 모듈이 추가로 요구하는
VRAM은 0 MiB이다. Orin의 CUDA/TensorRT 컨테이너에서 GPU 실행으로 변경할 경우에는
해당 컨테이너에서 별도로 최대 통합 메모리 사용량을 측정해야 한다.
