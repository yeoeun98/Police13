# Police13 lying-pedestrian module

The deployed catkin package is at the same level as `tailgating_detector` and
`designed_lane`.

- host/container path: `/home/yeoh/Police13/src/lying_pedestrian_work`
- ROS package name: `lying_pedestrian_ros`
- integration input: `/image_jpeg/compressed`
- input type: `sensor_msgs/CompressedImage`
- standard event output: `/preventive_patrol/fallen_pedestrian`
- output type: `custom_msgs/PreventivePatrol112Data`
- pose model: `models/yolo11n-pose.pt`
- independent person verifier: `models/yolo11n.pt`

## Enter the MORAI runtime

```bash
ssh yeoh
docker exec -it morai bash
source /home/yeoh/Police13/src/lying_pedestrian_work/scripts/source_police13_runtime.sh
```

## Positive smoke bag

The five-frame derived bag should start a temporally confirmed event:

```bash
roslaunch lying_pedestrian_ros police13_bag_validation.launch \
  bag_path:=/home/yeoh/Police13/src/lying_pedestrian_work/bag/lying_positive_vru175.bag \
  duration_seconds:=3.0 \
  process_every_n:=1
```

## NANCY stand-to-fall bags

Both bags publish 1280x720 JPEG frames at 5 Hz on
`/camera/image_raw/compressed`. The validation launch remaps that archived
topic to the Police13 integration topic `/image_jpeg/compressed`. Keep
`process_every_n:=1` because the videos are already sampled to the validated
decision rate.

Vehicle-mounted view:

```bash
roslaunch lying_pedestrian_ros police13_bag_validation.launch \
  bag_path:=/home/yeoh/Police13/src/lying_pedestrian_work/bag/nancy_s3_vehicle_stand_to_fall.bag \
  process_every_n:=1
```

Elevated roadside-unit view:

```bash
roslaunch lying_pedestrian_ros police13_bag_validation.launch \
  bag_path:=/home/yeoh/Police13/src/lying_pedestrian_work/bag/nancy_s3_rsu_stand_to_fall.bag \
  process_every_n:=1
```

Each bag has a sibling `.manifest.json` containing the source-video and bag
SHA-256, source URL, CC BY 4.0 license, sampling settings, and source commit.

## Real Police13 camera bag

The tested opening segment is normal driving, so an event is not expected:

```bash
roslaunch lying_pedestrian_ros police13_bag_validation.launch \
  bag_path:=/home/yeoh/Police13/bag/field_r09degree_c15fps_20260429_cam.bag \
  duration_seconds:=30.0 \
  process_every_n:=3
```

## Run the node and bag separately

Start the detector in the first container shell:

```bash
source /home/yeoh/Police13/src/lying_pedestrian_work/scripts/source_police13_runtime.sh
roslaunch lying_pedestrian_ros morai_lying_pedestrian.launch \
  model_path:="$LYING_PEDESTRIAN_MODEL" \
  person_verifier_model_path:="$LYING_PEDESTRIAN_PERSON_MODEL" \
  input_topic:=/image_jpeg/compressed \
  input_transport:=compressed \
  device:=cpu \
  process_every_n:=3
```

Play only the camera topic from a second container shell:

```bash
source /home/yeoh/Police13/src/lying_pedestrian_work/scripts/source_police13_runtime.sh
rosbag play \
  /home/yeoh/Police13/bag/field_r09degree_c15fps_20260429_cam.bag \
  --topics /camera/image_raw/compressed \
  /camera/image_raw/compressed:=/image_jpeg/compressed \
  --duration=30 \
  --rate=1.0 \
  --wait-for-subscribers
```

Inspect the three decision stages from a third shell:

```bash
source /home/yeoh/Police13/src/lying_pedestrian_work/scripts/source_police13_runtime.sh
rostopic echo /lying_pedestrian/posture_candidate
rostopic echo /lying_pedestrian/raw_candidate
rostopic echo /lying_pedestrian/event
rostopic echo /lying_pedestrian/detections
rostopic type /preventive_patrol/fallen_pedestrian
rostopic echo --noarr -n 1 /preventive_patrol/fallen_pedestrian
```

`posture_candidate` is geometry-only. `raw_candidate` has passed the anatomy
and independent person checks. `event` has additionally passed two-of-five
temporal persistence.

The typed preventive-patrol message is published only when a new confirmed
event starts. Its `eventType` is the specification-defined
`fallenPedestrian(20)`. Pixel bounding box and annotated JPEG are populated;
unknown mission IDs remain empty, and unavailable latitude/longitude/elevation
use the specification's sentinel values. See
`PATROL_MESSAGE_MAPPING.md` in the deployed package or
`docs/patrol_message_mapping.md` in the source repository.

View the continuous recognition overlay:

```bash
rqt_image_view /lying_pedestrian/annotated/compressed
```

View only temporally confirmed frames that currently contain a verified
fallen person:

```bash
rqt_image_view /lying_pedestrian/event_image/compressed
```

The continuous topic marks ordinary detections as `PERSON`. The event-only
topic draws a red `FALLEN PEDESTRIAN` box and a red
`FALLEN PEDESTRIAN DETECTED` banner. It does not publish on standing-only
frames or on persistence-tail frames where the person is no longer detected.

## Validated NANCY results

| Bag | Processed | Event start | Event frames | Event images | Dropped |
|---|---:|---:|---:|---:|---:|
| vehicle | 45 | frame 25 | 4 | 1 | 0 |
| RSU | 61 | frame 26 | 30 | 26 | 0 |

Evidence bundles:

```text
/home/yeoh/Police13/src/lying_pedestrian_work/artifacts/ros_vehicle_fall_overlay_9e7ad43
/home/yeoh/Police13/src/lying_pedestrian_work/artifacts/ros_rsu_fall_overlay_9e7ad43
```
