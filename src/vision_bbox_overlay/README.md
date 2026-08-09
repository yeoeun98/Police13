# Police13 vision message adapter

The field bag publishes `custom_msgs/VisionDetectObjectArray` on
`/vision/front/data`. This package converts it to the shared
`custom_msgs/BoundingBoxArray` input used by the designated-lane and
tailgating services.

Build and run inside the MORAI ROS container:

```bash
cd /home/yeoh/Police13
catkin_make
source devel/setup.bash
roslaunch vision_bbox_overlay vision_to_bbox_array.launch
```

The converted bounding boxes are published on:

```bash
/perception/object_bboxes
```
