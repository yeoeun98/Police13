# custom_msgs/msg/VisionDetectObject.msg

uint8 vehId
uint8 vehType          # 클래스 이름
uint8 vehConfidence    # 신뢰도 (0 ~ 100, %)
DDateTime detectTime  # 최초 검지시각
BoundingBox bbox      # bBox