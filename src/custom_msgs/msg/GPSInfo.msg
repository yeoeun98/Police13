#System node -> Vision system

std_msgs/Header header
int32 latitude             # 1e-7 degree (unavailable: 900000001)
int32 longitude            # 1e-7 degree (unavailable: 1800000001)
int32 elevation            # 0.1m (unavailable: -4096)
uint16 heading             # 0.0125 degree, 0~28800 (0~359.9875, north-clockwise)
uint16 pitch               # 0.0125 degree, -7200~7200 (-90~90)
uint16 roll                # 0.0125 degree, -14400~14400 (-180~180)
uint16 yaw                 # 0.0125 degree, -14400~14400 (-180~180)
