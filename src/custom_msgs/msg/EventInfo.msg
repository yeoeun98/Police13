# DF_EventInfo from the patrol-service interface specification (section 6.4).
uint8 FALLEN_PEDESTRIAN=20
int32 LATITUDE_UNAVAILABLE=900000001
int32 LONGITUDE_UNAVAILABLE=1800000001
int32 ELEVATION_UNAVAILABLE=-4096

StandardDDateTime eventTime
uint8 eventType
int32 lat
int32 lon
int32 elev
bool hasElev
BoundingBox eventPos
MultiMediaFile file
uint8 lane
bool hasLane
string vehNumber
bool hasVehNumber
