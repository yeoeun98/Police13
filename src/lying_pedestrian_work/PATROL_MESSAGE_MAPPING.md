# 112 preventive-patrol output mapping

The ROS integration follows the draft patrol-service interface specification:

- `112PreventivePatrolData` in sections 2.2 and table 4-16;
- `DF_MissionInfoRes` in section 6.2 and table 4-55;
- `DF_EventInfo` in section 6.4 and table 4-57;
- `DF_BoundingBox` and `DF_MultiMediaFile` in sections 6.5 and 6.6.

The specification already assigns `fallenPedestrian(20)` to a preventive
patrol event. No private event code is added.

ROS message names cannot start with a digit, so the equivalent ROS type is
`custom_msgs/PreventivePatrol112Data`. It is published once when temporal
persistence changes from unconfirmed to confirmed on:

```text
/preventive_patrol/fallen_pedestrian
```

## Field population

| Standard field | ROS value | Source |
|---|---|---|
| `msgCnt` | incrementing event counter | node state |
| `timeStamp` | UTC date/time | input image header stamp |
| `missionInfo.missionId` | empty unless configured | `~mission_id` |
| `missionInfo.missionAsignmentId` | empty unless configured | `~mission_assignment_id` |
| `missionInfo.vehicleId` | empty unless configured | `~vehicle_id` |
| `missionInfo.serviceType` | `1` | preventive patrol |
| `missionInfo.missionType` | `1` | 112 preventive patrol |
| `eventInfo.eventTime` | UTC date/time | input image header stamp |
| `eventInfo.eventType` | `20` | `fallenPedestrian` |
| `eventInfo.lat` | `900000001` | standard unavailable code |
| `eventInfo.lon` | `1800000001` | standard unavailable code |
| `eventInfo.elev` | `-4096`, `hasElev=false` | standard unavailable code |
| `eventInfo.eventPos` | pixel `posX`, `posY`, `width`, `height` | highest-score verified fallen-person box |
| `eventInfo.file` | JPEG, UUID, filename, size and bytes | annotated event frame already produced by the node |
| `eventInfo.lane` | `0`, `hasLane=false` | unavailable |
| `eventInfo.vehNumber` | empty, `hasVehNumber=false` | not applicable/unavailable |

No geolocation, lane, mission identity, or vehicle identity is inferred from
the image. Empty strings, standard unavailable sentinel values, and the ROS
`has*` flags preserve the distinction between missing data and measured
values. The `has*` flags are ROS transport helpers for ASN.1 OPTIONAL fields;
an eventual UPER gateway should omit fields whose flag is false.

`MultiMediaFile.fileSize` is encoded as an eight-byte unsigned big-endian
integer and `fileData` contains the JPEG bytes. The output is a typed ROS
message, not an ASN.1 UPER byte stream; UPER encoding remains the
center-interface gateway's responsibility.
