# Shadow Watch → ROS 2

`shadow_bridge.py` turns Shadow Watch output into standard ROS 2 messages, so a robot or driving stack can use it
without custom code. Tested on ROS 2 Jazzy (`ros:jazzy-ros-base` container, `python3 test_bridge.py`).

```bash
sudo apt install ros-jazzy-vision-msgs
source /opt/ros/jazzy/setup.bash
python3 shadow_bridge.py                   # live: listen on UDP 5005
python3 shadow_bridge.py --replay x.jsonl  # recorded: lines from app/tools/Replay.java
```

On the phone, long-press the Live map and enter this computer's address, e.g. `192.168.1.20:5005`. Leave it empty
to stop. The phone and computer must be on the same network, and the computer's firewall must allow UDP 5005 in.

## Topics

All in frame `shadow_watch`: metres, x forward, y left (REP 103), with the phone or vehicle at the origin.

| Topic | Type | Content |
|---|---|---|
| `/shadow_watch/detections` | `vision_msgs/Detection3DArray` | One detection per confirmed shadow track. `class_id` is `hidden_mover` (score 1.0) or `shadow` (0.5). `bbox.center` is where the shadow is now; size is a fixed 0.5 m. `id` is `<track>` or `<track>:<seconds until it crosses your path>` |
| `/shadow_watch/markers` | `visualization_msgs/MarkerArray` | A sphere per track plus a 1-second velocity arrow, for RViz or Foxglove. Coral = hidden mover |
| `/shadow_watch/status` | `std_msgs/String` | `ok`, or why shadows can't be trusted right now (`No direct sun`, `Too dark`, `Glare on the ground`, `Light too soft for clear shadows`) |

## Wire format (UDP, one JSON object per frame)

```json
{"t": 1796150900267, "source": "phone", "heading_deg": 336.5, "camera_height_m": 1.40, "quiet": null,
 "tracks": [{"x": -1.20, "y": 6.00, "vx": 1.00, "vy": 0.00, "hidden": true, "cross_s": 0.20}]}
```

- `t`: milliseconds (phone) or nanoseconds (replay).
- `x`, `y`, `vx`, `vy`: metres and m/s, x to the right of the camera, y ahead. The bridge rotates them into REP 103.
- `heading_deg`: compass heading of the camera. True north when the phone knows its location, magnetic otherwise.
- `quiet`: a reason string or `null`. Replay files have one entry per camera; the bridge reports a reason only when
  every camera is quiet.
- `cross_s`: seconds until the track enters the 2 m wide corridor straight ahead, or `null` if it isn't heading in.
