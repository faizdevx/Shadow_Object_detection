"""Run inside a ROS 2 container: feeds sample frames through convert(), then a live UDP round trip."""
import json, socket, subprocess, sys, time
sys.path.insert(0, '/ws')
import rclpy
from shadow_bridge import convert

rclpy.init()
phone = {"t": 1, "source": "phone", "heading_deg": 336.5, "camera_height_m": 1.4, "quiet": None,
         "tracks": [{"x": -1.2, "y": 6.0, "vx": 1.0, "vy": 0.0, "hidden": True, "cross_s": 0.2},
                    {"x": 3.0, "y": 9.0, "vx": 0.0, "vy": 0.0, "hidden": False, "cross_s": None}]}
d, m, s = convert(phone, rclpy.clock.Clock().now().to_msg())
assert len(d.detections) == 2 and d.header.frame_id == 'shadow_watch'
h = d.detections[0]
assert h.results[0].hypothesis.class_id == 'hidden_mover' and h.id == '0:0.2'
assert abs(h.bbox.center.position.x - 6.0) < 1e-6 and abs(h.bbox.center.position.y - 1.2) < 1e-6, 'x right/y ahead -> x forward/y left'
assert len(m.markers) == 5 and s.data == 'ok'
d, m, s = convert({"t": 2, "quiet": ["Glare on the ground", "Too dark", "Glare on the ground"], "tracks": []}, rclpy.clock.Clock().now().to_msg())
assert s.data == 'Glare on the ground' and not d.detections
d, m, s = convert({"t": 3, "quiet": ["Glare on the ground", None, None], "tracks": []}, rclpy.clock.Clock().now().to_msg())
assert s.data == 'ok', 'one camera still usable'
print('convert() checks passed', flush=True)
rclpy.shutdown()

bridge = subprocess.Popen(['python3', '/ws/shadow_bridge.py', '--port', '5005'])
time.sleep(3)
echo = subprocess.Popen(['ros2', 'topic', 'echo', '--once', '/shadow_watch/detections'], stdout=subprocess.PIPE, text=True)
time.sleep(4)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
for _ in range(10): sock.sendto(json.dumps(phone).encode(), ('127.0.0.1', 5005)); time.sleep(.3)
out = echo.communicate(timeout=30)[0]
bridge.send_signal(2); bridge.wait(timeout=10)
assert 'hidden_mover' in out and 'frame_id: shadow_watch' in out, out
print(out[:600])
print('UDP -> ROS 2 round trip passed')
