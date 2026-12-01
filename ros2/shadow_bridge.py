#!/usr/bin/env python3
"""Shadow Watch -> ROS 2. Listens for the app's UDP JSON (or reads a replay file) and publishes standard messages.

  python3 shadow_bridge.py                      # listen on UDP 5005 (set the phone to this computer's IP:5005)
  python3 shadow_bridge.py --replay out.jsonl   # publish lines written by app/tools/Replay.java, at recorded pace

Topics (frame_id "shadow_watch", REP 103: x forward, y left, z up, metres, camera / vehicle at the origin):
  /shadow_watch/detections   vision_msgs/Detection3DArray  one detection per confirmed shadow track;
                             results[0].hypothesis.class_id = "hidden_mover" or "shadow"; score = 1.0 / 0.5;
                             bbox.center = where the shadow is now; bbox.size = 0.5 m cube (position only, no extent)
  /shadow_watch/markers      visualization_msgs/MarkerArray  spheres + 1 s velocity arrows, for RViz / Foxglove
  /shadow_watch/status       std_msgs/String  "ok", or the reason the app can't trust shadows right now
The crossing time ("cross_s") is in each detection's id as "<track>:<seconds>" when known, e.g. "7:1.4".
"""
import argparse, json, socket, threading, time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Point
from std_msgs.msg import String
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

FRAME = 'shadow_watch'


def to_ros(x_right, y_ahead):
    """App/replay convention (x right, y ahead) -> REP 103 (x forward, y left)."""
    return y_ahead, -x_right


def convert(msg, stamp):
    """One JSON frame -> (Detection3DArray, MarkerArray, status). Pure function so it can be tested without a network."""
    dets = Detection3DArray(); dets.header.frame_id = FRAME; dets.header.stamp = stamp
    marks = MarkerArray()
    clear = Marker(); clear.header = dets.header; clear.action = Marker.DELETEALL; marks.markers.append(clear)
    for i, t in enumerate(msg.get('tracks', [])):
        x, y = to_ros(t['x'], t['y']); vx, vy = to_ros(t['vx'], t['vy'])
        d = Detection3D(); d.header = dets.header
        d.id = f"{t.get('id', i)}" + (f":{t['cross_s']:.1f}" if t.get('cross_s') is not None else '')
        h = ObjectHypothesisWithPose()
        h.hypothesis.class_id = 'hidden_mover' if t['hidden'] else 'shadow'
        h.hypothesis.score = 1.0 if t['hidden'] else 0.5
        h.pose.pose.position.x, h.pose.pose.position.y = float(x), float(y)
        d.results.append(h)
        d.bbox.center.position.x, d.bbox.center.position.y = float(x), float(y)
        d.bbox.center.orientation.w = 1.0
        d.bbox.size.x = d.bbox.size.y = d.bbox.size.z = 0.5
        dets.detections.append(d)
        for kind, mid in ((Marker.SPHERE, 2 * i + 1), (Marker.ARROW, 2 * i + 2)):
            m = Marker(); m.header = dets.header; m.ns = 'shadow_watch'; m.id = mid; m.type = kind; m.action = Marker.ADD
            m.color.r, m.color.g, m.color.b, m.color.a = (1.0, .42, .35, 1.0) if t['hidden'] else (.48, .64, 1.0, 1.0)
            m.pose.orientation.w = 1.0
            if kind == Marker.SPHERE:
                m.pose.position.x, m.pose.position.y = float(x), float(y); m.scale.x = m.scale.y = m.scale.z = .5
            else:
                m.points = [Point(x=float(x), y=float(y)), Point(x=float(x + vx), y=float(y + vy))]
                m.scale.x, m.scale.y, m.scale.z = .08, .2, .2
            marks.markers.append(m)
    quiet = msg.get('quiet')
    if isinstance(quiet, list): quiet = next((q for q in quiet if q), None) if all(quiet) else None  # several cameras
    status = String(); status.data = quiet or 'ok'
    return dets, marks, status


class Bridge(Node):
    def __init__(self):
        super().__init__('shadow_watch_bridge')
        self.dets = self.create_publisher(Detection3DArray, '/shadow_watch/detections', 10)
        self.marks = self.create_publisher(MarkerArray, '/shadow_watch/markers', 10)
        self.status = self.create_publisher(String, '/shadow_watch/status', 10)

    def publish(self, line):
        try: msg = json.loads(line)
        except ValueError: self.get_logger().warn('not JSON, skipped'); return
        d, m, s = convert(msg, self.get_clock().now().to_msg())
        self.dets.publish(d); self.marks.publish(m); self.status.publish(s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=5005); ap.add_argument('--replay')
    a = ap.parse_args()
    rclpy.init(); node = Bridge()

    def spin():
        try: rclpy.spin(node)
        except (ExternalShutdownException, KeyboardInterrupt): pass  # stopped from outside: exit quietly
    threading.Thread(target=spin, daemon=True).start()
    if a.replay:
        last = None
        for line in open(a.replay):
            t = json.loads(line)['t']
            if last is not None: time.sleep(max(0, min((t - last) / (1e9 if t > 1e15 else 1e3), 1)))  # ns (replay) or ms (phone)
            last = t; node.publish(line)
    else:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sock.bind(('0.0.0.0', a.port))
        node.get_logger().info(f'listening for Shadow Watch on UDP {a.port}')
        try:
            while rclpy.ok(): node.publish(sock.recv(65535).decode())
        except KeyboardInterrupt: pass
    node.destroy_node()
    if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
