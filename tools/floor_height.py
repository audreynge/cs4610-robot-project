"""Where does a camera think the floor is? Prints the floor's height in base_link (should be ~0).

On the robot, with stretch_driver and the camera running, and the floor in view (clear floor,
nothing on it):

    source install/setup.bash
    python3 tools/floor_height.py                 # head camera (D435i)
    python3 tools/floor_height.py gripper_camera  # wrist camera (D405)

If the floor comes out several cm above or below 0, the camera's pose in TF is off
(uncalibrated URDF, wrong head tilt reading), and every height and on-floor check is off by
about that much.
"""

import sys

import numpy as np
import rclpy
import tf2_ros
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image

from clean_sweep_perception.geometry import CameraModel
from clean_sweep_perception.ros_conversions import image_to_numpy, transform_from_tf


def main():
    cam = sys.argv[1] if len(sys.argv) > 1 else "camera"
    rclpy.init()
    node = Node("floor_height")
    buf = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buf, node, spin_thread=True)
    got = {}
    node.create_subscription(Image, f"/{cam}/aligned_depth_to_color/image_raw",
                             lambda m: got.setdefault("depth", m), 1)
    node.create_subscription(CameraInfo, f"/{cam}/color/camera_info",
                             lambda m: got.setdefault("info", m), 1)
    while rclpy.ok() and len(got) < 2:
        rclpy.spin_once(node, timeout_sec=0.5)
    depth_msg, info = got["depth"], got["info"]
    tf = buf.lookup_transform("base_link", depth_msg.header.frame_id, Time(),
                              timeout=Duration(seconds=5.0))
    to_base = transform_from_tf(tf.transform.translation, tf.transform.rotation)

    d = image_to_numpy(depth_msg.encoding, depth_msg.height, depth_msg.width, depth_msg.step,
                       depth_msg.data)   # meters
    v, u = np.mgrid[0:d.shape[0]:8, 0:d.shape[1]:8]
    dd = d[v, u]
    ok = np.isfinite(dd) & (dd > 0.1) & (dd < 3.0)
    camera = CameraModel(fx=info.k[0], fy=info.k[4], cx=info.k[2], cy=info.k[5])
    pts = to_base.points(camera.rays(u[ok], v[ok]) * dd[ok][:, None])
    pts = pts[np.abs(pts[:, 2]) < 0.4]   # floor candidates, not walls or furniture
    if len(pts) < 50:
        print("Not enough floor in view: point the camera at a clear floor and retry.")
        sys.exit(1)
    ranges = np.linalg.norm(pts[:, :2] - to_base.translation[:2], axis=1)
    print(f"camera at height {to_base.translation[2]:.3f} m in base_link")
    for lo, hi in [(0.0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 3.0)]:
        sel = (ranges >= lo) & (ranges < hi)
        if sel.sum() > 20:
            print(f"floor {lo:.1f}-{hi:.1f} m away: median height {np.median(pts[sel, 2]) * 100:+.1f} cm"
                  f"  ({sel.sum()} points)")
    listener.unregister()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
