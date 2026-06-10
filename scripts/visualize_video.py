#!/usr/bin/env python3
"""
visualize_video.py — Alpamayo trajectory + explanation as an MP4 video.

Key properties vs visualize_trajectories.py:
  - Continuous recording instead of N static snapshots.
  - Timestamp-matched camera: each trajectory is paired with the camera frame
    whose ROS sim-stamp is closest to the trajectory header stamp.  The
    projected trajectory overlay is therefore geometrically consistent with
    the scene even when inference latency is variable.
  - Pure cv2 rendering (no per-frame matplotlib) — ~10 ms/frame vs ~200 ms,
    enabling smooth 10-30 fps output.
  - Navigation command banner: the active /alpamayo/nav_text instruction is
    drawn as a turn-by-turn banner (directional arrow + text) over the camera
    panel, so the model's navigation conditioning is visible per frame.

Prerequisites:
    source scripts/setup_alpamayo_ros_env.bash

Run while both runbook terminals are active:
    python3 scripts/visualize_video.py
    python3 scripts/visualize_video.py --duration 60 --fps 10 --out run.mp4

Options:
    --duration  D   Seconds to record after first data arrives (default: 30)
    --fps       F   Output video frames per second (default: 10)
    --out       PATH  Output MP4 path (default: trajectory_viz.mp4)
    --width     W   Frame width in pixels (default: 1440)
    --height    H   Frame height in pixels (default: 540)
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import numpy as np

# Import matplotlib only to precompute the plasma LUT at startup — no
# per-frame matplotlib rendering in this script.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_PLASMA_RGB: np.ndarray = np.array(
    [[int(c * 255) for c in plt.cm.plasma(i / 255)[:3]] for i in range(256)],
    dtype=np.uint8,
)  # shape (256, 3)  –– RGB lookup table for the plasma colormap

try:
    import cv2
except ImportError:
    sys.exit("ERROR: cv2 not found.  Run inside the sourced workspace.")

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from autoware_planning_msgs.msg import Trajectory
from std_msgs.msg import String


# ── Topic / camera config (matches alpamayo_bag.launch.py) ────────────────────
CAMERA_TOPICS = ["/sensing/camera/camera0/image_rect_color/compressed"]
CAMERA_INDICES = [1]
FRONT_CAM_IDX = 1
TRAJ_TOPIC = "/alpamayo/predicted_trajectory"
REASONING_TOPIC = "/alpamayo/reasoning"
NAV_TOPIC = "/alpamayo/nav_text"

# ── Camera projection constants (match visualize_trajectories.py) ─────────────
HFOV_DEG = 60.0
CAM_HEIGHT_M = 1.5
CAM_FWD_OFFSET_M = 2.0


# ── Plasma colormap in BGR (for cv2) ─────────────────────────────────────────
def _plasma_bgr(t: float) -> Tuple[int, int, int]:
    idx = max(0, min(255, int(t * 255)))
    r, g, b = _PLASMA_RGB[idx]
    return (int(b), int(g), int(r))


# ── Thread-safe state with timestamped camera ring buffer ─────────────────────
class LiveState:
    """
    Camera frames are stored together with their ROS sim-time stamp.
    When a new trajectory arrives (also stamped in sim-time), the camera frame
    with the nearest stamp is selected as the 'matched' frame.  This keeps the
    projected trajectory overlay geometrically consistent across frames.
    """

    _CAM_BUF_SIZE = 300  # ≈10 s at 29 fps

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # entries: (ros_stamp_sec: float, frame_rgb: np.ndarray)
        self._cam_buf: Deque[Tuple[float, np.ndarray]] = deque(
            maxlen=self._CAM_BUF_SIZE
        )
        self._trajectory: Optional[np.ndarray] = None
        self._traj_stamp: float = 0.0   # data-collection sim-time for current traj
        self._matched_cam: Optional[np.ndarray] = None
        self._reasoning: str = ""
        self._nav_text: str = ""

    def update_image(self, img_rgb: np.ndarray, ros_stamp_sec: float) -> None:
        with self._lock:
            self._cam_buf.append((ros_stamp_sec, img_rgb))

    def update_trajectory(self, traj: np.ndarray, ros_stamp_sec: float) -> None:
        with self._lock:
            self._trajectory = traj
            self._traj_stamp = ros_stamp_sec
            if self._cam_buf:
                # Find camera frame closest in sim-time to this trajectory stamp.
                # After the node fix, ros_stamp_sec is the data-collection time, so
                # this gives the camera frame the model actually saw.
                best = min(self._cam_buf, key=lambda x: abs(x[0] - ros_stamp_sec))
                self._matched_cam = best[1]

    def update_reasoning(self, text: str) -> None:
        with self._lock:
            self._reasoning = text

    def update_nav(self, text: str) -> None:
        with self._lock:
            self._nav_text = text

    def snapshot(self) -> Optional[Tuple[np.ndarray, np.ndarray, str, str]]:
        """Return (camera_rgb, trajectory_xyz, reasoning, nav_text) or None.

        trajectory_xyz has already had the stale leading waypoints removed:
        waypoints that correspond to sim-times before the latest camera frame
        (i.e. positions the vehicle has already passed) are clipped from the
        front so the overlay only shows the still-future portion of the path.
        """
        with self._lock:
            if self._trajectory is None or self._matched_cam is None:
                return None
            # Latest camera sim-time tells us how much the vehicle has moved
            # since the trajectory's data-collection stamp.
            latest_cam_t = self._cam_buf[-1][0] if self._cam_buf else self._traj_stamp
            elapsed_sim = max(0.0, latest_cam_t - self._traj_stamp)
            # Each waypoint covers dt=0.1 s; skip the ones already in the past.
            skip = min(int(elapsed_sim / 0.1), len(self._trajectory) - 1)
            future_traj = self._trajectory[skip:]
            return (self._matched_cam.copy(), future_traj.copy(),
                    self._reasoning, self._nav_text)


# ── ROS subscriber node ───────────────────────────────────────────────────────
class VizSubscriber(Node):
    def __init__(self, state: LiveState) -> None:
        super().__init__("alpamayo_viz_video")
        self._state = state
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        for topic in CAMERA_TOPICS:
            self.create_subscription(CompressedImage, topic, self._on_image, qos)
        self.create_subscription(Trajectory, TRAJ_TOPIC, self._on_traj, qos)
        self.create_subscription(String, REASONING_TOPIC, self._on_text, qos)
        self.create_subscription(String, NAV_TOPIC, self._on_nav, qos)
        self.get_logger().info("Alpamayo video recorder subscribed.")

    def _on_image(self, msg: CompressedImage) -> None:
        buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return
        ros_t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._state.update_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), ros_t)

    def _on_traj(self, msg: Trajectory) -> None:
        if not msg.points:
            return
        pts = np.array(
            [[p.pose.position.x, p.pose.position.y, p.pose.position.z]
             for p in msg.points],
            dtype=np.float32,
        )
        ros_t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._state.update_trajectory(pts, ros_t)

    def _on_text(self, msg: String) -> None:
        self._state.update_reasoning(msg.data)

    def _on_nav(self, msg: String) -> None:
        self._state.update_nav(msg.data)


# ── Trajectory overlay on camera image ────────────────────────────────────────
def _project_to_front_cam(
    traj: np.ndarray, img_hw: Tuple[int, int]
) -> List[Tuple[int, int]]:
    H, W = img_hw
    fx = W / (2.0 * np.tan(np.radians(HFOV_DEG / 2.0)))
    cx, cy = W / 2.0, H / 2.0
    pts = []
    for pt in traj:
        z_cam = pt[0] - CAM_FWD_OFFSET_M
        if z_cam <= 0.2:
            continue
        u = int(cx + fx * (-pt[1]) / z_cam)
        v = int(cy + fx * (CAM_HEIGHT_M - pt[2]) / z_cam)
        if 0 <= u < W and 0 <= v < H:
            pts.append((u, v))
    return pts


def _overlay_trajectory(img_rgb: np.ndarray, traj: np.ndarray) -> np.ndarray:
    """Return a BGR image with the trajectory drawn on it (green=near, red=far)."""
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    pts = _project_to_front_cam(traj, (out.shape[0], out.shape[1]))
    if not pts:
        return out
    n = len(pts)
    for i, (u, v) in enumerate(pts):
        t = i / max(n - 1, 1)
        r = int(255 * min(2.0 * t, 1.0))
        g = int(255 * min(2.0 * (1.0 - t), 1.0))
        cv2.circle(out, (u, v), max(3, 14 - i // 3), (0, g, r), -1, cv2.LINE_AA)
    for i in range(1, n):
        t = i / max(n - 1, 1)
        r = int(255 * min(2.0 * t, 1.0))
        g = int(255 * min(2.0 * (1.0 - t), 1.0))
        cv2.line(out, pts[i - 1], pts[i], (0, g, r), 2, cv2.LINE_AA)
    return out  # BGR


# ── Bird's-eye view panel (pure cv2) ─────────────────────────────────────────
def _render_bev(traj: Optional[np.ndarray], H: int, W: int) -> np.ndarray:
    panel = np.full((H, W, 3), 10, dtype=np.uint8)
    if traj is None:
        return panel

    T = len(traj)
    max_fwd = max(float(traj[:, 0].max()), 5.0)
    scale = (H * 0.75) / max_fwd  # pixels per metre
    ego_x, ego_y = W // 2, int(H * 0.88)

    def to_px(fwd: float, lat: float) -> Tuple[int, int]:
        return (ego_x + int(-lat * scale), ego_y - int(fwd * scale))

    # Distance grid lines (forward every 5 m, lateral every 5 m)
    for d in range(0, int(max_fwd) + 6, 5):
        gy = ego_y - int(d * scale)
        if 0 <= gy < H:
            cv2.line(panel, (0, gy), (W, gy), (30, 30, 30), 1)
            cv2.putText(panel, f"{d}m", (4, max(10, gy - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (70, 70, 70), 1, cv2.LINE_AA)
    for lat in range(-10, 11, 5):
        gx = ego_x + int(-lat * scale)
        if 0 <= gx < W:
            cv2.line(panel, (gx, 0), (gx, H), (30, 30, 30), 1)

    # Trajectory: coloured segments + dots using plasma LUT
    px_pts = [to_px(float(traj[i, 0]), float(traj[i, 1])) for i in range(T)]
    for i in range(T - 1):
        cv2.line(panel, px_pts[i], px_pts[i + 1],
                 _plasma_bgr(i / max(T - 1, 1)), 2, cv2.LINE_AA)
    for i, p in enumerate(px_pts):
        cv2.circle(panel, p, 3, _plasma_bgr(i / max(T - 1, 1)), -1, cv2.LINE_AA)

    # Ego triangle (white, pointing forward/up)
    tri = np.array([[ego_x, ego_y - 12], [ego_x - 7, ego_y + 6], [ego_x + 7, ego_y + 6]])
    cv2.fillPoly(panel, [tri], (255, 255, 255))

    cv2.putText(panel, "BEV  (+right)", (4, H - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (100, 100, 100), 1, cv2.LINE_AA)
    return panel


# ── Reasoning text panel (pure cv2) ───────────────────────────────────────────
def _render_text(reasoning: str, H: int, W: int) -> np.ndarray:
    panel = np.full((H, W, 3), 10, dtype=np.uint8)
    cv2.putText(panel, "Model reasoning / CoT", (6, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 160, 255), 1, cv2.LINE_AA)
    cv2.line(panel, (4, 19), (W - 4, 19), (50, 50, 80), 1)

    max_chars = max(20, W // 8)
    lines: List[str] = []
    for para in (reasoning or "(waiting for reasoning...)").split("\n"):
        lines.extend(textwrap.wrap(para or " ", width=max_chars) or [" "])

    y = 34
    for line in lines:
        if y + 14 > H:
            break
        cv2.putText(panel, line, (6, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 200, 255), 1, cv2.LINE_AA)
        y += 15
    return panel


# ── Navigation command banner (pure cv2) ────────────────────────────────────
def _nav_direction(nav_text: str) -> str:
    """Classify the maneuver for the arrow icon."""
    t = nav_text.lower()
    if "roundabout" in t:
        return "roundabout"
    if "u-turn" in t or "uturn" in t:
        return "uturn"
    # Match the maneuver verb, not a street name that happens to contain
    # "left"/"right": the instruction always starts with "Turn left/right".
    if t.startswith("turn left") or " left " in f" {t} ":
        return "left"
    if t.startswith("turn right") or " right " in f" {t} ":
        return "right"
    return "straight"


def _draw_nav_arrow(img: np.ndarray, cx: int, cy: int, r: int, direction: str,
                    color: Tuple[int, int, int]) -> None:
    """Draw a simple maneuver arrow centred at (cx, cy)."""
    if direction == "roundabout":
        cv2.circle(img, (cx, cy), r, color, 2, cv2.LINE_AA)
        cv2.arrowedLine(img, (cx, cy + r), (cx + r, cy - r), color, 2,
                        cv2.LINE_AA, tipLength=0.4)
        return
    if direction == "left":
        tail, tip = (cx + r, cy), (cx - r, cy)
    elif direction == "right":
        tail, tip = (cx - r, cy), (cx + r, cy)
    elif direction == "uturn":
        cv2.line(img, (cx - r // 2, cy + r), (cx - r // 2, cy - r // 2), color, 2, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy - r // 2), (r // 2, r // 2), 0, 180, 360, color, 2, cv2.LINE_AA)
        cv2.arrowedLine(img, (cx + r // 2, cy - r // 2), (cx + r // 2, cy + r),
                        color, 2, cv2.LINE_AA, tipLength=0.4)
        return
    else:  # straight
        tail, tip = (cx, cy + r), (cx, cy - r)
    cv2.arrowedLine(img, tail, tip, color, 3, cv2.LINE_AA, tipLength=0.4)


def _draw_nav_banner(frame: np.ndarray, nav_text: str, cam_w: int) -> None:
    """Overlay a navigation banner across the top of the camera panel."""
    if not nav_text:
        return
    # Green for turns, blue-grey for "Continue straight".
    is_straight = _nav_direction(nav_text) == "straight"
    bg = (40, 110, 40) if not is_straight else (70, 60, 45)

    pad = 8
    icon_box = 56
    x0, y0 = pad, 30
    text_x = x0 + icon_box + 10
    max_chars = max(12, (cam_w - text_x - pad) // 11)
    lines = textwrap.wrap(nav_text, width=max_chars)[:2] or [nav_text]
    banner_h = max(icon_box + 2 * pad, 18 * len(lines) + 2 * pad)
    x1 = cam_w - pad
    y1 = y0 + banner_h

    # Semi-transparent rounded-ish banner.
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), bg, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (230, 230, 230), 1, cv2.LINE_AA)

    # Arrow icon.
    icx, icy = x0 + pad + icon_box // 2, y0 + banner_h // 2
    _draw_nav_arrow(frame, icx, icy, icon_box // 2 - 4, _nav_direction(nav_text),
                    (245, 245, 245))

    # Command text (vertically centred).
    ty = y0 + (banner_h - 16 * (len(lines) - 1)) // 2 + 4
    for line in lines:
        cv2.putText(frame, line, (text_x, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        ty += 22


# ── Full frame assembly ────────────────────────────────────────────────────────
def render_frame(
    camera_rgb: Optional[np.ndarray],
    traj: Optional[np.ndarray],
    reasoning: str,
    nav_text: str,
    elapsed_sec: float,
    width: int,
    height: int,
) -> np.ndarray:
    """Assemble camera | BEV + text into a single BGR video frame."""
    cam_w = int(width * 0.60)
    side_w = width - cam_w
    bev_h = int(height * 0.56)
    txt_h = height - bev_h

    # ── Camera panel ────────────────────────────────────────────────────────
    if camera_rgb is not None:
        cam_bgr = (_overlay_trajectory(camera_rgb, traj)
                   if traj is not None
                   else cv2.cvtColor(camera_rgb, cv2.COLOR_RGB2BGR))
        cam_panel = cv2.resize(cam_bgr, (cam_w, height))
    else:
        cam_panel = np.zeros((height, cam_w, 3), dtype=np.uint8)
        cv2.putText(cam_panel, "waiting for camera...", (20, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (140, 140, 140), 1, cv2.LINE_AA)

    # ── Right side: BEV on top, text below ──────────────────────────────────
    bev_panel = _render_bev(traj, bev_h, side_w)
    txt_panel = _render_text(reasoning, txt_h, side_w)
    right = np.vstack([bev_panel, txt_panel])

    frame = np.hstack([cam_panel, right])

    # ── Dividers ─────────────────────────────────────────────────────────────
    cv2.line(frame, (cam_w, 0), (cam_w, height), (55, 55, 55), 1)
    cv2.line(frame, (cam_w, bev_h), (width, bev_h), (55, 55, 55), 1)

    # ── Timestamp overlay ────────────────────────────────────────────────────
    label = f"t = {elapsed_sec:5.1f}s  |  green=near  red=far"
    cv2.putText(frame, label, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, label, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

    # ── Navigation command banner over the camera panel ──────────────────────
    _draw_nav_banner(frame, nav_text, cam_w)

    return frame


# ── Entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--duration", type=float, default=30.0,
                        help="Recording duration in seconds after first data (default: 30)")
    parser.add_argument("--fps", type=int, default=10,
                        help="Output video FPS (default: 10)")
    parser.add_argument("--out", default="trajectory_viz.mp4",
                        help="Output MP4 path (default: trajectory_viz.mp4)")
    parser.add_argument("--width", type=int, default=1440,
                        help="Frame width in pixels (default: 1440)")
    parser.add_argument("--height", type=int, default=540,
                        help="Frame height in pixels (default: 540)")
    args = parser.parse_args()

    rclpy.init()
    state = LiveState()
    node = VizSubscriber(state)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    out_path = Path(args.out)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (args.width, args.height))
    if not writer.isOpened():
        sys.exit(f"ERROR: could not open VideoWriter for {out_path}")

    print("Waiting for first camera + trajectory data ...")
    while state.snapshot() is None:
        time.sleep(0.05)

    print(f"Recording {args.duration:.0f}s at {args.fps} fps → {out_path}")
    frame_interval = 1.0 / args.fps
    start_time = time.time()
    next_frame_t = start_time
    frame_idx = 0

    try:
        while True:
            now = time.time()
            elapsed = now - start_time
            if elapsed >= args.duration:
                break

            sleep_for = next_frame_t - now
            if sleep_for > 0:
                time.sleep(sleep_for)
            next_frame_t += frame_interval

            snap = state.snapshot()
            if snap is None:
                cam_rgb, traj, reasoning, nav_text = None, None, "(waiting...)", ""
            else:
                cam_rgb, traj, reasoning, nav_text = snap

            frame = render_frame(cam_rgb, traj, reasoning, nav_text, elapsed,
                                  args.width, args.height)
            writer.write(frame)
            frame_idx += 1

            if frame_idx % args.fps == 0:
                print(f"  {elapsed:5.1f}s / {args.duration:.0f}s  ({frame_idx} frames)")

    except KeyboardInterrupt:
        print("\nInterrupted — saving ...")
    finally:
        writer.release()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()

    print(f"\nSaved {frame_idx} frames ({frame_idx / args.fps:.1f}s) → {out_path.resolve()}")


if __name__ == "__main__":
    main()
