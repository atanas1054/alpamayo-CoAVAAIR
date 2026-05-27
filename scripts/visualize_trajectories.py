#!/usr/bin/env python3
"""
visualize_trajectories.py — Alpamayo trajectory + explanation viewer.

Subscribes to the running Alpamayo node's output topics and saves a PNG
with camera frames (predicted path overlaid on the front camera),
bird's-eye-view trajectory plots, and the model's reasoning text.

Prerequisites — source the workspace first:
    source /home/atpo01/alpamayo-autoware/scripts/setup_alpamayo_ros_env.bash

Then run while both runbook terminals are active:
    python3 scripts/visualize_trajectories.py
    python3 scripts/visualize_trajectories.py --snapshots 4 --out viz.png

Options:
    --snapshots N    Number of panels to collect (default: 4)
    --spacing  S     Min seconds between snapshots (default: 3.0)
    --timeout  T     Max seconds to wait for data (default: 120)
    --out      PATH  Output PNG path (default: trajectory_viz.png)
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("ERROR: cv2 not found. Run inside the sourced workspace.")

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from autoware_planning_msgs.msg import Trajectory
from std_msgs.msg import String


# ── Topic / camera config (matches alpamayo_bag.launch.py) ───────────────────
CAMERA_TOPICS = [
    "/sensing/camera/camera0/image_rect_color/compressed",  # front camera (a0, yaw=0°)
]
CAMERA_INDICES = [1]
CAMERA_NAMES = {1: "Front"}
FRONT_CAM_IDX = 1

TRAJ_TOPIC = "/alpamayo/predicted_trajectory"
REASONING_TOPIC = "/alpamayo/reasoning"

# ── Approximate front-camera pinhole (no calibration file needed) ─────────────
# Tweak HFOV_DEG if the projected dots look systematically too wide/narrow.
HFOV_DEG = 60.0
CAM_HEIGHT_M = 1.5    # camera height above ground (base_link z=0 plane)
CAM_FWD_OFFSET_M = 2.0  # camera forward offset from base_link origin


# ── Data ─────────────────────────────────────────────────────────────────────
class Snapshot:
    __slots__ = ("images", "trajectory", "reasoning", "ts")

    def __init__(
        self,
        images: Dict[int, np.ndarray],
        trajectory: np.ndarray,
        reasoning: str,
        ts: float,
    ) -> None:
        self.images = images          # cam_idx -> H×W×3 uint8 RGB
        self.trajectory = trajectory  # [T, 3] float32, base_link frame (x=fwd, y=left, z=up)
        self.reasoning = reasoning
        self.ts = ts


# ── ROS subscriber node ───────────────────────────────────────────────────────
class VizCollector(Node):
    def __init__(self, n_snapshots: int, spacing_sec: float) -> None:
        super().__init__("alpamayo_viz_collector")
        self._n = n_snapshots
        self._spacing = spacing_sec
        self._lock = threading.Lock()
        self._images: Dict[int, np.ndarray] = {}
        self._reasoning = ""
        self._snapshots: List[Snapshot] = []
        self._last_ts = 0.0
        self._done = threading.Event()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        for topic, idx in zip(CAMERA_TOPICS, CAMERA_INDICES):
            self.create_subscription(
                CompressedImage,
                topic,
                lambda msg, i=idx: self._on_image(i, msg),
                qos,
            )
        self.create_subscription(Trajectory, TRAJ_TOPIC, self._on_traj, qos)
        self.create_subscription(String, REASONING_TOPIC, self._on_text, qos)
        self.get_logger().info(
            f"Collecting {n_snapshots} snapshots (>= {spacing_sec:.1f}s apart) ..."
        )

    def _on_image(self, idx: int, msg: CompressedImage) -> None:
        buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return
        with self._lock:
            self._images[idx] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _on_text(self, msg: String) -> None:
        with self._lock:
            self._reasoning = msg.data

    def _on_traj(self, msg: Trajectory) -> None:
        if not msg.points or self._done.is_set():
            return
        pts = np.array(
            [[p.pose.position.x, p.pose.position.y, p.pose.position.z]
             for p in msg.points],
            dtype=np.float32,
        )
        now = time.time()
        with self._lock:
            if now - self._last_ts < self._spacing:
                return
            if len(self._images) < len(CAMERA_TOPICS):
                return
            snap = Snapshot(
                images=dict(self._images),
                trajectory=pts,
                reasoning=self._reasoning,
                ts=now,
            )
            self._snapshots.append(snap)
            self._last_ts = now
            n = len(self._snapshots)

        self.get_logger().info(f"  snapshot {n}/{self._n}")
        if n >= self._n:
            self._done.set()

    def collect(self, timeout: float) -> List[Snapshot]:
        self._done.wait(timeout=timeout)
        with self._lock:
            return list(self._snapshots)


# ── Projection helpers ────────────────────────────────────────────────────────
def _project_to_front_cam(
    traj: np.ndarray, img_hw: Tuple[int, int]
) -> List[Tuple[int, int]]:
    """Rough pinhole projection of base_link trajectory onto the front camera."""
    H, W = img_hw
    fx = W / (2.0 * np.tan(np.radians(HFOV_DEG / 2.0)))
    cx, cy = W / 2.0, H / 2.0
    pts: List[Tuple[int, int]] = []
    for pt in traj:
        z_cam = pt[0] - CAM_FWD_OFFSET_M   # depth — forward from camera
        if z_cam <= 0.2:
            continue
        x_cam = -pt[1]                      # right (+x = right in image)
        y_cam = CAM_HEIGHT_M - pt[2]        # down  (+y = down  in image)
        u = int(cx + fx * x_cam / z_cam)
        v = int(cy + fx * y_cam / z_cam)
        if 0 <= u < W and 0 <= v < H:
            pts.append((u, v))
    return pts


def _overlay_trajectory(img: np.ndarray, traj: np.ndarray) -> np.ndarray:
    """Return a copy of img with the trajectory drawn (green=near, red=far)."""
    out = img.copy()
    pts = _project_to_front_cam(traj, (out.shape[0], out.shape[1]))
    if not pts:
        return out
    n = len(pts)
    for i, (u, v) in enumerate(pts):
        t = i / max(n - 1, 1)
        # green (t=0, near) → yellow → red (t=1, far)
        r = int(255 * min(2.0 * t, 1.0))
        g = int(255 * min(2.0 * (1.0 - t), 1.0))
        radius = max(3, 14 - i // 3)
        # Writing to channel 0 and 1 of the RGB array: R=r, G=g — correct.
        cv2.circle(out, (u, v), radius, (r, g, 0), -1)
    for i in range(1, n):
        t = i / max(n - 1, 1)
        r = int(255 * min(2.0 * t, 1.0))
        g = int(255 * min(2.0 * (1.0 - t), 1.0))
        cv2.line(out, pts[i - 1], pts[i], (r, g, 0), 2)
    return out


def _camera_strip(snap: Snapshot, target_h: int = 220) -> np.ndarray:
    """Camera image(s) with trajectory overlaid on the front camera."""
    frames: List[np.ndarray] = []
    for cam_idx in CAMERA_INDICES:
        img = snap.images.get(cam_idx, np.zeros((target_h, 320, 3), dtype=np.uint8))
        if cam_idx == FRONT_CAM_IDX:
            img = _overlay_trajectory(img, snap.trajectory)
        # Resize to uniform height
        h, w = img.shape[:2]
        new_w = max(1, int(w * target_h / h))
        resized = cv2.resize(img, (new_w, target_h))
        # Camera label — white on semi-transparent black bar
        label = CAMERA_NAMES[cam_idx]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(resized, (4, 2), (tw + 8, th + 8), (0, 0, 0), -1)
        cv2.putText(resized, label, (6, th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(resized)
    return np.concatenate(frames, axis=1)


# ── Rendering ─────────────────────────────────────────────────────────────────
_BG = "#111118"
_PANEL_BG = "#0a0a14"


def render(snapshots: List[Snapshot], out_path: Path) -> None:
    n = len(snapshots)
    if n == 0:
        print("No snapshots collected — nothing to render.")
        return

    col_w = 7.0
    row_h = [3.2, 3.5, 2.2]
    fig = plt.figure(
        figsize=(col_w * n, sum(row_h)),
        facecolor=_BG,
    )
    gs = fig.add_gridspec(3, n, hspace=0.38, wspace=0.10, height_ratios=row_h)

    for col, snap in enumerate(snapshots):

        # ── Row 0: camera strip ──────────────────────────────────────────────
        strip = _camera_strip(snap)
        ax_cam = fig.add_subplot(gs[0, col])
        ax_cam.imshow(strip)
        ax_cam.set_title(
            f"Snapshot {col + 1}   |   Front cam: green=near → red=far",
            color="white", fontsize=7.5, pad=3,
        )
        ax_cam.axis("off")

        # ── Row 1: bird's-eye-view trajectory ───────────────────────────────
        ax_bev = fig.add_subplot(gs[1, col])
        ax_bev.set_facecolor(_PANEL_BG)
        traj = snap.trajectory  # [T, 3]
        T = len(traj)
        cmap = plt.cm.plasma
        # Draw coloured segments.
        # Negate y so the BEV matches the camera image: right is right.
        # (base_link y is LEFT-positive; un-negated it would mirror the image.)
        for i in range(T - 1):
            c = cmap(i / max(T - 1, 1))
            ax_bev.plot(
                -traj[i : i + 2, 1],  # lateral: negate → +right
                traj[i : i + 2, 0],   # forward x
                color=c, linewidth=2.0,
            )
        ax_bev.scatter(
            -traj[:, 1], traj[:, 0],
            c=np.linspace(0, 1, T), cmap="plasma", s=18, zorder=5,
        )
        ax_bev.plot(0, 0, "^w", markersize=11, label="ego", zorder=6)
        ax_bev.set_xlabel("lateral (m)  [+right]", color="#aaa", fontsize=7)
        ax_bev.set_ylabel("forward x (m)", color="#aaa", fontsize=7)
        ax_bev.tick_params(colors="#888", labelsize=6)
        for sp in ax_bev.spines.values():
            sp.set_color("#444")
        ax_bev.grid(True, color="#222", linewidth=0.5)
        ax_bev.set_aspect("equal", adjustable="datalim")
        ax_bev.set_title("Bird's-eye view  (plasma = time)", color="white", fontsize=7.5)
        ax_bev.legend(loc="upper right", fontsize=6, labelcolor="white",
                      facecolor="#1a1a2e", edgecolor="#555")

        # ── Row 2: reasoning text ────────────────────────────────────────────
        ax_txt = fig.add_subplot(gs[2, col])
        ax_txt.set_facecolor(_PANEL_BG)
        ax_txt.axis("off")
        text = snap.reasoning or "(no reasoning received — is Alpamayo publishing to /alpamayo/reasoning?)"
        # Wrap to ~65 chars per line; narrower columns get narrower wrap
        wrap_w = max(30, 65 // max(n // 2, 1))
        wrapped = "\n".join(textwrap.wrap(text, width=wrap_w))
        ax_txt.text(
            0.02, 0.97, wrapped,
            transform=ax_txt.transAxes,
            fontsize=5.8, color="#c8c8ff",
            verticalalignment="top",
            family="monospace",
        )
        ax_txt.set_title("Model reasoning / chain-of-thought", color="white", fontsize=7.5)

    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    print(f"Saved: {out_path.resolve()}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshots", type=int, default=4,
                        help="Number of timestep panels to collect (default: 4)")
    parser.add_argument("--spacing", type=float, default=3.0,
                        help="Min seconds between snapshots (default: 3.0)")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="Max seconds to wait (default: 120)")
    parser.add_argument("--out", default="trajectory_viz.png",
                        help="Output PNG path (default: trajectory_viz.png)")
    args = parser.parse_args()

    rclpy.init()
    node = VizCollector(n_snapshots=args.snapshots, spacing_sec=args.spacing)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    print(f"Waiting up to {args.timeout:.0f}s for {args.snapshots} snapshots ...")
    snaps = node.collect(timeout=args.timeout)

    executor.shutdown()
    node.destroy_node()
    rclpy.shutdown()

    if not snaps:
        print(
            "\nNo snapshots collected.\n"
            "  - Is Terminal 1 (alpamayo_bag.launch.py) running and model loaded?\n"
            "  - Is Terminal 2 (ros2 bag play) running?\n"
            "  - Try --timeout 180 if the model is still warming up.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"\nRendering {len(snaps)} snapshot(s) ...")
    render(snaps, Path(args.out))


if __name__ == "__main__":
    main()
