#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Publish nav_msgs/Odometry for Alpamayo from standard GNSS bag topics."""

from __future__ import annotations

import math
from typing import Optional

import rclpy
from geometry_msgs.msg import TwistWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, NavSatFix


class GnssOdometryBridge(Node):
    """Converts NavSatFix plus optional heading/velocity topics to Odometry.

    The bridge exists for replay bags that do not contain Autoware's
    /localization/kinematic_state topic. Coordinates are a local tangent-plane
    approximation initialized from the first valid fix, which is sufficient for
    Alpamayo's relative ego-history input.
    """

    def __init__(self) -> None:
        super().__init__("gnss_odometry_bridge")

        self.declare_parameter("fix_topic", "/sensing/gnss/nav_sat_fix")
        self.declare_parameter("heading_topic", "/sensing/gnss/navheading")
        self.declare_parameter("velocity_topic", "/sensing/gnss/fix_velocity")
        self.declare_parameter("odometry_topic", "/localization/kinematic_state")
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("child_frame_id", "base_link")

        self._origin_lat_rad: Optional[float] = None
        self._origin_lon_rad: Optional[float] = None
        self._origin_alt: Optional[float] = None
        self._latest_fix: Optional[NavSatFix] = None
        self._latest_heading: Optional[Imu] = None
        self._latest_velocity: Optional[TwistWithCovarianceStamped] = None
        self._last_xy: Optional[tuple[float, float]] = None
        # Last reliable yaw derived from fix_velocity (ENU, x=East, y=North).
        # Retained when speed is too low to trust direction.
        self._last_vel_yaw_rad: Optional[float] = None
        self._min_speed_for_heading_m_s: float = 0.5

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
        )

        self.create_subscription(
            NavSatFix,
            str(self.get_parameter("fix_topic").value),
            self._fix_callback,
            qos,
        )
        self.create_subscription(
            Imu,
            str(self.get_parameter("heading_topic").value),
            self._heading_callback,
            qos,
        )
        self.create_subscription(
            TwistWithCovarianceStamped,
            str(self.get_parameter("velocity_topic").value),
            self._velocity_callback,
            qos,
        )

        odom_topic = str(self.get_parameter("odometry_topic").value)
        self._odom_pub = self.create_publisher(Odometry, odom_topic, 50)

        rate_hz = float(self.get_parameter("publish_rate_hz").value)
        self.create_timer(1.0 / rate_hz, self._timer_callback)
        self.get_logger().info(f"Publishing synthesized odometry on {odom_topic}")

    def _fix_callback(self, msg: NavSatFix) -> None:
        if not math.isfinite(msg.latitude) or not math.isfinite(msg.longitude):
            return
        if self._origin_lat_rad is None:
            self._origin_lat_rad = math.radians(msg.latitude)
            self._origin_lon_rad = math.radians(msg.longitude)
            self._origin_alt = msg.altitude if math.isfinite(msg.altitude) else 0.0
            self.get_logger().info("Initialized local GNSS origin from first fix.")
        self._latest_fix = msg

    def _heading_callback(self, msg: Imu) -> None:
        self._latest_heading = msg

    def _velocity_callback(self, msg: TwistWithCovarianceStamped) -> None:
        self._latest_velocity = msg
        # fix_velocity is in ENU frame (x=East, y=North). Update cached yaw when
        # speed is high enough that the direction vector is trustworthy.
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        speed = math.hypot(vx, vy)
        if speed >= self._min_speed_for_heading_m_s:
            self._last_vel_yaw_rad = math.atan2(vy, vx)

    def _to_local_xy(self, fix: NavSatFix) -> tuple[float, float, float]:
        assert self._origin_lat_rad is not None
        assert self._origin_lon_rad is not None
        assert self._origin_alt is not None

        earth_radius_m = 6378137.0
        lat_rad = math.radians(fix.latitude)
        lon_rad = math.radians(fix.longitude)
        x = (lon_rad - self._origin_lon_rad) * math.cos(self._origin_lat_rad) * earth_radius_m
        y = (lat_rad - self._origin_lat_rad) * earth_radius_m
        z = (fix.altitude - self._origin_alt) if math.isfinite(fix.altitude) else 0.0
        return x, y, z

    def _timer_callback(self) -> None:
        if self._latest_fix is None or self._origin_lat_rad is None:
            return

        x, y, z = self._to_local_xy(self._latest_fix)

        odom = Odometry()
        odom.header.stamp = self._latest_fix.header.stamp
        odom.header.frame_id = str(self.get_parameter("frame_id").value)
        odom.child_frame_id = str(self.get_parameter("child_frame_id").value)
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = z

        # Use velocity-derived ENU yaw as the primary heading source.
        # fix_velocity (x=East, y=North) gives atan2(vy, vx) = ENU yaw directly,
        # matching the ENU positions from _to_local_xy. navheading.orientation is
        # NOT used: the ublox driver outputs a NED-convention compass bearing
        # with an additional antenna-mounting offset (~120° total error vs ENU).
        if self._last_vel_yaw_rad is not None:
            yaw = self._last_vel_yaw_rad
            odom.pose.pose.orientation.z = math.sin(yaw * 0.5)
            odom.pose.pose.orientation.w = math.cos(yaw * 0.5)
        elif self._last_xy is not None:
            dx = x - self._last_xy[0]
            dy = y - self._last_xy[1]
            yaw = math.atan2(dy, dx) if abs(dx) + abs(dy) > 1e-3 else 0.0
            odom.pose.pose.orientation.z = math.sin(yaw * 0.5)
            odom.pose.pose.orientation.w = math.cos(yaw * 0.5)
        else:
            odom.pose.pose.orientation.w = 1.0

        if self._latest_velocity is not None:
            odom.twist.twist = self._latest_velocity.twist.twist

        self._odom_pub.publish(odom)
        self._last_xy = (x, y)


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node = GnssOdometryBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
