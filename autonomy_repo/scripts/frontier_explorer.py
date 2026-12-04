#!/usr/bin/env python3
"""Frontier exploration node.

Listens to /map, /state and /nav_success, picks the closest valid frontier
state using the same heuristics as HW4 Problem 2, and sends it to the
navigator on /cmd_nav. Repeats until no frontier states are left.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.signal import convolve2d

from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool
from asl_tb3_msgs.msg import TurtleBotState
from asl_tb3_lib.grids import StochOccupancyGrid2D


class FrontierExplorer(Node):
    def __init__(self) -> None:
        super().__init__("frontier_explorer")

        self.rudolph_found = False
        self.paused = False
        self.stop_until = None
        self.detector_sub = self.create_subscription(
            Bool, "/detector_bool", self.detector_callback, 10
        )
        self.rudolph_sub = self.create_subscription(
            Bool, "/rudolph_detected", self.rudolph_callback, 10
        )
        self.pedestrian_sub = self.create_subscription(
            Bool, "/pedestrian_detected", self.pedestrian_callback, 10
        )
        self.pedestrian_seen_at = -1e9          # last time a person was in view [s]
        self.pedestrian_clear_duration = 2.0    # person must be gone this long before moving [s]
        self.sign_clear_since = None
        self.sign_clear_duration = 2.0

        self.sign_seen = False
        self.pause_pub = self.create_publisher(Bool, "/exploration_pause", 10)
        self.pause_ack_sub = self.create_subscription(
            Bool, "/exploration_pause_ack", self.pause_ack_callback, 10
        )
        
        # parameters
        self.declare_parameter("window_size", 5)       # frontier window side length [cells]
        self.declare_parameter("min_goal_dist", 0.2)    # allow nearby frontiers on the initial map [m]
        self.declare_parameter("fail_radius", 0.2)      # skip frontiers near goals that failed [m]

        self.occupancy = None
        self.state = None
        self.goal_active = False
        self.last_goal = None
        self.failed_goals = []
        self.failed_goal_timeout = 8.0

        self.map_sub = self.create_subscription(OccupancyGrid, "/map", self.map_callback, 10)
        self.state_sub = self.create_subscription(TurtleBotState, "/state", self.state_callback, 10)
        self.nav_success_sub = self.create_subscription(Bool, "/nav_success", self.nav_success_callback, 10)
        self.cmd_nav_pub = self.create_publisher(TurtleBotState, "/cmd_nav", 10)

        # sends the first goal once map and state have arrived
        self.timer = self.create_timer(1.0, self.timer_callback)

    # ---------------- callbacks ----------------
    def map_callback(self, msg: OccupancyGrid) -> None:
        self.occupancy = StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
            window_size=5,
            probs=msg.data,
        )

    def state_callback(self, msg: TurtleBotState) -> None:
        self.state = msg

    def nav_success_callback(self, msg: Bool) -> None:
        if not self.goal_active:
            return
        if not msg.data:
            self.get_logger().warn(
                f"Navigation failed for ({self.last_goal[0]:.2f}, {self.last_goal[1]:.2f}); "
                "trying a different frontier"
            )
            now = self.get_clock().now().nanoseconds / 1e9
            self.failed_goals.append((self.last_goal, now))
        self.goal_active = False
        self.last_goal = None

    def timer_callback(self) -> None:
        now = self.get_clock().now().nanoseconds / 1e9

        if self.paused:
            if self.stop_until is None:
                self.pause_pub.publish(Bool(data=True))
                return
            if self.rudolph_found:
                self.get_logger().info("Found Rudolph! Mission complete.", throttle_duration_sec=3.0)
                return
            # Stay stopped at least 5 s, and until no pedestrian has been seen for 2 s.
            if now < self.stop_until or now - self.pedestrian_seen_at < self.pedestrian_clear_duration:
                return

            self.paused = False
            self.stop_until = None
            self.pause_pub.publish(Bool(data=False))
            self.get_logger().info("Resuming exploration")
            return

        if not self.goal_active:
            self.send_next_goal()

    def pause_ack_callback(self, msg: Bool) -> None:
        if msg.data and self.paused and self.stop_until is None:
            self.stop_until = self.get_clock().now().nanoseconds / 1e9 + 5.0

    def rudolph_callback(self, msg: Bool) -> None:
        if msg.data and not self.rudolph_found:
            self.rudolph_found = True
            self.paused = True
            self.pause_pub.publish(Bool(data=True))
            self.get_logger().info("Found Rudolph! Mission complete.")

    def pedestrian_callback(self, msg: Bool) -> None:
        if not msg.data or self.rudolph_found:
            return
        self.pedestrian_seen_at = self.get_clock().now().nanoseconds / 1e9
        if not self.paused:
            self.paused = True
            self.pause_pub.publish(Bool(data=True))
            self.get_logger().info("Pedestrian detected; waiting until they leave")

    def detector_callback(self, msg: Bool) -> None:
        if self.paused:
            return
        now = self.get_clock().now().nanoseconds / 1e9

        if not msg.data:
            if self.sign_clear_since is None:
                self.sign_clear_since = now
            elif now - self.sign_clear_since >= self.sign_clear_duration:
                self.sign_seen = False
            return

        self.sign_clear_since = None

        if self.sign_seen:
            return

        self.sign_seen = True
        self.paused = True
        self.pause_pub.publish(Bool(data=True))
        self.get_logger().info("Stop sign detected; requesting 5-second pause")

    # ---------------- exploration ----------------
    def explore(self, window_size: int) -> np.ndarray:
        """Frontier states using the HW4 Problem 2 heuristics."""
        kernel = np.ones((window_size, window_size))
        n = float(window_size ** 2)

        # ROS map data: -1 unknown, 0-100 occupancy probability in percent
        probs = self.occupancy.probs
        unknown = (probs == -1).astype(float)
        occupied = (probs >= 50).astype(float)
        free = ((probs >= 0) & (probs < 50)).astype(float)

        n_unknown = convolve2d(unknown, kernel, mode="same", boundary="fill", fillvalue=0)
        n_occupied = convolve2d(occupied, kernel, mode="same", boundary="fill", fillvalue=0)
        n_free = convolve2d(free, kernel, mode="same", boundary="fill", fillvalue=0)

        valid = (free > 0) & (n_unknown / n >= 0.2) & (n_occupied == 0) & (n_free / n >= 0.3)
        rows, cols = np.where(valid)
        return self.occupancy.grid2state(np.stack([cols, rows], axis=1))

    def send_next_goal(self) -> None:
        if self.occupancy is None or self.state is None:
            return
        if not self.cmd_nav_pub.get_subscription_count():
            return

        current = np.array([self.state.x, self.state.y])

        now = self.get_clock().now().nanoseconds / 1e9
        self.failed_goals = [
            (goal, failed_at)
            for goal, failed_at in self.failed_goals
            if now - failed_at < self.failed_goal_timeout
        ]

        window = self.get_parameter("window_size").value
        min_distance = self.get_parameter("min_goal_dist").value
        fail_radius = self.get_parameter("fail_radius").value
        # A narrow passage can fit the navigator's clearance window even when
        # its walls rule out every candidate under the wider HW4 window.
        windows = [window]
        if window > self.occupancy.window_size:
            windows.append(self.occupancy.window_size)

        for window_size in windows:
            frontier = self.explore(window_size)
            distances = np.linalg.norm(frontier - current, axis=1)
            keep = distances >= min_distance
            for failed_goal, _ in self.failed_goals:
                keep &= np.linalg.norm(frontier - failed_goal, axis=1) >= fail_radius

            for index in np.argsort(distances):
                goal_xy = frontier[index]
                if not keep[index] or not self.occupancy.is_free(goal_xy):
                    continue
                goal = TurtleBotState(x=float(goal_xy[0]), y=float(goal_xy[1]), theta=float(self.state.theta))
                self.last_goal = goal_xy
                self.goal_active = True
                self.cmd_nav_pub.publish(goal)
                self.get_logger().info(
                    f"New frontier goal: ({goal.x:.2f}, {goal.y:.2f}), window {window_size}"
                )
                return

        self.get_logger().info(
            "No usable frontiers on the current map; retrying", throttle_duration_sec=5.0
        )


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
