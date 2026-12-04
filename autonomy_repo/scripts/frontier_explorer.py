#!/usr/bin/env python3
"""Frontier exploration node.

Sends the closest usable frontier to the navigator on /cmd_nav. When no
frontier is available, it tries an unvisited spot in known open space.
Pauses for stop signs and ends exploration when Rudolph is detected.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.ndimage import minimum_filter
from scipy.signal import convolve2d

from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool
from asl_tb3_msgs.msg import TurtleBotState
from asl_tb3_lib.grids import StochOccupancyGrid2D


class FrontierExplorer(Node):
    def __init__(self) -> None:
        super().__init__("frontier_explorer")

        self.rudolph_found = False
        self.detector_sub = self.create_subscription(
            Bool, "/detector_bool", self.detector_callback, 10
        )
        self.rudolph_sub = self.create_subscription(
            Bool, "/rudolph_detected", self.rudolph_callback, 10
        )
        self.sign_clear_since = None
        self.sign_seen = False
        self.pause_pub = self.create_publisher(Bool, "/exploration_pause", 10)
        self.stop_timer = self.create_timer(5.0, self.resume_exploration)
        self.stop_timer.cancel()

        # parameters
        self.declare_parameter("window_size", 9)       # frontier window side length [cells]
        self.declare_parameter("min_goal_dist", 0.25)    # ignore frontiers closer than this [m]
        self.declare_parameter("fail_radius", 0.2)      # skip frontiers near goals that failed [m]

        self.occupancy = None
        self.state = None
        self.pending_goal = None
        self.visited_open_goals = []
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
            window_size=9,
            probs=msg.data,
        )

    def state_callback(self, msg: TurtleBotState) -> None:
        self.state = msg

    def nav_success_callback(self, msg: Bool) -> None:
        if self.pending_goal is None:
            return
        goal, is_fallback = self.pending_goal
        if not msg.data:
            self.get_logger().warn("Navigation failed, trying a different goal")
            now = self.get_clock().now().nanoseconds / 1e9
            self.failed_goals.append((goal, now))
        elif is_fallback:
            self.visited_open_goals.append(goal)
        self.pending_goal = None

    def timer_callback(self) -> None:
        if not self.rudolph_found and self.stop_timer.is_canceled() and self.pending_goal is None:
            self.send_next_goal()

    def resume_exploration(self) -> None:
        self.stop_timer.cancel()
        if not self.rudolph_found:
            self.pause_pub.publish(Bool(data=False))
            self.get_logger().info("Resuming exploration")

    def rudolph_callback(self, msg: Bool) -> None:
        if msg.data and not self.rudolph_found:
            self.rudolph_found = True
            self.stop_timer.cancel()
            self.pause_pub.publish(Bool(data=True))
            self.get_logger().info("Found Rudolph! Mission complete.")

    def detector_callback(self, msg: Bool) -> None:
        if self.rudolph_found:
            return
        now = self.get_clock().now().nanoseconds / 1e9

        if not msg.data:
            if self.sign_clear_since is None:
                self.sign_clear_since = now
            elif self.stop_timer.is_canceled() and now - self.sign_clear_since >= 2.0:
                self.sign_seen = False
            return

        self.sign_clear_since = None
        if self.sign_seen or not self.stop_timer.is_canceled():
            return

        self.sign_seen = True
        self.pause_pub.publish(Bool(data=True))
        self.stop_timer.reset()
        self.get_logger().info("Stop sign detected; pausing for 5 seconds")

    # ---------------- exploration ----------------
    def explore(self) -> np.ndarray:
        """Find frontier cells using the HW4 Problem 2 heuristics."""
        window_size = self.get_parameter("window_size").value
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

        return (free > 0) & (n_unknown >= 0.2 * n) & (n_occupied == 0) & (n_free >= 0.3 * n)

    def goal_candidates(self, cells: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = np.where(cells)
        points = self.occupancy.grid2state(np.stack([cols, rows], axis=1)) + self.occupancy.resolution / 2
        distances = np.linalg.norm(points - current, axis=1)
        keep = distances >= self.get_parameter("min_goal_dist").value
        fail_radius = self.get_parameter("fail_radius").value
        for failed_goal, _ in self.failed_goals:
            keep &= np.linalg.norm(points - failed_goal, axis=1) >= fail_radius
        return points[keep], distances[keep]

    def open_space_goal(self, current: np.ndarray) -> np.ndarray | None:
        # Require the entire clearance window to be known free, including at map edges.
        clear = minimum_filter(self.occupancy.probs == 0, size=self.occupancy.window_size, mode="constant")
        points, distances = self.goal_candidates(clear, current)
        spacing = 0.75  # Move far enough to give LiDAR a different viewpoint [m].
        keep = np.ones(len(points), dtype=bool)
        for visited_goal in self.visited_open_goals:
            keep &= np.linalg.norm(points - visited_goal, axis=1) >= spacing
        points, distances = points[keep], distances[keep]
        if len(points):
            return points[np.argmin(np.abs(distances - spacing))]
        return None

    def send_next_goal(self) -> None:
        if self.occupancy is None or self.state is None or not self.cmd_nav_pub.get_subscription_count():
            return

        current = np.array([self.state.x, self.state.y])

        now = self.get_clock().now().nanoseconds / 1e9
        self.failed_goals = [
            (goal, failed_at)
            for goal, failed_at in self.failed_goals
            if now - failed_at < self.failed_goal_timeout
        ]

        frontier, distances = self.goal_candidates(self.explore(), current)
        is_fallback = len(frontier) == 0
        goal_xy = self.open_space_goal(current) if is_fallback else frontier[np.argmin(distances)]
        if goal_xy is None:
            self.get_logger().info("No usable frontier or unvisited open space; retrying", throttle_duration_sec=5.0)
            return

        self.pending_goal = (goal_xy, is_fallback)
        goal = TurtleBotState(x=float(goal_xy[0]), y=float(goal_xy[1]), theta=float(self.state.theta))
        self.cmd_nav_pub.publish(goal)
        kind = "open-space fallback" if is_fallback else "frontier"
        self.get_logger().info(f"New {kind} goal: ({goal.x:.2f}, {goal.y:.2f})")


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
