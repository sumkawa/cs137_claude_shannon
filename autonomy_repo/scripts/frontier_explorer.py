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
from visualization_msgs.msg import Marker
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
        self.sign_clear_since = None
        self.sign_clear_duration = 2.0

        self.sign_seen = False
        self.pause_pub = self.create_publisher(Bool, "/exploration_pause", 10)
        self.pause_ack_sub = self.create_subscription(
            Bool, "/exploration_pause_ack", self.pause_ack_callback, 10
        )
        
        # parameters
        self.declare_parameter("window_size", 13)       # frontier window side length [cells]
        self.declare_parameter("min_goal_dist", 0.2)    # allow nearby frontiers on the initial map [m]
        self.declare_parameter("fail_radius", 0.5)      # skip frontiers near goals that failed [m]

        self.occupancy = None
        self.state = None
        self.goal_active = False
        self.done = False
        self.failed_goals = []
        self.failed_goal_timeout = 30.0

        self.map_sub = self.create_subscription(OccupancyGrid, "/map", self.map_callback, 10)
        self.state_sub = self.create_subscription(TurtleBotState, "/state", self.state_callback, 10)
        self.nav_success_sub = self.create_subscription(Bool, "/nav_success", self.nav_success_callback, 10)
        self.cmd_nav_pub = self.create_publisher(TurtleBotState, "/cmd_nav", 10)
        self.goal_marker_pub = self.create_publisher(Marker, "/frontier_goal_marker", 10)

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
        self.done = False

    def state_callback(self, msg: TurtleBotState) -> None:
        self.state = msg

    def nav_success_callback(self, msg: Bool) -> None:
        if not msg.data and self.last_goal is not None:
            self.get_logger().warn("Navigation failed, trying a different frontier")
            now = self.get_clock().now().nanoseconds / 1e9
            self.failed_goals.append((self.last_goal, now))
        self.goal_active = False
        if not self.paused:
            self.send_next_goal()


    def publish_goal_marker(self) -> None:
        """Show the current frontier goal in RViz: green while exploring, orange while stopped."""
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "frontier_goal"
        marker.id = 0
        if self.last_goal is None:
            marker.action = Marker.DELETE
        else:
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = float(self.last_goal[0])
            marker.pose.position.y = float(self.last_goal[1])
            marker.pose.position.z = 0.05
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = 0.2
            marker.color.a = 0.9
            if self.paused:
                marker.color.r, marker.color.g, marker.color.b = 1.0, 0.5, 0.0
            else:
                marker.color.r, marker.color.g, marker.color.b = 0.0, 0.8, 0.2
        self.goal_marker_pub.publish(marker)

    def timer_callback(self) -> None:
        now = self.get_clock().now().nanoseconds / 1e9
        # republish so an RViz window opened later still shows the goal
        self.publish_goal_marker()

        if self.paused:
            if self.stop_until is None:
                self.pause_pub.publish(Bool(data=True))
                return
            if self.rudolph_found or now < self.stop_until:
                return

            self.paused = False
            self.stop_until = None
            self.pause_pub.publish(Bool(data=False))
            self.get_logger().info("Resuming exploration")
            return

        if self.done and any(
            now - failed_at >= self.failed_goal_timeout for _, failed_at in self.failed_goals
        ):
            self.done = False

        if not self.goal_active and not self.done:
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
    def explore(self) -> np.ndarray:
        """Frontier states using the HW4 Problem 2 heuristics."""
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

        valid = (n_unknown / n >= 0.2) & (n_occupied == 0) & (n_free / n >= 0.3)
        rows, cols = np.where(valid)
        return self.occupancy.grid2state(np.stack([cols, rows], axis=1))

    def send_next_goal(self) -> None:
        if self.occupancy is None or self.state is None:
            return
        if not self.cmd_nav_pub.get_subscription_count():
            return

        frontier = self.explore()
        current = np.array([self.state.x, self.state.y])

        now = self.get_clock().now().nanoseconds / 1e9
        self.failed_goals = [
            (goal, failed_at)
            for goal, failed_at in self.failed_goals
            if now - failed_at < self.failed_goal_timeout
        ]

        # drop frontiers that are too close, or near goals that already failed
        if len(frontier) > 0:
            dists = np.linalg.norm(frontier - current, axis=1)
            keep = dists >= self.get_parameter("min_goal_dist").value
            for g, _ in self.failed_goals:
                keep &= np.linalg.norm(frontier - g, axis=1) >= self.get_parameter("fail_radius").value
            frontier, dists = frontier[keep], dists[keep]



        if len(frontier) == 0:
            self.get_logger().info("No usable frontiers: waiting for map update")
            self.done = True
            self.last_goal = None
            self.publish_goal_marker()
            return

        goal_xy = frontier[np.argmin(dists)]
        self.last_goal = goal_xy
        goal = TurtleBotState(x=float(goal_xy[0]), y=float(goal_xy[1]), theta=float(self.state.theta))
        self.cmd_nav_pub.publish(goal)
        self.goal_active = True
        self.publish_goal_marker()
        self.get_logger().info(f"New frontier goal: ({goal.x:.2f}, {goal.y:.2f}), "
                               f"{len(frontier)} frontier states remaining")

    last_goal = None


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
