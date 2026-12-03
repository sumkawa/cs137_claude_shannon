#!/usr/bin/env python3

import rclpy
import numpy as np
from asl_tb3_lib.navigation import BaseNavigator, NavMode, TrajectoryPlan
from asl_tb3_lib.math_utils import wrap_angle
from asl_tb3_msgs.msg import TurtleBotControl, TurtleBotState
from asl_tb3_lib.grids import StochOccupancyGrid2D
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool
from scipy.interpolate import splev, splrep
from scipy.ndimage import distance_transform_edt
from scipy.signal import convolve2d


PREFERRED_CLEARANCE = 0.5   # [m] A* pays extra to pass closer than this to walls or unknown cells
CLEARANCE_COST = 3.0        # extra cost per meter at zero clearance
ESCAPE_RADIUS = 0.3         # [m] a start inside the inflated zone may plan out within this radius
ESCAPE_CLEARANCE = 0.15     # [m] ...through cells at least this far from occupied cell centers
BODY_CLEARANCE = 0.2        # [m] smoothed path keeps this distance from occupied cell centers
NARROW_WINDOW = 7           # fallback clearance window [cells] when the 9-cell window finds no path


class ClearanceMap(object):
    """Distance from each map cell to the nearest occupied cell and the nearest unknown cell."""

    def __init__(self, probs, resolution, origin_xy):
        self.resolution = resolution
        self.origin_xy = origin_xy
        self.shape = probs.shape
        self.to_wall = self.distance_to(probs >= 50)
        self.to_unknown = self.distance_to(probs < 0)

    def distance_to(self, mask):
        if not mask.any():
            return np.full(mask.shape, np.inf)
        return distance_transform_edt(~mask) * self.resolution

    def lookup(self, grid, x):
        col = int(np.floor((x[0] - self.origin_xy[0]) / self.resolution))
        row = int(np.floor((x[1] - self.origin_xy[1]) / self.resolution))
        if 0 <= row < self.shape[0] and 0 <= col < self.shape[1]:
            return grid[row, col]
        return 0.0

    def wall(self, x):
        return self.lookup(self.to_wall, x)

    def margin(self, x):
        return min(self.lookup(self.to_wall, x), self.lookup(self.to_unknown, x))


class AStar(object):
    """Represents a motion planning problem to be solved using A*"""

    def __init__(self, statespace_lo, statespace_hi, x_init, x_goal, occupancy, resolution=1, clearance=None):
        self.statespace_lo = statespace_lo         # state space lower bound (e.g., [-5, -5])
        self.statespace_hi = statespace_hi         # state space upper bound (e.g., [5, 5])
        self.occupancy = occupancy                 # occupancy grid (a DetOccupancyGrid2D object)
        self.resolution = resolution               # resolution of the discretization of state space (cell/m)
        self.clearance = clearance                 # optional ClearanceMap for wall cost and start escape
        self.x_offset = x_init
        self.x_init = self.snap_to_grid(x_init)    # initial state
        self.x_goal = self.snap_to_grid(x_goal)    # goal state
        # After brushing a wall or a map update, the robot can start inside the
        # inflated zone where none of its neighbors are free. Let it plan out.
        self.escape = clearance is not None and not occupancy.is_free(np.asarray(self.x_init))

        self.closed_set = set()    # the set containing the states that have been visited
        self.open_set = set()      # the set containing the states that are condidate for future expension

        self.est_cost_through = {}  # dictionary of the estimated cost from start to goal passing through state (often called f score)
        self.cost_to_arrive = {}    # dictionary of the cost-to-arrive at state from start (often called g score)
        self.came_from = {}         # dictionary keeping track of each state's parent to reconstruct the path

        self.open_set.add(self.x_init)
        self.cost_to_arrive[self.x_init] = 0
        self.est_cost_through[self.x_init] = self.distance(self.x_init,self.x_goal)

        self.path = None        # the final path as a list of states

    def is_free(self, x):
        """
        Checks if a give state x is free, meaning it is inside the bounds of the map and
        is not inside any obstacle.
        Inputs:
            x: state tuple
        Output:
            Boolean True/False
        Hint: self.occupancy is a DetOccupancyGrid2D object, take a look at its methods for what might be
              useful here
        """
        ########## Code starts here ##########
        if x[0] < self.statespace_lo[0] or x[1] < self.statespace_lo[1] or x[0] > self.statespace_hi[0] or x[1] > self.statespace_hi[1]:
            return False

        if self.occupancy.is_free(np.asarray(x)):
            return True
        return (
            self.escape
            and self.distance(x, self.x_init) <= ESCAPE_RADIUS
            and self.clearance.wall(x) >= ESCAPE_CLEARANCE
        )
        ########## Code ends here ##########

    def step_cost(self, x1, x2):
        """Path length, plus a penalty for passing close to walls or unknown cells."""
        cost = self.distance(x1, x2)
        if self.clearance is None:
            return cost
        shortfall = max(0.0, 1.0 - self.clearance.margin(x2) / PREFERRED_CLEARANCE)
        return cost * (1.0 + CLEARANCE_COST * shortfall)

    def distance(self, x1, x2):
        """
        Computes the Euclidean distance between two states.
        Inputs:
            x1: First state tuple
            x2: Second state tuple
        Output:
            Float Euclidean distance

        HINT: This should take one line. Tuples can be converted to numpy arrays using np.array().
        """
        ########## Code starts here ##########
        return np.linalg.norm(np.array(x1) - np.array(x2))
        ########## Code ends here ##########

    def snap_to_grid(self, x):
        """ Returns the closest point on a discrete state grid
        Input:
            x: tuple state
        Output:
            A tuple that represents the closest point to x on the discrete state grid
        """
        return (
            self.resolution * round((x[0] - self.x_offset[0]) / self.resolution) + self.x_offset[0],
            self.resolution * round((x[1] - self.x_offset[1]) / self.resolution) + self.x_offset[1],
        )

    def get_neighbors(self, x):
        """
        Gets the FREE neighbor states of a given state x. Assumes a motion model
        where we can move up, down, left, right, or along the diagonals by an
        amount equal to self.resolution.
        Input:
            x: tuple state
        Ouput:
            List of neighbors that are free, as a list of TUPLES

        HINTS: Use self.is_free to check whether a given state is indeed free.
               Use self.snap_to_grid (see above) to ensure that the neighbors
               you compute are actually on the discrete grid, i.e., if you were
               to compute neighbors by adding/subtracting self.resolution from x,
               numerical errors could creep in over the course of many additions
               and cause grid point equality checks to fail. To remedy this, you
               should make sure that every neighbor is snapped to the grid as it
               is computed.
        """
        neighbors = []
        r = self.resolution
        for dx in (-r, 0, r):
            for dy in (-r, 0, r):
                if dx == 0 and dy == 0:
                    continue
                candidate = self.snap_to_grid((x[0] + dx, x[1] + dy))
                if self.is_free(candidate):
                    neighbors.append(candidate)
        return neighbors

    def find_best_est_cost_through(self):
        """
        Gets the state in open_set that has the lowest est_cost_through
        Output: A tuple, the state found in open_set that has the lowest est_cost_through
        """
        return min(self.open_set, key=lambda x: self.est_cost_through[x])

    def reconstruct_path(self):
        """
        Use the came_from map to reconstruct a path from the initial location to
        the goal location
        Output:
            A list of tuples, which is a list of the states that go from start to goal
        """
        path = [self.x_goal]
        current = path[-1]
        while current != self.x_init:
            path.append(self.came_from[current])
            current = path[-1]
        return list(reversed(path))

    def solve(self):
        """
        Solves the planning problem using the A* search algorithm. It places
        the solution as a list of tuples (each representing a state) that go
        from self.x_init to self.x_goal inside the variable self.path
        Input:
            None
        Output:
            Boolean, True if a solution from x_init to x_goal was found

        HINTS:  We're representing the open and closed sets using python's built-in
                set() class. This allows easily adding and removing items using
                .add(item) and .remove(item) respectively, as well as checking for
                set membership efficiently using the syntax "if item in set".
        """
        ########## Code starts here ##########
        while len(self.open_set) > 0:
            x_current = self.find_best_est_cost_through()
            if x_current == self.x_goal:
                self.path = self.reconstruct_path()
                return True
            self.open_set.remove(x_current)
            self.closed_set.add(x_current)
            for x_neigh in self.get_neighbors(x_current):
                if x_neigh in self.closed_set:
                    continue
                tentative = self.cost_to_arrive[x_current] + self.step_cost(x_current, x_neigh)
                if x_neigh not in self.open_set:
                    self.open_set.add(x_neigh)
                elif tentative > self.cost_to_arrive[x_neigh]:
                    continue
                self.came_from[x_neigh] = x_current
                self.cost_to_arrive[x_neigh] = tentative
                self.est_cost_through[x_neigh] = tentative + self.distance(x_neigh, self.x_goal)

        return False
        ########## Code ends here ##########

class DetOccupancyGrid2D(object):
    """
    A 2D state space grid with a set of rectangular obstacles. The grid is
    fully deterministic
    """
    def __init__(self, width, height, obstacles):
        self.width = width
        self.height = height
        self.obstacles = obstacles

    def is_free(self, x):
        """Verifies that point is not inside any obstacles by some margin"""
        for obs in self.obstacles:
            if x[0] >= obs[0][0] - self.width * .01 and \
               x[0] <= obs[1][0] + self.width * .01 and \
               x[1] >= obs[0][1] - self.height * .01 and \
               x[1] <= obs[1][1] + self.height * .01:
                return False
        return True

    def plot(self, fig_num=0):
        """Plots the space and its obstacles"""
        fig = plt.figure(fig_num)
        ax = fig.add_subplot(111, aspect='equal')
        for obs in self.obstacles:
            ax.add_patch(
            patches.Rectangle(
            obs[0],
            obs[1][0]-obs[0][0],
            obs[1][1]-obs[0][1],))
        ax.set(xlim=(0,self.width), ylim=(0,self.height))



class Navigator(BaseNavigator):
    def __init__(self) -> None:
        super().__init__()
        self.exploration_paused = False
        self.pause_sub = self.create_subscription(Bool, "/exploration_pause", self.pause_callback, 10)
        self.pause_ack_pub = self.create_publisher(Bool, "/exploration_pause_ack", 10)
        self.kp = 2.0 # gain initialization
        self.resume_goal = None
        self.kpx = 2.0
        self.kpy = 2.0
        self.kdx = 2.0
        self.kdy = 2.0

        self.V_PREV_THRES = 0.0001

        self.V_prev = 0.0
        self.om_prev = 0.0
        self.t_prev = 0.0

        self.v_desired = 0.15
        self.spline_alpha = 0.05
        self.clearance = None
        self.narrow_occupancy = None
        self.plan_window = 9

    def compute_heading_control(self, state : TurtleBotState, goal : TurtleBotState) -> TurtleBotControl:
        err = wrap_angle(goal.theta - state.theta)
        om = self.kp * err
        msg = TurtleBotControl()
        msg.omega = om
        return msg
    def compute_trajectory_tracking_control(self, state : TurtleBotState, plan : TrajectoryPlan, t : float) -> TurtleBotControl:
        x_spline = plan.path_x_spline
        y_spline = plan.path_y_spline
        x_d = float(splev(t, x_spline, der=0))
        y_d = float(splev(t, y_spline, der=0))
        xd_d = float(splev(t, x_spline, der=1))
        yd_d = float(splev(t, y_spline, der=1))
        xdd_d = float(splev(t, x_spline, der=2))
        ydd_d = float(splev(t, y_spline, der=2))

        dt = t - self.t_prev
        x, y, th = state.x, state.y, state.theta

        if self.V_prev < self.V_PREV_THRES:
            self.V_prev = self.V_PREV_THRES

        xd = self.V_prev * np.cos(th)
        yd = self.V_prev * np.sin(th)

        u1 = xdd_d + self.kpx * (x_d - x) + self.kdx * (xd_d - xd)
        u2 = ydd_d + self.kpy * (y_d - y) + self.kdy * (yd_d - yd)

        a = u1 * np.cos(th) + u2 * np.sin(th)
        om = (-u1 * np.sin(th) + u2 * np.cos(th)) / self.V_prev

        # The command is clipped to v_max, so keep the integrated speed consistent with it.
        V = float(np.clip(self.V_prev + dt * a, 0.0, self.v_max))

        self.t_prev = t
        self.V_prev = V
        self.om_prev = om

        msg = TurtleBotControl()
        msg.omega = om
        msg.v = V

        return msg

    def make_astar(self, start, goal, occupancy, resolution, horizon) -> AStar:
        return AStar(
            (start[0] - horizon, start[1] - horizon), (start[0] + horizon, start[1] + horizon),
            tuple(start), tuple(goal), occupancy, resolution, clearance=self.clearance,
        )

    def compute_trajectory_plan(self, state : TurtleBotState, goal : TurtleBotState, occupancy : StochOccupancyGrid2D, resolution : float, horizon : float) -> TrajectoryPlan | None:
        # Wall-edge noise can narrow a 0.55 m corridor below what the 9-cell
        # window passes; retry with the 7-cell window before giving up.
        astar = None
        goal_free = False
        for grid in (occupancy, self.narrow_occupancy):
            candidate = self.make_astar((state.x, state.y), (goal.x, goal.y), grid, resolution, horizon)
            if not candidate.is_free(candidate.x_goal):
                continue
            goal_free = True
            if candidate.solve() and len(candidate.path) >= 2:
                astar = candidate
                break
        if not goal_free:
            self.get_logger().warn("Goal is outside the planning bounds or blocked after snapping to the grid")
        if astar is None:
            return None
        if astar.escape:
            self.get_logger().warn("Start is inside the wall clearance zone; planning a way out")
        if astar.occupancy is not occupancy:
            self.get_logger().info("Planned with the narrow-passage clearance window")
        self.plan_window = astar.occupancy.window_size

        self.V_prev = 0.0
        self.om_prev = 0.0
        self.t_prev = 0.0

        path = np.asarray(astar.path)
        samples = path
        if len(path) < 4:
            # A short route still needs four samples for cubic tracking.
            # Subdivide each segment while keeping every A* waypoint.
            subdivisions = np.linspace(path[:-1], path[1:], num=3, endpoint=False, axis=1)
            samples = np.vstack((subdivisions.reshape(-1, 2), path[-1]))
        seg = np.linalg.norm(np.diff(samples, axis=0), axis=1)
        ts = np.concatenate([[0.0], np.cumsum(seg) / self.v_desired])

        # Smoothing can cut a corner into a wall the A* path cleared. Fit tighter
        # until the spline keeps the robot body clear, but stop short of an exact
        # fit: a sharp corner is harder to track at om_max than a slightly cut one.
        check_ts = np.arange(0.0, ts[-1], 0.1)
        for alpha in (self.spline_alpha, self.spline_alpha / 2.0, self.spline_alpha / 5.0, self.spline_alpha / 10.0):
            path_x_spline = splrep(ts, samples[:, 0], k=3, s=alpha)
            path_y_spline = splrep(ts, samples[:, 1], k=3, s=alpha)
            xs = splev(check_ts, path_x_spline)
            ys = splev(check_ts, path_y_spline)
            if all(self.clearance.wall((x, y)) >= BODY_CLEARANCE for x, y in zip(xs, ys)):
                break

        return TrajectoryPlan(
            path=path,
            path_x_spline=path_x_spline,
            path_y_spline=path_y_spline,
            duration=ts[-1],
        )

    def map_callback(self, msg: OccupancyGrid) -> None:
        probs = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        # The robot's map has single occupied cells scattered through free space.
        # Under the 9-cell clearance window each one blocks a 0.45 m square and
        # can seal a corridor, so drop occupied cells with no occupied neighbor.
        occupied = (probs >= 50).astype(int)
        neighbors = convolve2d(occupied, np.ones((3, 3)), mode="same") - occupied
        probs = np.where((occupied == 1) & (neighbors == 0), 0, probs)

        origin = np.array([msg.info.origin.position.x, msg.info.origin.position.y])
        self.clearance = ClearanceMap(probs, msg.info.resolution, origin)
        grid = lambda window: StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=origin,
            window_size=window,
            probs=probs,
        )
        self.occupancy = grid(9)
        self.narrow_occupancy = grid(NARROW_WINDOW)

        # Replan if the new map blocks the current plan, using the planner's own rule
        # so a plan that escapes the clearance zone is not rejected on every update.
        if self.is_planned and self.plan is not None:
            path = self.plan.path
            checker = self.make_astar(
                path[0], path[-1],
                self.narrow_occupancy if self.plan_window == NARROW_WINDOW else self.occupancy,
                self.get_parameter("plan_resolution").value,
                self.get_parameter("plan_horizon").value,
            )
            if not all(checker.is_free(tuple(s)) for s in path[1:]):
                self.is_planned = False
                self.replan(self.goal)

    def replan(self, goal: TurtleBotState) -> None:
        if self.exploration_paused:
            self.resume_goal = goal
            return

        if self.occupancy is None or self.state is None:
            self.get_logger().warn("Unable to plan: waiting for map and pose")
            self.nav_success_pub.publish(Bool(data=False))
            return

        self.switch_mode(NavMode.IDLE)
        super().replan(goal)

    def pause_callback(self, msg: Bool) -> None:
        if msg.data:
            if not self.exploration_paused:
                self.exploration_paused = True
                if self.mode in (NavMode.ALIGN, NavMode.TRACK):
                    self.resume_goal = self.goal
                self.is_planned = False
                self.switch_mode(NavMode.IDLE)
                self.get_logger().info("Navigation paused")
            self.stop()
            self.pause_ack_pub.publish(Bool(data=True))

        elif self.exploration_paused:
            self.exploration_paused = False
            self.get_logger().info("Navigation resumed")

            goal = self.resume_goal
            self.resume_goal = None

            if goal is not None:
                self.goal = goal
                # The base navigator reports arrival when tracking reaches the goal.
                # A stop can leave us within tolerance before tracking restarts.
                if self.state is not None and self.near_goal():
                    self.nav_success_pub.publish(Bool(data=True))
                else:
                    self.replan(goal)

    def compute_control(self) -> TurtleBotControl:
        if self.exploration_paused:
            return TurtleBotControl()  # Zero linear and angular velocity

        return super().compute_control()



if __name__ == "__main__":
    rclpy.init()
    node = Navigator()
    rclpy.spin(node)
    rclpy.shutdown()
