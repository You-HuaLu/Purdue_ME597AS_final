#!/usr/bin/env python3
"""
ME597 Final Project - Task 1: autonomous exploration / mapping (clean v20).

Pipeline
  INITIAL_8 : two opposite circular lobes (figure-eight) to seed the map.
  PLAN      : 1) BREAKTHROUGH - if an open LiDAR heading looks into a lot of
                 unknown from right here, drive into it (PROBE). slam_toolbox
                 never marks +inf beams free, so long corridors leave an unknown
                 wedge that only driving into it can clear.
              2) GOAL - nearest reachable frontier farther than
                 min_goal_distance (slam_toolbox adds a scan only after 0.5 m /
                 0.5 rad). Tiers: high-gain frontier > any frontier > any unknown
                 > short frontier.
              3) NUDGE  - map stale and nothing to do: turn > 0.5 rad and back
                 so SLAM integrates a new scan.
              4) IDLE   - wait for the next map change, then PLAN again.
  NAVIGATE  : pure pursuit on the A* path (TB3 waffle inflated grid).
  PROBE     : straight LiDAR-guarded drive into unknown (align, advance, re-aim).

Safety (TB3 waffle, base_footprint frame: front 0.077, rear 0.205, half width
0.155, LiDAR at x = -0.064):
  * in-place rotation only if every LiDAR return is farther than the swept
    radius from base_footprint (fail-closed: stale / partial scan => no turn);
    otherwise back off straight away from the nearest return.
  * forward motion only along segments clear in the inflated map AND not
    bringing the robot closer to a live LiDAR return inside the margin.
"""

import heapq
import json
import math
import os
from collections import deque
from datetime import datetime

import numpy as np
import rclpy
from gazebo_msgs.msg import ContactsState
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker

VERSION = 'v24-clean'


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Task1(Node):

    # ------------------------------------------------------------------ setup
    def __init__(self):
        super().__init__('task1_node')
        defaults = {
            # TB3 waffle geometry (base_footprint frame) and safety margins
            'lidar_offset_x': -0.064,
            'footprint_front': 0.077,
            'footprint_rear': 0.205,
            'footprint_half_width': 0.155,
            'inflation_radius': 0.28,          # >= rotation sweep 0.257 m
            'rotation_collision_radius': 0.28,  # <= inflation_radius
            'front_stop_distance': 0.32,        # LiDAR range, front +/-25 deg
            'scan_max_age': 0.6,
            # map interpretation / goal selection
            'unknown_speckle_cells': 2,         # unknown blobs < 5x5 cells = noise
            'information_radius': 1.0,
            'min_goal_distance': 0.5,           # = slam minimum_travel_distance
            'high_gain_fraction': 0.15,
            'high_gain_slack': 1.0,
            't3_min_gain': 5,                   # unknown cells near a tier-3 target             # m a high-gain frontier may be farther
            'log_dir': '~/.ros/me597_task1_logs',
            'inflation_exit_radius': 0.50,
            # path following
            'pursuit_speed': 0.20,             # waffle max 0.26
            'pursuit_lookahead': 0.50,
            'pursuit_max_w': 0.8,
            'rotate_in_place_deg': 55.0,
            'goal_tolerance': 0.12,
            'stuck_timeout': 12.0,
            # probing into unknown
            'probe_speed': 0.15,
            'probe_horizon': 0.55,
            'probe_clearance': 0.24,
            'probe_max_distance': 0.90,
            'probe_min_gain': 8,
            'probe_max_reaims': 6,
            'breakthrough_min_gain': 10,        # right after arriving
            'breakthrough_local_gain': 25,      # any other PLAN pass
            # SLAM nudge
            'map_stale_time': 3.0,
            'nudge_angle': 0.65,
            'nudge_map_wait': 6.0,
            'max_nudges_per_map': 2,
            # initial figure-eight
            'figure8_speed': 0.11,
            'figure8_turn_rate': 0.42,
            'figure8_min_clearance': 0.34,
            'figure8_timeout': 55.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

        # Own log files (no `| tee` needed): <log_dir>/task1_<time>_{console.log,summary.json,events.jsonl}
        self.log_tag = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_folder = os.path.expanduser(str(self.get_parameter('log_dir').value))
        self.console = None
        self._throttle = {}
        try:
            os.makedirs(self.log_folder, exist_ok=True)
            self.console = open(os.path.join(self.log_folder, f'task1_{self.log_tag}_console.log'),
                                'a', buffering=1)
        except OSError as e:
            self.get_logger().warn(f'cannot open console log: {e}')

        # sensors
        self.ranges = None
        self.angle_min = 0.0
        self.angle_inc = 0.0
        self.range_min = 0.0
        self.range_max = 3.5
        self.scan_time = None
        self.wall_collision_count = 0
        self.touching_wall = False
        self.odom_yaw = None
        self.odom_time = None
        # map
        self.grid = None
        self.res = None
        self.ox = self.oy = 0.0
        self.W = self.H = 0
        self.map_seq = 0
        self.map_gen = 0
        self.map_change_time = None
        self.cache_gen = -1
        self.free_like = self.big_unknown = self.passable = None
        # navigation
        self.state = 'INITIAL_8'
        self.goal = None
        self.goal_kind = ''
        self.path = []             # world polyline (simplified A*)
        self.path_cells = []
        self.seg = 0               # pure-pursuit progress segment
        self.bad_goals = {}        # (x, y) -> map_gen when parked
        self.progress_pos = None
        self.progress_time = None
        self.rot_blocked_since = None
        self.rot_blocked_pos = None
        self.replanned = False
        self.blocked_since = None
        # probe / breakthrough
        self.probe_heading = None
        self.probe_origin = None
        self.probe_start = None
        self.probe_gen = -1
        self.probe_reaims = 0
        self.probe_is_breakthrough = False
        self.probe_goal = None
        self.probe_fails = []      # dicts x, y, heading, gen, n
        self.bt_armed = False
        self.bt_pos = None
        self.bt_goal = None
        # nudge / idle
        self.nudge_gen = -1
        self.nudge_count = 0
        self.nudge_phase = 0
        self.nudge_turned = 0.0
        self.nudge_prev_yaw = None
        self.nudge_t0 = None
        self.nudge_start_gen = -1
        self.nudge_wait = None
        self.idle_gen = -1
        self.idle_since = None
        # figure-eight
        self.f8_lobe = 0
        self.f8_turned = 0.0
        self.f8_prev_yaw = None
        self.f8_start = None
        self.f8_done_seq = None
        # logging
        self.t_start = self.get_clock().now()
        self.events = []
        self.counts = {'goals': 0, 'arrivals': 0, 'goal_fail': 0, 'probes': 0,
                       'breakthroughs': 0, 'probe_fail': 0, 'nudges': 0,
                       'rotation_stops': 0, 'escapes': 0}
        self.logs_saved = False
        self.errors = 0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/global_plan', 10)
        self.goal_pub = self.create_publisher(Marker, '/frontier_goal', 10)
        self.probe_pub = self.create_publisher(Marker, '/probe_direction', 10)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, 10)
        self.create_subscription(
            ContactsState, '/bumper_collisions', self.bumper_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom_cb, 10)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, 10)
        self.create_timer(0.1, self.timer_cb)
        self.say(
            f'[TASK1 {VERSION}] inflation={self.P("inflation_radius"):.2f} m, '
            f'rotation_radius={self.P("rotation_collision_radius"):.2f} m, '
            f'min_goal_distance={self.P("min_goal_distance"):.2f} m')

    def P(self, name):
        return self.get_parameter(name).value

    def say(self, msg, warn=False, throttle=0.0):
        """Log to the terminal AND to the console log file."""
        if throttle > 0.0:
            t = self.get_clock().now().nanoseconds / 1e9
            if t - self._throttle.get(msg, -1e9) < throttle:
                return
            self._throttle[msg] = t
        # rclpy forbids one call site logging at two severities -> two call sites.
        if warn:
            self.get_logger().warn(msg)
        else:
            self.get_logger().info(msg)
        if self.console is not None:
            try:
                stamp = datetime.now().strftime('%H:%M:%S')
                self.console.write(f'[{stamp}] {"WARN " if warn else "INFO "}{msg}\n')
            except (OSError, ValueError):
                pass

    def event(self, kind, **data):
        if len(self.events) < 5000:
            self.events.append({'time': datetime.now().isoformat(timespec='seconds'),
                                'event': kind, 'data': data})

    # -------------------------------------------------------------- callbacks
    def bumper_cb(self, msg):
        touching_wall = any(
            name.rsplit('::', 1)[-1].startswith('Wall_')
            for contact in msg.states
            for name in (contact.collision1_name, contact.collision2_name)
        )
        if touching_wall and not self.touching_wall:
            self.wall_collision_count += 1
            self.say(f'[TASK1] Wall collisions: {self.wall_collision_count}', warn=True)
        self.touching_wall = touching_wall

    def scan_cb(self, msg):
        self.ranges = list(msg.ranges)
        self.angle_min = msg.angle_min
        self.angle_inc = msg.angle_increment
        self.range_min = msg.range_min
        self.range_max = msg.range_max
        self.scan_time = self.get_clock().now()

    def odom_cb(self, msg):
        q = msg.pose.pose.orientation
        self.odom_yaw = 2.0 * math.atan2(q.z, q.w)
        self.odom_time = self.get_clock().now()

    def map_cb(self, msg):
        grid = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        changed = (self.grid is None or self.grid.shape != grid.shape
                   or self.ox != msg.info.origin.position.x
                   or self.oy != msg.info.origin.position.y
                   or not np.array_equal(self.grid, grid))
        self.grid = grid
        self.H, self.W = grid.shape
        self.res = msg.info.resolution
        self.ox = msg.info.origin.position.x
        self.oy = msg.info.origin.position.y
        self.map_seq += 1
        if changed:
            self.map_gen += 1
            self.map_change_time = self.get_clock().now()

    # ------------------------------------------------------------ geometry
    def pose(self):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        except TransformException:
            return None
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                2.0 * math.atan2(q.z, q.w))

    def w2c(self, x, y):
        cx = int(math.floor((x - self.ox) / self.res))
        cy = int(math.floor((y - self.oy) / self.res))
        if 0 <= cx < self.W and 0 <= cy < self.H:
            return (cx, cy)
        return None

    def c2w(self, c):
        return (self.ox + (c[0] + 0.5) * self.res, self.oy + (c[1] + 0.5) * self.res)

    def scan_fresh(self):
        if self.ranges is None or self.scan_time is None:
            return False
        age = (self.get_clock().now() - self.scan_time).nanoseconds / 1e9
        return -0.05 <= age <= self.P('scan_max_age')

    def scan_points_base(self, max_range=None):
        """Valid LiDAR returns (finite, in range) as (x, y) in base_footprint."""
        off = self.P('lidar_offset_x')
        pts = []
        for i, r in enumerate(self.ranges or []):
            if not math.isfinite(r) or r < self.range_min or r > self.range_max:
                continue
            if max_range is not None and r > max_range:
                continue
            a = self.angle_min + i * self.angle_inc
            pts.append((off + r * math.cos(a), r * math.sin(a)))
        return pts

    def scan_ray(self, angle):
        """Range near robot-relative angle; +inf (no return) => range_max."""
        if not self.ranges or self.angle_inc == 0:
            return None
        n = len(self.ranges)
        idx = int(round((wrap(angle) - self.angle_min) / self.angle_inc))
        if not 0 <= idx < n:
            if abs(abs(self.angle_inc) * n - 2 * math.pi) > 0.1:
                return None
            idx %= n
        v = self.ranges[idx]
        if math.isinf(v) and v > 0:
            return self.range_max
        if not math.isfinite(v) or not self.range_min <= v <= self.range_max:
            return None
        return v

    # ------------------------------------------------------------ map cache
    @staticmethod
    def _shift_any(mask, offsets, pad):
        h, w = mask.shape
        r = max(max(abs(dx), abs(dy)) for dx, dy in offsets)
        padded = np.pad(mask, r, mode='constant', constant_values=pad)
        out = np.zeros_like(mask, dtype=bool)
        for dx, dy in offsets:
            out |= padded[r + dy:r + dy + h, r + dx:r + dx + w]
        return out

    def prepare_map(self):
        """Speckle-filtered unknown, free-like space and inflated passable mask,
        recomputed once per map generation."""
        if self.grid is None or self.cache_gen == self.map_gen:
            return self.grid is not None
        g = self.grid
        unknown = (g == -1)
        k = int(self.P('unknown_speckle_cells'))
        if k > 0:
            sq = [(dx, dy) for dx in range(-k, k + 1) for dy in range(-k, k + 1)]
            eroded = ~self._shift_any(~unknown, sq, False)      # erosion, border = unknown
            big = self._shift_any(eroded, sq, False) & unknown  # dilation => opening
        else:
            big = unknown
        self.big_unknown = big
        self.free_like = ~(g > 0) & ~big
        r = max(1, math.ceil(self.P('inflation_radius') / self.res))
        disk = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                if dx * dx + dy * dy <= r * r]
        self.passable = ~self._shift_any(~self.free_like, disk, True)
        self.cache_gen = self.map_gen
        return True

    def safe(self, c, mask=None):
        m = self.passable if mask is None else mask
        return c is not None and 0 <= c[0] < self.W and 0 <= c[1] < self.H and bool(m[c[1], c[0]])

    def clearance(self, c):
        """Distance (m) from cell to nearest non-free-like cell, capped."""
        r = max(1, math.ceil(self.P('inflation_radius') / self.res)) + 1
        x, y = c
        y0, y1 = max(0, y - r), min(self.H, y + r + 1)
        x0, x1 = max(0, x - r), min(self.W, x + r + 1)
        ys, xs = np.nonzero(~self.free_like[y0:y1, x0:x1])
        if len(xs) == 0:
            return r * self.res
        return float(np.min(np.hypot(xs + x0 - x, ys + y0 - y))) * self.res

    # ------------------------------------------------------------- planning
    def exit_paths(self, start, mask, max_n=6):
        """BFS through free-like cells from an unsafe start. Returns up to max_n
        paths [start..safe_cell], each ending in a DIFFERENT safe component, in
        order of distance. (The nearest safe cell can be a tiny island between a
        wall and furniture that leads nowhere.)"""
        lim = int(math.ceil(self.P('inflation_exit_radius') / self.res))
        parent = {start: None}
        q = deque([start])
        covered = set()
        out = []
        while q and len(out) < max_n:
            c = q.popleft()
            if c != start and self.safe(c, mask) and c not in covered:
                path = [c]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                out.append(path[::-1])
                comp, fq = {c}, deque([c])          # mark this safe component (bounded)
                while fq and len(comp) < 400:
                    a = fq.popleft()
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        b = (a[0] + dx, a[1] + dy)
                        if b not in comp and self.safe(b, mask):
                            comp.add(b)
                            fq.append(b)
                covered |= comp
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                n = (c[0] + dx, c[1] + dy)
                if n in parent or abs(n[0] - start[0]) > lim or abs(n[1] - start[1]) > lim:
                    continue
                if not (0 <= n[0] < self.W and 0 <= n[1] < self.H) or not self.free_like[n[1], n[0]]:
                    continue
                if dx and dy and (not self.free_like[c[1], n[0]] or not self.free_like[n[1], c[0]]):
                    continue
                parent[n] = c
                q.append(n)
        return out

    def astar(self, start, goal, mask=None):
        """8-connected A* on the inflated grid; may first exit inflation."""
        m = self.passable if mask is None else mask
        if start is None or not self.safe(goal, m):
            return None
        if not self.safe(start, m):
            for ex in self.exit_paths(start, m):    # try exits until one leads to the goal
                p = self.astar(ex[-1], goal, m)
                if p is not None:
                    return ex[:-1] + p
            return None
        if start == goal:
            return [start]
        h = lambda c: max(abs(c[0] - goal[0]), abs(c[1] - goal[1])) + \
            0.41421356 * min(abs(c[0] - goal[0]), abs(c[1] - goal[1]))
        pq = [(h(start), 0.0, start)]
        gs = {start: 0.0}
        parent = {}
        closed = set()
        while pq:
            _, g, c = heapq.heappop(pq)
            if c in closed:
                continue
            if c == goal:
                out = [c]
                while out[-1] in parent:
                    out.append(parent[out[-1]])
                return out[::-1]
            closed.add(c)
            for dx, dy, cost in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                                 (1, 1, 1.41421356), (1, -1, 1.41421356),
                                 (-1, 1, 1.41421356), (-1, -1, 1.41421356)):
                n = (c[0] + dx, c[1] + dy)
                if n in closed or not self.safe(n, m):
                    continue
                if dx and dy and (not self.safe((c[0] + dx, c[1]), m) or not self.safe((c[0], c[1] + dy), m)):
                    continue
                ng = g + cost
                if ng < gs.get(n, 1e18) - 1e-9:
                    gs[n] = ng
                    parent[n] = c
                    heapq.heappush(pq, (ng + h(n), ng, n))
        return None

    @staticmethod
    def simplify(cells):
        if len(cells) <= 2:
            return list(cells)
        out = [cells[0]]
        for a, b, c in zip(cells, cells[1:], cells[2:]):
            if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1]):
                out.append(b)
        out.append(cells[-1])
        return out

    def path_len(self, cells):
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells, cells[1:])) * self.res

    def info_gain(self, c):
        """Big-unknown cells visible within information_radius (occluded by walls)."""
        r = max(1, int(self.P('information_radius') / self.res))
        x0, y0 = c
        score = 0
        for dy in range(-r, r + 1, 2):
            for dx in range(-r, r + 1, 2):
                if dx * dx + dy * dy > r * r:
                    continue
                x, y = x0 + dx, y0 + dy
                if not (0 <= x < self.W and 0 <= y < self.H) or not self.big_unknown[y, x]:
                    continue
                steps = max(abs(dx), abs(dy))
                if all(self.grid[y0 + round(dy * k / steps), x0 + round(dx * k / steps)] <= 0
                       for k in range(1, steps)):
                    score += 1
        return score

    def gain_max(self):
        r = max(1, int(self.P('information_radius') / self.res))
        return sum(1 for dy in range(-r, r + 1, 2) for dx in range(-r, r + 1, 2)
                   if dx * dx + dy * dy <= r * r)

    def goal_parked(self, w):
        return any(math.hypot(w[0] - x, w[1] - y) < 0.35 and self.map_gen - g <= 2
                   for (x, y), g in self.bad_goals.items())

    def frontier_clusters(self):
        big = self.big_unknown
        nb = np.zeros_like(big)
        nb[1:, :] |= big[:-1, :]; nb[:-1, :] |= big[1:, :]
        nb[:, 1:] |= big[:, :-1]; nb[:, :-1] |= big[:, 1:]
        ys, xs = np.nonzero(self.free_like & nb)
        cells = set(zip(xs.tolist(), ys.tolist()))
        clusters, seen = [], set()
        for c in cells:
            if c in seen:
                continue
            seen.add(c)
            comp, q = [], deque([c])
            while q:
                a = q.popleft()
                comp.append(a)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        n = (a[0] + dx, a[1] + dy)
                        if n in cells and n not in seen:
                            seen.add(n)
                            q.append(n)
            if len(comp) >= 3:
                clusters.append(comp)
        return clusters

    def viewpoints(self, cluster):
        """Up to 5 safe cells near a frontier cluster (centre and extremes)."""
        cx = sum(c[0] for c in cluster) / len(cluster)
        cy = sum(c[1] for c in cluster) / len(cluster)
        samples = {min(cluster, key=lambda c: (c[0] - cx) ** 2 + (c[1] - cy) ** 2),
                   min(cluster), max(cluster),
                   min(cluster, key=lambda c: c[1]), max(cluster, key=lambda c: c[1])}
        r = int(0.6 / self.res)
        out = []
        for fx, fy in samples:
            best, bd = None, 1e9
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    c = (fx + dx, fy + dy)
                    d = dx * dx + dy * dy
                    if d < bd and self.safe(c) and c not in out:
                        best, bd = c, d
            if best is not None:
                out.append(best)
        return out

    def unknown_candidates(self, pose, min_d):
        """Tier 3: safe cells within 0.35 m of ANY unknown cell (speckles too)."""
        # Only unknown cells touching known FREE space: the inside of pillars and
        # thick walls stays unknown forever and must not attract goals.
        unknown = (self.grid == -1)
        free = (self.grid == 0)
        touch = np.zeros_like(free)
        touch[1:, :] |= free[:-1, :]; touch[:-1, :] |= free[1:, :]
        touch[:, 1:] |= free[:, :-1]; touch[:, :-1] |= free[:, 1:]
        unknown = unknown & touch
        k = max(1, int(math.ceil(0.35 / self.res)))
        sq = [(dx, dy) for dx in range(-k, k + 1) for dy in range(-k, k + 1)]
        near = self._shift_any(unknown, sq, False) & self.passable
        ys, xs = np.nonzero(near)
        if len(xs) == 0:
            return []
        wx = self.ox + (xs + 0.5) * self.res
        wy = self.oy + (ys + 0.5) * self.res
        d = np.hypot(wx - pose[0], wy - pose[1])
        out, spacing2 = [], (0.2 / self.res) ** 2
        for i in np.argsort(d):
            if d[i] <= min_d:
                continue
            c = (int(xs[i]), int(ys[i]))
            if any((c[0] - o[2][0]) ** 2 + (c[1] - o[2][1]) ** 2 < spacing2 for o in out):
                continue
            if self.goal_parked(self.c2w(c)):
                continue
            gain = int(np.count_nonzero(unknown[max(0, c[1] - k):c[1] + k + 1,
                                                max(0, c[0] - k):c[0] + k + 1]))
            if gain < self.P('t3_min_gain'):
                continue                      # a few stray unknown cells: not worth a trip
            out.append((float(d[i]), gain, c))
            if len(out) >= 40:
                break
        return out

    def select_goal(self, pose):
        """Nearest reachable goal, by tier. Returns (cell, cells_path, label) or None."""
        start = self.w2c(pose[0], pose[1])
        if start is None:
            return None
        min_d = self.P('min_goal_distance')
        frontier = []
        for cl in self.frontier_clusters():
            for c in self.viewpoints(cl):
                w = self.c2w(c)
                if self.goal_parked(w):
                    continue
                gain = self.info_gain(c)
                if gain >= 2:
                    frontier.append((math.hypot(w[0] - pose[0], w[1] - pose[1]), gain, c))
        high = self.P('high_gain_fraction') * self.gain_max()
        far = [f for f in frontier if f[0] > min_d]
        tiers = [('T1 high-gain frontier', [f for f in far if f[1] >= high]),
                 ('T2 frontier', far),
                 ('T3 unknown', None),
                 ('T4 short frontier', frontier)]
        def nearest(cands):
            best = None
            for d, gain, c in sorted(cands)[:20]:
                p = self.astar(start, c)
                if p is None:
                    continue
                L = self.path_len(p)
                if best is None or L < best[0]:
                    best = (L, c, p, gain)
            return best

        # T1 vs T2: a high-gain frontier is preferred only if its path is at
        # most high_gain_slack longer than the nearest frontier's path.
        b1, b2 = nearest(tiers[0][1]), nearest(tiers[1][1])
        if b1 is not None and b2 is not None and b1[0] > b2[0] + self.P('high_gain_slack'):
            self.say(f'[GOAL] nearer frontier wins: {b2[0]:.2f} m vs high-gain {b1[0]:.2f} m')
            b1 = None
        for (label, _), best in ((tiers[0], b1), (tiers[1], b2),
                                 (tiers[2], 'lazy'), (tiers[3], 'lazy')):
            if best == 'lazy':
                cands = self.unknown_candidates(pose, min_d) if label.startswith('T3') else tiers[3][1]
                best = nearest(cands)
            if best is not None:
                L, c, p, gain = best
                self.say(f'[GOAL] {label}: path {L:.2f} m, gain {gain}')
                return c, p, label
        return None

    # --------------------------------------------------------- motion safety
    def cmd(self, v, w):
        """Single /cmd_vel exit. Pure in-place rotation requires a clear footprint."""
        if abs(v) < 1e-3 and abs(w) > 1e-5 and not self.rotation_clear():
            v = w = 0.0
            self.counts['rotation_stops'] += 1
        t = Twist()
        t.linear.x = float(v)
        t.angular.z = float(w)
        self.cmd_pub.publish(t)

    def stop(self):
        self.cmd(0.0, 0.0)

    def rotation_clear(self):
        """Every return farther than the swept radius from base_footprint; the
        whole 360 deg must be observed (inf = observed free), scan fresh."""
        if not self.scan_fresh() or self.angle_inc == 0:
            return False
        n = len(self.ranges)
        if n < 60 or abs(abs(self.angle_inc) * n - 2 * math.pi) > 0.12:
            return False
        radius = self.P('rotation_collision_radius')
        off = self.P('lidar_offset_x')
        seen = [False] * 24
        for i, r in enumerate(self.ranges):
            if math.isinf(r) and r > 0:
                seen[min(23, i * 24 // n)] = True
                continue
            if not math.isfinite(r):
                continue
            if r < self.range_min:
                return False          # saturated near return: not evidence of space
            if r > self.range_max:
                continue
            seen[min(23, i * 24 // n)] = True
            a = self.angle_min + i * self.angle_inc
            if math.hypot(off + r * math.cos(a), r * math.sin(a)) < radius:
                return False
        return all(seen)

    def escape(self):
        """Straight 0.10 m move (fwd or back) that increases clearance. True if commanded."""
        pts = self.scan_points_base(0.9)
        if not pts or not self.scan_fresh():
            return False
        hw = self.P('footprint_half_width') + 0.02
        front = self.P('footprint_front') + 0.02
        rear = self.P('footprint_rear') + 0.02
        step = 0.10
        now_min = min(math.hypot(x, y) for x, y in pts)
        best = None
        for sgn in (1.0, -1.0):
            if sgn > 0:
                hit = any(abs(y) < hw and 0.0 < x < front + step for x, y in pts)
            else:
                hit = any(abs(y) < hw and -(rear + step) < x < 0.0 for x, y in pts)
            if hit:
                continue
            new_min = min(math.hypot(x - sgn * step, y) for x, y in pts)
            if new_min > now_min + 0.005 and (best is None or new_min > best[0]):
                best = (new_min, sgn)
        if best is None:
            return False
        self.counts['escapes'] += 1
        self.cmd(0.06 * best[1], 0.0)
        return True

    def turn(self, w):
        """Rotate in place, or back off when the footprint is too close. False = stuck."""
        if self.rotation_clear():
            self.cmd(0.0, w)
            return True
        if self.escape():
            return True
        self.stop()
        return False

    def front_range(self):
        best = None
        for d in range(-25, 26, 2):
            r = self.scan_ray(math.radians(d))
            if r is not None and (best is None or r < best):
                best = r
        return best

    def corridor_clear(self, direction, distance, clearance):
        """LiDAR capsule ahead along robot-relative direction (90% beams valid)."""
        if not self.scan_fresh() or self.range_max < distance + clearance + 0.05:
            return False
        half = max(math.atan2(clearance, max(0.1, distance)) + 0.08, math.radians(18))
        n = max(11, int(math.ceil(2 * half / max(abs(self.angle_inc), 0.012))))
        usable = 0
        for k in range(n + 1):
            a = direction - half + 2 * half * k / n
            m = self.scan_ray(a)
            if m is None:
                continue
            usable += 1
            diff = wrap(a - direction)
            fwd, lat = m * math.cos(diff), abs(m * math.sin(diff))
            if (-clearance < fwd < distance + clearance and lat < clearance) or m < clearance + 0.03:
                return False
        return usable >= 0.9 * (n + 1)

    def segment_clear(self, pose, b):
        """Map: inflated-safe (may start inside inflation, must leave it and never
        re-enter); LiDAR: never closer than now to a return inside the margin."""
        a = pose[:2]
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        if dist < 1e-6:
            return True
        start_c = self.w2c(*a)
        start_clear = self.clearance(start_c) if start_c else 0.0
        exiting = True
        n = max(1, math.ceil(dist / (self.res * 0.5)))
        for k in range(n + 1):
            px, py = a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n
            c = self.w2c(px, py)
            if self.safe(c):
                exiting = False
                continue
            if (exiting and c is not None and self.free_like[c[1], c[0]]
                    and math.hypot(px - a[0], py - a[1]) <= self.P('inflation_exit_radius')
                    and self.clearance(c) >= start_clear - 1e-6):
                continue
            return False
        margin = self.P('inflation_radius')
        look = min(dist, 1.0)
        ex, ey = a[0] + (b[0] - a[0]) * look / dist, a[1] + (b[1] - a[1]) * look / dist
        sx, sy = ex - a[0], ey - a[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        for bx, by in self.scan_points_base(1.5):
            px, py = a[0] + c * bx - s * by, a[1] + s * bx + c * by
            t = max(0.0, min(1.0, ((px - a[0]) * sx + (py - a[1]) * sy) / (sx * sx + sy * sy)))
            seg_d = math.hypot(px - (a[0] + t * sx), py - (a[1] + t * sy))
            if seg_d < margin and seg_d < math.hypot(px - a[0], py - a[1]) - 0.01:
                return False
        return True

    # ---------------------------------------------------------- RViz output
    def publish_path(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def publish_marker(self, pub, ns, mtype, xy=None, heading=None, color=(1.0, 0.65, 0.0)):
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id = ns, 0
        if xy is None:
            m.action = Marker.DELETE
        else:
            m.action, m.type = Marker.ADD, mtype
            m.pose.orientation.w = 1.0
            if heading is None:
                m.pose.position.x, m.pose.position.y = xy
                m.scale.x = m.scale.y = m.scale.z = 0.16
            else:
                m.points = [Point(x=xy[0], y=xy[1], z=0.12),
                            Point(x=xy[0] + 0.55 * math.cos(heading),
                                  y=xy[1] + 0.55 * math.sin(heading), z=0.12)]
                m.scale.x, m.scale.y, m.scale.z = 0.04, 0.09, 0.09
            m.color.r, m.color.g, m.color.b = color
            m.color.a = 1.0
        pub.publish(m)

    # ------------------------------------------------------------ main loop
    def timer_cb(self):
        now = self.get_clock().now()
        if self.scan_time is None or self.odom_time is None or self.grid is None:
            self.stop()
            return
        if (not self.scan_fresh() or
                (now - self.odom_time).nanoseconds > 1_000_000_000):
            self.stop()
            self.say('Stale LiDAR or odometry', warn=True, throttle=2.0)
            return
        handler = {'INITIAL_8': self.run_figure8, 'PLAN': self.run_plan,
                   'NAVIGATE': self.run_navigate, 'PROBE_ALIGN': self.run_probe,
                   'PROBE_ADVANCE': self.run_probe, 'NUDGE': self.run_nudge,
                   'IDLE': self.run_idle}.get(self.state)
        if handler is None:
            self.stop()
            return
        # Safety net: an unexpected exception must never kill the node mid-run
        # (rclpy would exit and the robot would just sit there). Stop, log the
        # traceback to the console log, and re-plan on the next tick.
        try:
            handler(now)
        except Exception:
            import traceback
            self.stop()
            self.errors += 1
            self.say(f'[ERROR] in {self.state}: {traceback.format_exc()}', warn=True, throttle=5.0)
            self.event('ERROR', state=self.state)
            self.goal = None
            self.path = []
            self.state = 'PLAN' if self.errors < 50 else 'IDLE'
            self.idle_gen, self.idle_since = self.map_gen, now

    # ---------------------------------------------------------- figure-eight
    def figure8_safe(self, sign):
        clearance = self.P('figure8_min_clearance')
        for deg in range(-180, 180, 12):
            d = self.scan_ray(math.radians(deg))
            if d is None or d < clearance:
                return False
        return self.corridor_clear(math.radians(22 if sign > 0 else -22), 0.35, 0.22)

    def run_figure8(self, now):
        if self.odom_yaw is None:
            self.stop()
            return
        if self.f8_done_seq is not None:
            self.stop()
            if self.map_seq > self.f8_done_seq:      # one fresh /map after the 8
                self.say('Figure-eight complete; exploring')
                self.state = 'PLAN'
            return
        if self.f8_start is None:
            self.f8_start = now
            self.f8_prev_yaw = self.odom_yaw
            self.say('Initial figure-eight')
        delta = wrap(self.odom_yaw - self.f8_prev_yaw)
        self.f8_prev_yaw = self.odom_yaw
        sign = 1.0 if self.f8_lobe == 0 else -1.0
        self.f8_turned += max(0.0, sign * delta)
        if self.f8_turned >= 2 * math.pi - math.radians(8):
            self.f8_lobe += 1
            self.f8_turned = 0.0
            self.stop()
            if self.f8_lobe >= 2:
                self.f8_done_seq = self.map_seq
            return
        if (now - self.f8_start).nanoseconds / 1e9 > self.P('figure8_timeout') or \
                not self.figure8_safe(sign):
            self.say('Figure-eight skipped/stopped (space or time)', warn=True)
            self.stop()
            self.f8_done_seq = self.map_seq
            return
        self.cmd(self.P('figure8_speed'), sign * self.P('figure8_turn_rate'))

    # ------------------------------------------------------------------ PLAN
    def run_plan(self, now):
        self.stop()
        pose = self.pose()
        if pose is None or not self.prepare_map():
            return
        if self.try_breakthrough(pose, now):
            return
        sel = self.select_goal(pose)
        if sel is not None:
            cell, cells, label = sel
            self.start_navigation(cell, cells, label, pose, now)
            return
        probe = self.choose_probe(pose, self.P('probe_min_gain'))
        if probe is not None and self.begin_probe(probe, pose, now, False, None):
            return
        if self.map_stale(now) and self.start_nudge(now, 'nothing reachable on stale map'):
            return
        self.say('[IDLE] nothing reachable; waiting for the map to change')
        self.state = 'IDLE'
        self.idle_gen = self.map_gen
        self.idle_since = now

    def run_idle(self, now):
        self.stop()
        if self.map_gen != self.idle_gen or (now - self.idle_since).nanoseconds > 15e9:
            self.state = 'PLAN'

    def map_stale(self, now):
        if self.map_change_time is None:
            return True
        return (now - self.map_change_time).nanoseconds / 1e9 >= self.P('map_stale_time')

    # -------------------------------------------------------------- NAVIGATE
    def start_navigation(self, cell, cells, label, pose, now):
        self.goal = self.c2w(cell)
        self.goal_kind = label
        self.path_cells = cells
        self.path = [self.c2w(c) for c in self.simplify(cells)]
        self.seg = 0
        self.progress_pos, self.progress_time = pose[:2], now
        self.rot_blocked_since = None
        self.replanned = False
        self.blocked_since = None
        self.counts['goals'] += 1
        self.event('GOAL', goal=self.goal, tier=label, path_m=round(self.path_len(cells), 2))
        self.publish_path()
        self.publish_marker(self.goal_pub, 'goal', Marker.SPHERE, self.goal)
        self.state = 'NAVIGATE'

    def fail_goal(self, reason):
        self.stop()
        if self.goal is not None:
            self.bad_goals[tuple(self.goal)] = self.map_gen
        self.counts['goal_fail'] += 1
        self.event('GOAL_FAIL', goal=self.goal, reason=reason)
        self.say(f'[GOAL FAIL] {reason}', warn=True)
        self.goal = None
        self.path = []
        self.publish_path()
        self.state = 'PLAN'

    def path_project(self, p):
        """Closest point on path from current segment on: (segment, arc length s)."""
        s_acc = sum(math.hypot(self.path[k + 1][0] - self.path[k][0],
                               self.path[k + 1][1] - self.path[k][1]) for k in range(self.seg))
        best = (1e9, self.seg, s_acc)
        for k in range(self.seg, min(len(self.path) - 1, self.seg + 4)):
            a, b = self.path[k], self.path[k + 1]
            vx, vy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(vx, vy)
            t = 0.0 if L < 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / (L * L)))
            d = math.hypot(p[0] - a[0] - t * vx, p[1] - a[1] - t * vy)
            if d < best[0] - 1e-6:
                best = (d, k, s_acc + t * L)
            s_acc += L
        return best[1], best[2]

    def path_point(self, s):
        acc = 0.0
        for a, b in zip(self.path, self.path[1:]):
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            if acc + L >= s:
                t = 0.0 if L < 1e-9 else (s - acc) / L
                return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            acc += L
        return self.path[-1]

    def lookahead_target(self, pose):
        if len(self.path) < 2:
            return self.path[-1] if self.path else None
        self.seg, s0 = self.path_project(pose[:2])
        L = self.P('pursuit_lookahead')
        for la in (L, 0.75 * L, 0.5 * L, 0.3 * L, 0.15):
            pt = self.path_point(s0 + la)
            if self.segment_clear(pose, pt):
                return pt
        return None

    def run_navigate(self, now):
        pose = self.pose()
        if pose is None or self.goal is None or not self.prepare_map():
            self.stop()
            return
        # goal swallowed by the updated map?
        if not self.safe(self.w2c(*self.goal)):
            self.fail_goal('goal no longer reachable in updated map')
            return
        dist_goal = math.hypot(self.goal[0] - pose[0], self.goal[1] - pose[1])
        if dist_goal <= self.P('goal_tolerance'):
            self.stop()
            self.counts['arrivals'] += 1
            self.event('ARRIVED', goal=self.goal, tier=self.goal_kind)
            self.bad_goals[tuple(self.goal)] = self.map_gen    # visited: don't re-pick at once
            self.bt_armed, self.bt_pos, self.bt_goal = True, pose[:2], self.goal
            self.goal = None
            self.path = []
            self.publish_path()
            self.state = 'PLAN'
            return
        # progress watchdog
        if math.hypot(pose[0] - self.progress_pos[0], pose[1] - self.progress_pos[1]) > 0.10:
            self.progress_pos, self.progress_time = pose[:2], now
        elif (now - self.progress_time).nanoseconds / 1e9 > self.P('stuck_timeout'):
            self.fail_goal('no progress')
            return
        target = self.lookahead_target(pose)
        if target is None:
            # Typically right after a probe ended close to a wall corner: every
            # first segment would approach some return. Back off straight (more
            # clearance) for up to 3 s before re-planning / giving up.
            if self.blocked_since is None:
                self.blocked_since = now
            if (now - self.blocked_since).nanoseconds < 3e9 and self.escape():
                return
            self.stop()
            if not self.replanned and self.replan_around_scan(pose, now):
                return
            self.fail_goal('path blocked')
            return
        self.blocked_since = None
        dx, dy = target[0] - pose[0], target[1] - pose[1]
        alpha = wrap(math.atan2(dy, dx) - pose[2])
        if abs(alpha) > math.radians(self.P('rotate_in_place_deg')):
            if self.turn(float(np.clip(1.5 * alpha, -self.P('pursuit_max_w'), self.P('pursuit_max_w')))):
                if self.rotation_clear():
                    self.rot_blocked_since = None
                return
            if self.rot_blocked_since is None:
                self.rot_blocked_since = now
            elif (now - self.rot_blocked_since).nanoseconds > 5e9:
                self.fail_goal('cannot turn or back off')
            return
        front = self.front_range()
        if front is not None and front <= self.P('front_stop_distance') and abs(alpha) < math.radians(30):
            self.stop()
            if not self.replanned and self.replan_around_scan(pose, now):
                return
            self.fail_goal('obstacle ahead')
            return
        v = min(self.P('pursuit_speed'), 0.6 * dist_goal + 0.04) * max(0.4, math.cos(alpha))
        curv = 2.0 * math.sin(alpha) / max(1e-3, math.hypot(dx, dy))
        w = v * curv
        w_max = self.P('pursuit_max_w')
        if abs(w) > w_max:
            v, w = w_max / abs(curv), math.copysign(w_max, w)
        self.cmd(max(0.03, v), w)

    def replan_around_scan(self, pose, now):
        """One A* re-plan to the same goal with live LiDAR returns inflated in."""
        self.replanned = True
        mask = self.passable.copy()
        r = max(1, math.ceil(self.P('inflation_radius') / self.res))
        c, s = math.cos(pose[2]), math.sin(pose[2])
        for bx, by in self.scan_points_base(2.5):
            cell = self.w2c(pose[0] + c * bx - s * by, pose[1] + s * bx + c * by)
            if cell is None:
                continue
            mask[max(0, cell[1] - r):cell[1] + r + 1, max(0, cell[0] - r):cell[0] + r + 1] = False
        cells = self.astar(self.w2c(pose[0], pose[1]), self.w2c(*self.goal), mask)
        if cells is None:
            return False
        self.path_cells = cells
        self.path = [self.c2w(cc) for cc in self.simplify(cells)]
        self.seg = 0
        self.event('REPLAN', goal=self.goal)
        self.publish_path()
        return True

    # ----------------------------------------------------------------- PROBE
    def probe_unknown_gain(self, heading, origin):
        score = 0
        reach = min(self.P('information_radius') + 0.6, self.range_max - 0.3)
        for off in (-0.2, -0.1, 0.0, 0.1, 0.2):
            h = heading + off
            for step in range(2, int(reach / 0.08) + 1):
                c = self.w2c(origin[0] + step * 0.08 * math.cos(h), origin[1] + step * 0.08 * math.sin(h))
                if c is None:
                    break
                v = self.grid[c[1], c[0]]
                if v > 0:
                    break
                if v == -1:
                    score += 1
        return score

    def probe_map_clear(self, origin, heading, distance):
        """Never cross a KNOWN wall (unknown allowed) within the probe capsule."""
        cl = self.P('probe_clearance')
        nx = max(1, int(math.ceil(distance / (self.res * 0.5))))
        ny = max(1, int(math.ceil(cl / self.res)))
        px, py = -math.sin(heading), math.cos(heading)
        for i in range(nx + 1):
            r = distance * i / nx
            cx, cy = origin[0] + r * math.cos(heading), origin[1] + r * math.sin(heading)
            for j in range(-ny, ny + 1):
                c = self.w2c(cx + cl * j / ny * px, cy + cl * j / ny * py)
                if c is not None and self.grid[c[1], c[0]] > 0:
                    return False
        return True

    def probe_blacklisted(self, x, y, heading):
        return any(f['n'] >= 2 and self.map_gen <= f['gen'] + 2
                   and math.hypot(f['x'] - x, f['y'] - y) < 0.5
                   and abs(wrap(f['heading'] - heading)) < math.radians(30)
                   for f in self.probe_fails)

    def choose_probe(self, pose, min_gain):
        x, y, yaw = pose
        horizon = self.P('probe_horizon')
        best = None
        for deg in range(-180, 180, 10):
            rel = math.radians(deg)
            heading = wrap(yaw + rel)
            if self.probe_blacklisted(x, y, heading):
                continue
            if not self.corridor_clear(rel, horizon, self.P('probe_clearance')):
                continue
            if not self.probe_map_clear((x, y), heading, horizon):
                continue
            gain = self.probe_unknown_gain(heading, (x, y))
            if gain < min_gain:
                continue
            value = gain - 3.0 * abs(rel)
            if best is None or value > best[0]:
                best = (value, heading, gain)
        return best

    def begin_probe(self, choice, pose, now, breakthrough, goal):
        _, heading, gain = choice
        self.probe_heading = heading
        self.probe_origin = pose[:2]
        self.probe_start = now
        self.probe_gen = self.map_gen
        self.probe_reaims = 0
        self.probe_is_breakthrough = breakthrough
        self.probe_goal = goal
        self.counts['probes'] += 1
        self.event('PROBE', heading_deg=round(math.degrees(heading), 1), gain=gain,
                   breakthrough=breakthrough)
        self.say(f'[{"BREAKTHROUGH" if breakthrough else "PROBE"}] '
                               f'heading {math.degrees(heading):.0f} deg, unknown gain {gain}')
        self.publish_marker(self.probe_pub, 'probe', Marker.ARROW, pose[:2], heading, (0.1, 0.7, 1.0))
        self.state = 'PROBE_ALIGN'
        return True

    def try_breakthrough(self, pose, now):
        armed = self.bt_armed and self.bt_pos is not None and \
            math.hypot(pose[0] - self.bt_pos[0], pose[1] - self.bt_pos[1]) <= 0.4
        goal = self.bt_goal if armed else None
        self.bt_armed = False
        min_gain = self.P('breakthrough_min_gain') if armed else self.P('breakthrough_local_gain')
        probe = self.choose_probe(pose, min_gain)
        if probe is None:
            return False
        self.counts['breakthroughs'] += 1
        return self.begin_probe(probe, pose, now, True, goal)

    def end_probe(self, now, pose, ok, travelled, reason):
        self.stop()
        self.publish_marker(self.probe_pub, 'probe', Marker.ARROW)
        if not ok:
            self.counts['probe_fail'] += 1
            for f in self.probe_fails:
                if math.hypot(f['x'] - pose[0], f['y'] - pose[1]) < 0.5 and \
                        abs(wrap(f['heading'] - self.probe_heading)) < math.radians(25):
                    f['n'] += 1
                    f['gen'] = self.map_gen
                    break
            else:
                self.probe_fails.append({'x': pose[0], 'y': pose[1], 'heading': self.probe_heading,
                                         'gen': self.map_gen, 'n': 1})
                self.probe_fails = self.probe_fails[-40:]
            if self.probe_is_breakthrough and self.probe_goal is not None:
                self.bad_goals[tuple(self.probe_goal)] = self.map_gen
        elif self.probe_is_breakthrough and travelled >= 0.30:
            self.bt_armed, self.bt_pos, self.bt_goal = True, pose[:2], self.probe_goal   # keep pushing
        self.event('PROBE_END', ok=ok, travelled=round(travelled, 2), reason=reason)
        self.say(f'[PROBE END] {reason}, {travelled:.2f} m')
        self.state = 'PLAN'

    def probe_reaim(self, pose):
        if self.probe_reaims >= self.P('probe_max_reaims'):
            return False
        horizon, cl = self.P('probe_horizon'), self.P('probe_clearance')
        for k in sorted(range(-8, 9), key=abs):
            if k == 0:
                continue
            heading = wrap(self.probe_heading + math.radians(5 * k))
            rel = wrap(heading - pose[2])
            if (self.corridor_clear(rel, horizon, cl) and self.probe_map_clear(pose[:2], heading, horizon)
                    and self.probe_unknown_gain(heading, pose[:2]) >= self.P('probe_min_gain')):
                self.probe_reaims += 1
                self.probe_heading = heading
                self.publish_marker(self.probe_pub, 'probe', Marker.ARROW, pose[:2], heading, (0.1, 0.7, 1.0))
                return True
        return False

    def run_probe(self, now):
        pose = self.pose()
        if pose is None:
            self.stop()
            return
        travelled = math.hypot(pose[0] - self.probe_origin[0], pose[1] - self.probe_origin[1])
        if (now - self.probe_start).nanoseconds / 1e9 > 25.0:
            self.end_probe(now, pose, travelled >= 0.3, travelled, 'time limit')
            return
        err = wrap(self.probe_heading - pose[2])
        if self.state == 'PROBE_ALIGN':
            if abs(err) > math.radians(7):
                if not self.turn(float(np.clip(1.3 * err, -0.5, 0.5))):
                    self.end_probe(now, pose, False, travelled, 'cannot turn')
                return
            self.state = 'PROBE_ADVANCE'
            return
        horizon = self.P('probe_horizon')
        if not (self.corridor_clear(err, horizon, self.P('probe_clearance'))
                and self.probe_map_clear(pose[:2], self.probe_heading, horizon)):
            if self.probe_reaim(pose):
                return
            self.end_probe(now, pose, travelled >= 0.3, travelled, 'blocked')
            return
        # end on a map change only once SLAM's travel threshold is passed,
        # otherwise every 0.3 m costs a stop + re-plan for nothing new.
        if travelled >= self.P('probe_max_distance') or \
                (self.map_gen != self.probe_gen and travelled >= self.P('min_goal_distance')):
            self.end_probe(now, pose, True, travelled, 'done')
            return
        if abs(err) > math.radians(25):
            self.turn(float(np.clip(err, -0.4, 0.4)))
        else:
            self.cmd(self.P('probe_speed'), float(np.clip(1.0 * err, -0.3, 0.3)))

    # ----------------------------------------------------------------- NUDGE
    def start_nudge(self, now, reason):
        if self.odom_yaw is None:
            return False
        if self.nudge_gen != self.map_gen:
            self.nudge_gen, self.nudge_count = self.map_gen, 0
        if self.nudge_count >= self.P('max_nudges_per_map') or not self.rotation_clear():
            return False
        self.nudge_count += 1
        self.nudge_phase, self.nudge_turned = 0, 0.0
        self.nudge_prev_yaw = self.odom_yaw
        self.nudge_t0 = now
        self.nudge_start_gen = self.map_gen
        self.counts['nudges'] += 1
        self.event('NUDGE', reason=reason)
        self.say(f'[NUDGE] {reason}')
        self.state = 'NUDGE'
        return True

    def run_nudge(self, now):
        if self.map_gen != self.nudge_start_gen or (now - self.nudge_t0).nanoseconds > 20e9:
            self.stop()
            self.state = 'PLAN'
            return
        if self.nudge_phase < 2:
            delta = wrap(self.odom_yaw - self.nudge_prev_yaw)
            self.nudge_prev_yaw = self.odom_yaw
            sign = 1.0 if self.nudge_phase == 0 else -1.0
            self.nudge_turned += max(0.0, sign * delta)
            if self.nudge_turned >= self.P('nudge_angle'):
                self.nudge_phase += 1
                self.nudge_turned = 0.0
                self.stop()
                if self.nudge_phase == 2:
                    self.nudge_wait = now
                return
            if not self.turn(sign * 0.35):
                self.nudge_phase, self.nudge_wait = 2, now
            return
        self.stop()
        if (now - self.nudge_wait).nanoseconds / 1e9 >= self.P('nudge_map_wait'):
            self.state = 'PLAN'

    # ------------------------------------------------------------- shutdown
    def save_logs(self):
        if self.logs_saved:
            return
        self.logs_saved = True
        try:
            folder, tag = self.log_folder, self.log_tag
            os.makedirs(folder, exist_ok=True)
            g = self.grid
            summary = {
                'version': VERSION,
                'elapsed_s': round((self.get_clock().now() - self.t_start).nanoseconds / 1e9, 1),
                'counts': self.counts,
                'params': {k: self.P(k) for k in ('inflation_radius', 'rotation_collision_radius',
                                                   'min_goal_distance', 'pursuit_speed',
                                                   'breakthrough_local_gain')},
                'map_cells': {'known': int(np.count_nonzero(g != -1)),
                              'free': int(np.count_nonzero(g == 0))} if g is not None else {},
            }
            with open(os.path.join(folder, f'task1_{tag}_summary.json'), 'w') as f:
                json.dump(summary, f, indent=2)
            with open(os.path.join(folder, f'task1_{tag}_events.jsonl'), 'w') as f:
                for e in self.events:
                    f.write(json.dumps(e) + '\n')
        except Exception as e:  # never crash on shutdown
            self.get_logger().warn(f'log save failed: {e}')
        if self.console is not None:
            try:
                self.console.close()
            except OSError:
                pass
            self.console = None

    def destroy_node(self):
        self.save_logs()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = Task1()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cmd_pub.publish(Twist())   # leave the robot stopped
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
