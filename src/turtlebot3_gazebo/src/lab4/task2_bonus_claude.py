#!/usr/bin/env python3
"""
ME597 Final Project - Task 2 BONUS: local path replanning with RRT* (or RRT),
plus avoidance of moving obstacles.

  global planner  : A* on an inflated copy of the Task 1 map (+ line-of-sight smoothing)
  path tracking   : pure pursuit
  perception      : laser hits that are not on the static map are "new" obstacles.
                    - ray clearing keeps the obstacle layer to what is there *now*
                    - new points are clustered and tracked -> position + velocity per obstacle
                    - the straight lanes moving obstacles shuttle along are learned online
  static obstacle : blocks the global path -> LOCAL RRT* (default) from the robot to a rejoin
                    point on the global path past the obstacle, spliced into the path
  moving obstacle : predicted (incl. bouncing at learned lane ends) to cross the robot's next
                    seconds of path -> DWA with the predicted obstacle trajectories
  fallback        : full A* replan, back off + replan, stall detection

Choose the local planner with the ROS parameter `local_planner` ("rrt_star" | "rrt"):
  ros2 run turtlebot3_gazebo task2_bonus --ros-args -p local_planner:=rrt

Topics
  sub  /map, /move_base_simple/goal, /scan, /amcl_pose, TF map -> base_footprint
  pub  /cmd_vel, /global_plan (followed path), /local_plan (raw RRT/RRT* path or DWA trajectory),
       /rrt_tree (visualization_msgs/Marker of the last search tree)
"""

import math
import os
import time
import heapq

import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from tf2_ros import Buffer, TransformListener


# ----------------------------------------------------------------------------
# Tunable parameters
# ----------------------------------------------------------------------------
STATIC_AVOIDANCE = 'rrt_star'  # how static unmapped obstacles are handled: 'rrt_star' | 'rrt' | 'dwa'

# Robot geometry (Turtlebot3 Waffle). base_footprint sits on the wheel axle;
# footprint spans x in [-0.205, 0.077], y in [-0.155, 0.155].
LIDAR_X = -0.064          # lidar offset from base_footprint (m)
ROBOT_RADIUS = 0.21       # circle around the lidar that covers the footprint (m)
DWA_CIRCLES = (-0.135, 0.007)  # DWA uses two circles along the body (x offsets from base_footprint) ...
DWA_CIRCLE_R = 0.17       # ... of this radius: tighter than one big circle at the sides

# Global planning
INFLATE = 0.30            # cells closer than this to an obstacle are not allowed (m)
SMOOTH_INFLATE = 0.35     # stricter check used when shortcutting the A* path (m)
SAFE_DIST = 0.60          # A* prefers to stay this far from walls (m)
WALL_WEIGHT = 2.0         # strength of that preference
PATH_SPACING = 0.05       # spacing of the densified path (m)

# Pure pursuit
V_MAX = 0.24              # waffle max is 0.26 m/s
W_MAX = 1.5               # rad/s
LOOKAHEAD = 0.40          # m
ROTATE_IN_PLACE = 0.9     # rad: rotate on the spot above this heading error
GOAL_TOL = 0.12           # m
ACC_V = 0.8               # m/s^2 (command ramp)

# Obstacle layer (unmapped obstacles)
KNOWN_TOL = 0.20          # laser hit farther than this from the static map = new obstacle (m)
NEW_OBS_RANGE = 3.0       # ignore new-obstacle hits farther than this (m)
DYN_HIT = 0.6             # layer increment per scan hit
DYN_THRESH = 0.5          # layer value considered occupied
DYN_DECAY = 0.97          # per control tick (20 Hz); ray clearing does most of the forgetting
RAY_CLEAR_MARGIN = 0.15   # clear cells along each beam up to this short of the hit (m)
FREE_BEAM_RANGE = 3.0     # beams with no return clear this far (m)
BLOCK_CHECK_DIST = 1.2    # look this far ahead along the path for blockage (m)
BLOCK_CLEAR = 0.22        # path point closer than this to an obstacle = blocked (m)
DYN_INFLATE_MIN = 0.24    # second-try inflation around unmapped obstacles (m)

# Obstacle tracking (moving obstacles)
CLUSTER_GAP = 0.25        # consecutive laser points farther apart start a new cluster (m)
CLUSTER_MIN_PTS = 3
CENTRE_PUSH = 0.08         # we only see the near side: push the cluster centre back by this (m)
OBS_MIN_R = 0.20          # minimum obstacle radius (m) (the laser only sees the near side)
TRACK_GATE = 0.7          # association distance (m)
TRACK_TIMEOUT = 1.0       # drop tracks not seen for this long (s)
VEL_ALPHA = 0.4           # velocity low-pass factor
V_OBS_MAX = 0.8           # clamp on estimated obstacle speed (m/s)
MOVING_ON = 0.12          # speed above which a track is "moving" (m/s)
MOVING_OFF = 0.06         # ... and below which it is static again (hysteresis)
TRACK_MIN_HITS = 4
PRED_T = 4.0              # predict moving obstacles this far ahead (s)
PRED_DT = 0.2
V_NOMINAL = 0.20          # assumed robot speed along the path for the prediction (m/s)
THREAT_MARGIN = 0.15      # extra clearance for a predicted conflict (m)
CALM_TIME = 0.6           # no threat for this long -> leave moving-obstacle mode (s)
LANE_TOL = 0.30           # a mover within this of a learned lane's line belongs to it (m)
LANE_MIN_LEN = 0.8        # lane is used for prediction once it is this long (m)
LANE_COST_DIST = 0.6      # A* avoids driving within this of a learned lane ... (m)
LANE_WEIGHT = 6.0         # ... with this extra cost per cell (crossing it is still fine)
STALL_TIME = 25.0         # no 0.3 m of progress toward the goal for this long -> replan, ... (s)
STALL_LANE_SCALE = 3.0    # ... each time weighting the moving-obstacle lanes this much more

# DWA
DWA_T = 2.0               # prediction horizon (s)
DWA_DT = 0.1              # integration step (s)
DWA_WIN = 0.25            # dynamic window = current cmd +/- acc * DWA_WIN
DWA_ACC_V = 0.8
DWA_ACC_W = 4.0
DWA_NV = 7
DWA_NW = 15
DWA_V_REVERSE = -0.20     # reversing allowed when dodging a moving obstacle (m/s)
DWA_ACC_V_DODGE = 1.5     # larger window when dodging a moving obstacle (m/s^2)
DWA_HOLD = 2.0            # after a rollout, assume we stop there this long while movers keep going (s)
MOVER_MARGIN = 0.06       # extra clearance kept from moving obstacles (m)
DWA_SAFETY = 0.04         # minimum clearance along a trajectory (m)
DWA_W_GOAL = 1.0
DWA_W_HEAD = 0.3
DWA_W_CLEAR = 0.6
DWA_W_SPEED = 0.35
DWA_W_PATH = 1.5          # (moving-obstacle mode) stay near the path: wait rather than detour wide
DWA_CLEAR_CAP = 0.5
DWA_LOOKAHEAD = 0.8       # DWA target sits this far down the path (pushed past the obstacle) (m)
AVOID_RADIUS = 1.0        # DWA drives while an unmapped obstacle is this close (m)
REJOIN_TOL = 0.25         # back to pure pursuit when this close to the path (m)
DWA_TIMEOUT = 25.0        # s, hard cap; real stalls are caught by the no-progress watchdog
DWA_STUCK = 1.5           # s with no admissible trajectory -> recovery

# Local RRT / RRT* (used when STATIC_AVOIDANCE is 'rrt_star' or 'rrt')
REJOIN_AFTER = 0.6        # rejoin the global path this far past the last blocked point (m)
RRT_MARGIN = 1.5          # sampling window = bounding box of start/rejoin + margin (m)
RRT_STEP = 0.30           # steer distance (m)
RRT_GOAL_BIAS = 0.10
RRT_GOAL_TOL = 0.30       # connect to the rejoin point from this close (m)
RRT_RADIUS_MAX = 1.0      # cap on the RRT* neighbourhood radius (m)
RRT_MAX_ITER = 3000
RRT_TIME = 0.35           # s, planning budget (RRT* keeps improving until then)
RRT_SMOOTH = False        # shortcut-smooth the RRT* path (RRT is always smoothed)
REPLAN_COOLDOWN = 1.0     # s between local replans

# Recovery / watchdog
BACKUP_TIME = 1.2         # s
BACKUP_SPEED = -0.08      # m/s
NO_PROGRESS_TIME = 10.0   # s
NO_PROGRESS_DIST = 0.10   # m

CONTROL_DT = 0.05         # 20 Hz


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def wrap_arr(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def rot(x, y, a):
    c, s = math.cos(a), math.sin(a)
    return c * x - s * y, s * x + c * y


def to_map(pts, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + c * pts[:, 0] - s * pts[:, 1],
                     pose[1] + s * pts[:, 0] + c * pts[:, 1]], axis=1)


def to_robot(pts, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = pts[:, 0] - pose[0], pts[:, 1] - pose[1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)


# ----------------------------------------------------------------------------
# Grid map + obstacle layer
# ----------------------------------------------------------------------------
class GridMap:
    def __init__(self, occ, res, ox, oy):
        """occ: int array (rows=y, cols=x) in ROS OccupancyGrid order, -1 unknown."""
        self.res, self.ox, self.oy = float(res), float(ox), float(oy)
        self.h, self.w = occ.shape
        self.static_obst = (occ >= 50) | (occ < 0)      # unknown counts as obstacle
        self.static_dist = self._dist(self.static_obst)
        self.dyn = np.zeros((self.h, self.w), np.float32)
        self.lane_cost = np.zeros((self.h, self.w), np.float32)

    def set_lane_cost(self, lanes, scale=1.0):
        """Extra A* cost near the learned paths of moving obstacles."""
        self.lane_cost[:] = 0.0
        if not lanes:
            return
        ys, xs = np.mgrid[0:self.h, 0:self.w]
        X, Y = self.g2w(ys, xs)
        for L in lanes:
            a = L.c + (L.smin - 0.2) * L.u
            b = L.c + (L.smax + 0.2) * L.u
            ab = b - a
            tt = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / float(np.dot(ab, ab)), 0.0, 1.0)
            d = np.hypot(X - (a[0] + tt * ab[0]), Y - (a[1] + tt * ab[1]))
            self.lane_cost += scale * LANE_WEIGHT * np.clip((LANE_COST_DIST - d) / LANE_COST_DIST, 0.0, 1.0)

    def _dist(self, obst):
        free = (~obst).astype(np.uint8)
        return cv2.distanceTransform(free, cv2.DIST_L2, 5).astype(np.float32) * self.res

    # coordinates -----------------------------------------------------------
    def w2g(self, x, y):
        c = np.floor((np.asarray(x) - self.ox) / self.res).astype(int)
        r = np.floor((np.asarray(y) - self.oy) / self.res).astype(int)
        return r, c

    def g2w(self, r, c):
        return (self.ox + (np.asarray(c) + 0.5) * self.res,
                self.oy + (np.asarray(r) + 0.5) * self.res)

    def inside(self, r, c):
        return (r >= 0) & (r < self.h) & (c >= 0) & (c < self.w)

    def static_dist_at(self, pts):
        """Distance (m) from each world point to the nearest mapped obstacle (0 outside)."""
        r, c = self.w2g(pts[:, 0], pts[:, 1])
        ok = self.inside(r, c)
        out = np.zeros(len(pts), np.float32)
        out[ok] = self.static_dist[r[ok], c[ok]]
        return out

    # obstacle layer --------------------------------------------------------
    def decay(self):
        self.dyn *= DYN_DECAY

    def mark(self, pts):
        if len(pts) == 0:
            return
        r, c = self.w2g(pts[:, 0], pts[:, 1])
        ok = self.inside(r, c)
        np.add.at(self.dyn, (r[ok], c[ok]), DYN_HIT)
        np.minimum(self.dyn, 1.0, out=self.dyn)

    def clear_rays(self, origin, ends):
        """Zero the obstacle layer along each beam from origin to ends (N, 2)."""
        if len(ends) == 0:
            return
        L = np.hypot(ends[:, 0] - origin[0], ends[:, 1] - origin[1])
        n = int(L.max() / (0.7 * self.res)) + 2
        s = np.linspace(0.0, 1.0, n)
        xs = origin[0] + (ends[:, 0:1] - origin[0]) * s[None, :]
        ys = origin[1] + (ends[:, 1:2] - origin[1]) * s[None, :]
        r, c = self.w2g(xs.ravel(), ys.ravel())
        ok = self.inside(r, c)
        self.dyn[r[ok], c[ok]] = 0.0

    def clear_disk(self, p, radius):
        r0, c0 = self.w2g(p[0], p[1])
        k = int(math.ceil(radius / self.res))
        rr, cc = np.mgrid[r0 - k:r0 + k + 1, c0 - k:c0 + k + 1]
        m = self.inside(rr, cc) & ((rr - r0) ** 2 + (cc - c0) ** 2 <= k * k)
        self.dyn[rr[m], cc[m]] = 0.0

    def dyn_points(self):
        r, c = np.nonzero(self.dyn > DYN_THRESH)
        if len(r) == 0:
            return np.zeros((0, 2))
        x, y = self.g2w(r, c)
        return np.stack([x, y], axis=1)

    # planning layers ------------------------------------------------------
    def layers(self, use_dyn, dyn_inflate=INFLATE):
        dist = self.static_dist
        blocked = dist < INFLATE
        strict = dist < SMOOTH_INFLATE
        if use_dyn and np.any(self.dyn > DYN_THRESH):
            ddist = self._dist(self.dyn > DYN_THRESH)
            blocked = blocked | (ddist < dyn_inflate)
            strict = strict | (ddist < dyn_inflate + SMOOTH_INFLATE - INFLATE)
            dist = np.minimum(dist, ddist)
        extra = WALL_WEIGHT * np.clip((SAFE_DIST - dist) / SAFE_DIST, 0.0, 1.0) + self.lane_cost
        return blocked, strict, extra

    def nearest_free(self, blocked, r, c):
        free = np.argwhere(~blocked)
        if len(free) == 0:
            return None
        k = np.argmin((free[:, 0] - r) ** 2 + (free[:, 1] - c) ** 2)
        return int(free[k, 0]), int(free[k, 1])

    def plan(self, start, goal, use_dyn=True, dyn_inflate=INFLATE):
        """A* from start (x, y) to goal (x, y). Returns (M, 2) world points or None."""
        blocked, strict, extra = self.layers(use_dyn, dyn_inflate)
        sr, sc = self.w2g(start[0], start[1])
        gr, gc = self.w2g(goal[0], goal[1])
        if not (self.inside(sr, sc) and self.inside(gr, gc)):
            return None
        goal_moved = False
        if blocked[sr, sc]:
            sr, sc = self.nearest_free(blocked, sr, sc)
        if blocked[gr, gc]:
            gr, gc = self.nearest_free(blocked, gr, gc)
            goal_moved = True
        cells = astar(blocked, extra, (int(sr), int(sc)), (int(gr), int(gc)))
        if cells is None:
            return None
        cells = shortcut(cells, strict)
        xs, ys = self.g2w(np.array([p[0] for p in cells]), np.array([p[1] for p in cells]))
        pts = np.stack([xs, ys], axis=1)
        pts = np.vstack([np.asarray(start, float)[None, :], pts[1:] if len(pts) > 1 else pts])
        if not goal_moved:
            pts[-1] = goal
        return densify(pts, PATH_SPACING)


# ----------------------------------------------------------------------------
# A* and path helpers
# ----------------------------------------------------------------------------
SQ2 = math.sqrt(2.0)
MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, SQ2), (-1, 1, SQ2), (1, -1, SQ2), (1, 1, SQ2)]


def astar(blocked, extra, start, goal):
    h, w = blocked.shape
    blk = blocked.ravel().tolist()
    ext = extra.ravel().tolist()
    s = start[0] * w + start[1]
    g_idx = goal[0] * w + goal[1]
    gr, gc = goal
    g = {s: 0.0}
    parent = {s: -1}
    closed = set()

    def heur(r, c):
        dr, dc = abs(r - gr), abs(c - gc)
        return (dr + dc) + (SQ2 - 2.0) * min(dr, dc)    # octile

    heap = [(heur(*start), 0.0, s)]
    while heap:
        _, gcur, i = heapq.heappop(heap)
        if i in closed:
            continue
        if i == g_idx:
            out = []
            while i != -1:
                out.append(divmod(i, w))
                i = parent[i]
            return out[::-1]
        closed.add(i)
        r, c = divmod(i, w)
        for dr, dc, step in MOVES:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue
            j = nr * w + nc
            if blk[j] or j in closed:
                continue
            ng = gcur + step * (1.0 + ext[j])
            if ng < g.get(j, math.inf):
                g[j] = ng
                parent[j] = i
                heapq.heappush(heap, (ng + heur(nr, nc), ng, j))
    return None


def line_free(blocked, a, b):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 2
    rr = np.rint(np.linspace(a[0], b[0], n)).astype(int)
    cc = np.rint(np.linspace(a[1], b[1], n)).astype(int)
    return not np.any(blocked[rr, cc])


def shortcut(cells, blocked):
    """Greedy line-of-sight smoothing of a grid path."""
    if len(cells) < 3:
        return cells
    out = [cells[0]]
    i = 0
    while i < len(cells) - 1:
        j = i + 1
        k = i + 2
        while k < len(cells) and line_free(blocked, cells[i], cells[k]):
            j = k
            k += 1
        out.append(cells[j])
        i = j
    return out


def densify(pts, spacing):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        d = float(np.hypot(*(b - a)))
        n = max(1, int(math.ceil(d / spacing)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    return np.array(out)


# ----------------------------------------------------------------------------
# DWA (with constant-velocity prediction of moving obstacles)
# ----------------------------------------------------------------------------
def dwa_times():
    """Time grid used for moving obstacles: rollout steps, then DWA_HOLD more seconds."""
    return np.arange(1, int((DWA_T + DWA_HOLD) / DWA_DT) + 1) * DWA_DT


def dwa_control(v0, w0, target, obs, movers=(), allow_reverse=False, path=None):
    """target: (2,) in robot frame. obs: (N, 2) static laser points in robot frame.
    movers: list of (pred (len(dwa_times()), 2), r): predicted moving-obstacle centres in robot frame.
    path: optional (M, 2) nearby path points in robot frame; rollouts that leave it are penalised.
    Returns (v, w, ok, best_trajectory_xy)."""
    v_lo = DWA_V_REVERSE if allow_reverse else 0.0
    acc = DWA_ACC_V_DODGE if allow_reverse else DWA_ACC_V
    nv = DWA_NV + 4 if allow_reverse else DWA_NV
    vs = np.linspace(max(v_lo, v0 - acc * DWA_WIN), min(V_MAX, v0 + acc * DWA_WIN), nv)
    if allow_reverse:
        vs = np.unique(np.append(vs, 0.0 if vs[0] <= 0.0 <= vs[-1] else vs[0]))
    ws = np.linspace(max(-W_MAX, w0 - DWA_ACC_W * DWA_WIN), min(W_MAX, w0 + DWA_ACC_W * DWA_WIN), DWA_NW)
    V, W = np.meshgrid(vs, ws)
    V, W = V.ravel(), W.ravel()
    t = np.arange(1, int(DWA_T / DWA_DT) + 1) * DWA_DT
    th = W[:, None] * t[None, :]
    small = np.abs(W[:, None]) < 1e-3
    Wsafe = np.where(np.abs(W) < 1e-3, 1.0, W)[:, None]
    x = np.where(small, V[:, None] * t, V[:, None] / Wsafe * np.sin(th))
    y = np.where(small, 0.0, V[:, None] / Wsafe * (1.0 - np.cos(th)))
    # footprint = two circles along the body
    circles = [(x + off * np.cos(th), y + off * np.sin(th)) for off in DWA_CIRCLES]

    clear_t = np.full(x.shape, 10.0)                       # clearance per rollout, per step
    if len(obs):
        for cx, cy in circles:
            d = np.hypot(cx[:, :, None] - obs[None, None, :, 0], cy[:, :, None] - obs[None, None, :, 1])
            clear_t = np.minimum(clear_t, d.min(axis=2) - DWA_CIRCLE_R)
    if len(movers):
        # moving obstacles: follow the rollout, then assume we stop at its end for DWA_HOLD
        # seconds while the obstacle keeps going -> never park in an obstacle's way
        t_h = dwa_times()[len(t):]
        clear_e = np.hstack([clear_t, np.full((len(V), len(t_h)), 10.0)])
        for cx, cy in circles:
            cxe = np.hstack([cx, np.repeat(cx[:, -1:], len(t_h), axis=1)])
            cye = np.hstack([cy, np.repeat(cy[:, -1:], len(t_h), axis=1)])
            for pred, r in movers:
                clear_e = np.minimum(clear_e, np.hypot(cxe - pred[None, :, 0], cye - pred[None, :, 1])
                                     - r - DWA_CIRCLE_R - MOVER_MARGIN)
        clear_t = clear_e
    clear = clear_t.min(axis=1)

    ok = clear > DWA_SAFETY
    ok &= np.abs(V) <= np.sqrt(2.0 * DWA_ACC_V * np.maximum(clear, 0.0)) + 1e-6    # can still brake
    ex, ey, eth = x[:, -1], y[:, -1], th[:, -1]
    goal_d = np.hypot(target[0] - ex, target[1] - ey)
    head = np.abs(wrap_arr(np.arctan2(target[1] - ey, target[0] - ex) - eth)) / math.pi
    score = (-DWA_W_GOAL * goal_d - DWA_W_HEAD * head
             + DWA_W_CLEAR * np.clip(clear, 0, DWA_CLEAR_CAP) / DWA_CLEAR_CAP
             + DWA_W_SPEED * V / V_MAX)
    if path is not None and len(path):
        mid = x.shape[1] // 2
        dev = np.zeros(len(V))
        for k in (mid, -1):
            dev = np.maximum(dev, np.min(np.hypot(x[:, k:k + 1 if k != -1 else None] - path[None, :, 0],
                                                  y[:, k:k + 1 if k != -1 else None] - path[None, :, 1]), axis=1))
        score -= DWA_W_PATH * dev
    if not np.any(ok):
        if not len(movers):
            return 0.0, 0.0, False, None
        # something is coming at us and nothing is fully safe: keep the most clearance
        k = int(np.argmax(clear + 0.01 * score))
        return float(V[k]), float(W[k]), True, np.stack([x[k], y[k]], axis=1)
    score[~ok] = -np.inf
    k = int(np.argmax(score))
    return float(V[k]), float(W[k]), True, np.stack([x[k], y[k]], axis=1)


# ----------------------------------------------------------------------------
# RRT / RRT*
# ----------------------------------------------------------------------------
def rrt_plan(is_free, seg_free, start, goal, lo, hi, star=True, rng=None):
    """Plan from start to goal (world (2,) arrays) inside the box [lo, hi].
    is_free(p) / seg_free(a, b): collision checks against the inflated grid.
    Returns (path (M, 2) or None, tree edges (K, 2, 2))."""
    rng = np.random.default_rng() if rng is None else rng
    N = RRT_MAX_ITER + 1
    nodes = np.zeros((N, 2))
    cost = np.zeros(N)
    parent = np.full(N, -1, dtype=int)
    children = [[] for _ in range(N)]
    nodes[0] = start
    n = 1
    area = float(np.prod(hi - lo))
    gamma = 2.0 * math.sqrt(1.5) * math.sqrt(area / math.pi)     # RRT* constant for 2D
    best, best_cost = -1, math.inf
    t0 = time.time()

    for _ in range(RRT_MAX_ITER):
        if time.time() - t0 > RRT_TIME:
            break
        if not star and best >= 0:
            break                                   # plain RRT: first solution wins
        sample = goal if rng.random() < RRT_GOAL_BIAS else rng.uniform(lo, hi)
        d_all = np.hypot(nodes[:n, 0] - sample[0], nodes[:n, 1] - sample[1])
        i_near = int(np.argmin(d_all))
        L = d_all[i_near]
        if L < 1e-6:
            continue
        new = nodes[i_near] + (sample - nodes[i_near]) * min(1.0, RRT_STEP / L)
        if not is_free(new) or not seg_free(nodes[i_near], new):
            continue

        par = i_near
        c_new = cost[i_near] + float(np.hypot(*(new - nodes[i_near])))
        near = np.zeros(0, dtype=int)
        if star:
            # choose the best parent among neighbours
            r = max(min(RRT_RADIUS_MAX, gamma * math.sqrt(math.log(n + 1) / (n + 1))), RRT_STEP * 1.1)
            dn = np.hypot(nodes[:n, 0] - new[0], nodes[:n, 1] - new[1])
            near = np.nonzero(dn < r)[0]
            for k in near[np.argsort(cost[near] + dn[near])]:
                if cost[k] + dn[k] >= c_new:
                    break
                if seg_free(nodes[k], new):
                    par, c_new = int(k), cost[k] + dn[k]
                    break

        nodes[n], cost[n], parent[n] = new, c_new, par
        children[par].append(n)

        if star:
            # rewire neighbours through the new node if that is cheaper
            for k in near:
                if k == par:
                    continue
                c_k = c_new + dn[k]
                if c_k < cost[k] - 1e-9 and seg_free(new, nodes[k]):
                    children[parent[k]].remove(k)
                    parent[k] = n
                    children[n].append(int(k))
                    delta = c_k - cost[k]
                    stack = [int(k)]
                    while stack:                    # push the cost change down the subtree
                        q = stack.pop()
                        cost[q] += delta
                        stack.extend(children[q])

        dg = float(np.hypot(*(goal - new)))
        if dg < RRT_GOAL_TOL and seg_free(new, goal) and c_new + dg < best_cost:
            best, best_cost = n, c_new + dg
        n += 1

    if star and best >= 0:
        # rewiring may have changed costs: pick the cheapest goal connection again
        dg = np.hypot(nodes[:n, 0] - goal[0], nodes[:n, 1] - goal[1])
        for k in np.argsort(cost[:n] + dg):
            if dg[k] < RRT_GOAL_TOL and seg_free(nodes[k], goal):
                best = int(k)
                break

    edges = np.stack([nodes[parent[1:n]], nodes[1:n]], axis=1) if n > 1 else np.zeros((0, 2, 2))
    if best < 0:
        return None, edges
    path = [goal]
    k = best
    while k != -1:
        path.append(nodes[k])
        k = parent[k]
    return np.array(path[::-1]), edges


def shortcut_world(pts, seg_free):
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not seg_free(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return np.array(out)


# ----------------------------------------------------------------------------
# Obstacle tracking
# ----------------------------------------------------------------------------
class Track:
    def __init__(self, p, r, t):
        self.p = np.array(p, float)
        self.v = np.zeros(2)
        self.r = r
        self.last = t
        self.hits = 1
        self.moving = False
        self.lane = None

    def predict(self, t):
        return self.p + self.v * (t - self.last)

    def future(self, taus):
        """Predicted world positions (len(taus), 2) after taus seconds. Constant velocity,
        but along the learned lane and bouncing at ends where we have seen it turn around."""
        L = self.lane
        if L is None or not L.ready():
            return self.p[None, :] + self.v[None, :] * taus[:, None]
        s0 = float(np.dot(self.p - L.c, L.u))
        off = self.p - (L.c + s0 * L.u)
        s = s0 + float(np.dot(self.v, L.u)) * taus
        hi = None if L.hi_pt is None else float(np.dot(L.hi_pt - L.c, L.u))
        lo = None if L.lo_pt is None else float(np.dot(L.lo_pt - L.c, L.u))
        for _ in range(2):
            if hi is not None:
                s = np.where(s > hi, 2.0 * hi - s, s)
            if lo is not None:
                s = np.where(s < lo, 2.0 * lo - s, s)
        return L.c[None, :] + s[:, None] * L.u[None, :] + off[None, :]


    def futures(self, taus):
        """Prediction hypotheses. Until we have seen where it turns around (in the direction
        it is heading), it may turn back at any moment -> also predict the reverse motion."""
        out = [self.future(taus)]
        L = self.lane
        if L is None or not L.ready():
            unknown = True
        else:
            ahead = float(np.dot(self.v, L.u))
            unknown = (L.hi_pt is None) if ahead > 0 else (L.lo_pt is None)
        if unknown:
            out.append(self.p[None, :] - self.v[None, :] * taus[:, None])
        return out


class Lane:
    """Straight segment a moving obstacle shuttles along, learned online:
    direction = principal axis of the positions seen, ends = where it was seen turning back."""

    def __init__(self, p):
        self.pts = [np.array(p, float)]
        self.c = np.array(p, float)
        self.u = None
        self.smin = self.smax = 0.0
        self.hi_pt = self.lo_pt = None    # confirmed turn-around points (world)
        self.last_sign = 0
        self.flip_count = 0

    def ready(self):
        return self.u is not None and self.smax - self.smin > LANE_MIN_LEN

    def matches(self, p):
        if self.u is None:
            return float(np.hypot(*(p - self.c))) < 0.5
        d = p - self.c
        s = float(np.dot(d, self.u))
        perp = abs(d[0] * self.u[1] - d[1] * self.u[0])
        return perp < LANE_TOL and self.smin - 1.0 < s < self.smax + 1.0

    def update(self, p, v):
        self.pts.append(np.array(p, float))
        if len(self.pts) > 400:
            self.pts.pop(0)
        P = np.array(self.pts)
        self.c = P.mean(axis=0)
        if len(P) < 5:
            return
        w, vec = np.linalg.eigh(np.cov((P - self.c).T))
        u = vec[:, np.argmax(w)]
        if self.u is not None and float(np.dot(u, self.u)) < 0:
            u = -u                               # keep a consistent orientation
        self.u = u
        sp = (P - self.c) @ u
        self.smin, self.smax = float(sp.min()), float(sp.max())
        if not self.ready():
            return
        vs = float(np.dot(v, u))
        sign = int(np.sign(vs)) if abs(vs) > MOVING_ON else 0
        if sign == 0 or sign == self.last_sign:
            self.flip_count = 0
        elif self.last_sign == 0:
            self.last_sign = sign
        else:
            self.flip_count += 1
            if self.flip_count >= 3:             # a real turn-around, not noise
                if self.last_sign > 0:
                    self.hi_pt = P[int(np.argmax(sp))].copy()
                else:
                    self.lo_pt = P[int(np.argmin(sp))].copy()
                self.last_sign = sign
                self.flip_count = 0


def cluster_points(pts, origin):
    """Split angle-ordered laser points into clusters -> list of (centre, radius, member mask)."""
    if len(pts) == 0:
        return []
    gap = np.hypot(*np.diff(pts, axis=0).T) > CLUSTER_GAP
    labels = np.concatenate([[0], np.cumsum(gap)])
    if len(pts) > 2 and np.hypot(*(pts[0] - pts[-1])) < CLUSTER_GAP:
        labels[labels == labels[-1]] = 0                 # wrap-around at +-pi
    out = []
    for lab in np.unique(labels):
        m = labels == lab
        if m.sum() < CLUSTER_MIN_PTS:
            continue
        q = pts[m]
        c = q.mean(axis=0)
        u = c - origin
        c = c + CENTRE_PUSH * u / max(np.hypot(*u), 1e-6)   # we only see the near half
        r = max(OBS_MIN_R, float(np.max(np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]))))
        out.append((c, r, m))
    return out


# ----------------------------------------------------------------------------
# Navigation core (ROS-free so it can be reused / tested)
# ----------------------------------------------------------------------------
class NavCore:
    IDLE, FOLLOW, AVOID, DYNAMIC, RECOVER = 'IDLE', 'FOLLOW', 'AVOID', 'DYNAMIC', 'RECOVER'

    def __init__(self, grid, log=print, static_avoidance=STATIC_AVOIDANCE):
        self.grid = grid
        self.log = log
        self.static_avoidance = static_avoidance
        self.state = self.IDLE
        self.goal = None
        self.path = None
        self.idx = 0
        self.path_changed = False
        self.v_cmd = 0.0
        self.w_cmd = 0.0
        self.obs = np.zeros((0, 2))        # unmapped STATIC obstacle points (map frame)
        self.tracks = []
        self.movers = []
        self.lanes = []                    # learned paths of moving obstacles
        self.local_traj = None             # DWA best trajectory (map frame), for RViz
        self.local_raw = None              # last raw RRT/RRT* path, for RViz
        self.tree = None                   # last RRT search tree edges, for RViz
        self.local_changed = False
        self.rng = np.random.default_rng()
        self.avoid_start = 0.0
        self.last_replan = -1e9
        self.last_threat = -1e9
        self.park = None                   # where we parked after reaching a goal
        self.lane_scale = 1.0
        self.best_goal_d, self.best_goal_t = math.inf, 0.0
        self.no_traj_since = None
        self.recover_until = 0.0
        self.recover_fails = 0
        self.prog_pose = None
        self.prog_time = 0.0

    # goal / planning -------------------------------------------------------
    def set_goal(self, goal_xy, pose, t):
        self.goal = np.asarray(goal_xy, float)
        self.park = None
        self.lane_scale = 1.0
        self.best_goal_d, self.best_goal_t = math.inf, t
        self.recover_fails = 0
        if self._replan(pose):
            self.state = self.FOLLOW
            self._reset_progress(pose, t)
            self.log(f'New goal ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}): path with {len(self.path)} pts')
        else:
            self.state = self.IDLE
            self.log('No path to goal!')

    def _replan(self, pose):
        self.grid.set_lane_cost([L for L in self.lanes if L.ready()], self.lane_scale)
        path = None
        for infl in (INFLATE, DYN_INFLATE_MIN):        # try a tighter squeeze before giving up
            path = self.grid.plan(pose[:2], self.goal, use_dyn=True, dyn_inflate=infl)
            if path is not None:
                break
        if path is None:
            path = self.grid.plan(pose[:2], self.goal, use_dyn=False)
        if path is None:
            return False
        self.path, self.idx, self.path_changed = path, 0, True
        self.best_goal_d = math.inf                   # progress is measured along the new path
        return True

    # main step ----------------------------------------------------------------
    def step(self, pose, scan, t, new_scan, free_ends=None):
        """pose: (x, y, yaw) in map. scan: (N, 2) laser hits in base_footprint frame, in beam
        order. free_ends: (K, 2) end points of beams with no return (base_footprint frame)."""
        self._perceive(pose, scan, t, new_scan, free_ends)
        if self.state == self.IDLE or self.path is None:
            return self._idle_guard(pose, scan, t)

        self._update_idx(pose)
        if np.hypot(*(self.path[-1] - pose[:2])) < GOAL_TOL:
            self.state = self.IDLE
            self.log('Goal reached.')
            return self._cmd(0.0, 0.0)

        self._stall_check(pose, t)

        # moving obstacles have priority over everything else (incl. blind backing off)
        if self._moving_threat(pose):
            self.last_threat = t
            if self.state != self.DYNAMIC:
                self.log('Moving obstacle ahead -> DWA with obstacle prediction')
                self.state = self.DYNAMIC
                self.no_traj_since = None
        if self.state == self.DYNAMIC:
            return self._tick_dynamic(pose, scan, t)

        if self.state == self.RECOVER:
            return self._tick_recover(pose, scan, t)

        if self._front_blocked(scan):
            self.log('Too close to an obstacle -> backing off')
            return self._start_recover(t)

        if self._no_progress(pose, t):
            self.log('No progress -> recovery')
            return self._start_recover(t)

        if self.state == self.FOLLOW:
            if not self._path_blocked():
                return self._pure_pursuit(pose)
            if self.static_avoidance == 'dwa':
                # global detour around the obstacle layer, DWA drives it near the obstacle
                self.log('Path blocked by unmapped obstacle -> A* detour + DWA')
                self._replan(pose)
                self.state = self.AVOID
                self.avoid_start = self.last_replan = t
                self.no_traj_since = None
            else:
                return self._rrt_on_block(pose, t)

        return self._tick_avoid(pose, scan, t)

    # perception ---------------------------------------------------------------
    def _perceive(self, pose, scan, t, new_scan, free_ends):
        g = self.grid
        g.decay()
        if new_scan and len(scan):
            origin = np.array([pose[0], pose[1]]) + np.array(rot(LIDAR_X, 0.0, pose[2]))
            hits = to_map(scan, pose)
            rng = np.hypot(hits[:, 0] - origin[0], hits[:, 1] - origin[1])
            # ray clearing: what the beams pass through is free right now
            u = (hits - origin) / np.maximum(rng, 1e-6)[:, None]
            ends = origin + u * np.maximum(rng - RAY_CLEAR_MARGIN, 0.0)[:, None]
            if free_ends is not None and len(free_ends):
                ends = np.vstack([ends, to_map(free_ends, pose)])
            g.clear_rays(origin, ends)

            new = (rng < NEW_OBS_RANGE) & (g.static_dist_at(hits) > KNOWN_TOL)
            self._update_tracks(cluster_points(hits[new], origin), t)
            g.mark(hits[new])
            for tr in self.movers:                   # moving obstacles are not map content
                g.clear_disk(tr.p, tr.r + 0.15)
        self.obs = g.dyn_points()

    def _update_tracks(self, clusters, t):
        used = set()
        for c, r, _ in clusters:
            best, bd = None, TRACK_GATE
            for tr in self.tracks:
                d = float(np.hypot(*(c - tr.predict(t))))
                if d < bd and id(tr) not in used:
                    best, bd = tr, d
            if best is None:
                self.tracks.append(Track(c, r, t))
                used.add(id(self.tracks[-1]))
                continue
            used.add(id(best))
            dt = t - best.last
            if dt > 1e-3:
                v_new = (c - best.p) / dt
                best.v = v_new if best.hits == 1 else (1 - VEL_ALPHA) * best.v + VEL_ALPHA * v_new
                sp = float(np.hypot(*best.v))
                if sp > V_OBS_MAX:
                    best.v *= V_OBS_MAX / sp
            best.p = c
            best.r = 0.7 * best.r + 0.3 * r
            best.last = t
            best.hits += 1
            sp = float(np.hypot(*best.v))
            if best.hits >= TRACK_MIN_HITS:
                best.moving = sp > (MOVING_OFF if best.moving else MOVING_ON)
        self.tracks = [tr for tr in self.tracks if t - tr.last < TRACK_TIMEOUT]
        self.movers = [tr for tr in self.tracks if tr.moving]
        for tr in self.tracks:
            if tr.hits < TRACK_MIN_HITS:
                continue
            if tr.lane is None and tr.moving:
                tr.lane = next((L for L in self.lanes if L.matches(tr.p)), None)
                if tr.lane is None:
                    tr.lane = Lane(tr.p)
                    self.lanes.append(tr.lane)
            if tr.lane is not None:
                tr.lane.update(tr.p, tr.v)

    def _obs_dist(self, pts):
        if len(self.obs) == 0 or len(pts) == 0:
            return np.full(len(pts), np.inf)
        d = np.hypot(pts[:, None, 0] - self.obs[None, :, 0], pts[:, None, 1] - self.obs[None, :, 1])
        return d.min(axis=1)

    def _path_blocked(self):
        n = int(BLOCK_CHECK_DIST / PATH_SPACING)
        seg = self.path[self.idx:self.idx + n]
        return bool(np.any(self._obs_dist(seg) < BLOCK_CLEAR))

    def _moving_threat(self, pose):
        """Will a moving obstacle cross where we will be in the next PRED_T seconds?"""
        if not self.movers:
            return False
        seg = np.vstack([np.array(pose[:2])[None, :], self.path[self.idx:]])
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
        taus = np.arange(0.0, PRED_T + 1e-9, PRED_DT)
        s = V_NOMINAL * taus
        rx = np.interp(s, along, seg[:, 0])
        ry = np.interp(s, along, seg[:, 1])
        for tr in self.movers:
            for f in tr.futures(taus):
                if np.any(np.hypot(rx - f[:, 0], ry - f[:, 1]) < tr.r + ROBOT_RADIUS + THREAT_MARGIN):
                    return True
            if math.hypot(tr.p[0] - pose[0], tr.p[1] - pose[1]) < tr.r + ROBOT_RADIUS + 0.35:
                return True
        return False

    def _front_blocked(self, scan):
        if self.v_cmd <= 0.01 or len(scan) == 0:
            return False
        m = (scan[:, 0] > 0.0) & (scan[:, 0] < 0.077 + 0.07) & (np.abs(scan[:, 1]) < 0.175)
        return bool(np.any(m))

    def _rear_clear(self, scan):
        if len(scan) == 0:
            return True
        m = (scan[:, 0] < -0.205 + 0.02) & (scan[:, 0] > -0.205 - 0.15) & (np.abs(scan[:, 1]) < 0.18)
        return not np.any(m)

    # path tracking --------------------------------------------------------------
    def _update_idx(self, pose):
        win = self.path[self.idx:self.idx + 60]
        self.idx += int(np.argmin(np.hypot(win[:, 0] - pose[0], win[:, 1] - pose[1])))

    def _pure_pursuit(self, pose):
        x, y, yaw = pose
        d = np.hypot(self.path[self.idx:, 0] - x, self.path[self.idx:, 1] - y)
        far = np.nonzero(d >= LOOKAHEAD)[0]
        tgt = self.path[self.idx + far[0]] if len(far) else self.path[-1]
        lx, ly = rot(tgt[0] - x, tgt[1] - y, -yaw)
        alpha = math.atan2(ly, lx)
        if abs(alpha) > ROTATE_IN_PLACE:
            w = math.copysign(max(0.5, min(W_MAX, 2.0 * abs(alpha))), alpha)
            return self._cmd(0.0, w, ramp=True)
        L = max(math.hypot(lx, ly), 1e-3)
        v = V_MAX * max(0.35, 1.0 - 0.7 * abs(alpha) / ROTATE_IN_PLACE)
        dist_goal = math.hypot(self.path[-1][0] - x, self.path[-1][1] - y)
        v = min(v, max(0.06, 0.7 * dist_goal))
        w = float(np.clip(2.0 * v * math.sin(alpha) / L, -W_MAX, W_MAX))
        return self._cmd(v, w, ramp=True)

    def _dist_to_path(self, pose):
        win = self.path[self.idx:self.idx + 60]
        return float(np.min(np.hypot(win[:, 0] - pose[0], win[:, 1] - pose[1])))

    # DWA helpers -----------------------------------------------------------------
    def _path_target(self, lookahead, push_past_obstacles):
        seg = self.path[self.idx:self.idx + int(4.0 / PATH_SPACING)]
        along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(seg, axis=0).T))])
        j = int(np.searchsorted(along, lookahead))
        if push_past_obstacles:
            bad = np.nonzero(self._obs_dist(seg) < BLOCK_CLEAR + 0.10)[0]
            if len(bad):
                j = max(j, int(bad[-1]) + int(0.4 / PATH_SPACING))
        return seg[min(j, len(seg) - 1)]

    def _run_dwa(self, pose, scan, t, target, allow_reverse, keep_path=False):
        tgt_r = np.array(rot(target[0] - pose[0], target[1] - pose[1], -pose[2]))
        obs = scan[np.hypot(scan[:, 0], scan[:, 1]) < 2.5] if len(scan) else scan
        movers = []
        tt = dwa_times()
        for tr in self.movers:
            p = to_robot(tr.p[None, :], pose)[0]
            for f in tr.futures(tt):
                movers.append((to_robot(f, pose), tr.r))
            if len(obs):       # its own laser points are replaced by the predicted circle
                obs = obs[np.hypot(obs[:, 0] - p[0], obs[:, 1] - p[1]) > tr.r + 0.10]
        path_r = None
        if keep_path and self.path is not None:
            path_r = to_robot(self.path[max(0, self.idx - 10):self.idx + int(2.0 / PATH_SPACING):2], pose)
        v, w, ok, traj = dwa_control(self.v_cmd, self.w_cmd, tgt_r, obs[::2] if len(obs) else obs,
                                     movers, allow_reverse, path_r)
        if not ok:
            if self.no_traj_since is None:
                self.no_traj_since = t
            elif t - self.no_traj_since > DWA_STUCK:
                self.log('DWA found no safe trajectory -> recovery')
                return self._start_recover(t)
            return self._cmd(0.0, 0.0)
        self.no_traj_since = None
        self.local_traj = to_map(traj, pose)
        return self._cmd(v, w)

    # moving obstacles ------------------------------------------------------------
    def _tick_dynamic(self, pose, scan, t):
        self._reset_progress(pose, t)                # waiting for an obstacle is not "stuck"
        if t - self.last_threat > CALM_TIME:
            self.local_traj = None
            if self._dist_to_path(pose) > REJOIN_TOL or self._path_blocked():
                self.log('Moving obstacle passed -> replan from here')
                self._replan(pose)
            else:
                self.log('Moving obstacle passed -> back to pure pursuit')
            self.state = self.FOLLOW
            return self._pure_pursuit(pose)
        return self._run_dwa(pose, scan, t, self._path_target(1.0, False), allow_reverse=True, keep_path=True)

    def _idle_guard(self, pose, scan, t):
        """Parked (goal reached / no goal): step aside if a moving obstacle will hit us."""
        if self.park is None:
            self.park = np.array(pose[:2], float)
        taus = np.arange(0.0, PRED_T + 1e-9, PRED_DT)
        for tr in self.movers:
            for f in tr.futures(taus):
                d = np.hypot(f[:, 0] - pose[0], f[:, 1] - pose[1])
                if np.any(d < tr.r + ROBOT_RADIUS + 0.02):
                    return self._run_dwa(pose, scan, t, self.park, allow_reverse=True)
        return self._cmd(0.0, 0.0)

    # static obstacles: A* detour + DWA ------------------------------------------
    def _tick_avoid(self, pose, scan, t):
        near = len(self.obs) and np.min(np.hypot(self.obs[:, 0] - pose[0], self.obs[:, 1] - pose[1])) < AVOID_RADIUS
        if not near and not self._path_blocked() and self._dist_to_path(pose) < REJOIN_TOL:
            self.log('Obstacle passed -> back to pure pursuit')
            self.state = self.FOLLOW
            self.local_traj = None
            self._reset_progress(pose, t)
            return self._pure_pursuit(pose)
        if t - self.avoid_start > DWA_TIMEOUT:
            self.log('DWA timeout -> A* replan with obstacle layer')
            return self._replan_and_follow(pose, t)
        if self._path_blocked() and t - self.last_replan > 1.0:
            # obstacle layer grew (more of the obstacle became visible) -> refresh detour
            self._replan(pose)
            self.last_replan = t
        return self._run_dwa(pose, scan, t, self._path_target(DWA_LOOKAHEAD, True), allow_reverse=False)

    # static obstacles: local RRT / RRT* ------------------------------------------
    def _rrt_on_block(self, pose, t):
        if t - self.last_replan > REPLAN_COOLDOWN:
            self.last_replan = t
            name = 'RRT' if self.static_avoidance == 'rrt' else 'RRT*'
            t0 = time.time()
            if self._local_replan(pose):
                self.log(f'Path blocked -> local {name} replan OK ({(time.time() - t0) * 1000:.0f} ms)')
            else:
                self.log(f'Local {name} failed -> full A* replan with obstacle layer')
                if not self._replan(pose):
                    return self._start_recover(t)
        return self._pure_pursuit(pose)

    def _local_replan(self, pose):
        star = self.static_avoidance != 'rrt'
        seg = self.path[self.idx:]
        n = int(4.0 / PATH_SPACING)
        bad = np.nonzero(self._obs_dist(seg[:n]) < BLOCK_CLEAR + 0.10)[0]
        if len(bad) == 0:
            return True
        blocked, strict, _ = self.grid.layers(use_dyn=True)
        g = self.grid

        def is_free(p):
            r, c = g.w2g(p[0], p[1])
            return bool(g.inside(r, c)) and not blocked[r, c]

        def seg_free(a, b, grid_mask=blocked):
            k = int(np.hypot(*(b - a)) / (g.res * 0.5)) + 2
            r, c = g.w2g(np.linspace(a[0], b[0], k), np.linspace(a[1], b[1], k))
            if not np.all(g.inside(r, c)):
                return False
            return not np.any(grid_mask[r, c])

        # rejoin point: past the blocked stretch, on a free cell
        j = int(bad[-1]) + int(REJOIN_AFTER / PATH_SPACING)
        while j < len(seg) - 1 and not is_free(seg[j]):
            j += 1
        j = min(j, len(seg) - 1)
        goal = seg[j]
        start = np.array(pose[:2], float)
        if not is_free(start):
            r, c = g.w2g(start[0], start[1])
            start = np.array(g.g2w(*g.nearest_free(blocked, r, c)), float)
        if not is_free(goal):
            return False

        lo = np.maximum(np.minimum(start, goal) - RRT_MARGIN, [g.ox, g.oy])
        hi = np.minimum(np.maximum(start, goal) + RRT_MARGIN, [g.ox + g.w * g.res, g.oy + g.h * g.res])
        raw, self.tree = rrt_plan(is_free, seg_free, start, goal, lo, hi, star=star, rng=self.rng)
        if raw is None:
            return False
        self.local_raw = raw
        self.local_changed = True
        local = raw
        if not star or RRT_SMOOTH:
            local = shortcut_world(raw, lambda a, b: seg_free(a, b, strict) or seg_free(a, b))
        local = np.vstack([np.array(pose[:2], float)[None, :], local])
        self.path = np.vstack([densify(local, PATH_SPACING), seg[j + 1:]])
        self.idx = 0
        self.path_changed = True
        return True

    def _replan_and_follow(self, pose, t):
        self.local_traj = None
        if self._replan(pose):
            self.state = self.FOLLOW
            self._reset_progress(pose, t)
            return self._pure_pursuit(pose)
        return self._start_recover(t)

    # recovery -----------------------------------------------------------------
    def _start_recover(self, t):
        self.state = self.RECOVER
        self.recover_until = t + BACKUP_TIME
        return self._cmd(0.0, 0.0)

    def _tick_recover(self, pose, scan, t):
        if t < self.recover_until:
            return self._cmd(BACKUP_SPEED if self._rear_clear(scan) else 0.0, 0.0)
        if self._replan(pose):
            self.recover_fails = 0
            self.state = self.FOLLOW
            self._reset_progress(pose, t)
            return self._cmd(0.0, 0.0)
        self.recover_fails += 1
        if self.recover_fails >= 3:
            self.log('Giving up on this goal.')
            self.state = self.IDLE
            return self._cmd(0.0, 0.0)
        return self._start_recover(t)

    def _stall_check(self, pose, t):
        """No real progress toward the goal for a long time (e.g. our path runs along a moving
        obstacle's lane and we keep yielding): replan, weighting the lanes ever more."""
        d = (len(self.path) - 1 - self.idx) * PATH_SPACING          # path length still to go
        if d < self.best_goal_d - 0.3:
            self.best_goal_d, self.best_goal_t = d, t
        elif t - self.best_goal_t > STALL_TIME:
            self.lane_scale *= STALL_LANE_SCALE
            self.log(f'Stalled for {STALL_TIME:.0f} s -> replan (lane cost x{self.lane_scale:.0f})')
            self._replan(pose)
            self.best_goal_t = t
            self.best_goal_d = d

    def _reset_progress(self, pose, t):
        self.prog_pose, self.prog_time = np.array(pose[:2]), t

    def _no_progress(self, pose, t):
        if self.prog_pose is None:
            self._reset_progress(pose, t)
            return False
        if np.hypot(*(np.array(pose[:2]) - self.prog_pose)) > NO_PROGRESS_DIST:
            self._reset_progress(pose, t)
            return False
        return t - self.prog_time > NO_PROGRESS_TIME

    # command output -----------------------------------------------------------
    def _cmd(self, v, w, ramp=False):
        if ramp:
            dv = ACC_V * CONTROL_DT
            v = float(np.clip(v, self.v_cmd - dv, self.v_cmd + dv)) if v > 0 else v
        self.v_cmd, self.w_cmd = float(v), float(w)
        return self.v_cmd, self.w_cmd


def load_map_file(yaml_path):
    """Minimal map_server-style loader (fallback if /map never arrives)."""
    meta = {}
    with open(yaml_path, 'r') as f:
        for line in f:
            if ':' in line:
                k, v = line.split(':', 1)
                meta[k.strip()] = v.strip()
    img = cv2.imread(os.path.join(os.path.dirname(yaml_path), meta['image']), cv2.IMREAD_GRAYSCALE)
    img = np.flipud(img).astype(np.float32)
    p = img / 255.0 if int(meta.get('negate', '0')) else (255.0 - img) / 255.0
    occ = np.full(img.shape, -1, np.int16)
    occ[p > float(meta.get('occupied_thresh', 0.65))] = 100
    occ[p < float(meta.get('free_thresh', 0.25))] = 0
    origin = [float(v) for v in meta['origin'].strip('[]').split(',')]
    return occ, float(meta['resolution']), origin[0], origin[1]


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


# ----------------------------------------------------------------------------
# ROS 2 node
# ----------------------------------------------------------------------------
class Task2Bonus(Node):
    """Navigation with RRT*/RRT local replanning around unmapped obstacles."""

    def __init__(self):
        super().__init__('task2_bonus_node')
        self.static_avoidance = self.declare_parameter('local_planner', STATIC_AVOIDANCE).value
        self.core = None
        self.pending_goal = None
        self.amcl_pose = None
        self.scan_pts = np.zeros((0, 2))
        self.free_ends = np.zeros((0, 2))
        self.new_scan = False
        self.start_time = self.get_clock().now()

        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, map_qos)
        self.create_subscription(PoseStamped, '/move_base_simple/goal', self.goal_cb, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.amcl_cb, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/global_plan', 10)
        self.local_pub = self.create_publisher(Path, '/local_plan', 10)
        self.extra_publishers()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.timer = self.create_timer(CONTROL_DT, self.timer_cb)
        self.get_logger().info(f'{self.get_name()} started (static obstacles: {self.static_avoidance}), '
                               'waiting for map / goal ...')

    def extra_publishers(self):
        self.tree_pub = self.create_publisher(Marker, '/rrt_tree', 10)

    # callbacks ----------------------------------------------------------------
    def map_cb(self, msg):
        occ = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        self._set_map(occ, msg.info.resolution, msg.info.origin.position.x, msg.info.origin.position.y)

    def _set_map(self, occ, res, ox, oy):
        grid = GridMap(occ, res, ox, oy)
        if self.core is None:
            self.core = NavCore(grid, log=lambda s: self.get_logger().info(s),
                                static_avoidance=self.static_avoidance)
        else:
            self.core.grid = grid
        self.get_logger().info(f'Map loaded: {occ.shape[1]}x{occ.shape[0]} @ {res} m')

    def goal_cb(self, msg):
        self.pending_goal = (msg.pose.position.x, msg.pose.position.y)
        self.get_logger().info(f'Goal received: {self.pending_goal[0]:.2f}, {self.pending_goal[1]:.2f}')

    def amcl_cb(self, msg):
        p = msg.pose.pose
        self.amcl_pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def scan_cb(self, msg):
        r = np.asarray(msg.ranges, dtype=np.float32)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ok = np.isfinite(r) & (r > max(msg.range_min, 0.05)) & (r < min(msg.range_max, 3.5))
        self.scan_pts = np.stack([r[ok] * np.cos(a[ok]) + LIDAR_X, r[ok] * np.sin(a[ok])], axis=1)
        none = ~np.isfinite(r) | (r >= msg.range_max)               # beams with no return
        self.free_ends = np.stack([FREE_BEAM_RANGE * np.cos(a[none]) + LIDAR_X,
                                   FREE_BEAM_RANGE * np.sin(a[none])], axis=1)
        self.new_scan = True

    # helpers -----------------------------------------------------------------
    def get_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', Time())
            tr = tf.transform.translation
            return (tr.x, tr.y, yaw_of(tf.transform.rotation))
        except Exception:
            return self.amcl_pose

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish_path(self, pts, pub):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in ([] if pts is None else pts):
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        pub.publish(msg)

    # main loop ---------------------------------------------------------------
    def timer_cb(self):
        if self.core is None:
            # map_server should latch /map; fall back to the package map file
            if (self.get_clock().now() - self.start_time).nanoseconds * 1e-9 > 5.0:
                try:
                    path = os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'maps', 'map.yaml')
                    self._set_map(*load_map_file(path))
                except Exception as e:
                    self.get_logger().warn(f'Waiting for map ({e})', throttle_duration_sec=2.0)
            return

        pose = self.get_pose()
        if pose is None:
            self.get_logger().info('Waiting for localization ...', throttle_duration_sec=2.0)
            return
        t = self.now()

        if self.pending_goal is not None:
            self.core.set_goal(self.pending_goal, pose, t)
            self.pending_goal = None

        v, w = self.core.step(pose, self.scan_pts, t, self.new_scan, self.free_ends)
        self.new_scan = False

        cmd = Twist()
        cmd.linear.x, cmd.angular.z = v, w
        self.cmd_pub.publish(cmd)

        if self.core.path_changed:
            self.publish_path(self.core.path, self.path_pub)
            self.core.path_changed = False
        if self.core.state in (NavCore.AVOID, NavCore.DYNAMIC):
            self.publish_path(self.core.local_traj, self.local_pub)
        self.publish_extra()

    def publish_extra(self):
        if not self.core.local_changed:
            return
        self.core.local_changed = False
        self.publish_path(self.core.local_raw, self.local_pub)
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = 'rrt', 0, Marker.LINE_LIST, Marker.ADD
        m.scale.x = 0.01
        m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.6, 1.0, 0.8
        m.pose.orientation.w = 1.0
        for a, b in ([] if self.core.tree is None else self.core.tree):
            m.points.append(Point(x=float(a[0]), y=float(a[1]), z=0.02))
            m.points.append(Point(x=float(b[0]), y=float(b[1]), z=0.02))
        self.tree_pub.publish(m)

    def stop(self):
        self.cmd_pub.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    task2 = Task2Bonus()
    try:
        rclpy.spin(task2)
    except KeyboardInterrupt:
        pass
    finally:
        task2.stop()
        task2.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()