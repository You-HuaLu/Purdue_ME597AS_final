#!/usr/bin/env python3

# ME597 Final Project - Task 2 bonus
# Same as task2 (A* global path on the map + pure pursuit, moving trash cans are handled by
# tracking / lanes / waiting). The difference: when a static trash can blocks the path (or we got
# off the path) I do NOT run A* over the whole map again. A local RRT* is grown from the robot to
# a point on the old global path behind the problem, and that piece is glued into the global path.
# (A* is only used for the first global plan and as a backup when RRT* finds nothing.)

import math
import os
import heapq
import random
import time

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
from tf2_ros import Buffer, TransformListener


# ---------------- parameters ----------------
# INFLATE = 0.20        # robot scraped the wall at the kitchen door
INFLATE = 0.30          # m, keep robot center this far from walls
NEAR_WALL = 0.50        # m, cells closer than this to a wall cost more in A*
NEAR_WALL_COST = 3.0
# MAX_V = 0.26          # waffle max speed, but it overshoots the corners
MAX_V = 0.22
MAX_W = 1.2
LOOKAHEAD = 0.40
GOAL_TOL = 0.15
TURN_IN_PLACE = 0.8     # rad, bigger heading error than this -> turn on the spot
TURN_CHECK_TIME = 2.5   # s, check at most this much of a turn on the spot for collisions
# small moves to get away from a wall when we cannot turn on the spot (slow, also arcs)
TURN_ESCAPE_CMDS = [(0.08, 0.0), (-0.08, 0.0), (0.10, 0.6), (0.10, -0.6), (-0.10, 0.6), (-0.10, -0.6)]
TURN_ESCAPE_TIME = 0.5  # s, look this far ahead for those small moves
TURN_FOOT = (-0.215, 0.087, 0.165)   # real waffle box + 1cm, for turning (3cm made every turn near a wall "blocked")

LIDAR_X = -0.064        # lidar is behind base_footprint on the waffle
MAP_TOL = 0.25          # laser point farther than this from any wall = new obstacle
OBS_RANGE = 2.5         # only care about new obstacles closer than this
OBS_INFLATE = 0.32      # m, inflation around new obstacle points
OBS_INFLATE_SMALL = 0.22  # m, second try when the big one closes the way
OBS_MEMORY = 1.5        # s, remember obstacle points a little bit (it goes out of view when turning)
BLOCK_DIST = 1.2        # m, look this far ahead on the path
BLOCK_CLEAR = 0.25      # path point this close to an obstacle point -> path blocked
REPLAN_COOLDOWN = 1.0   # s
OFF_PATH = 0.30         # m, robot farther than this from its path -> plan again (after dodges)
# moving trash cans
MOVING_DIST = 1.5       # m, only care about moving things closer than this
# MOVING_SPEED = 0.12
# FIX: static cans were seen as "moving" (center of the visible points shifts when the robot
# turns or amcl jumps, 2.4cm between 2 scans was already 0.12 m/s) -> robot waited / backed off
# for nothing. higher limit + the speed has to keep the same direction for a few scans
# MOVING_SPEED = 0.20  # FIX: obstacle1 (0.22 m/s) took 7 s to be seen as moving
MOVING_SPEED = 0.15     # m/s, faster than this = moving (speed over the last 1 s, see VEL_WINDOW)
MOVING_CONFIRM = 3      # scans in a row before it counts as moving
MOVING_COUNT_MAX = 5    # a bit of memory, so it stays "moving" when the can turns around
# objects / tracking
CLUSTER_GAP = 0.25      # m, neighbour laser points closer than this = same object
CLUSTER_MIN_PTS = 3     # fewer points = noise, not tracked
CLUSTER_MAX_SIZE = 1.0  # m, bigger than this cannot be a trash can -> never "moving"
TRACK_MATCH = 0.5       # m, same object as in the last scan if the center moved less than this
TRACK_KEEP = 1.0        # s, keep an object this long when we do not see it (turning, hidden)
TRACK_HIST = 2.0        # s, remember where an object has been
# getting out of a moving can's lane
ESCAPE_CMDS = [(MAX_V, 0.0), (MAX_V, 0.6), (MAX_V, -0.6), (MAX_V, 1.2), (MAX_V, -1.2),
               (-0.15, 0.0), (-0.15, 0.8), (-0.15, -0.8)]
ESCAPE_HORIZON = 3.0    # s, way out has to be found within this time
ESCAPE_MIN_DIST = 0.50  # m, centers, until we are out (side contact ~0.46)
ESCAPE_MARGIN = 0.15    # m, out of the lane = this far outside of it
# lanes (moving cans go back and forth on a line) + prediction
LANE_MAX_PTS = 300      # centers we keep per lane
LANE_MIN_PTS = 15       # fewer -> do not trust the lane yet
LANE_RMS = 0.12         # m, points farther from the line than this on average -> not a lane (circle, ...)
LANE_ANGLE_TOL = 0.35   # sin of the angle, ~20 deg: can drives this much off the lane direction -> not a lane now
LANE_END_MARGIN = 0.20  # m, the can may go this much further than the end we learned
LANE_END_TOL = 0.5      # m, a turn counts as "end of the lane" only this close to the end we have seen
LANE_DIR_SPEED = 0.08   # m/s along the lane, slower = it is turning around
LANE_STALE = 20.0       # s, stop trusting a lane prediction when we have not seen the can this long
STALE_GROWTH = 0.02     # m of extra safety per second we have not seen the can
LANE_HORIZON = 8.0      # s, look this far ahead with the lane model (a whole crossing)
CV_HORIZON = 3.0        # s, straight line model (first lap / not a lane)
MOVER_RANGE = 4.0       # m, care about moving cans / lanes this close
# PASS_DIST = 0.58
PASS_DIST = 0.52        # m, centers, when our path is NEXT to a lane (not crossing it). touching side by side ~0.46
LANE_CROSS_BAND = 0.40  # m, path point closer than this to the lane line = crossing the lane
TRAIL_NEAR = 0.35       # m, band around a lane (A* cost TRAIL_NEAR_COST) -> paths keep ~0.8m from the can line
TRAIL_NEAR_COST = 3.0
# PATH_V_SLOW = 0.15  # FIX: with a fast can (0.35 m/s) a 0.15 m/s robot never had a gap -> waited for ever
PATH_V_SLOW = 0.18      # m/s, a crossing must also be ok when we are slower than planned
APPROACH_STOP = 0.30    # m, wait this far before the lane
NEAR_HORIZON = 1.5      # s, "the next moment is safe" when driving up to the lane
ESCAPE_MAX_T = 5.0      # s
TURN_W = MAX_W * 0.7    # rad/s, turn on the spot speed (same as follow_path)
MOVING_STICKY = 3.0    # s, stays "moving" this long after it was last seen moving (turning around)
VEL_WINDOW = 1.0       # s, speed = distance it went in this time
CAN_OFFSET = 0.20       # m, mean of the visible points -> real center (can radius ~0.3)
DODGE_OK = 0.60        # m, dodge that keeps at least this distance (centers) is good enough
# robot footprint for the collision check (waffle: back -0.205, front 0.077, side 0.155) + margin
# FIX: circle r=0.24 around base_footprint missed the back corners (0.257 away) when backing up
FOOT_BACK = -0.235
FOOT_FRONT = 0.107
FOOT_SIDE = 0.185
SAFE_DIST = 0.75        # m, center robot to center can (can radius ~0.3 + robot ~0.25 + margin)
# FIX: robot waited next to the door, 0.7m from the can track -> "not safe" -> dodged back and
# forth for 2 min. for standing still only use the real touching distance + a bit
WAIT_SAFE_DIST = 0.62
# DODGE_TIME = 1.5      # too long, robot drove way off the path
DODGE_TIME = 0.5        # s, then check again
TRAIL_RADIUS = 0.45     # m, area around where a moving can has been
# TRAIL_COST = 6.0
TRAIL_COST = 10.0       # A* extra cost there. FIX: with 6 the path crossed right at the END of the
                        # track (where the can turns around) and got hit. 10 -> goes around the end

# local RRT*
RRT_STEP = 0.25         # m, max length of a new edge
RRT_RADIUS = 0.6        # m, neighbours for choose-parent / rewire
RRT_MAX_ITER = 2500
RRT_MAX_TIME = 0.4      # s, per try
RRT_EXTRA_TIME = 0.15   # s, keep improving this long after the first solution (it is RRT*, not RRT)
RRT_GOAL_BIAS = 0.1
RRT_TRAIL_EXTRA = 5.0   # edge cost x (1 + this) inside the lane of a moving can (like TRAIL_COST in A*)
REJOIN_AFTER = 0.6      # m, rejoin the global path this far behind the last bad path point
REJOIN_MIN_PTS = 8      # path points (0.1 m), rejoin at least this far ahead of the robot
RRT_LOOK_PTS = 30       # path points (3 m) we look ahead for bad places
# (inflation around the cans, sampling margin around start / rejoin box). small inflation / bigger
# box when the first try finds nothing (same idea as in A*: the gap next to the can is narrow)
# RRT_TRIES = [(OBS_INFLATE, 1.2), (OBS_INFLATE_SMALL, 1.2), (OBS_INFLATE_SMALL, 2.5)]
# FIX: first Gazebo run: robot cut the corner of the RRT* path (lookahead 0.4m) and came to 0.46m from the
# can center = touching distance. first try with more room, the old values are the fallbacks
OBS_INFLATE_BIG = 0.42
RRT_TRIES = [(OBS_INFLATE_BIG, 1.2), (OBS_INFLATE, 1.2), (OBS_INFLATE_SMALL, 1.2), (OBS_INFLATE_SMALL, 2.5)]
BLOCK_CLEAR_SMALL = 0.17  # m, path made with the small inflation is allowed this close (else it is "blocked" again)


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    # return 2 * math.atan(q.z / q.w)   # first version, broke when w ~ 0


def angle_wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Task2Bonus(Node):
    """
    Navigation with A* (global) and RRT* (local replanning around unmapped obstacles).
    """
    def __init__(self):
        super().__init__('task2_bonus_node')
        self.block_clear = BLOCK_CLEAR   # how close an obstacle point may be to the path

        # map
        self.occ = None
        self.res = 0.05
        self.ox = 0.0
        self.oy = 0.0
        self.static_blocked = None   # inflated walls
        self.near_wall = None        # for extra cost
        self.wall_tol = None         # walls dilated by MAP_TOL, to tell new obstacles from walls

        # robot
        self.amcl_pose = None
        self.scan = None
        self.new_obs = []            # new obstacle points from the last scan (world)
        self.obs_memory = []         # (x, y, time)
        self.obs_c = None            # center of the closest new obstacle (last scan)
        self.obs_t = 0.0
        self.obs_v = (0.0, 0.0)      # its speed
        self.moving = False
        self.tracks = []             # every object we see: center, speed, moving or not, history
        self.static_obs = []         # new obstacle points that do NOT belong to a moving object
        self.trail = None            # where moving obstacles have been (grid)
        self.trail_wide = None       # same + ESCAPE_MARGIN, "really out of the lane"
        self.trail_near = None       # same + TRAIL_NEAR, A* keeps a bit away from lanes
        self.replan_after_dodge = False
        self.dodge_until = 0.0
        self.dodge_cmd = (0.0, 0.0)
        self.escape_plan = None      # way out of a moving can's lane we decided on (stick to it)
        self.escape_t0 = 0.0
        self.lanes = []              # lines the moving cans drive back and forth on (see update_lane)
        self.trail_at_plan = 0       # size of the trail when we made the path
        self.turn_dir = 0            # direction of the turn on the spot we picked (+1 / -1, 0 = none)
        self.got_new_scan = False

        # path
        self.goal = None
        self.path = []
        self.path_idx = 0
        self.state = 'IDLE'
        self.last_replan = 0.0
        self.stop_since = None
        self.backup_until = 0.0
        self.start_time = self.now()

        # FIX: map_server publishes /map only once, I never got it with the default qos
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, map_qos)
        self.create_subscription(PoseStamped, '/move_base_simple/goal', self.goal_cb, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.amcl_cb, 10)
        # self.create_subscription(LaserScan, '/scan', self.scan_cb, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)  # FIX: no msgs with 10

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/global_plan', 10)
        self.rrt_pub = self.create_publisher(Path, '/rrt_path', 10)    # the local RRT* piece, for rviz

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.timer = self.create_timer(0.1, self.timer_cb)
        self.get_logger().info('task2 started, waiting for map and goal')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------------- callbacks ----------------
    def map_cb(self, msg):
        occ = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        self.set_map(occ, msg.info.resolution, msg.info.origin.position.x, msg.info.origin.position.y)

    def set_map(self, occ, res, ox, oy):
        self.occ = occ
        self.res = res
        self.ox = ox
        self.oy = oy
        # walls = occ >= 50
        walls = (occ >= 50) | (occ < 0)    # FIX: unknown (-1) was free, A* went outside the house
        walls = walls.astype(np.uint8)
        # FIX: no path to the left room / the bottom right room. there are single noise pixels
        # (and some -1 pixels) right in the door, after inflation the door is closed. remove them
        # FIX: wall_tol has to use the map BEFORE removing the specks, otherwise the lidar hits on
        # those pixels count as new obstacles and close the door again
        self.wall_tol = self.dilate(walls, MAP_TOL) > 0
        walls = self.remove_specks(walls.copy())
        self.static_blocked = self.dilate(walls, INFLATE) > 0
        self.near_wall = self.dilate(walls, NEAR_WALL) > 0
        self.trail = np.zeros(occ.shape, bool)
        self.trail_wide = np.zeros(occ.shape, bool)
        self.trail_near = np.zeros(occ.shape, bool)
        self.get_logger().info(f'map loaded {occ.shape[1]} x {occ.shape[0]}, res {res}')

    def remove_specks(self, walls):
        # wall blobs with only 1-3 pixels are noise (real walls / furniture are bigger)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(walls, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] <= 3:
                walls[labels == i] = 0
        return walls

    def dilate(self, img, radius_m):
        r = int(math.ceil(radius_m / self.res))
        kernel = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        cv2.circle(kernel, (r, r), r, 1, -1)   # round kernel, square one blocked the diagonals too much
        return cv2.dilate(img, kernel)

    def goal_cb(self, msg):
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        self.block_clear = BLOCK_CLEAR
        self.get_logger().info(f'new goal {self.goal[0]:.2f}, {self.goal[1]:.2f}')
        pose = self.get_pose()
        if pose is None or self.occ is None:
            self.get_logger().warn('no pose / map yet')
            return
        # if self.make_plan(pose):
        # BONUS: the global A* path only uses the map. cans that we see now are NOT put in, they
        # are handled by the local RRT* when they block the path (that is the point of the bonus)
        if self.make_plan(pose, 0.0):
            self.state = 'FOLLOW'
        else:
            self.get_logger().warn('no path found!')
            self.state = 'IDLE'

    def amcl_cb(self, msg):
        p = msg.pose.pose
        self.amcl_pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def scan_cb(self, msg):
        self.scan = msg
        self.got_new_scan = True

    # ---------------- helpers ----------------
    def get_pose(self):
        # return self.amcl_pose
        # FIX: amcl_pose only updates after the robot moved ~0.2m, the robot overshot every
        # corner. tf map->base_footprint is amcl + odom so it is up to date
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', Time())
            t = tf.transform.translation
            return (t.x, t.y, yaw_from_quat(tf.transform.rotation))
        except Exception:
            return self.amcl_pose

    def to_cell(self, x, y):
        col = int((x - self.ox) / self.res)
        row = int((y - self.oy) / self.res)
        return row, col
        # return col, row   # had x,y swapped here at first, path was mirrored

    def to_world(self, row, col):
        return (self.ox + (col + 0.5) * self.res, self.oy + (row + 0.5) * self.res)

    def inside(self, row, col):
        return 0 <= row < self.occ.shape[0] and 0 <= col < self.occ.shape[1]

    def load_map_file(self):
        # backup if /map never shows up
        folder = os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'maps')
        info = {}
        with open(os.path.join(folder, 'map.yaml')) as f:
            for line in f:
                if ':' in line:
                    k, v = line.split(':', 1)
                    info[k.strip()] = v.strip()
        img = cv2.imread(os.path.join(folder, info['image']), cv2.IMREAD_GRAYSCALE)
        img = np.flipud(img)    # FIX: pgm row 0 is the top of the map, OccupancyGrid row 0 is the bottom
        occ = np.full(img.shape, -1, np.int16)
        occ[img < 100] = 100
        occ[img > 220] = 0
        origin = info['origin'].strip('[]').split(',')
        self.set_map(occ, float(info['resolution']), float(origin[0]), float(origin[1]))

    # ---------------- lidar ----------------
    def update_obstacles(self, pose):
        """laser points that are not close to a wall in the map = new obstacles"""
        self.new_obs = []
        if self.scan is None:
            return
        x, y, yaw = pose
        c = math.cos(yaw)
        s = math.sin(yaw)
        for i in range(len(self.scan.ranges)):
            r = self.scan.ranges[i]
            # FIX: inf / nan in ranges -> crash in int()
            if math.isinf(r) or math.isnan(r):
                continue
            if r < self.scan.range_min or r > OBS_RANGE:
                continue
            a = self.scan.angle_min + i * self.scan.angle_increment
            bx = LIDAR_X + r * math.cos(a)    # in base_footprint
            by = r * math.sin(a)
            wx = x + c * bx - s * by
            wy = y + s * bx + c * by
            row, col = self.to_cell(wx, wy)
            if not self.inside(row, col):
                continue
            if self.wall_tol[row, col]:
                continue          # this is a wall we already know
            self.new_obs.append((wx, wy))

        t = self.now()
        # FIX: points of the MOVING can also went into obs_memory -> A* put a wall where it drives
        # (closed the only way, "A* failed ... try without"). now: laser points -> objects -> track
        # every object -> only objects that are NOT moving go into the memory for A*
        clusters = self.make_clusters(self.new_obs, pose)
        if self.got_new_scan:      # tracking only once per new scan (timer 10 Hz, lidar 5 Hz)
            self.got_new_scan = False
            self.update_tracks(clusters, t)
        self.static_obs = []
        for cl in clusters:
            tr = self.find_track(cl['c'])
            if tr is None or not tr['moving']:
                self.static_obs.extend(cl['pts'])

        # for p in self.new_obs[::2]:
        for p in self.static_obs[::2]:
            self.obs_memory.append((p[0], p[1], t))
        # also forget memory points where a moving can has just been (they were saved before we
        # knew it is moving)
        moving_hist = []
        for tr in self.tracks:
            if tr['moving']:
                moving_hist.extend(tr['hist'])
        keep = []
        for o in self.obs_memory:
            if t - o[2] >= OBS_MEMORY:
                continue
            near_moving = False
            for hx, hy, _ in moving_hist:
                if math.hypot(o[0] - hx, o[1] - hy) < TRAIL_RADIUS:
                    near_moving = True
                    break
            if not near_moving:
                keep.append(o)
        self.obs_memory = keep

    def make_clusters(self, pts, pose=None):
        """points come in scan order -> neighbours closer than CLUSTER_GAP are the same object"""
        groups = []
        cur = []
        for p in pts:
            if len(cur) > 0 and math.hypot(p[0] - cur[-1][0], p[1] - cur[-1][1]) > CLUSTER_GAP:
                groups.append(cur)
                cur = []
            cur.append(p)
        if len(cur) > 0:
            groups.append(cur)
        # the scan starts and ends behind the robot -> first and last group can be the same object
        if len(groups) > 1 and math.hypot(groups[0][0][0] - groups[-1][-1][0],
                                          groups[0][0][1] - groups[-1][-1][1]) <= CLUSTER_GAP:
            groups[0] = groups.pop() + groups[0]
        out = []
        for g in groups:
            xs = [p[0] for p in g]
            ys = [p[1] for p in g]
            cx = sum(xs) / len(g)
            cy = sum(ys) / len(g)
            size = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            # FIX: we only see the front side of the can -> the mean of the points is ~0.2m too close
            # to the robot, and it moves around when we look from another side (static cans looked
            # "moving"). push it back along the line robot -> object
            if pose is not None and size <= CLUSTER_MAX_SIZE:
                dx = cx - pose[0]
                dy = cy - pose[1]
                d = math.hypot(dx, dy)
                if d > 0.01:
                    cx += CAN_OFFSET * dx / d
                    cy += CAN_OFFSET * dy / d
            out.append({'pts': g, 'c': (cx, cy), 'size': size})
        return out

    def find_track(self, c):
        best = None
        best_d = TRACK_MATCH
        for tr in self.tracks:
            d = math.hypot(c[0] - tr['c'][0], c[1] - tr['c'][1])
            if d < best_d:
                best_d = d
                best = tr
        return best

    def update_tracks(self, clusters, t):
        """match the objects of this scan to the ones of the last scans -> speed of every object"""
        # only things that can be a trash can: a few points and not too big (walls / furniture that
        # are a bit off the map are long -> never "moving")
        cands = [cl for cl in clusters if len(cl['pts']) >= CLUSTER_MIN_PTS and cl['size'] <= CLUSTER_MAX_SIZE]
        pairs = []
        for i in range(len(self.tracks)):
            for j in range(len(cands)):
                d = math.hypot(cands[j]['c'][0] - self.tracks[i]['c'][0], cands[j]['c'][1] - self.tracks[i]['c'][1])
                if d < TRACK_MATCH:
                    pairs.append((d, i, j))
        pairs.sort()
        used_t = set()
        used_c = set()
        for d, i, j in pairs:      # closest pairs first
            if i in used_t or j in used_c:
                continue
            used_t.add(i)
            used_c.add(j)
            self.update_one_track(self.tracks[i], cands[j]['c'], t)
        for j in range(len(cands)):
            if j not in used_c:
                c = cands[j]['c']
                # FIX: we lose the can for a moment (turning / hidden) -> new track -> "static" again.
                # something new right in the lane of a moving can = that moving can
                dyn = self.in_trail(c[0], c[1])
                self.tracks.append({'c': c, 'v': (0.0, 0.0), 't': t, 'count': 0, 'moving': dyn,
                                    'last_fast': t if dyn else -1e9, 'hist': [(c[0], c[1], t)]})
        # not seen for a while -> gone
        self.tracks = [tr for tr in self.tracks if t - tr['t'] < TRACK_KEEP]

    def update_one_track(self, tr, c, t):
        dt = t - tr['t']
        if dt <= 0.05:
            return
        tr['c'] = c
        tr['t'] = t
        tr['hist'].append((c[0], c[1], t))
        tr['hist'] = [h for h in tr['hist'] if t - h[2] < TRACK_HIST]
        # speed = how far it went in the last ~1 s (not between 2 scans)
        # FIX: scan-to-scan speed of a static can jumped around (+-0.05m center noise / 0.2s = 0.25 m/s).
        # a static can wobbles but does not keep going, a moving one does
        old = None
        for h in tr['hist']:
            if t - h[2] <= VEL_WINDOW:
                old = h          # oldest point inside the window
                break
        if old is not None and t - old[2] >= 0.6 * VEL_WINDOW:
            v = ((c[0] - old[0]) / (t - old[2]), (c[1] - old[1]) / (t - old[2]))
            fast = math.hypot(v[0], v[1]) > MOVING_SPEED
            prev = tr['v']
            # not just jumping back and forth
            same_dir = prev[0] * v[0] + prev[1] * v[1] > 0.0 or math.hypot(prev[0], prev[1]) < 1e-6
            if fast and same_dir:
                tr['count'] = min(MOVING_COUNT_MAX, tr['count'] + 1)
            else:
                tr['count'] = max(0, tr['count'] - 1)
            tr['v'] = v
        if tr['count'] >= MOVING_CONFIRM:
            tr['last_fast'] = t
        was_moving = tr['moving']
        # tr['moving'] = tr['count'] >= MOVING_CONFIRM
        # FIX: robot got hit (and fell over) at the end of the lane: when the can turns around its speed
        # is ~0 for a moment -> it was "static" again -> into the A* map, no dodge. once it moved
        # it stays a moving object for a while
        # (forever was bad: a can half hidden behind another one "jumped" once -> static can was
        # "moving" for the whole run)
        tr['moving'] = t - tr['last_fast'] < MOVING_STICKY
        if tr['moving']:
            # remember where it drives, A* will try not to drive along there
            # (just found out it moves -> also the places it has been before)
            pts = tr['hist'] if not was_moving else [tr['hist'][-1]]
            img = self.trail.astype(np.uint8)
            for hx, hy, _ in pts:
                row, col = self.to_cell(hx, hy)
                if self.inside(row, col):
                    cv2.circle(img, (col, row), int(TRAIL_RADIUS / self.res), 1, -1)
            self.trail = img > 0
            self.trail_wide = self.dilate(img, ESCAPE_MARGIN) > 0
            self.trail_near = self.dilate(img, TRAIL_NEAR) > 0
            self.update_lane(tr, t)

    def track_moving(self, pose, t):
        """closest MOVING object -> obs_c / obs_v for the dodge part"""
        # FIX: before it only looked at the closest object at all. a static can next to the robot
        # hid the moving one that was coming
        best = None
        best_d = 1e9
        for tr in self.tracks:
            if not tr['moving']:
                continue
            d = math.hypot(tr['c'][0] - pose[0], tr['c'][1] - pose[1])
            if d < best_d:
                best_d = d
                best = tr
        if best is None or best_d > MOVING_DIST:
            self.obs_c = None
            self.moving = False
            return
        self.obs_c = best['c']
        self.obs_v = best['v']
        self.moving = True

    def in_trail(self, x, y, wide=False):
        """is this place in the lane of a moving can? (trail radius ~ can radius + half robot)
        wide=True: lane + a margin, to say "we are really out" (no flipping in/out at the edge)"""
        grid = self.trail_wide if wide else self.trail
        if grid is None:
            return False
        row, col = self.to_cell(x, y)
        return self.inside(row, col) and bool(grid[row, col])

    # ---------------- moving cans: lanes + prediction ----------------
    # the moving cans drive back and forth on a line ("lane"). we collect where a can has been, fit a
    # line, and remember where it really turned around. then we can say where it will be in a few
    # seconds (bounce at the ends), not just "straight on" (that was wrong every time it turned around)
    def update_lane(self, tr, t):
        c = tr['c']
        lane = tr.get('lane')
        if lane is None:
            lane = self.find_lane(c)
            if lane is None:
                lane = {'pts': [], 'm': c, 'd': (1.0, 0.0), 'smin': 0.0, 'smax': 0.0, 'rms': 1.0,
                        'fitted': False, 'min_ok': False, 'max_ok': False,
                        'speed': math.hypot(tr['v'][0], tr['v'][1]), 's': 0.0, 'dir': 0, 't': t,
                        'last_fit': -1e9}
                self.lanes.append(lane)
            tr['lane'] = lane
        lane['pts'].append(c)
        if len(lane['pts']) > LANE_MAX_PTS:
            lane['pts'].pop(0)
        if t - lane['last_fit'] > 1.0 and len(lane['pts']) >= 5:
            self.fit_lane(lane)
            lane['last_fit'] = t
        d = lane['d']
        s = (c[0] - lane['m'][0]) * d[0] + (c[1] - lane['m'][1]) * d[1]
        lane['s'] = s
        lane['t'] = t
        if not lane['fitted'] or len(lane['pts']) < LANE_MIN_PTS:
            return
        vs = tr['v'][0] * d[0] + tr['v'][1] * d[1]      # speed along the lane
        if abs(vs) > LANE_DIR_SPEED:
            new_dir = 1 if vs > 0 else -1
            # it turned around -> this end of the lane is real (not just "seen until here")
            # FIX: used lane['dir'] here. the can went out of view going down, came back going up ->
            # "turned around" at the edge of what we saw -> wrong end, the real end was 0.5m further.
            # robot drove around that fake end and got hit. now: only if the SAME track (seen all the
            # time) turned, and only close to an end of what we have seen
            if tr.get('ldir', 0) != 0 and new_dir != tr['ldir']:
                if abs(s - lane['smin']) < abs(s - lane['smax']):
                    if abs(s - lane['smin']) < LANE_END_TOL:
                        lane['min_ok'] = True
                elif abs(s - lane['smax']) < LANE_END_TOL:
                    lane['max_ok'] = True
            tr['ldir'] = new_dir
            lane['dir'] = new_dir
            if lane['smin'] + 0.3 < s < lane['smax'] - 0.3:     # speed only in the middle, not while turning
                lane['speed'] = 0.8 * lane['speed'] + 0.2 * abs(vs)

    def fit_lane(self, lane):
        P = np.array(lane['pts'])
        m = P.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((P - m).T))
        d = evecs[:, int(np.argmax(evals))]
        if lane['fitted'] and d[0] * lane['d'][0] + d[1] * lane['d'][1] < 0:
            d = -d       # keep the same direction as before, otherwise min / max end swap
        s = (P - m) @ d
        perp = (P - m) @ np.array([-d[1], d[0]])
        lane['m'] = (float(m[0]), float(m[1]))
        lane['d'] = (float(d[0]), float(d[1]))
        # (FIX: 2 / 98 % cut off the very end, the can is there only for a moment -> end 0.2m short)
        lane['smin'] = float(np.percentile(s, 1))
        lane['smax'] = float(np.percentile(s, 99))
        lane['rms'] = float(np.sqrt(np.mean(perp ** 2)))
        lane['fitted'] = True

    def find_lane(self, c):
        for lane in self.lanes:
            if not lane['fitted']:
                if len(lane['pts']) > 0 and math.hypot(c[0] - lane['pts'][-1][0], c[1] - lane['pts'][-1][1]) < 0.6:
                    return lane
                continue
            dx = c[0] - lane['m'][0]
            dy = c[1] - lane['m'][1]
            s = dx * lane['d'][0] + dy * lane['d'][1]
            p = -dx * lane['d'][1] + dy * lane['d'][0]
            if lane['smin'] - 0.6 < s < lane['smax'] + 0.6 and abs(p) < 0.4:
                return lane
        return None

    def lane_ok(self, lane, t):
        """good enough to predict with the back-and-forth model?"""
        # (ends do not have to be known: an unknown end = it may go on, see predict)
        return (lane['fitted'] and len(lane['pts']) >= LANE_MIN_PTS and lane['rms'] < LANE_RMS
                and lane['smax'] - lane['smin'] > 0.6
                and lane['dir'] != 0 and t - lane['t'] < LANE_STALE)

    def fits_lane(self, tr, lane):
        """does the can really drive along the lane right now? (FIX: the first part of a circle looked
        like a straight lane -> wrong prediction. a circle turns away from the line -> use the
        straight line model then)"""
        vx, vy = tr['v']
        sp = math.hypot(vx, vy)
        if sp < 0.1:
            return True        # standing / turning around at the end: fine
        sin_a = abs(vx * lane['d'][1] - vy * lane['d'][0]) / sp
        if sin_a > LANE_ANGLE_TOL:
            lane['bad_until'] = self.now() + 5.0
        return self.now() > lane.get('bad_until', -1e9)

    def lane_dist(self, lane, x, y):
        """distance from (x, y) to the lane segment"""
        dx = x - lane['m'][0]
        dy = y - lane['m'][1]
        s = max(lane['smin'], min(lane['smax'], dx * lane['d'][0] + dy * lane['d'][1]))
        return math.hypot(x - lane['m'][0] - lane['d'][0] * s, y - lane['m'][1] - lane['d'][1] * s)

    def get_movers(self, pose, t):
        """everything that moves and is near: ('lane', lane) = back-and-forth model,
        ('cv', track) = straight line model (first lap, circles, ...)"""
        movers = []
        used = set()
        for tr in self.tracks:
            if not tr['moving']:
                continue
            if math.hypot(tr['c'][0] - pose[0], tr['c'][1] - pose[1]) > MOVER_RANGE:
                continue
            lane = tr.get('lane')
            if lane is not None and self.lane_ok(lane, t) and self.fits_lane(tr, lane):
                movers.extend(self.lane_movers(lane))
                used.add(id(lane))
            else:
                movers.append(('cv', tr))
        # lanes whose can we do not see right now (hidden / out of range) -> still predict it
        for lane in self.lanes:
            if id(lane) in used or not self.lane_ok(lane, t) or t < lane.get('bad_until', -1e9):
                continue
            if self.lane_dist(lane, pose[0], pose[1]) > MOVER_RANGE:
                continue
            movers.extend(self.lane_movers(lane))
        return movers

    def lane_movers(self, lane):
        """('lane', ..) = bounce only at ends we saw it turn, else it goes on.
        an end we did not see: it could ALSO turn right there and come back -> check that too
        (FIX: robot followed the can up the lane, the far end was not seen yet -> 'it goes on, away
        from us' -> can turned at the end and came back at the robot in a 1m wide passage)"""
        if lane['min_ok'] and lane['max_ok']:
            return [('lane', lane)]
        return [('lane', lane), ('lane_b', lane)]

    def predict(self, mover, tt, t):
        """where is the can tt seconds from now"""
        kind, obj = mover
        if kind == 'cv':
            dt = t - obj['t'] + tt
            return obj['c'][0] + obj['v'][0] * dt, obj['c'][1] + obj['v'][1] * dt
        lane = obj
        dt = t - lane['t'] + tt
        # along the lane, bounce at the ends we have SEEN it turn at. an end we have not seen it turn
        # at: maybe the lane goes on (we just did not see that part) -> assume it keeps going
        # turn a bit later than we saw (FIX: path went around the end of the lane, the real end was 0.2m
        # further than the learned one -> 0.44m)
        lo = lane['smin'] - LANE_END_MARGIN if lane['min_ok'] or kind == 'lane_b' else -1e9
        hi = lane['smax'] + LANE_END_MARGIN if lane['max_ok'] or kind == 'lane_b' else 1e9
        s = min(hi, max(lo, lane['s']))
        dirn = lane['dir']
        left = lane['speed'] * dt
        for _ in range(20):
            room = (hi - s) if dirn > 0 else (s - lo)
            if left <= room:
                s += dirn * left
                break
            s += dirn * room      # reached the end -> turn around
            left -= room
            dirn = -dirn
        return lane['m'][0] + lane['d'][0] * s, lane['m'][1] + lane['d'][1] * s

    def mover_horizon(self, mover):
        return LANE_HORIZON if mover[0] != 'cv' else CV_HORIZON

    def mover_dist(self, mover, x, y, tt, t):
        px, py = self.predict(mover, tt, t)
        d = math.hypot(x - px, y - py)
        if mover[0] != 'cv':
            d -= STALE_GROWTH * (t - mover[1]['t'])     # not seen for a while -> less sure
        return d

    # ---------------- robot motion / collision checks ----------------
    def simulate(self, pose, v, w, seconds):
        """robot positions if we drive with (v, w) for some seconds"""
        return self.simulate_plan(pose, [(v, w, seconds)])

    def simulate_plan(self, pose, plan, max_t=1e9):
        """plan = [(v, w, seconds), ...] one after the other"""
        x, y, th = pose
        out = []
        for v, w, dur in plan:
            for k in range(int(round(dur / 0.1))):
                if len(out) * 0.1 >= max_t - 1e-6:
                    return out
                x += v * 0.1 * math.cos(th)
                y += v * 0.1 * math.sin(th)
                th += w * 0.1
                out.append((x, y, th))
        return out

    def plan_rest(self, plan, elapsed):
        """what is left of a plan after 'elapsed' seconds"""
        rest = []
        for v, w, dur in plan:
            if elapsed >= dur:
                elapsed -= dur
                continue
            rest.append((v, w, dur - elapsed))
            elapsed = 0.0
        return rest

    def min_dist_if(self, pose, v, w, movers, t, cap=1e9):
        """drive with (v, w) -> closest distance (centers) to any moving can (predicted)"""
        if len(movers) == 0:
            return 1e9
        horizon = min(cap, max(self.mover_horizon(m) for m in movers))
        traj = self.simulate(pose, v, w, horizon)
        if len(traj) == 0:
            traj = [pose] * int(horizon / 0.1)
        best = 1e9
        for k, (rx, ry, _) in enumerate(traj, 1):
            tt = k * 0.1
            for m in movers:
                if tt <= min(cap, self.mover_horizon(m)):
                    best = min(best, self.mover_dist(m, rx, ry, tt, t))
        return best

    def in_footprint(self, rx, ry, th, px, py, foot=None):
        """is the point (px, py) inside the robot box when the robot is at (rx, ry, th)?"""
        return self.depth_in_footprint(rx, ry, th, px, py, foot) > 0.0

    def depth_in_footprint(self, rx, ry, th, px, py, foot=None):
        """how deep is the point inside the robot box (m, <= 0 = outside)"""
        back, front, side = foot if foot is not None else (FOOT_BACK, FOOT_FRONT, FOOT_SIDE)
        dx = px - rx
        dy = py - ry
        fx = math.cos(th) * dx + math.sin(th) * dy     # into robot frame
        fy = -math.sin(th) * dx + math.cos(th) * dy
        return min(fx - back, front - fx, side - abs(fy))

    def near_points(self, pose, skip_moving=True):
        """laser points closer than 1.5 m, in the map frame (N x 2 array)"""
        if self.scan is None:
            return np.zeros((0, 2))
        x, y, yaw = pose
        r = np.asarray(self.scan.ranges, dtype=float)
        a = self.scan.angle_min + np.arange(len(r)) * self.scan.angle_increment
        ok = np.isfinite(r) & (r >= self.scan.range_min) & (r <= 1.5)
        r = r[ok]
        a = a[ok]
        bx = LIDAR_X + r * np.cos(a)
        by = r * np.sin(a)
        px = x + math.cos(yaw) * bx - math.sin(yaw) * by
        py = y + math.sin(yaw) * bx + math.cos(yaw) * by
        if skip_moving:
            # the moving cans themselves are handled by the prediction, not as walls
            # (FIX: was only the closest one -> obs_c could be None and crash)
            keep = np.ones(len(px), bool)
            for tr in self.tracks:
                if tr['moving']:
                    keep &= np.hypot(px - tr['c'][0], py - tr['c'][1]) >= 0.45
            px = px[keep]
            py = py[keep]
        return np.stack([px, py], axis=1)

    def traj_hits(self, pose, traj, pts, foot=None):
        """does the robot box hit one of the points somewhere on the trajectory?"""
        if len(traj) == 0 or len(pts) == 0:
            return False
        back, front, side = foot if foot is not None else (FOOT_BACK, FOOT_FRONT, FOOT_SIDE)
        T = np.asarray([pose] + list(traj))
        dx = pts[None, :, 0] - T[:, None, 0]
        dy = pts[None, :, 1] - T[:, None, 1]
        c = np.cos(T[:, 2])[:, None]
        s = np.sin(T[:, 2])[:, None]
        fx = c * dx + s * dy
        fy = -s * dx + c * dy
        depth = np.minimum(np.minimum(fx - back, front - fx), side - np.abs(fy))
        d0 = depth[0]
        inside0 = d0 > 0.0
        # FIX: use the real robot box, not a circle (back corners stick out)
        if np.any(depth[1:, ~inside0] > 0.0):
            return True
        # already inside the margin now -> every move would "hit" and the robot gets stuck.
        # only bad if this move pushes the point deeper into the robot box
        # (was: center distance. turning on the spot does not change that -> the back corner
        # swept into the wall and it never noticed)
        if np.any(depth[1:, inside0] > d0[inside0] + 0.01):
            return True
        return False

    def hits_wall(self, pose, v, w, seconds=1.0, skip_moving=True, foot=None):
        """would (v, w) for some seconds bring us too close to a wall / other obstacle (lidar points)?"""
        if self.scan is None:
            return False
        return self.traj_hits(pose, self.simulate(pose, v, w, seconds), self.near_points(pose, skip_moving), foot)

    # ---------------- crossing a lane at the right time ----------------
    def turn_delay(self, pose):
        """seconds the robot needs to turn on the spot before it can drive along the path"""
        if len(self.path) == 0:
            return 0.0
        tx, ty = self.path[min(len(self.path) - 1, self.path_idx + 4)]
        err = abs(angle_wrap(math.atan2(ty - pose[1], tx - pose[0]) - pose[2]))
        return max(0.0, err - TURN_IN_PLACE * 0.5) / TURN_W

    def path_slack(self, pose, movers, t, speed, cap=1e9):
        """follow our path with 'speed' -> how much room is left to the (predicted) moving cans.
        < 0 = too close. inside a lane (crossing it) we want SAFE_DIST, next to a lane PASS_DIST
        (FIX: path ran next to the lane, 0.55m from the can line. with SAFE_DIST everywhere the path
        was never 'clear' when the can drove by -> robot waited forever)"""
        if len(movers) == 0:
            return 1e9
        horizon = min(cap, max(self.mover_horizon(m) for m in movers))
        delay = self.turn_delay(pose)
        best = 1e9
        for k in range(1, int(horizon / 0.1) + 1):
            tt = k * 0.1
            i = min(len(self.path) - 1, self.path_idx + int(max(0.0, tt - delay) * speed / 0.1))   # path points are 0.1m apart
            px, py = self.path[i]
            for m in movers:
                if tt <= min(cap, self.mover_horizon(m)):
                    best = min(best, self.mover_dist(m, px, py, tt, t) - self.need_dist(px, py, m))
        return best

    def path_clear(self, pose, movers, t, cap=1e9):
        """can we follow the path now (fast or a bit slow) without any can coming close?"""
        for speed in (PATH_V_SLOW, MAX_V):
            if self.path_slack(pose, movers, t, speed, cap) <= 0.0:
                return False
        return True

    def in_lane_band(self, x, y, lane, band):
        """closer than 'band' to the line of the lane (also past an end we have not seen it turn at)?"""
        dx = x - lane['m'][0]
        dy = y - lane['m'][1]
        s = dx * lane['d'][0] + dy * lane['d'][1]
        p = -dx * lane['d'][1] + dy * lane['d'][0]
        lo = lane['smin'] - LANE_END_MARGIN - band if lane['min_ok'] else -1e9
        hi = lane['smax'] + LANE_END_MARGIN + band if lane['max_ok'] else 1e9
        return abs(p) < band and lo < s < hi

    def need_dist(self, x, y, mover):
        """how far the can has to stay from this point of our path: crossing its lane -> SAFE_DIST
        (timing can be a bit off), next to the lane -> PASS_DIST (it just drives by)
        FIX: used the trail grid for "crossing". the trail is a bit wider than the lane (noise of the
        can center) -> a path point 0.5m beside the lane counted as crossing, the can drove by at
        0.56m every time -> never clear -> robot waited for ever in the narrow passage"""
        if mover[0] != 'cv':
            return SAFE_DIST if self.in_lane_band(x, y, mover[1], LANE_CROSS_BAND) else PASS_DIST
        return SAFE_DIST if self.in_trail(x, y) else PASS_DIST

    def lane_entry_ahead(self, movers):
        """how many path points until the path starts CROSSING a lane (None = not soon)
        FIX: used the trail grid. in a narrow passage next to a lane the robot is always "at the
        trail" -> stopped right there and needed a gap for the whole way along the lane (1.7m)
        -> waited for ever. now: the part next to the lane is driven, it waits just before the
        part that really crosses (needs SAFE_DIST)"""
        for k in range(0, 40):
            i = self.path_idx + k
            if i >= len(self.path):
                return None
            px, py = self.path[i]
            for m in movers:
                if self.need_dist(px, py, m) >= SAFE_DIST:
                    return k
        return None

    def wait_ok(self, pose, movers, t):
        """is standing here safe while the cans drive on? next to a lane: PASS_DIST is enough
        (FIX: 0.62 everywhere -> the can driving by next to the robot "was not safe" -> dodge)"""
        x, y = pose[0], pose[1]
        for m in movers:
            need = WAIT_SAFE_DIST if self.need_dist(x, y, m) >= SAFE_DIST else PASS_DIST
            for k in range(1, int(self.mover_horizon(m) / 0.1) + 1):
                if self.mover_dist(m, x, y, k * 0.1, t) <= need:
                    return False
        return True

    # ---------------- getting out of a lane ----------------
    def escape_plans(self, pose, movers, t):
        """candidate ways out: the old arcs, and NEW: turn to go across the lane, then straight
        (FIX: robot drove into the lane head-on, can coming -> no arc got it out within 3 s,
        it backed up inside the lane for 6 s)"""
        plans = [[(v, w, ESCAPE_HORIZON)] for v, w in ESCAPE_CMDS]
        # direction of the closest moving thing
        best = None
        best_d = 1e9
        for m in movers:
            px, py = self.predict(m, 0.0, t)
            d = math.hypot(px - pose[0], py - pose[1])
            if d < best_d:
                best_d = d
                best = m
        if best is None:
            return plans
        if best[0] != 'cv':
            base = math.atan2(best[1]['d'][1], best[1]['d'][0])
        else:
            vx, vy = best[1]['v']
            if math.hypot(vx, vy) < 0.05:
                return plans
            base = math.atan2(vy, vx)
        for side in (math.pi / 2, -math.pi / 2):
            for tilt in (0.0, 0.5, -0.5):
                dh = angle_wrap(base + side + tilt - pose[2])
                w = TURN_W if dh > 0 else -TURN_W
                plans.append([(0.0, w, abs(dh) / TURN_W), (MAX_V, 0.0, ESCAPE_HORIZON)])
        return plans

    def escape_eval(self, pose, plan, movers, t):
        """follow the plan: after how many seconds are we out of the lane, how close does a can
        get until then? -> (exit_time or None, min distance, trajectory until out)"""
        traj = self.simulate_plan(pose, plan, ESCAPE_MAX_T)
        dmin = 1e9
        for k, (rx, ry, _) in enumerate(traj, 1):
            tt = k * 0.1
            for m in movers:
                dmin = min(dmin, self.mover_dist(m, rx, ry, tt, t))
            if not self.in_trail(rx, ry, wide=True):
                return tt, dmin, traj[:k]
        return None, dmin, traj

    def escape_ok(self, pose, plan, movers, t, pts=None):
        exit_t, dmin, traj = self.escape_eval(pose, plan, movers, t)
        if exit_t is None or dmin < ESCAPE_MIN_DIST:
            return False
        if pts is None:
            pts = self.near_points(pose)
        ext = traj + self.simulate_plan(traj[-1], self.plan_rest(plan, exit_t), 0.3)
        return not self.traj_hits(pose, ext, pts)

    def choose_escape(self, pose, movers, t):
        """we are in the lane of a moving can -> the way that gets us out fastest (and safe)"""
        gx, gy = self.path[min(len(self.path) - 1, self.path_idx + 10)]   # path point ~1m ahead
        pts = self.near_points(pose)
        best = None
        best_score = 1e9
        for plan in self.escape_plans(pose, movers, t):
            exit_t, dmin, traj = self.escape_eval(pose, plan, movers, t)
            if exit_t is None or dmin < ESCAPE_MIN_DIST:
                continue
            if self.traj_hits(pose, traj + self.simulate_plan(traj[-1], self.plan_rest(plan, exit_t), 0.3), pts):
                continue
            ex, ey, _ = traj[-1]
            # out fast first, then: out on the side where our path goes
            score = exit_t + 0.3 * math.hypot(ex - gx, ey - gy)
            if score < best_score:
                best = plan
                best_score = score
        if best is None:
            self.get_logger().info('in the lane of a moving obstacle, no safe way out found',
                                   throttle_duration_sec=1.0)
            return None      # -> normal dodge (biggest distance)
        self.escape_plan = best
        self.escape_t0 = t
        self.get_logger().info('in the lane of a moving obstacle -> get out: ' +
                               ' then '.join(f'(v={v:.2f} w={w:.1f} {d:.1f}s)' for v, w, d in best))
        return best[0][0], best[0][1]

    # ---------------- main decision ----------------
    def moving_obstacle_check(self, pose, t):
        """moving trash can will hit us? returns a command or None (= keep following the path)"""
        self.track_moving(pose, t)
        movers = self.get_movers(pose, t)
        in_lane = self.in_trail(pose[0], pose[1])
        # FIX: robot right at the edge of the lane -> in / out / in every 0.1 s -> the escape was
        # dropped and chosen again all the time. escape is only done when we are out by a margin
        if not self.in_trail(pose[0], pose[1], wide=True):
            self.escape_plan = None
        if len(movers) == 0 or len(self.path) == 0:
            self.escape_plan = None
            return None
        # FIX: path was planned before we knew the lane -> it went right up the middle of the lane.
        # lane got bigger since the last plan and our path goes along inside it -> plan again
        trail_now = int(self.trail.sum())
        if self.escape_plan is None and t - self.last_replan > 2.0 and trail_now > self.trail_at_plan + 40:
            inside = sum(1 for p in self.path[self.path_idx:self.path_idx + 30] if self.in_trail(p[0], p[1]))
            if inside * 0.1 > 1.0:
                self.get_logger().info('our path goes along a lane we just learned -> plan again')
                self.replan(pose, 'lane')
        # FIX: after getting out of a lane the robot was 0.3m next to its old path, the old path went
        # back through the lane -> "wait" for ever (the normal replan after a dodge never came,
        # every wait counts as dodge). off the path -> plan again from here first
        if self.escape_plan is None and t - self.last_replan > REPLAN_COOLDOWN:
            px, py = self.path[min(self.path_idx, len(self.path) - 1)]
            if math.hypot(px - pose[0], py - pose[1]) > OFF_PATH:
                self.get_logger().info('off the path -> plan again from here')
                self.replan(pose, 'off')
        # already getting out of its lane -> keep going the same way until we are out
        # FIX: robot got hit at the end of the lane: dodge was chosen again every 0.5 s and flipped
        # forward / backward / forward ... -> stayed 4 s in the lane. pick a way out once and stick to it
        if self.escape_plan is not None:
            rest = self.plan_rest(self.escape_plan, t - self.escape_t0)
            if len(rest) > 0 and self.escape_ok(pose, rest, movers, t):
                return rest[0][0], rest[0][1]
            if len(rest) > 0:
                self.get_logger().info('escape way is not safe anymore -> choose again')
            self.escape_plan = None
        # 1) following the path is fine for the next seconds (lane model: 8 s = the whole crossing)
        # if self.path_min_dist() > SAFE_DIST:
        if self.path_clear(pose, movers, t):
            return None
        if not in_lane:
            # 2) not in a lane: drive up to the lane, stop just before it and wait for a gap
            # FIX: robot stopped wherever it noticed the can (often 1-2 m before the lane) -> needed a
            # much bigger gap to get across -> waited 15 s again and again
            ahead = self.lane_entry_ahead(movers)
            if ahead is not None and ahead * 0.1 > APPROACH_STOP and \
                    self.path_clear(pose, movers, t, NEAR_HORIZON):
                return None
            # FIX: never wait INSIDE its lane (see in_lane)
            if self.wait_ok(pose, movers, t):
                kinds = '+'.join(sorted(set(m[0] for m in movers)))
                self.get_logger().info(f'moving obstacle will cross our path -> wait ({kinds} model)',
                                       throttle_duration_sec=1.0)
                return 0.0, 0.0
        else:
            # 3) in its lane -> get out of the lane as fast as possible (and stick to it)
            cmd = self.choose_escape(pose, movers, t)
            if cmd is not None:
                return cmd
        # 4) it will hit us even if we wait -> get out of the way. try a few (v, w) and take the best
        # (first version only had "stop", the can drove into the robot from the side)
        # FIX: "take the biggest distance" almost always picked backing up, even when going
        # around in front was safe too. now: from the ones that are safe enough take the one that
        # gets closest to our path ahead. only if none is safe enough take the biggest distance
        best = None
        best_score = -1e9
        fallback = (0.0, 0.0)
        fallback_d = -1.0
        gx, gy = self.path[min(len(self.path) - 1, self.path_idx + 10)]   # path point ~1m ahead
        for v, w in [(MAX_V, 0.0), (MAX_V, 0.8), (MAX_V, -0.8), (-0.15, 0.0), (-0.15, 0.8), (-0.15, -0.8)]:
            # FIX: dodged backwards into the wall once -> check the lidar points first
            if self.hits_wall(pose, v, w):
                continue
            d = self.min_dist_if(pose, v, w, movers, t, cap=3.0)
            if d > fallback_d:
                fallback = (v, w)
                fallback_d = d
            if d < DODGE_OK:
                continue
            ex, ey, _ = self.simulate(pose, v, w, 1.0)[-1]
            score = -math.hypot(ex - gx, ey - gy)
            if self.in_trail(ex, ey):
                score -= 1.0      # FIX: ending up in its lane is bad, prefer getting out of it
            if score > best_score:
                best = (v, w)
                best_score = score
        if best is None:
            best = fallback
        self.get_logger().info(f'moving obstacle coming at us -> dodge v={best[0]:.2f} w={best[1]:.1f}',
                               throttle_duration_sec=1.0)
        return best

    def path_blocked(self):
        # FIX: only static things. a moving can crossing the path made a replan every second, and
        # the new path was the same anyway (moving cans are handled by moving_obstacle_check)
        # if len(self.new_obs) == 0:
        if len(self.static_obs) == 0:
            return False
        n = int(BLOCK_DIST / 0.1)
        for p in self.path[self.path_idx:self.path_idx + n]:
            # for o in self.new_obs:
            for o in self.static_obs:
                # if math.hypot(p[0] - o[0], p[1] - o[1]) < BLOCK_CLEAR:
                # FIX: path made with the small inflation is only 0.2m from the can -> was "blocked"
                # again every second. block_clear gets smaller after such a path
                if math.hypot(p[0] - o[0], p[1] - o[1]) < self.block_clear:
                    return True
        return False

    def front_blocked(self, pose, dist):
        """new obstacle right in front of the robot?"""
        x, y, yaw = pose
        # for o in self.new_obs:
        # FIX: stopped for the moving can, standing right in its lane -> got hit. in a lane only stop
        # for static things (moving cans are handled by moving_obstacle_check). outside a lane
        # stopping is safe -> stop for everything
        pts = self.static_obs if self.in_trail(x, y) else self.new_obs
        for o in pts:
            dx = o[0] - x
            dy = o[1] - y
            fx = math.cos(yaw) * dx + math.sin(yaw) * dy     # into robot frame
            fy = -math.sin(yaw) * dx + math.cos(yaw) * dy
            if 0.0 < fx < 0.077 + dist and abs(fy) < 0.20:
                return True
        return False

    # ---------------- A* ----------------
    def make_plan(self, pose, obs_inflate=OBS_INFLATE):
        blocked = self.static_blocked.copy()
        if obs_inflate > 0:
            # put the new obstacles into the map
            img = blocked.astype(np.uint8)   # cv2.circle does not work on bool arrays
            # for o in self.new_obs:
            for o in self.obs_memory:      # FIX: use memory, the scan loses part of the can when turning
                row, col = self.to_cell(o[0], o[1])
                if self.inside(row, col):
                    cv2.circle(img, (col, row), int(obs_inflate / self.res), 1, -1)
            blocked = img > 0

        start = self.to_cell(pose[0], pose[1])
        goal = self.to_cell(self.goal[0], self.goal[1])
        if not self.inside(*start) or not self.inside(*goal):
            return False
        # FIX: robot sometimes starts inside the inflated area (after backing off) -> A* returns
        # nothing. Start from the closest free cell instead
        if blocked[start]:
            start = self.closest_free(blocked, start)
        goal_moved = False
        if blocked[goal]:
            goal = self.closest_free(blocked, goal)
            goal_moved = True
        if start is None or goal is None:
            return False

        cells = self.astar(blocked, start, goal)
        # if cells is None and use_obstacles:
        #     return self.make_plan(pose, use_obstacles=False)
        # FIX: the trash can next to the left room door + inflation closed the door. planning
        # without the can made the robot drive into it again and again. try a smaller inflation
        # around the can first, only then ignore it
        if cells is None and obs_inflate == OBS_INFLATE:
            self.get_logger().warn('A* failed, try smaller inflation around the obstacles')
            return self.make_plan(pose, OBS_INFLATE_SMALL)
        if cells is None and obs_inflate > 0:
            self.get_logger().warn('A* failed with obstacles, try without')
            return self.make_plan(pose, 0.0)
        if cells is None:
            return False

        # path = [self.to_world(r, c) for r, c in cells]
        # FIX: every cell = 5cm points, pure pursuit was shaky. keep every 2nd -> 10cm
        path = [self.to_world(r, c) for r, c in cells[::2]]
        path.append(self.to_world(*cells[-1]))
        # path[-1] = (self.goal[0], self.goal[1])
        # FIX: goal very close to a wall -> robot scraped the wall trying to reach it exactly.
        # if the goal is inside the inflated area, the free cell next to it is the new goal
        if goal_moved:
            self.goal = path[-1]
        else:
            path[-1] = (self.goal[0], self.goal[1])
        self.path = path
        self.path_idx = 0
        self.last_replan = self.now()
        self.trail_at_plan = int(self.trail.sum())
        self.publish_path()
        return True

    def closest_free(self, blocked, cell):
        free = np.argwhere(~blocked)
        if len(free) == 0:
            return None
        d = (free[:, 0] - cell[0]) ** 2 + (free[:, 1] - cell[1]) ** 2
        k = int(np.argmin(d))
        return (int(free[k, 0]), int(free[k, 1]))

    def astar(self, blocked, start, goal):
        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        open_list = []
        heapq.heappush(open_list, (0.0, start))
        g = {start: 0.0}
        parent = {start: None}
        closed = set()
        while open_list:
            f, cur = heapq.heappop(open_list)
            if cur in closed:
                continue      # FIX: same cell was expanded many times, A* took >5 s
            closed.add(cur)
            if cur == goal:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            for dr, dc, step in moves:
                nxt = (cur[0] + dr, cur[1] + dc)
                if not self.inside(nxt[0], nxt[1]) or blocked[nxt]:
                    continue
                # FIX: diagonal moves cut through wall corners
                if dr != 0 and dc != 0:
                    if blocked[cur[0] + dr, cur[1]] or blocked[cur[0], cur[1] + dc]:
                        continue
                cost = step
                # FIX: path was hugging the walls -> extra cost near walls, path goes in the middle
                if self.near_wall[nxt]:
                    cost += NEAR_WALL_COST
                # FIX: path went right along the wall where the moving can drives up and down
                # (0.5m from the wall = exactly its track). seen it once -> avoid driving along there
                if self.trail[nxt]:
                    cost += TRAIL_COST
                elif self.trail_near[nxt]:
                    cost += TRAIL_NEAR_COST     # next to a lane: ok, but a bit farther away is better
                new_g = g[cur] + cost
                if nxt not in g or new_g < g[nxt]:
                    g[nxt] = new_g
                    parent[nxt] = cur
                    h = math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                    heapq.heappush(open_list, (new_g + h, nxt))
        return None

    def publish_path(self):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    # ---------------- local replanning with RRT* ----------------
    def obstacle_grid(self, obs_inflate):
        """walls + the static cans we remember (same as in make_plan)"""
        blocked = self.static_blocked.copy()
        if obs_inflate > 0:
            img = blocked.astype(np.uint8)
            for o in self.obs_memory:
                row, col = self.to_cell(o[0], o[1])
                if self.inside(row, col):
                    cv2.circle(img, (col, row), int(obs_inflate / self.res), 1, -1)
            blocked = img > 0
        return blocked

    def is_free(self, blocked, x, y):
        row, col = self.to_cell(x, y)
        return self.inside(row, col) and not blocked[row, col]

    def segment_cost(self, blocked, a, b):
        """None if the straight edge a-b touches something, else its cost (= length, longer when
        it runs inside the lane of a moving can, like TRAIL_COST in A*)"""
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        n = int(d / (self.res * 0.5)) + 1    # check every half cell
        ts = np.linspace(0.0, 1.0, n + 1)
        rows = np.floor((a[1] + ts * (b[1] - a[1]) - self.oy) / self.res).astype(int)
        cols = np.floor((a[0] + ts * (b[0] - a[0]) - self.ox) / self.res).astype(int)
        if rows.min() < 0 or cols.min() < 0 or rows.max() >= blocked.shape[0] or cols.max() >= blocked.shape[1]:
            return None
        if blocked[rows, cols].any():
            return None
        return d * (1.0 + RRT_TRAIL_EXTRA * float(self.trail[rows, cols].mean()))

    def tree_cost(self, ecost, parent, i):
        # walk up to the root and add the edge costs (the stored costs get old after rewiring)
        c = 0.0
        count = 0
        while parent[i] != -1 and count < 5000:
            c += ecost[i]
            i = parent[i]
            count += 1
        return c

    def rrt_star(self, blocked, start, goal, margin):
        P = np.zeros((RRT_MAX_ITER + 1, 2))
        P[0] = start
        n = 1
        parent = [-1]
        ecost = [0.0]       # cost of the edge to the parent
        cost = [0.0]        # cost from the root (can be too big for children after a rewire, never too small)
        xmin = min(start[0], goal[0]) - margin
        xmax = max(start[0], goal[0]) + margin
        ymin = min(start[1], goal[1]) - margin
        ymax = max(start[1], goal[1]) + margin
        goal_nodes = {}     # node -> cost of its edge to the goal
        t0 = time.time()
        t_found = None

        for it in range(RRT_MAX_ITER):
            now = time.time()
            if now - t0 > RRT_MAX_TIME:
                break
            if t_found is not None and now - t_found > RRT_EXTRA_TIME:
                break
            # 1) random sample (sometimes the goal itself)
            if random.random() < RRT_GOAL_BIAS:
                sample = goal
            else:
                sample = (random.uniform(xmin, xmax), random.uniform(ymin, ymax))
            # 2) nearest node
            d = np.hypot(P[:n, 0] - sample[0], P[:n, 1] - sample[1])
            near_i = int(np.argmin(d))
            near_d = float(d[near_i])
            if near_d < 1e-6:
                continue
            # 3) steer: at most RRT_STEP from the nearest node
            if near_d > RRT_STEP:
                k = RRT_STEP / near_d
                new = (P[near_i, 0] + k * (sample[0] - P[near_i, 0]), P[near_i, 1] + k * (sample[1] - P[near_i, 1]))
            else:
                new = sample
            c_near = self.segment_cost(blocked, P[near_i], new)
            if c_near is None:
                continue
            # 4) choose the best parent among the neighbours (this is the * part)
            dn = np.hypot(P[:n, 0] - new[0], P[:n, 1] - new[1])
            neigh = [int(i) for i in np.nonzero(dn < RRT_RADIUS)[0]]
            best_parent = near_i
            best_e = c_near
            best_c = cost[near_i] + c_near
            for i in neigh:
                if i == near_i or cost[i] + dn[i] >= best_c:    # straight line is the cheapest possible
                    continue
                e = self.segment_cost(blocked, P[i], new)
                if e is not None and cost[i] + e < best_c:
                    best_parent = i
                    best_e = e
                    best_c = cost[i] + e
            P[n] = new
            parent.append(best_parent)
            ecost.append(best_e)
            cost.append(best_c)
            new_i = n
            n += 1
            # 5) rewire: neighbours go through the new node if that is cheaper
            for i in neigh:
                if i == best_parent or best_c + dn[i] >= cost[i]:
                    continue
                e = self.segment_cost(blocked, new, P[i])
                if e is not None and best_c + e < cost[i]:
                    parent[i] = new_i
                    ecost[i] = e
                    cost[i] = best_c + e
            # 6) close enough to the goal?
            if math.hypot(new[0] - goal[0], new[1] - goal[1]) < RRT_STEP:
                e = self.segment_cost(blocked, new, goal)
                if e is not None:
                    goal_nodes[new_i] = e
                    if t_found is None:
                        t_found = time.time()

        if len(goal_nodes) == 0:
            return None, n
        best = min(goal_nodes, key=lambda i: self.tree_cost(ecost, parent, i) + goal_nodes[i])
        path = [tuple(goal)]
        i = best
        while i != -1:
            path.append((float(P[i, 0]), float(P[i, 1])))
            i = parent[i]
        path.reverse()
        return path, n

    def shortcut(self, blocked, pts):
        """RRT paths are zig-zag -> jump over points when the straight edge is free and not worse"""
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            nxt = i + 1
            along = self.segment_cost(blocked, pts[i], pts[i + 1])
            for k in range(i + 2, len(pts)):
                along += self.segment_cost(blocked, pts[k - 1], pts[k]) or 1e9
                c = self.segment_cost(blocked, pts[i], pts[k])
                if c is not None and c <= along + 1e-6:
                    nxt = k
            out.append(pts[nxt])
            i = nxt
        return out

    def rejoin_index(self, pose, blocked, reason):
        """where does the local piece join the old path again? (index, number of bad path points)"""
        n = len(self.path)
        hi = min(n, self.path_idx + 60)
        base = self.path_idx
        best_d = 1e9
        for i in range(self.path_idx, hi):
            d = math.hypot(self.path[i][0] - pose[0], self.path[i][1] - pose[1])
            if d < best_d:
                best_d = d
                base = i

        def bad(i):
            x, y = self.path[i]
            if not self.is_free(blocked, x, y):
                return True
            return reason == 'lane' and self.in_trail(x, y)     # path along a lane we just learned

        last_bad = -1
        nbad = 0
        for i in range(base, min(n, base + RRT_LOOK_PTS)):
            if bad(i):
                last_bad = i
                nbad += 1
        j = base + REJOIN_MIN_PTS
        if last_bad >= 0:
            j = max(j, last_bad + int(REJOIN_AFTER / 0.1))
        j = min(j, n - 1)
        while j < n - 1 and bad(j):
            j += 1
        if not self.is_free(blocked, self.path[j][0], self.path[j][1]):
            return None, nbad
        return j, nbad

    def replan(self, pose, reason):
        """plan again, but only locally: RRT* from the robot to a point of the old path behind the
        problem (can on the path / robot off the path / lane). the rest of the old path stays.
        reason: 'blocked', 'off', 'dodge', 'backup', 'lane'. A* over the whole map only if RRT* fails"""
        if len(self.path) == 0 or self.goal is None:
            return self.make_plan(pose)
        self.send(0.0, 0.0)      # planning takes a few 100 ms, do not keep driving with the old command
        for infl, margin in RRT_TRIES:
            blocked = self.obstacle_grid(infl)
            j, nbad = self.rejoin_index(pose, blocked, reason)
            if j is None:
                continue
            if reason == 'blocked' and nbad == 0:
                return True          # not blocked in the inflated map, nothing to do
            goal = self.path[j]
            start = (pose[0], pose[1])
            # FIX: robot itself inside the inflated circle of the can -> no edge was ever free
            if not self.is_free(blocked, start[0], start[1]):
                cell = self.closest_free(blocked, self.to_cell(start[0], start[1]))
                if cell is None:
                    continue
                start = self.to_world(*cell)
            t0 = time.time()
            rrt_path, n_nodes = self.rrt_star(blocked, start, goal, margin)
            if rrt_path is None:
                continue
            rrt_path = self.shortcut(blocked, rrt_path)
            self.get_logger().info(f'local RRT* ({reason}) ok: {n_nodes} nodes, {len(rrt_path)} waypoints, '
                                   f'rejoin at path point {j} of {len(self.path)}, '
                                   f'inflation {infl:.2f}, {(time.time() - t0) * 1000:.0f} ms')
            # FIX: rrt edges are long but the rest of the code expects ~0.1m between path points
            # (path_blocked, path_idx search) -> split the edges
            local = [rrt_path[0]]
            for k in range(1, len(rrt_path)):
                a = rrt_path[k - 1]
                b = rrt_path[k]
                m = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1))
                for q in range(1, m + 1):
                    local.append((a[0] + (b[0] - a[0]) * q / m, a[1] + (b[1] - a[1]) * q / m))
            self.path = local + self.path[j + 1:]
            self.path_idx = 0
            self.last_replan = self.now()
            self.trail_at_plan = int(self.trail.sum())
            self.block_clear = BLOCK_CLEAR if infl >= OBS_INFLATE else BLOCK_CLEAR_SMALL
            self.publish_path()
            self.publish_rrt(rrt_path)
            return True
        self.get_logger().warn(f'local RRT* ({reason}) found nothing -> A* over the whole map')
        return self.make_plan(pose)

    def publish_rrt(self, pts):
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.rrt_pub.publish(msg)

    # ---------------- path following ----------------
    def follow_path(self, pose):
        x, y, yaw = pose
        # closest path point (only look forward a bit so it does not jump back)
        best = self.path_idx
        best_d = 1e9
        for i in range(self.path_idx, min(len(self.path), self.path_idx + 20)):
            d = math.hypot(self.path[i][0] - x, self.path[i][1] - y)
            if d < best_d:
                best_d = d
                best = i
        self.path_idx = best

        # lookahead point
        target = self.path[-1]
        for i in range(self.path_idx, len(self.path)):
            if math.hypot(self.path[i][0] - x, self.path[i][1] - y) > LOOKAHEAD:
                target = self.path[i]
                break

        err = angle_wrap(math.atan2(target[1] - y, target[0] - x) - yaw)
        if abs(err) > TURN_IN_PLACE:
            w = MAX_W * 0.7 if err > 0 else -MAX_W * 0.7
            # return 0.0, w
            # FIX: turned on the spot right next to a wall, the back corner (0.26m from the center)
            # swept into it and the robot climbed the wall. check the turn first
            return self.safe_turn(pose, err, w)

        # v = MAX_V
        self.turn_dir = 0     # not turning on the spot anymore
        v = MAX_V * (1.0 - abs(err) / 1.2)   # FIX: slow down in turns, it went wide and hit the door frame
        dist_goal = math.hypot(self.path[-1][0] - x, self.path[-1][1] - y)
        if dist_goal < 0.5:
            v = min(v, 0.5 * dist_goal + 0.03)   # FIX: overshoot at the goal
        v = max(v, 0.05)
        # w = 2.5 * err      # oscillates
        w = 1.5 * err
        w = max(-MAX_W, min(MAX_W, w))
        return v, w

    def safe_turn(self, pose, err, w):
        """turn on the spot, but not if the robot box would sweep into something"""
        # FIX: first version changed the turn direction every tick (left blocked a bit -> right ->
        # left ...). remember the direction we picked
        dirs = [w, -w]
        if self.turn_dir != 0 and self.turn_dir * w < 0:
            dirs = [-w, w]
        for ww in dirs:
            ang = abs(err) if ww * err > 0 else 2 * math.pi - abs(err)
            if not self.hits_wall(pose, 0.0, ww, min(ang / abs(ww), TURN_CHECK_TIME), skip_moving=False, foot=TURN_FOOT):
                if ww * err < 0:
                    self.get_logger().info('turn would hit the wall -> turn the other way', throttle_duration_sec=1.0)
                self.turn_dir = 1 if ww > 0 else -1
                return 0.0, ww
        # both ways blocked (e.g. driving along a wall, 0.2m away: the back corner is 0.26m from the
        # center, turning swings it into the wall). turning on the spot needs the center ~0.27m away
        # from everything -> small move (also arcs, e.g. backing up while turning so the tail swings
        # away) that moves the CENTER farthest from the closest point, then try again
        pts = self.near_points(pose, skip_moving=False)
        if len(pts) == 0:
            return 0.0, w
        best = None
        best_room = -1e9
        for v, w2 in TURN_ESCAPE_CMDS:
            if self.hits_wall(pose, v, w2, TURN_ESCAPE_TIME, skip_moving=False, foot=TURN_FOOT):
                continue
            ex, ey, _ = self.simulate(pose, v, w2, TURN_ESCAPE_TIME)[-1]
            room = min(math.hypot(px - ex, py - ey) for px, py in pts)
            if room > best_room:
                best_room = room
                best = (v, w2)
        if best is not None:
            self.get_logger().info(f'too close to the wall to turn -> move v={best[0]:+.2f} w={best[1]:+.1f} first',
                                   throttle_duration_sec=1.0)
            return best
        self.get_logger().warn('stuck: cannot turn or move safely', throttle_duration_sec=1.0)
        return 0.0, 0.0

    def send(self, v, w):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    # ---------------- main loop ----------------
    def timer_cb(self):
        if self.occ is None:
            if self.now() - self.start_time > 5.0:
                try:
                    self.load_map_file()
                except Exception as e:
                    self.get_logger().warn(f'waiting for map ({e})', throttle_duration_sec=2.0)
            return

        pose = self.get_pose()
        if pose is None:
            self.get_logger().info('waiting for localization', throttle_duration_sec=2.0)
            return

        self.update_obstacles(pose)
        t = self.now()

        if self.state == 'IDLE':
            self.send(0.0, 0.0)
            return

        # moving trash can coming at us -> get out of its way for a moment
        cmd = self.moving_obstacle_check(pose, t)
        if cmd is not None:
            self.dodge_until = t + DODGE_TIME
            self.dodge_cmd = cmd
        if t < self.dodge_until:
            self.send(self.dodge_cmd[0], self.dodge_cmd[1])
            self.replan_after_dodge = True
            return
        if self.replan_after_dodge and self.state == 'FOLLOW':
            # robot is off the path now, and the trail of the can is known -> new A* path
            self.replan_after_dodge = False
            self.replan(pose, 'dodge')

        if self.state == 'BACKUP':
            # if t < self.backup_until:
            # FIX: backed up without looking behind -> check first, stop backing if something is there
            if t < self.backup_until and not self.hits_wall(pose, -0.08, 0.0, 0.5, skip_moving=False):
                self.send(-0.08, 0.0)
                return
            self.replan(pose, 'backup')
            self.state = 'FOLLOW'

        # state FOLLOW
        if len(self.path) == 0:
            self.send(0.0, 0.0)
            return
        if math.hypot(self.goal[0] - pose[0], self.goal[1] - pose[1]) < GOAL_TOL:
            self.get_logger().info('goal reached')
            self.state = 'IDLE'
            self.send(0.0, 0.0)
            return

        # something new right in front -> stop. if it stays there, back up and replan
        if self.front_blocked(pose, 0.20):
            if self.stop_since is None:
                self.stop_since = t
                self.get_logger().info('obstacle in front, stop')
            if t - self.stop_since > 2.0:
                self.get_logger().info('still blocked -> back up and replan')
                self.state = 'BACKUP'
                # self.backup_until = t + 1.0
                self.backup_until = t + 1.5    # 1s was not enough, it stopped again right away
                self.stop_since = None
            self.send(0.0, 0.0)
            return
        self.stop_since = None

        # trash can on the path -> A* again with it in the map
        # if self.path_blocked():
        # FIX: replanned every 0.1s when a moving can was next to the path, robot just shook.
        # wait at least REPLAN_COOLDOWN between replans
        if self.path_blocked() and t - self.last_replan > REPLAN_COOLDOWN:
            # self.get_logger().info('path blocked -> replan')
            # if not self.make_plan(pose):
            # BONUS: only the blocked part is planned again (local RRT*), not the whole path
            self.get_logger().info('path blocked -> local RRT*')
            if not self.replan(pose, 'blocked'):
                self.get_logger().warn('replan failed')

        v, w = self.follow_path(pose)
        self.send(v, w)


def main(args=None):
    rclpy.init(args=args)

    task2 = Task2Bonus()

    try:
        rclpy.spin(task2)
    except KeyboardInterrupt:
        pass
    finally:
        task2.send(0.0, 0.0)
        task2.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
