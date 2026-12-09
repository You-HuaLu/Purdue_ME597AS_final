#!/usr/bin/env python3

# ME597 Final Project - Task 3
# Find the red / blue / green balls in the house and publish where they are.
#
# Driving + avoiding trash cans (static and moving) = my task2.py, copied in unchanged
# (only small FIXes marked "task3").
#
# Search (bottom of the file):
#   1) cut the map into rooms, every room: most open point + a few extra points (view points)
#   2) drive to the view points (rest of this room first, then the nearest room), turn a full
#      circle at each one
#   3) camera sees a color we do not have yet -> drive to ~1 m from the ball (A*, same obstacle
#      avoidance), stop, turn to it, measure 3 times:
#         direction from the camera, distance from the lidar in that direction
#      (idea from my classmate: measure only from close, then the nearest thing in that
#       direction is the ball)

import math
import os
import heapq
import threading
import time
from collections import deque

import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
from rclpy.time import Time
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist, Point
from sensor_msgs.msg import LaserScan, Image, CameraInfo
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
# MAP_TOL = 0.25
MAP_TOL = 0.15          # laser point farther than this from any wall = new obstacle
                        # FIX (task3): the balls sit right next to walls -> with 0.25 the ball was
                        # "wall" (ok now because the scan is put on the map with the right pose)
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

# ---------------- task3: search ----------------
ROOM_CORE = 0.50        # m, free cells farther than this from walls = room core (doors get cut off)
ROOM_MIN_AREA = 1.0     # m^2, smaller cores are not rooms
VP_CLEAR = 0.50         # m, view points at least this far from walls
VP_SPACING = 1.8        # m, extra view points in a room at least this far apart
VP_MAX_EXTRA = 4        # extra view points per room (besides the center)
VP_TOL = 0.25           # m, close enough to a view point
SPIN_W = 0.8            # rad/s, turning a full circle at a view point
SPIN_AT_EXTRA = True    # also turn a full circle at the extra points (False = just drive through)
MAX_PASSES = 2          # go through all view points again if a ball is still missing
# ---------------- task3: camera / balls ----------------
CAM_X = 0.069           # camera in base_footprint (m)
CAM_Y = -0.047
CAM_HFOV = 1.02974      # rad, only used if /camera/camera_info never comes
IMG_STRIDE = 4          # 1920x1080 -> 480x270, enough and much faster
IMG_PERIOD = 0.1        # s
BALL_R = 0.15           # m, ball radius (models/red_object/model.sdf)
BALL_R_LIDAR = 0.13     # m, the ball sits a bit in the floor -> smaller circle at lidar height
COLORS = ('red', 'blue', 'green')
# OpenCV HSV, H 0..180. Gazebo/Red H=0, Green H=60, Blue H=120. red kept narrow (wood is orange)
HSV_RANGES = {
    'red':   [((0, 150, 40), (6, 255, 255)), ((174, 150, 40), (180, 255, 255))],
    'green': [((45, 150, 40), (75, 255, 255))],
    'blue':  [((105, 150, 40), (135, 255, 255))],
}
MIN_BLOB_AREA = 15      # px in the small image
EDGE_MARGIN = 2         # px, blob touching the left / right border -> center not reliable
HORIZON_TOL = 3         # px, a ball on the floor always crosses the horizon row (red things up on
                        # furniture / walls do not)
MAX_DET_DIST = 7.5      # m, blobs that look farther away (by their size) are ignored
DET_CONFIRM = 3         # Consecutive consistent image frames required for one detection.
DET_FRESH = 0.4         # s, older detections are not used
COOLDOWN = 5.0          # s, ignore a color for a while after we lost it
DEBUG_IMAGES = True     # save a picture to ~/.ros/task3_debug when we go for a color. False for hand-in
# ---------------- task3: camera view window ----------------
# window runs in its OWN thread: ROS callbacks only hand over the newest frame (no copy, no drawing,
# no waiting). slow window / screen recording -> frames are skipped, the robot never waits for it
SHOW_VIEW = False       # window with what the camera sees + detections + state
VIEW_FPS = 10.0         # window refresh rate (the robot does not need more)
VIEW_SCALE = 2          # small image (480x270) x this. the window can also be resized with the mouse
RECORD_VIEW = True      # also write the window to RECORD_DIR/task3_view_<time>.avi (MJPG, same thread)
RECORD_DIR = '~/ros2/final_ws/pic_for_report/task3_camera'   # created if missing
                        # -> camera view video without screen recording
START_SNAP = 0.40       # m, robot free but in a small pocket (e.g. between ball and wall): start A*
                        # from a free cell connected to the goal if one is this close, else fail fast
# ---------------- task3: measuring ----------------
CLOSE_DIST = 1.3        # m, measure only when the ball is this close
APPROACH_DIST = 1.0     # m, drive to this far in front of the ball
APPROACH_TIMEOUT = 40.0  # s
N_MEAS = 3              # measurements per ball (median)
CENTER_TOL = 0.08       # rad, ball this close to the image center -> stop turning
LOOK_W = 0.6            # rad/s
STILL_TIME = 0.5        # s, scan + image must be TAKEN this long after we stopped
MEASURE_TIMEOUT = 8.0   # s
FIT_RETRY_MAX = 3
FIT_RETRY_ANGLES = (30, -30, 60, -60)
FIT_RETRY_DISTANCE = 1.0
FIT_RETRY_NAV_TIMEOUT = 25.0
FIT_RETRY_COOLDOWN = 30.0
MEAS_TOL = 0.2          # m, lidar distance may differ from the size distance by this (+ 10-15 %)
SIZE_ONLY_MAX = 2.0     # m, a size-only measurement farther than this is not published
COOLDOWN_LONG = 20.0    # s, ... and that color is ignored this long
PUBLISH_PERIOD = 0.5    # s


# Disable all dynamic obstacle tracking and avoidance in the static Task 3 world.
USE_MOVING_OBSTACLES = False
# Camera optical center height above the ground, in meters.
CAM_HEIGHT = 0.107
# Vertical penetration of a ball below the floor, in meters.
BALL_SINK = 0.04
# Maximum ground-contact row error at the downsampled image scale, in pixels.
GROUND_ROW_TOL = 7.0
# Radius below which contour shape tests become permissive, in small-image pixels.
FAR_RADIUS_PX = 6.0
# Small-blob minimum circularity for unreliable distant contours.
FAR_MIN_CIRCULARITY = 0.35
# Small-blob minimum area fraction of its enclosing circle.
FAR_MIN_FILLING = 0.35
# Minimum circularity for normal-sized ball candidates.
MIN_CIRCULARITY = 0.70
# Minimum area fraction of the minimum enclosing circle for normal candidates.
MIN_FILLING = 0.65
# Maximum image-center motion in pixels across frames while the robot spins.
DET_U_TOL = 65.0
# Maximum relative radius change across confirmed stationary frames.
DET_RADIUS_TOL = 0.30
# Maximum age between consecutive confirmed frames, in seconds.
# FIX: 0.35 -> 0.5. while screen recording the camera only gave ~5 Hz (0.2 s), one dropped frame broke it
DET_FRAME_GAP = 1.0      # ok because consistency is now checked by map direction
# rad, same ball in two frames = same direction IN THE MAP (robot yaw at the image time + bearing)
# FIX: spinning, the ball jumped 100-180 px between frames (video 2:27-2:29, ball 0.7 m away, fully
# visible) -> every frame "new" (1/3) -> never confirmed. map direction does not move when we turn
DET_ANG_TOL = 0.20
# stop driving / spinning and turn to an unconfirmed candidate of a missing color for at most this long
PEEK_MAX = 2.5           # s
PEEK_BLOCK = 6.0         # s, then do not stop for that color again for this long
# partly hidden ball (behind the trash can): visible part must lie on a circle of radius height/2
PARTIAL_MIN_H = 16       # px (small image) = ball closer than ~8 m. smaller blobs (bricks!) -> no partial check
PARTIAL_MIN_IOU = 0.80   # blob vs. 'circle cut at the side' overlap (a brick / rectangle has its corners filled)
PARTIAL_MIN_ON = 0.5     # fraction of the outline on that circle
PARTIAL_MIN_SOLIDITY = 0.9
# Minimum robot displacement before counting a second far observation, in meters.
FAR_BASELINE = 0.50
# Maximum disagreement between two far map positions, in meters.
FAR_MAP_TOL = 0.50
# Far candidates farther than this must be checked from a new viewpoint, in meters.
FAR_DISTANCE = 2.50
# Distance to stop from a far candidate before its second observation, in meters.
PROBE_DISTANCE = 2.50
# Maximum time allowed for a far-candidate viewpoint navigation, in seconds.
PROBE_TIMEOUT = 35.0
# Maximum time spent waiting for a second far image after stopping, in seconds.
PROBE_LOOK_TIME = 4.0
# Radius around a rejected color/position pair that will be ignored, in meters.
# FIX: was 1.0. a far estimate is easily 0.3-0.5 m off -> the blacklist around a wrong guess
# also covered the REAL ball (green: blacklist (7.63,-4.52), ball at (7.90,-4.90) = 0.46 m)
BLACKLIST_RADIUS = 0.35
# m, losses closer than this count as 'the same place' (far estimates jump around)
LOSE_MATCH_RADIUS = 0.8
# 'lost on second view' this many times at the same place before it is blacklisted
PROBE_LOSE_MAX = 2
# rad, turn to the candidate after arriving at the probe point until it is this close to the image center
PROBE_FACE_TOL = 0.15
# Half-angle around the camera bearing used for selecting LiDAR scan points, in radians.
FIT_BEARING_WINDOW = 0.20
# Minimum LiDAR points required to fit the horizontal sphere slice.
FIT_MIN_POINTS = 5
# Minimum accepted circle radius from LiDAR, in meters.
FIT_RADIUS_MIN = 0.10
# Maximum accepted circle radius from LiDAR, in meters.
FIT_RADIUS_MAX = 0.17
# Maximum root-mean-square circle fit residual, in meters.
FIT_RMS_MAX = 0.025
# Maximum LiDAR circle-center discrepancy from the image size estimate, in meters.
FIT_DEPTH_TOL = 0.40


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    # return 2 * math.atan(q.z / q.w)   # first version, broke when w ~ 0


def angle_wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def image_to_bgr(msg, stride=4):
    """sensor_msgs/Image -> small BGR numpy image (no cv_bridge)"""
    enc = msg.encoding.lower()
    n = 4 if enc in ('rgba8', 'bgra8') else 3
    buf = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = buf[::stride, :msg.width * n].reshape(-1, msg.width, n)[:, ::stride, :3]
    if enc.startswith('rgb'):
        img = img[:, :, ::-1]
    return np.ascontiguousarray(img)


def detect_balls(bgr, cy, fx=None):
    """Return color -> (u, enclosing_radius_px, clipped, far, v, partial) for floor balls."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = bgr.shape[:2]
    fx = float(fx if fx is not None else (w / 2) / math.tan(CAM_HFOV / 2))
    kernel = np.ones((3, 3), np.uint8)
    out = {}
    for color, ranges in HSV_RANGES.items():
        mask = None
        for lo, hi in ranges:
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        # speed-up: most frames do not have this color at all -> skip morphology / contours
        if cv2.countNonZero(mask) < MIN_BLOB_AREA // 2:
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best = None
        for contour in cnts:
            area = cv2.contourArea(contour)
            if area < MIN_BLOB_AREA:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 1e-6:
                continue
            (u, v), radius = cv2.minEnclosingCircle(contour)
            if radius <= 0.5:
                continue
            circularity = 4.0 * math.pi * area / (perimeter * perimeter)
            filling = area / (math.pi * radius * radius)
            far = radius < FAR_RADIUS_PX
            x, y, bw, bh = cv2.boundingRect(contour)
            partial = False
            if (circularity < (FAR_MIN_CIRCULARITY if far else MIN_CIRCULARITY) or
                    filling < (FAR_MIN_FILLING if far else MIN_FILLING)):
                # FIX: blue ball half hidden behind the trash can -> filling 0.5 -> never detected
                # (seen for 15 s in the video). try "ball cut off at the side"
                pb = partial_ball(contour, area, x, y, bw, bh)
                if pb is None:
                    continue
                u, radius = pb
                v = y + bh / 2.0
                far = False
                partial = True
            clipped = (x <= EDGE_MARGIN or x + bw >= w - EDGE_MARGIN or
                       y <= 1 or y + bh >= h - 1)
            # Preserve the existing horizon intersection filter.
            if y > cy + HORIZON_TOL or y + bh < cy - HORIZON_TOL:
                continue
            # A sphere partially buried in the floor has its visible colored base
            # at the ground plane, not at the mathematical bottom of the sphere.
            d = BALL_R / math.sin(math.atan2(radius, fx))
            expected_bottom = cy + fx * CAM_HEIGHT / max(d, 1e-6)
            # Sinking and coarse segmentation shift the apparent bottom row.
            tolerance = GROUND_ROW_TOL + fx * BALL_SINK / max(d, 1e-6)
            if not clipped and abs((y + bh - 1) - expected_bottom) > tolerance:
                continue
            if best is None or area > best[0]:
                best = (area, float(u), float(radius), clipped, far, float(v), partial)
        if best is not None:
            _, u, radius, clipped, far, v, partial = best
            out[color] = (u, radius, clipped, far, v, partial)
    return out


def partial_ball(contour, area, x, y, bw, bh):
    """ball hidden on the left or right side: full height visible, narrower than tall, the round
    part of the outline lies on a circle with radius bh/2. returns (u of the REAL center, radius)"""
    if bh < PARTIAL_MIN_H or bw > 0.9 * bh:
        return None
    hull = cv2.convexHull(contour)
    if area / max(cv2.contourArea(hull), 1.0) < PARTIAL_MIN_SOLIDITY:
        return None
    r = bh / 2.0
    pts = contour.reshape(-1, 2).astype(float) + 0.5
    cyy = y + r
    best = None
    for cxx in (x + r, x + bw - r):       # cut on the right / cut on the left
        d = np.hypot(pts[:, 0] - cxx, pts[:, 1] - cyy)
        on = float(np.mean(np.abs(d - r) < max(1.5, 0.12 * r)))
        if best is None or on > best[0]:
            best = (on, cxx)
    if best[0] < PARTIAL_MIN_ON:
        return None
    # shape check: blob vs. the circle cut to the bounding box (FIX: red bricks passed the arc test)
    blob = np.zeros((bh, bw), np.uint8)
    cv2.drawContours(blob, [contour - np.array([x, y])], -1, 1, -1)
    circ = np.zeros((bh, bw), np.uint8)
    cv2.circle(circ, (int(round(best[1] - x - 0.5)), int(round(r - 0.5))), int(round(r)), 1, -1)
    inter = int(np.count_nonzero(blob & circ))
    union = int(np.count_nonzero(blob | circ))
    if union == 0 or inter / union < PARTIAL_MIN_IOU:
        return None
    return best[1], r


VIEW_COLORS = {'red': (0, 0, 255), 'green': (0, 200, 0), 'blue': (255, 80, 0)}


class CameraViewer:
    """camera window in its own thread (all HighGUI calls only here)"""
    WIN = 'task3 camera'

    def __init__(self, logger, fps=VIEW_FPS, scale=VIEW_SCALE, show=True, record_path=None):
        self.logger = logger
        self.period = 1.0 / max(fps, 1.0)
        self.fps = fps
        self.scale = scale
        self.show = show
        self.record_path = record_path
        self.lock = threading.Lock()
        self.item = None
        self.seq = 0
        self.submit_t = deque(maxlen=20)
        self.stop_evt = threading.Event()
        self.thread = threading.Thread(target=self._run, name='task3_view', daemon=True)
        self.thread.start()

    def submit(self, bgr, info):
        """called from image_cb: just keep a reference to the newest frame"""
        with self.lock:
            self.item = (bgr, info)
            self.seq += 1
            self.submit_t.append(time.monotonic())

    def close(self):
        self.stop_evt.set()
        self.thread.join(timeout=1.0)

    def _rate(self):
        with self.lock:
            ts = list(self.submit_t)
        if len(ts) < 2 or ts[-1] <= ts[0]:
            return 0.0
        return (len(ts) - 1) / (ts[-1] - ts[0])

    def _draw(self, bgr, info):
        s = self.scale
        img = bgr if s == 1 else cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        if img is bgr:
            img = bgr.copy()         # never draw on the frame the node still uses
        h, w = img.shape[:2]
        cy = info.get('cy')
        cx = info.get('cx')
        if cy is not None and cx is not None:
            yy = int(round((cy + 0.5) * s))
            xx = int(round((cx + 0.5) * s))
            cv2.line(img, (0, yy), (w - 1, yy), (200, 200, 200), 1)          # horizon
            cv2.line(img, (xx, yy - 12), (xx, yy + 12), (200, 200, 200), 1)  # image center
        for c, d in info['dets'].items():
            u, r, clipped, far, v = d[:5]
            col = VIEW_COLORS.get(c, (255, 255, 255))
            ok = info['streak'].get(c, 0) >= DET_CONFIRM
            p = (int(round((u + 0.5) * s)), int(round((v + 0.5) * s)))
            cv2.circle(img, p, max(int(round(r * s)), 3), col, 2 if ok else 1)
            cv2.circle(img, p, 2, (255, 255, 255), -1)
            txt = f"{c} {info['dist'].get(c, 0.0):.1f}m"
            if clipped:
                txt += ' edge'
            if far:
                txt += ' far'
            if len(d) > 5 and d[5]:
                txt += ' part'
            if not ok:
                txt += f" ({info['streak'].get(c, 0)}/{DET_CONFIRM})"
            cv2.putText(img, txt, (p[0] + int(r * s) + 4, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(img, txt, (p[0] + int(r * s) + 4, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        # HUD
        state = info.get('state', '')
        if info.get('ball'):
            state += f" -> {info['ball']}"
        cv2.rectangle(img, (0, 0), (w - 1, 44), (0, 0, 0), -1)
        cv2.putText(img, state, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        x = 8
        for c in COLORS:
            done = info['found'].get(c, False)
            txt = f"{c}:{'OK' if done else '--'}"
            cv2.putText(img, txt, (x, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        VIEW_COLORS[c] if done else (150, 150, 150), 1)
            x += 90
        cv2.putText(img, f'img {self._rate():.1f} Hz  t={info.get("t", 0.0):.1f}s', (w - 210, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        return img

    def _run(self):
        show = self.show
        if show and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            self.logger.warn('no DISPLAY -> camera window off')
            show = False
        if show:
            try:
                cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL)
            except cv2.error as e:
                self.logger.warn(f'camera window failed: {e}')
                show = False
        writer = None
        was_visible = False          # FIX: right after the first imshow the window is not mapped yet
        last_seq = -1
        last_img = None
        next_t = time.monotonic()
        try:
            while not self.stop_evt.is_set() and (show or self.record_path):
                now = time.monotonic()
                if now < next_t:
                    self.stop_evt.wait(min(next_t - now, 0.05))
                    continue
                # fixed rate, no catch-up burst after a stall
                next_t = max(next_t + self.period, now)
                with self.lock:
                    item, seq = self.item, self.seq
                if item is not None and seq != last_seq:
                    last_seq = seq
                    last_img = self._draw(*item)
                    if show:
                        cv2.imshow(self.WIN, last_img)
                if show:
                    k = cv2.waitKey(1) & 0xFF
                    try:
                        visible = cv2.getWindowProperty(self.WIN, cv2.WND_PROP_VISIBLE) >= 1
                    except cv2.error:
                        visible = False
                    was_visible = was_visible or visible
                    if k == ord('q') or (was_visible and not visible):
                        self.logger.info('camera window closed (robot keeps going)')
                        show = False
                        cv2.destroyWindow(self.WIN)
                if self.record_path and last_img is not None:
                    if writer is None:
                        h, w = last_img.shape[:2]
                        writer = cv2.VideoWriter(self.record_path, cv2.VideoWriter_fourcc(*'MJPG'),
                                                 self.fps, (w, h))
                        self.logger.info(f'recording camera view -> {self.record_path}')
                    writer.write(last_img)    # same frame again if no new one -> video keeps real speed
        except Exception as e:
            self.logger.warn(f'camera window stopped: {e}')
        finally:
            if writer is not None:
                writer.release()
            if show:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

class Task3(Node):
    """
    Search for the colored balls and publish their positions.
    """
    def __init__(self):
        super().__init__('task3_node')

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
        self.scan_pts = np.zeros((0, 2))   # all lidar points of the last scan (base_footprint)
        self.scan_pose = None        # robot pose when that scan was taken
        self.scan_rx_t = -1e9
        self.scan_taken = -1e9
        # speed-up caches
        self.scan_r = np.zeros(0)        # ranges of scan_pts
        self.scan_seq = 0                # +1 for every new scan
        self._obs_key = None             # update_obstacles only once per (scan, final pose)
        self._near_key = None
        self._near_pts = np.zeros((0, 2))
        self._kernels = {}
        self._extra_static = None        # A* extra cost per cell (flat list)

        # task3
        self.rooms = None
        self.house = None
        self.targets = []
        self.target = None
        self.goto_t = 0.0
        self.goto_limit = 60.0
        self.passes = 0
        self.spin_acc = 0.0
        self.spin_prev = None
        self.spin_dir = 1
        self.backing = False
        self.backups = 0
        self.fx = None               # camera, in small-image pixels
        self.cx = None
        self.cy = None
        self.last_img_t = -1e9
        self.last_bgr = None
        self.n_debug = 0
        self.det = {}                # color -> (u, r_px, at_edge, stamp, far)
        self.streak = {c: 0 for c in COLORS}
        self.prev_candidate = {c: None for c in COLORS}
        self.far_sightings = {c: [] for c in COLORS}
        self.blacklist = []          # (color, x, y), rejected hypotheses
        self.peek = None             # (color, start time) while turning to an unconfirmed candidate
        self.peek_block = {}
        self.probe_losses = []       # (color, x, y), 'lost on second view' places
        self.fit_retry_angles = []
        self.fit_retry_origin = None
        self.fit_retry_count = 0
        self.fit_retry_t = 0.0
        self.search_phase = 'main'   # main room centers first, then extra viewpoints
        self.probe_t = 0.0
        self.probe_origin = None
        self.cooldown = {c: -1e9 for c in COLORS}
        self.found = {c: None for c in COLORS}
        self.ball_color = None
        self.ball_guess = None
        self.ball_tries = 0
        self.approach_t = 0.0
        self.measure_t = 0.0
        self.still_since = None
        self.meas = []
        self.last_meas_scan = -1e9
        self.last_pub = -1e9
        self.search_t0 = None

        # path
        self.goal = None
        self.path = []
        self.path_idx = 0
        self.state = 'START'         # START GOTO SPIN APPROACH MEASURE DONE
        self.last_replan = 0.0
        self.stop_since = None
        self.backup_until = 0.0
        self.start_time = self.now()

        # FIX: map_server publishes /map only once, I never got it with the default qos
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, map_qos)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.amcl_cb, 10)
        # self.create_subscription(LaserScan, '/scan', self.scan_cb, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)  # FIX: no msgs with 10
        # speed-up: depth 1 -> when we are busy, old 1920x1080 frames are dropped instead of queued
        img_qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, '/camera/image_raw', self.image_cb, img_qos)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.info_cb, qos_profile_sensor_data)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/global_plan', 10)
        self.ball_pubs = {c: self.create_publisher(Point, f'/{c}_pos', 10) for c in COLORS}

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.timer = self.create_timer(0.1, self.timer_cb)

        self.viewer = None
        if SHOW_VIEW or RECORD_VIEW:
            rec = None
            if RECORD_VIEW:
                folder = os.path.expanduser(RECORD_DIR)
                os.makedirs(folder, exist_ok=True)
                rec = os.path.join(folder, time.strftime('task3_view_%Y%m%d_%H%M%S.avi'))
            self.viewer = CameraViewer(self.get_logger(), show=SHOW_VIEW, record_path=rec)

        # all timeouts use self.now(). with sim time a slow Gazebo (e.g. screen recording) only makes
        # everything slower, it does not change what the robot does
        try:
            if not self.get_parameter('use_sim_time').value:
                self.get_logger().warn('use_sim_time is False -> timeouts run on wall time, a slow '
                                       'Gazebo (screen recording) makes them effectively shorter')
        except Exception:
            pass
        self.get_logger().info('task3 started, waiting for map / localization / camera')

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
        # speed-up: A* extra cost near walls as a flat python list (fast indexing in the A* loop)
        self._extra_static = (self.near_wall.astype(np.float64) * NEAR_WALL_COST).ravel().tolist()
        self.get_logger().info(f'map loaded {occ.shape[1]} x {occ.shape[0]}, res {res}')

    def remove_specks(self, walls):
        # wall blobs with only 1-3 pixels are noise (real walls / furniture are bigger)
        # FIX (task3): the table legs are also only 2-4 pixels -> were removed, A* drove right
        # through them. only remove specks next to a real wall (door frames)
        # (speed-up: same result, no python loop over every component)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(walls, connectivity=8)
        small_id = stats[:, cv2.CC_STAT_AREA] <= 3
        small_id[0] = False
        small = small_id[labels]
        near_big = self.dilate(((walls > 0) & ~small).astype(np.uint8), 0.45) > 0
        hit = np.bincount(labels[near_big & small], minlength=n) > 0
        walls[(small_id & hit)[labels]] = 0
        return walls

    def disk(self, r):
        """round kernel with radius r cells (cached)"""
        k = self._kernels.get(r)
        if k is None:
            k = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
            cv2.circle(k, (r, r), r, 1, -1)
            self._kernels[r] = k
        return k

    def dilate(self, img, radius_m):
        r = int(math.ceil(radius_m / self.res))
        # round kernel, square one blocked the diagonals too much
        return cv2.dilate(img, self.disk(r))

    def cells_of(self, P):
        """N x 2 world points -> rows, cols, inside-the-map mask (vectorized to_cell)"""
        cols = np.floor((P[:, 0] - self.ox) / self.res).astype(np.int64)
        rows = np.floor((P[:, 1] - self.oy) / self.res).astype(np.int64)
        ok = (rows >= 0) & (rows < self.occ.shape[0]) & (cols >= 0) & (cols < self.occ.shape[1])
        return rows, cols, ok

    def amcl_cb(self, msg):
        p = msg.pose.pose
        self.amcl_pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def scan_cb(self, msg):
        self.scan = msg
        self.got_new_scan = True
        r = np.asarray(msg.ranges, dtype=float)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ok = np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max)
        self.scan_pts = np.stack([LIDAR_X + r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], axis=1)
        self.scan_r = r[ok]
        self.scan_seq += 1
        self.scan_rx_t = self.now()
        self.scan_taken = self.stamp_sec(msg, self.scan_rx_t)
        self.scan_pose = None        # looked up in timer_cb (task3)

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
        """laser points that are not close to a wall in the map = new obstacles
        speed-up (task3): numpy instead of a python loop, and only once per scan (+ once more when
        the pose at the scan time is known) instead of every 10 Hz tick.
        FIX (speed): before, the SAME scan was added to obs_memory every tick (10 Hz timer, 5 Hz lidar,
        1.5 s memory -> ~15 copies of every point) -> make_plan drew thousands of circles.
        new_obs / static_obs are N x 2 arrays (scan order), obs_memory = [(points N x 2, time)]"""
        if self.scan is None or self.occ is None:
            self.new_obs = np.zeros((0, 2))
            return
        final = self.scan_pose is not None     # pose at the scan time known (or given up waiting)
        key = (self.scan_seq, final)
        if key == self._obs_key:
            return
        self._obs_key = key
        x, y, yaw = pose
        c = math.cos(yaw)
        s = math.sin(yaw)
        B = self.scan_pts[self.scan_r <= OBS_RANGE]          # base_footprint, inf / nan already gone
        W = np.empty_like(B)
        W[:, 0] = x + c * B[:, 0] - s * B[:, 1]
        W[:, 1] = y + s * B[:, 0] + c * B[:, 1]
        rows, cols, ok = self.cells_of(W)
        ok[ok] = ~self.wall_tol[rows[ok], cols[ok]]        # a wall we already know -> not new
        self.new_obs = W[ok]

        t = self.now()
        # FIX: points of the MOVING can also went into obs_memory -> A* put a wall where it drives
        # (closed the only way, "A* failed ... try without"). now: laser points -> objects -> track
        # every object -> only objects that are NOT moving go into the memory for A*
        if not USE_MOVING_OBSTACLES:
            self.got_new_scan = False
            self.static_obs = self.new_obs
            if final and len(self.static_obs):
                self.obs_memory.append((self.static_obs, t))
            self.obs_memory = [o for o in self.obs_memory if t - o[1] < OBS_MEMORY]
            return
        clusters = self.make_clusters(self.new_obs, pose)
        if self.got_new_scan:      # tracking only once per new scan (timer 10 Hz, lidar 5 Hz)
            self.got_new_scan = False
            self.update_tracks(clusters, t)
        static = []
        for cl in clusters:
            tr = self.find_track(cl['c'])
            if tr is None or not tr['moving']:
                static.extend(cl['pts'])
        self.static_obs = np.asarray(static, dtype=float).reshape(-1, 2)

        # for p in self.new_obs[::2]:
        # FIX (task3): every 2nd point -> a thin chair / table leg (1 point) was often dropped
        if final and len(self.static_obs):
            self.obs_memory.append((self.static_obs, t))
        # also forget memory points where a moving can has just been (they were saved before we
        # knew it is moving)
        hist = [(hx, hy) for tr in self.tracks if tr['moving'] for hx, hy, _ in tr['hist']]
        H = np.asarray(hist, dtype=float).reshape(-1, 2)
        keep = []
        for P, tm in self.obs_memory:
            if t - tm >= OBS_MEMORY:
                continue
            if len(H) and len(P):
                d2 = ((P[:, None, :] - H[None, :, :]) ** 2).sum(axis=2).min(axis=1)
                P = P[d2 >= TRAIL_RADIUS ** 2]
            if len(P):
                keep.append((P, tm))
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
        # FIX (task3): the points belong to the pose when the scan was taken
        src = self.scan_pose if self.scan_pose is not None else pose
        # speed-up: hits_wall / safe_turn / spin call this many times per tick for the same scan
        key = (self.scan_seq, tuple(src), bool(skip_moving and USE_MOVING_OBSTACLES))
        if key == self._near_key:
            return self._near_pts
        x, y, yaw = src
        B = self.scan_pts[self.scan_r <= 1.5]
        bx = B[:, 0]
        by = B[:, 1]
        px = x + math.cos(yaw) * bx - math.sin(yaw) * by
        py = y + math.sin(yaw) * bx + math.cos(yaw) * by
        if skip_moving and USE_MOVING_OBSTACLES:
            # the moving cans themselves are handled by the prediction, not as walls
            # (FIX: was only the closest one -> obs_c could be None and crash)
            keep = np.ones(len(px), bool)
            for tr in self.tracks:
                if tr['moving']:
                    keep &= np.hypot(px - tr['c'][0], py - tr['c'][1]) >= 0.45
            px = px[keep]
            py = py[keep]
        self._near_key = key
        self._near_pts = np.stack([px, py], axis=1)
        return self._near_pts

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
        if not USE_MOVING_OBSTACLES:
            return None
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
                self.make_plan(pose)
        # FIX: after getting out of a lane the robot was 0.3m next to its old path, the old path went
        # back through the lane -> "wait" for ever (the normal replan after a dodge never came,
        # every wait counts as dodge). off the path -> plan again from here first
        if self.escape_plan is None and t - self.last_replan > REPLAN_COOLDOWN:
            px, py = self.path[min(self.path_idx, len(self.path) - 1)]
            if math.hypot(px - pose[0], py - pose[1]) > OFF_PATH:
                self.get_logger().info('off the path -> plan again from here')
                self.make_plan(pose)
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
        seg = np.asarray(self.path[self.path_idx:self.path_idx + n], dtype=float).reshape(-1, 2)
        if len(seg) == 0:
            return False
        O = np.asarray(self.static_obs, dtype=float).reshape(-1, 2)
        d2 = (seg[:, None, 0] - O[None, :, 0]) ** 2 + (seg[:, None, 1] - O[None, :, 1]) ** 2
        return bool((d2 < BLOCK_CLEAR ** 2).any())     # (speed-up: numpy, was a double python loop)

    def front_blocked(self, pose, dist):
        """new obstacle right in front of the robot?"""
        x, y, yaw = pose
        # for o in self.new_obs:
        # FIX: stopped for the moving can, standing right in its lane -> got hit. in a lane only stop
        # for static things (moving cans are handled by moving_obstacle_check). outside a lane
        # stopping is safe -> stop for everything
        pts = self.static_obs if (USE_MOVING_OBSTACLES and self.in_trail(x, y)) else self.new_obs
        P = np.asarray(pts, dtype=float).reshape(-1, 2)
        if len(P) == 0:
            return False
        dx = P[:, 0] - x
        dy = P[:, 1] - y
        fx = math.cos(yaw) * dx + math.sin(yaw) * dy     # into robot frame
        fy = -math.sin(yaw) * dx + math.cos(yaw) * dy
        return bool(np.any((fx > 0.0) & (fx < 0.077 + dist) & (np.abs(fy) < 0.20)))

    # ---------------- A* ----------------
    def make_plan(self, pose, obs_inflate=OBS_INFLATE):
        img = np.zeros(self.static_blocked.shape, np.uint8)
        t = self.now()
        mem = [P for P, tm in self.obs_memory if t - tm < OBS_MEMORY and len(P)]
        if obs_inflate > 0 and mem:
            # put the new obstacles into the map
            # FIX: use memory, the scan loses part of the can when turning
            # speed-up: mark the cells, then ONE dilation (was one cv2.circle per memory point)
            rows, cols, ok = self.cells_of(np.concatenate(mem))
            img[rows[ok], cols[ok]] = 1
            img = cv2.dilate(img, self.disk(int(obs_inflate / self.res)))
        # task3: balls we found are obstacles too (the lidar memory forgets them when out of view)
        for p in self.found.values():
            if p is not None:
                row, col = self.to_cell(p[0], p[1])
                if self.inside(row, col):
                    cv2.circle(img, (col, row), int((BALL_R + 0.2) / self.res), 1, -1)
        blocked = self.static_blocked | (img > 0)

        start = self.to_cell(pose[0], pose[1])
        goal = self.to_cell(self.goal[0], self.goal[1])
        if not self.inside(*start) or not self.inside(*goal):
            return False
        # FIX: robot sometimes starts inside the inflated area (after backing off) -> A* returns
        # nothing. Start from the closest free cell instead
        goal_moved = False
        if blocked[goal]:
            goal = self.closest_free(blocked, goal)
            goal_moved = True
        if goal is None:
            return False
        # speed-up: check first if start and goal are connected at all. a failed A* searched the
        # whole house (3 times: big / small / no inflation, see the log after the red ball).
        # 4-connectivity = what A* can really drive (diagonals need both side cells free)
        _, lab = cv2.connectedComponents((~blocked).astype(np.uint8), connectivity=4)
        cells = None
        if blocked[start]:
            # FIX (task3): the closest free cell can be a small pocket (between a ball and a wall)
            # that leads nowhere -> take the closest free cell connected to the goal
            start = self.closest_free(lab != lab[goal], start)
        elif lab[start] != lab[goal]:
            # free, but in a pocket: ok if the connected area is right next to us, else no way
            snap = self.closest_free(lab != lab[goal], start)
            if snap is not None and math.hypot(snap[0] - start[0], snap[1] - start[1]) * self.res <= START_SNAP:
                start = snap
            else:
                start = None          # not connected -> fail fast (no A* over the whole map)
        if start is not None and lab[start] == lab[goal]:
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

    def astar_extra(self):
        """extra cost per cell (flat list)
        FIX: path was hugging the walls -> extra cost near walls, path goes in the middle
        FIX: path went right along the wall where the moving can drives up and down
        (0.5m from the wall = exactly its track). seen it once -> avoid driving along there"""
        if not USE_MOVING_OBSTACLES:
            return self._extra_static
        e = self.near_wall * NEAR_WALL_COST + np.where(
            self.trail, TRAIL_COST, np.where(self.trail_near, TRAIL_NEAR_COST, 0.0))
        return e.ravel().tolist()

    def grid_search(self, blocked, start, goals, heuristic):
        """A* (one goal, octile heuristic) / Dijkstra (several goals, no heuristic) on the grid.
        same moves + costs as my first A*: 8 neighbours, no corner cutting, extra cost near walls.
        speed-up: flat cell index + python lists instead of tuples / dicts / numpy indexing, the
        map border counts as blocked so there is no inside() check, octile heuristic (tighter than
        the straight line -> fewer cells expanded, still exact).
        returns {goal: (cells of the path, length in m)}"""
        H, W = blocked.shape
        fr = ~blocked
        fr[0, :] = False
        fr[-1, :] = False
        fr[:, 0] = False
        fr[:, -1] = False
        free = fr.ravel().tolist()
        extra = self.astar_extra()
        s = start[0] * W + start[1]
        if not free[s]:
            return {}
        todo = {}
        for gl in goals:
            gi = gl[0] * W + gl[1]
            if 0 < gl[0] < H - 1 and 0 < gl[1] < W - 1 and free[gi]:
                todo[gi] = gl
        if not todo:
            return {}
        D = 1.414
        moves = ((W, 1.0, 0, 0), (-W, 1.0, 0, 0), (1, 1.0, 0, 0), (-1, 1.0, 0, 0),
                 (W + 1, D, W, 1), (W - 1, D, W, -1), (-W + 1, D, -W, 1), (-W - 1, D, -W, -1))
        if heuristic:
            (gi,) = todo.keys()
            gr, gc = divmod(gi, W)
        g = {s: 0.0}
        glen = {s: 0.0}
        parent = {s: -1}
        closed = bytearray(H * W)
        heap = [(0.0, s)]
        out = {}
        pop = heapq.heappop
        push = heapq.heappush
        while heap:
            _, cur = pop(heap)
            if closed[cur]:
                continue      # FIX: same cell was expanded many times, A* took >5 s
            closed[cur] = 1
            if cur in todo:
                cells = []
                k = cur
                while k != -1:
                    cells.append(divmod(k, W))
                    k = parent[k]
                cells.reverse()
                out[todo.pop(cur)] = (cells, glen[cur] * self.res)
                if not todo:
                    break
            gcur = g[cur]
            lcur = glen[cur]
            for off, step, c1, c2 in moves:
                nxt = cur + off
                if not free[nxt] or closed[nxt]:
                    continue
                # FIX: diagonal moves cut through wall corners
                if c1 and (not free[cur + c1] or not free[cur + c2]):
                    continue
                ng = gcur + step + extra[nxt]
                old = g.get(nxt)
                if old is None or ng < old:
                    g[nxt] = ng
                    glen[nxt] = lcur + step
                    parent[nxt] = cur
                    if heuristic:
                        r, c = divmod(nxt, W)
                        dr = r - gr if r > gr else gr - r
                        dc = c - gc if c > gc else gc - c
                        h = dr + dc - 0.586 * (dr if dr < dc else dc)
                        push(heap, (ng + h, nxt))
                    else:
                        push(heap, (ng, nxt))
        return out

    def astar(self, blocked, start, goal):
        res = self.grid_search(blocked, start, [goal], heuristic=True)
        return res[goal][0] if goal in res else None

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
        # FIX (task3): next to a wall the check of the WHOLE turn said "ok" for one direction, a bit
        # later only for the other one -> turned left / right / left ... for minutes. keep the
        # direction we picked as long as the next 0.5 s of it is free
        if self.turn_dir != 0:
            ww = self.turn_dir * abs(w)
            if not self.hits_wall(pose, 0.0, ww, 0.5, skip_moving=False, foot=TURN_FOOT):
                return 0.0, ww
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


    # =====================================================================================
    # TASK 3 (everything above is my task2.py: A*, pure pursuit, static + moving trash cans)
    # =====================================================================================
    def log(self, s):
        self.get_logger().info(s)

    # ---------------- time of messages ----------------
    def stamp_sec(self, msg, default):
        """time a message was TAKEN (header stamp, sim time) in seconds"""
        try:
            st = msg.header.stamp
            return st.sec + st.nanosec * 1e-9
        except AttributeError:
            return default

    def get_pose_at(self, stamp):
        """robot pose at the time of a message (None if tf does not have it (yet))"""
        try:
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', Time.from_msg(stamp))
            t = tf.transform.translation
            return (t.x, t.y, yaw_from_quat(tf.transform.rotation))
        except Exception:
            return None

    def update_scan_pose(self, pose):
        """FIX (Gazebo): lidar points were put on the map with the pose of NOW, but the scan is up
        to 0.2 s old. turning -> points 20-50 cm off -> walls / table legs looked like new
        obstacles. now: the pose at the time the scan was taken (tf keeps the history)"""
        if self.scan is None or self.scan_pose is not None:
            return
        p = self.get_pose_at(self.scan.header.stamp) if hasattr(self.scan, 'header') else None
        if p is not None:
            self.scan_pose = p
        elif self.now() - self.scan_rx_t > 0.3:
            self.scan_pose = pose        # tf never had it -> best we can do

    # ---------------- rooms + view points ----------------
    def make_targets(self, occ, pose):
        """cut the map into rooms (doors are narrow: far from the walls = room core, the cores of
        two rooms do not touch), then the view points: the most open point of every room + a few
        extra points spread over the room"""
        free = (occ == 0).astype(np.uint8)
        # map_server turns the grey "unknown" of the pgm into FREE -> keep only the free area
        # the robot is in (otherwise the outside of the house is a 55 m^2 room)
        n, lab = cv2.connectedComponents(free, connectivity=8)
        cell = self.to_cell(pose[0], pose[1])
        if self.inside(*cell) and lab[cell] > 0:
            free = (lab == lab[cell]).astype(np.uint8)
        else:
            cnt = np.bincount(lab.ravel())
            cnt[0] = 0
            free = (lab == int(np.argmax(cnt))).astype(np.uint8)
        self.house = self.dilate(free, 0.20) > 0
        dist = cv2.distanceTransform(free, cv2.DIST_L2, 5) * self.res
        core = (dist > ROOM_CORE).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
        rooms = np.zeros(occ.shape, np.int32)
        k = 0
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] * self.res ** 2 >= ROOM_MIN_AREA:
                k += 1
                rooms[lab == i] = k
        # grow every room back out to its walls, one pixel per step
        kernel = np.ones((3, 3), np.uint8)
        for _ in range(100):
            changed = False
            for j in range(1, k + 1):
                grow = (cv2.dilate((rooms == j).astype(np.uint8), kernel) > 0) & (rooms == 0) & (free > 0)
                if grow.any():
                    rooms[grow] = j
                    changed = True
            if not changed:
                break
        self.rooms = rooms
        self.targets = []
        for j in range(1, k + 1):
            ok = (rooms == j) & (dist >= VP_CLEAR) & ~self.static_blocked
            if not ok.any():
                continue
            d = np.where(ok, dist, 0.0)
            r0, c0 = np.unravel_index(int(np.argmax(d)), d.shape)
            pts = [(r0, c0)]
            rr, cc = np.nonzero(ok)
            for _ in range(VP_MAX_EXTRA):      # always the point farthest from the ones we have
                dd = np.min([np.hypot(rr - a, cc - b) for a, b in pts], axis=0) * self.res
                i = int(np.argmax(dd))
                if dd[i] < VP_SPACING:
                    break
                pts.append((rr[i], cc[i]))
            for q, (a, b) in enumerate(pts):
                self.targets.append({'xy': self.to_world(a, b), 'room': j, 'center': q == 0, 'visited': False, 'area': float((rooms == j).sum() * self.res ** 2)})
            x, y = self.to_world(r0, c0)
            self.log(f'room {j}: {(rooms == j).sum() * self.res ** 2:.1f} m^2, center ({x:.2f}, {y:.2f}), '
                     f'{len(pts) - 1} extra points')
        self.log(f'{k} rooms, {len(self.targets)} view points')

    def room_of(self, x, y):
        row, col = self.to_cell(x, y)
        if self.rooms is None or not self.inside(row, col):
            return 0
        return int(self.rooms[row, col])

    def in_house(self, x, y):
        row, col = self.to_cell(x, y)
        return self.house is None or (self.inside(row, col) and bool(self.house[row, col]))

    def pick_target(self, pose):
        """Main viewpoints by A* drive distance; extras in descending room size.
        speed-up: ONE Dijkstra for all view points left (was one full A* per view point, up to 17)"""
        left = [tg for tg in self.targets if not tg['visited'] and
                (tg['center'] if self.search_phase == 'main' else not tg['center'])]
        if not left:
            return None
        start = self.to_cell(pose[0], pose[1])
        blocked = self.static_blocked
        if not self.inside(*start):
            return None
        if blocked[start]:
            start = self.closest_free(blocked, start)
        if start is None:
            return None
        cells = {id(tg): self.to_cell(*tg['xy']) for tg in left}
        goals = [c for c in cells.values() if self.inside(*c)]
        found = self.grid_search(blocked, start, goals, heuristic=False)

        def how_far(tg):
            r = found.get(cells[id(tg)])
            return r[1] if r is not None else 1e9
        if self.search_phase == 'main':
            return min(left, key=how_far)
        return min(left, key=lambda tg: (-tg['area'], how_far(tg)))

    # ---------------- camera ----------------
    def info_cb(self, msg):
        if self.fx is None and msg.k[0] > 0:
            self.fx = msg.k[0] / IMG_STRIDE                 # full image -> small image
            self.cx = (msg.k[2] + 0.5) / IMG_STRIDE - 0.5
            self.cy = (msg.k[5] + 0.5) / IMG_STRIDE - 0.5
            self.log(f'camera: fx {self.fx:.1f} cx {self.cx:.1f} (small image)')

    def image_cb(self, msg):
        t = self.now()
        t_img = self.stamp_sec(msg, t)
        if t_img - self.last_img_t < IMG_PERIOD or self.occ is None:
            return
        self.last_img_t = t_img
        try:
            bgr = image_to_bgr(msg)
        except Exception as e:
            self.get_logger().warn(f'cannot read image ({msg.encoding}): {e}', throttle_duration_sec=5.0)
            return
        if self.fx is None:
            w = bgr.shape[1]
            self.fx = (w / 2.0) / math.tan(CAM_HFOV / 2.0)
            self.cx = (w - 1) / 2.0
            self.cy = (bgr.shape[0] - 1) / 2.0
        self.last_bgr = bgr
        dets = detect_balls(bgr, self.cy, self.fx)
        img_pose = self.get_pose_at(msg.header.stamp) if dets else None
        dists = {c: self.size_dist(d[1]) for c, d in dets.items()}
        for c in COLORS:
            dd = dets.get(c)
            if dd is None or dists[c] > MAX_DET_DIST:
                self.streak[c] = 0
                self.prev_candidate[c] = None
                self.det.pop(c, None)
                continue
            u, radius, clipped, far = dd[:4]
            prev = self.prev_candidate[c]
            if img_pose is not None:
                ang = img_pose[2] + self.bearing(u)        # direction of the ball in the map
            else:
                ang = None
            consistent = prev is not None and 0 < t_img - prev[2] <= DET_FRAME_GAP
            if consistent:
                if ang is not None and prev[3] is not None:
                    consistent = abs(angle_wrap(ang - prev[3])) <= DET_ANG_TOL
                else:      # no tf for this image -> pixel check (allow what a spin moves it)
                    consistent = abs(u - prev[0]) <= DET_U_TOL + self.fx * SPIN_W * (t_img - prev[2])
            # size only when the whole ball is visible (cut at the image edge -> radius is wrong)
            if consistent and not clipped and not prev[4]:
                consistent = abs(radius - prev[1]) <= DET_RADIUS_TOL * max(radius, prev[1], 1.0)
            self.streak[c] = self.streak[c] + 1 if consistent else 1
            self.prev_candidate[c] = (u, radius, t_img, ang, clipped)
            self.det[c] = (u, radius, clipped, t_img, far)
        if self.viewer is not None:
            # only hands over references, drawing happens in the window thread
            self.viewer.submit(bgr, {
                'dets': {c: d for c, d in dets.items() if dists[c] <= MAX_DET_DIST},
                'dist': dists, 'streak': dict(self.streak), 'state': self.state,
                'ball': self.ball_color if self.state in ('PROBE', 'APPROACH', 'MEASURE', 'FIT_RETRY') else None,
                'found': {c: self.found[c] is not None for c in COLORS},
                'cx': self.cx, 'cy': self.cy,
                't': (t - self.search_t0) if self.search_t0 is not None else 0.0})

    def fresh_det(self, c, t):
        d = self.det.get(c)
        if d is None or t - d[3] > DET_FRESH or self.streak[c] < DET_CONFIRM:
            return None
        return d

    def bearing(self, u):
        """direction of image column u, seen from the camera (rad, left = +)"""
        return math.atan2(self.cx - u, self.fx)

    def size_dist(self, r_px):
        """camera -> ball center distance from the ball's size in the image"""
        return BALL_R / math.sin(math.atan2(max(r_px, 0.5), self.fx))

    def cam_to_map(self, pose, th, d):
        """point d meters from the camera in direction th (camera frame) -> map"""
        bx = CAM_X + d * math.cos(th)
        by = CAM_Y + d * math.sin(th)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return (pose[0] + c * bx - s * by, pose[1] + s * bx + c * by)

    def blacklisted(self, c, xy):
        return any(col == c and math.hypot(xy[0] - x, xy[1] - y) < BLACKLIST_RADIUS
                   for col, x, y in self.blacklist)

    def reject_ball(self, pose, t, reason):
        c = self.ball_color
        if c and self.ball_guess is not None:
            bx, by = self.ball_guess
            if not self.blacklisted(c, (bx, by)):
                self.blacklist.append((c, bx, by))
                self.log(f'{c} blacklist ({bx:.2f}, {by:.2f}): {reason}')
        if c:
            self.cooldown[c] = t + COOLDOWN
            self.far_sightings[c].clear()
        return self.next_target(pose, t)

    def skip_ball(self, pose, t, reason):
        """give up for now WITHOUT blacklisting (not seeing it is no proof that it is not a ball).
        only after PROBE_LOSE_MAX losses at the same place -> blacklist"""
        c = self.ball_color
        if c and self.ball_guess is not None:
            bx, by = self.ball_guess
            n = 1 + sum(1 for col, x, y in self.probe_losses
                        if col == c and math.hypot(bx - x, by - y) < LOSE_MATCH_RADIUS)
            self.probe_losses.append((c, bx, by))
            if n >= PROBE_LOSE_MAX:
                return self.reject_ball(pose, t, f'{reason} ({n}x)')
            self.log(f'{c} skip for {COOLDOWN:.0f} s ({reason}, {n}/{PROBE_LOSE_MAX}), no blacklist')
        if c:
            self.cooldown[c] = t + COOLDOWN
            self.far_sightings[c].clear()
        return self.next_target(pose, t)

    def sighting(self, c, det, pose):
        d = self.size_dist(det[1])
        xy = self.cam_to_map(pose, self.bearing(det[0]), d)
        return {'pose': pose, 'bearing': self.bearing(det[0]),
                'size_dist': d, 'xy': xy, 'stamp': det[3]}

    def start_probe(self, c, pose, t, obs):
        """Move toward the far candidate, but stop 2.5 m away for an independent image."""
        bx, by = obs['xy']
        dx, dy = bx - pose[0], by - pose[1]
        d = math.hypot(dx, dy)
        step = max(0.0, d - PROBE_DISTANCE)
        goal = (pose[0] + step * dx / max(d, 1e-6),
                pose[1] + step * dy / max(d, 1e-6))
        self.ball_color = c
        self.ball_guess = (bx, by)
        self.probe_origin = obs
        if step < FAR_BASELINE or not self.go_to(pose, goal):
            # FIX: no place for a second view is no evidence against the ball -> no blacklist
            return self.skip_ball(pose, t, 'no independent far view')
        self.probe_t = t
        self.state = 'PROBE'
        self.log(f'{c} far ~{d:.1f} m; probe from {PROBE_DISTANCE:.1f} m')
        return 0.0, 0.0

    def tick_probe(self, pose, t):
        c = self.ball_color
        if t - self.probe_t > PROBE_TIMEOUT or self.backups >= 3:
            return self.skip_ball(pose, t, 'probe timed out')
        v, w, arrived = self.nav_step(pose, t, GOAL_TOL)
        if not arrived:
            self.still_since = None
            # NEW: the second view does not have to wait for the probe point. seen well while
            # driving (already moved FAR_BASELINE, or close enough to trust the size) -> check now
            det = self.fresh_det(c, t)
            if det is not None and not det[2]:
                obs_pose = self.get_pose_at(Time(nanoseconds=int(det[3] * 1e9)).to_msg()) or pose
                obs = self.sighting(c, det, obs_pose)
                base = math.hypot(obs_pose[0] - self.probe_origin['pose'][0],
                                  obs_pose[1] - self.probe_origin['pose'][1])
                if base >= FAR_BASELINE and (obs['size_dist'] <= FAR_DISTANCE or not det[4]):
                    return self.probe_result(pose, t, obs)
            return v, w
        # FIX: arrived at the probe point -> robot just stood there with the heading of the
        # last path piece. the ball was often outside the camera view (~59 deg) -> "lost on second
        # view" -> real ball blacklisted. now: first turn to the ball, then look
        det = self.fresh_det(c, t)
        if det is not None and not det[2]:
            b = self.bearing(det[0])
        else:
            b = angle_wrap(math.atan2(self.ball_guess[1] - pose[1], self.ball_guess[0] - pose[0]) - pose[2])
        if abs(b) > PROBE_FACE_TOL:
            w = max(-LOOK_W, min(LOOK_W, 1.5 * b))
            w = math.copysign(max(0.2, abs(w)), w)
            if not self.hits_wall(pose, 0.0, w, 0.5, skip_moving=False, foot=TURN_FOOT):
                self.still_since = None
                return 0.0, w
        if self.still_since is None:
            self.still_since = t
            return 0.0, 0.0
        if t < self.still_since + STILL_TIME:
            return 0.0, 0.0
        if (det is None or self.streak[c] < DET_CONFIRM or det[3] < self.still_since + STILL_TIME):
            if t - self.still_since > PROBE_LOOK_TIME:
                return self.skip_ball(pose, t, 'lost on second view')
            return 0.0, 0.0
        return self.probe_result(pose, t, self.sighting(c, det, pose))

    def probe_result(self, pose, t, obs):
        """second view -> agree: approach. disagree: trust the NEWER (closer) view instead of
        blacklisting the first one (the first one is the far, less exact one)"""
        c = self.ball_color
        delta = math.hypot(obs['xy'][0] - self.probe_origin['xy'][0],
                           obs['xy'][1] - self.probe_origin['xy'][1])
        # FIX: green seen perfectly from 3.8 m and 2.9 m, the two guesses were 0.52 m apart (size
        # distance error at 3-4 m is easily 10-15 %) -> "inconsistent" -> skipped, robot drove away.
        # seeing it AGAIN from another place is already the confirmation. where exactly it is gets
        # measured from close with the lidar anyway (and a fake one is rejected there)
        # -> always go on with the newer, closer view
        self.log(f'{c} seen again from {obs["size_dist"]:.1f} m (moved {delta:.2f} m) -> approach')
        self.ball_guess = obs['xy']
        self.ball_tries = 0
        self.reset_fit_retry()
        return self.start_approach(pose, t)

    def peek_step(self, pose, t):
        """turn to an unconfirmed candidate of a color we still need. returns a command or None"""
        best = None
        for c in COLORS:
            d = self.det.get(c)
            if (self.found[c] is not None or d is None or t - d[3] > 0.8 or
                    t <= self.cooldown[c] or t <= self.peek_block.get(c, -1e9) or
                    self.streak[c] >= DET_CONFIRM):
                continue
            best = c
            break
        if best is None:
            if self.peek is not None:
                self.peek = None
            return None
        if self.peek is None or self.peek[0] != best:
            self.peek = (best, t)
            self.log(f'{best} maybe seen ({self.streak[best]}/{DET_CONFIRM}) -> stop and look')
        if t - self.peek[1] > PEEK_MAX:
            self.peek_block[best] = t + PEEK_BLOCK
            self.peek = None
            return None
        d = self.det[best]
        b = self.bearing(d[0])
        if d[2]:                                  # cut at the image edge -> turn that way
            b = 0.5 if d[0] < self.cx else -0.5
        if abs(b) < CENTER_TOL:
            return 0.0, 0.0
        w = max(-LOOK_W, min(LOOK_W, 1.5 * b))
        w = math.copysign(max(0.2, abs(w)), w)
        if self.hits_wall(pose, 0.0, w, 0.5, skip_moving=False, foot=TURN_FOOT):
            return 0.0, 0.0
        return 0.0, w

    def want_color(self, t):
        """Only confirmed, nonblacklisted color candidates may interrupt exploration."""
        for c in COLORS:
            det = self.fresh_det(c, t)
            if (self.found[c] is not None or self.streak[c] < DET_CONFIRM or
                    t <= self.cooldown[c] or det is None or det[2]):
                continue
            # Image pose is resolved by the caller at the exact image stamp.
            return c
        return None

    def save_debug(self, name):
        """picture of what the camera saw (to check the colors). off for the hand-in"""
        if not DEBUG_IMAGES or self.last_bgr is None:
            return
        try:
            folder = os.path.join(os.path.expanduser('~'), '.ros', 'task3_debug')
            os.makedirs(folder, exist_ok=True)
            img = self.last_bgr.copy()
            cv2.line(img, (0, int(self.cy)), (img.shape[1] - 1, int(self.cy)), (255, 255, 255), 1)
            self.n_debug += 1
            cv2.imwrite(os.path.join(folder, f'{self.n_debug:02d}_{name}.png'), img)
        except Exception as e:
            self.get_logger().warn(f'debug picture failed: {e}', throttle_duration_sec=5.0)

    # ---------------- measuring (only from close, like my classmate) ----------------
    def measure(self, det, pose):
        """Fit the LiDAR horizontal sphere slice; return map center or None."""
        if self.scan is None or self.scan_pose is None:
            return None
        # Never mix image and LiDAR captures from different robot poses.
        if abs(self.scan_taken - det[3]) > DET_FRESH:
            return None
        th = self.bearing(det[0])
        d_size = self.size_dist(det[1])
        pts = self.scan_pts
        if len(pts) < FIT_MIN_POINTS:
            return None
        q = pts - np.array([CAM_X, CAM_Y])
        angles = np.arctan2(q[:, 1], q[:, 0])
        along = q[:, 0] * math.cos(th) + q[:, 1] * math.sin(th)
        near = ((np.abs(np.arctan2(np.sin(angles - th), np.cos(angles - th))) < FIT_BEARING_WINDOW) &
                (along > 0.1) & (np.abs(along - d_size) < FIT_DEPTH_TOL + BALL_R))
        pts = pts[near]
        if len(pts) < FIT_MIN_POINTS:
            return None
        # Only fit one contiguous foreground scan cluster, not the room wall.
        sep = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        chunks = np.split(pts, np.where(sep > CLUSTER_GAP)[0] + 1)
        candidates = []
        for chunk in chunks:
            if len(chunk) < FIT_MIN_POINTS:
                continue
            # Algebraic least-squares circle: x² + y² = 2cx*x + 2cy*y + k.
            M = np.column_stack((2.0 * chunk[:, 0], 2.0 * chunk[:, 1], np.ones(len(chunk))))
            if np.linalg.matrix_rank(M) < 3:
                continue
            sol, *_ = np.linalg.lstsq(M, np.sum(chunk ** 2, axis=1), rcond=None)
            cx_l, cy_l, k = sol
            r_sq = k + cx_l ** 2 + cy_l ** 2
            if r_sq <= 0:
                continue
            radius = math.sqrt(r_sq)
            residual = float(np.sqrt(np.mean((np.linalg.norm(chunk - [cx_l, cy_l], axis=1) - radius) ** 2)))
            depth = math.hypot(cx_l - CAM_X, cy_l - CAM_Y)
            err = abs(depth - d_size)
            if FIT_RADIUS_MIN <= radius <= FIT_RADIUS_MAX and residual <= FIT_RMS_MAX and err <= FIT_DEPTH_TOL:
                candidates.append((residual + 0.04 * err, cx_l, cy_l, radius, residual))
        if not candidates:
            self.log(f'{self.ball_color} lidar fit rejected')
            return None
        _, bx, by, radius, residual = min(candidates)
        sx, sy, yaw = self.scan_pose
        x = sx + math.cos(yaw) * bx - math.sin(yaw) * by
        y = sy + math.sin(yaw) * bx + math.cos(yaw) * by
        self.log(f'{self.ball_color} fit radius={radius:.3f} residual={residual:.3f} m')
        return (x, y, True)

    # ---------------- search states ----------------
    def go_to(self, pose, xy):
        self.goal = (xy[0], xy[1])
        self.stop_since = None
        self.backing = False
        self.backups = 0
        self.dodge_until = 0.0
        return self.make_plan(pose)

    def nav_step(self, pose, t, tol):
        """one step of task2's FOLLOW: moving cans, back up, front blocked, replan, pure pursuit.
        returns (v, w, arrived)"""
        cmd = self.moving_obstacle_check(pose, t) if USE_MOVING_OBSTACLES else None
        if cmd is not None:
            self.dodge_until = t + DODGE_TIME
            self.dodge_cmd = cmd
        if USE_MOVING_OBSTACLES and t < self.dodge_until:
            self.replan_after_dodge = True
            return self.dodge_cmd[0], self.dodge_cmd[1], False
        if USE_MOVING_OBSTACLES and self.replan_after_dodge:
            self.replan_after_dodge = False
            self.make_plan(pose)
        if self.backing:
            if t < self.backup_until and not self.hits_wall(pose, -0.08, 0.0, 0.5, skip_moving=False):
                return -0.08, 0.0, False
            self.backing = False
            self.make_plan(pose)
        if len(self.path) == 0:
            return 0.0, 0.0, False
        if math.hypot(self.goal[0] - pose[0], self.goal[1] - pose[1]) < tol:
            return 0.0, 0.0, True
        # something new right in front -> stop. if it stays there, back up and replan
        if self.front_blocked(pose, 0.20):
            if self.stop_since is None:
                self.stop_since = t
            if t - self.stop_since > 2.0:
                self.log('still blocked -> back up and replan')
                self.backing = True
                self.backup_until = t + 1.5
                self.backups += 1
                self.stop_since = None
            return 0.0, 0.0, False
        self.stop_since = None
        if self.path_blocked() and t - self.last_replan > REPLAN_COOLDOWN:
            self.log('path blocked -> replan')
            self.make_plan(pose)
        v, w = self.follow_path(pose)
        return v, w, False

    def stand_step(self, pose, t):
        """standing still (turning / measuring): a moving can coming -> get out of its way.
        returns a command or None"""
        if len(self.path) == 0:
            return None
        cmd = self.moving_obstacle_check(pose, t) if USE_MOVING_OBSTACLES else None
        if cmd is not None and (abs(cmd[0]) > 1e-3 or abs(cmd[1]) > 1e-3):
            self.dodge_until = t + DODGE_TIME
            self.dodge_cmd = cmd
        if USE_MOVING_OBSTACLES and t < self.dodge_until:
            return self.dodge_cmd
        return None

    def next_target(self, pose, t):
        """Visit every main viewpoint before trying extras in largest rooms."""
        if all(self.found[k] is not None for k in COLORS):
            return self.finish('all three balls found')
        while True:
            tg = self.pick_target(pose)
            if tg is None:
                if self.search_phase == 'main':
                    self.search_phase = 'extra'
                    self.log('all main viewpoints done -> extra viewpoints, largest rooms first')
                    continue
                return self.finish('all viewpoints visited')
            if self.go_to(pose, tg['xy']):
                break
            tg['visited'] = True
        self.target = tg
        self.goto_t = t
        self.goto_limit = 20.0 + len(self.path)
        self.state = 'GOTO'
        self.log(f'viewpoint room {tg["room"]} ({tg["xy"][0]:.2f}, {tg["xy"][1]:.2f})')
        return 0.0, 0.0

    def finish(self, why):
        self.state = 'DONE'
        el = self.now() - self.search_t0
        txt = ', '.join(f'{c}=({p[0]:.2f}, {p[1]:.2f})' if p else f'{c}=?' for c, p in self.found.items())
        self.log(f'DONE ({why}) after {el:.1f} s: {txt}')
        self.publish_balls()
        return 0.0, 0.0

    def publish_balls(self):
        for c in COLORS:
            p = self.found[c]
            if p is not None:
                self.ball_pubs[c].publish(Point(x=float(p[0]), y=float(p[1]), z=0.0))

    def start_spin(self, pose):
        self.state = 'SPIN'
        self.spin_acc = 0.0
        self.spin_prev = pose[2]

    def tick_goto(self, pose, t):
        if t - self.goto_t > self.goto_limit or self.backups >= 3:
            self.log('view point takes too long / blocked -> skip')
            self.target['visited'] = True
            return self.next_target(pose, t)
        v, w, arrived = self.nav_step(pose, t, VP_TOL)
        if arrived:
            if self.target['center'] or SPIN_AT_EXTRA:
                self.start_spin(pose)
                return 0.0, 0.0
            self.target['visited'] = True
            return self.next_target(pose, t)
        return v, w

    def tick_spin(self, pose, t):
        cmd = self.stand_step(pose, t)
        if cmd is not None:
            self.spin_prev = pose[2]
            return cmd
        self.spin_acc += abs(angle_wrap(pose[2] - self.spin_prev))
        self.spin_prev = pose[2]
        if self.spin_acc >= 2 * math.pi - 0.1:
            if self.target is not None:
                self.target['visited'] = True
            return self.next_target(pose, t)
        w = SPIN_W * self.spin_dir
        if self.hits_wall(pose, 0.0, w, 1.0, skip_moving=False, foot=TURN_FOOT):
            self.spin_dir = -self.spin_dir
            w = -w
            if self.hits_wall(pose, 0.0, w, 1.0, skip_moving=False, foot=TURN_FOOT):
                self.log('cannot turn here -> next view point')
                if self.target is not None:
                    self.target['visited'] = True
                return self.next_target(pose, t)
        return 0.0, w

    def start_ball(self, c, pose, t):
        """Require a second vantage for far candidates before committing to approach."""
        det = self.fresh_det(c, t)
        if det is None:
            return 0.0, 0.0
        obs_pose = self.get_pose_at(Time(nanoseconds=int(det[3] * 1e9)).to_msg()) or pose
        obs = self.sighting(c, det, obs_pose)
        if self.blacklisted(c, obs['xy']):
            self.cooldown[c] = t + COOLDOWN
            return 0.0, 0.0
        d = obs['size_dist']
        if det[4] or d > FAR_DISTANCE:
            past = self.far_sightings[c]
            for old in past:
                baseline = math.hypot(obs_pose[0] - old['pose'][0], obs_pose[1] - old['pose'][1])
                delta = math.hypot(obs['xy'][0] - old['xy'][0], obs['xy'][1] - old['xy'][1])
                if baseline >= FAR_BASELINE and delta < max(FAR_MAP_TOL, 0.2 * max(d, old['size_dist'])):
                    self.log(f'{c} two views agree ({delta:.2f} m)')
                    self.ball_color = c
                    self.ball_guess = obs['xy']
                    self.ball_tries = 0
                    self.reset_fit_retry()
                    return self.start_approach(pose, t)
            past.append(obs)
            if len(past) > 8:
                past.pop(0)
            self.log(f'{c} far candidate at ({obs["xy"][0]:.2f}, {obs["xy"][1]:.2f})')
            return self.start_probe(c, pose, t, obs)
        self.ball_color = c
        self.ball_guess = obs['xy']
        self.ball_tries = 0
        self.reset_fit_retry()
        self.save_debug(f'{c}_seen')
        if d <= CLOSE_DIST:
            return self.start_measure(t)
        return self.start_approach(pose, t)

    def start_approach(self, pose, t):
        c = self.ball_color
        bx, by = self.ball_guess
        dx, dy = pose[0] - bx, pose[1] - by
        n = max(math.hypot(dx, dy), 1e-6)
        goal = (bx + APPROACH_DIST * dx / n, by + APPROACH_DIST * dy / n)
        if not self.go_to(pose, goal):
            return self.skip_ball(pose, t, 'no safe approach path')
        self.log(f'{c} ball ~{n:.1f} m away at ({bx:.2f}, {by:.2f}) -> drive closer to ({goal[0]:.2f}, {goal[1]:.2f})')
        self.approach_t = t
        self.state = 'APPROACH'
        return 0.0, 0.0

    def tick_approach(self, pose, t):
        det = self.fresh_det(self.ball_color, t)
        if det is not None and not det[2]:
            # keep the guess up to date (the first one is from far away)
            if self.size_dist(det[1]) <= CLOSE_DIST:
                return self.start_measure(t)
        v, w, arrived = self.nav_step(pose, t, GOAL_TOL)
        if arrived or t - self.approach_t > APPROACH_TIMEOUT or self.backups >= 3:
            return self.start_measure(t)
        return v, w

    def start_measure(self, t):
        self.state = 'MEASURE'
        self.meas = []
        self.measure_t = t
        self.still_since = None
        return 0.0, 0.0

    def tick_measure(self, pose, t):
        c = self.ball_color
        cmd = self.stand_step(pose, t)
        if cmd is not None:
            self.still_since = None
            return cmd
        if t - self.measure_t > MEASURE_TIMEOUT:
            return self.end_measure(pose, t)
        det = self.fresh_det(c, t)
        # 1) turn so the ball is in the middle of the image (or to where we think it is)
        if det is not None and not det[2]:
            b = self.bearing(det[0])
        elif det is not None:
            b = 0.5 if det[0] < self.cx else -0.5
        else:
            b = angle_wrap(math.atan2(self.ball_guess[1] - pose[1], self.ball_guess[0] - pose[0]) - pose[2])
        if abs(b) > CENTER_TOL:
            w = max(-LOOK_W, min(LOOK_W, 1.5 * b))
            w = math.copysign(max(0.2, abs(w)), w)
            if not self.hits_wall(pose, 0.0, w, 0.5, skip_moving=False, foot=TURN_FOOT):
                self.still_since = None
                return 0.0, w
        # 2) stand still. scan + image must be TAKEN after we stopped (they arrive late)
        if self.still_since is None:
            self.still_since = t
            return 0.0, 0.0
        if det is None or det[2] or det[3] < self.still_since + STILL_TIME:
            return 0.0, 0.0
        if self.scan_pose is not None and self.scan_taken > max(self.last_meas_scan, self.still_since + STILL_TIME):
            self.last_meas_scan = self.scan_taken
            m = self.measure(det, pose)
            if m is not None and self.in_house(m[0], m[1]):
                self.meas.append(m)
        if len(self.meas) >= N_MEAS:
            return self.end_measure(pose, t)
        return 0.0, 0.0

    def reset_fit_retry(self):
        self.fit_retry_angles = list(FIT_RETRY_ANGLES)
        self.fit_retry_origin = None
        self.fit_retry_count = 0

    def defer_fit(self, pose, t, reason):
        # Occlusion is not evidence of a false positive. Never permanently
        # blacklist a candidate solely because its LiDAR fits were insufficient.
        c = self.ball_color
        self.log(f'{c} temporary cooldown {FIT_RETRY_COOLDOWN:.0f}s: {reason}')
        self.cooldown[c] = t + FIT_RETRY_COOLDOWN
        self.far_sightings[c].clear()
        return self.next_target(pose, t)

    def retry_fit_view(self, pose, t):
        bx, by = self.ball_guess
        if self.fit_retry_origin is None:
            self.fit_retry_origin = math.atan2(pose[1] - by, pose[0] - bx)
        while self.fit_retry_angles and self.fit_retry_count < FIT_RETRY_MAX:
            offset = self.fit_retry_angles.pop(0)
            a = self.fit_retry_origin + math.radians(offset)
            goal = (bx + FIT_RETRY_DISTANCE * math.cos(a),
                    by + FIT_RETRY_DISTANCE * math.sin(a))
            cell = self.to_cell(*goal)
            if (not self.inside(*cell) or self.static_blocked[cell] or
                    not self.in_house(*goal) or math.hypot(goal[0]-pose[0], goal[1]-pose[1]) < 0.30):
                continue
            # Reject known walls/pillars along the viewing ray, excluding the
            # final 0.20 m near the estimated sphere center.
            blocked_view = False
            for f in np.linspace(0.0, 0.80, 17):
                rc = self.to_cell(goal[0]+f*(bx-goal[0]), goal[1]+f*(by-goal[1]))
                if not self.inside(*rc) or self.occ[rc] != 0:
                    blocked_view = True
                    break
            if blocked_view or not self.go_to(pose, goal):
                continue
            # The existing planner may snap a blocked goal to another cell.
            if math.hypot(self.goal[0]-goal[0], self.goal[1]-goal[1]) > 0.15:
                continue
            self.fit_retry_count += 1
            self.fit_retry_t = t
            self.state = 'FIT_RETRY'
            self.log(f'{self.ball_color} fit retry {self.fit_retry_count}/{FIT_RETRY_MAX}: '
                     f'{offset:+d} deg -> ({self.goal[0]:.2f}, {self.goal[1]:.2f})')
            return 0.0, 0.0
        return self.defer_fit(pose, t, 'no more safe alternate fit views')

    def tick_fit_retry(self, pose, t):
        if t - self.fit_retry_t > FIT_RETRY_NAV_TIMEOUT or self.backups >= 3:
            return self.retry_fit_view(pose, t)
        v, w, arrived = self.nav_step(pose, t, GOAL_TOL)
        if arrived:
            return self.start_measure(t)
        return v, w

    def end_measure(self, pose, t):
        c = self.ball_color
        if len(self.meas) < N_MEAS:
            self.log(f'{c} insufficient fits ({len(self.meas)}/{N_MEAS}) -> alternate viewpoint')
            return self.retry_fit_view(pose, t)
        x = float(np.median([m[0] for m in self.meas]))
        y = float(np.median([m[1] for m in self.meas]))
        if math.hypot(x - pose[0], y - pose[1]) > CLOSE_DIST + 0.5:
            return self.skip_ball(pose, t, 'fitted ball too far away')
        self.found[c] = (x, y)
        self.log(f'PUBLISH {c} ({x:.2f}, {y:.2f}, 0.00) [{t - self.search_t0:.1f} s]')
        self.ball_pubs[c].publish(Point(x=x, y=y, z=0.0))
        if all(self.found[k] is not None for k in COLORS):
            return self.finish('all three balls found')
        return self.next_target(pose, t)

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
        if pose is None or self.scan is None or self.fx is None:
            self.get_logger().info('waiting for localization / lidar / camera', throttle_duration_sec=2.0)
            return
        t = self.now()
        if self.search_t0 is None:
            self.search_t0 = t
        if t - self.last_pub > PUBLISH_PERIOD:
            self.last_pub = t
            self.publish_balls()

        self.update_scan_pose(pose)
        self.update_obstacles(self.scan_pose if self.scan_pose is not None else pose)

        if self.state == 'DONE':
            self.send(0.0, 0.0)
            return
        # a color we still need -> go and get it (also in the middle of driving / turning)
        if self.state in ('GOTO', 'SPIN'):
            c = self.want_color(t)
            if c is not None:
                self.peek = None
                self.send(*self.start_ball(c, pose, t))
                return
            # NEW: a missing color seen but not confirmed yet (1/3, 2/3) -> stop and turn to it
            # for a moment, so the next frames see it too (spinning past it was too fast)
            cmd = self.peek_step(pose, t)
            if cmd is not None:
                if self.state == 'SPIN':
                    self.spin_prev = pose[2]      # this turning does not count for the full circle
                self.send(*cmd)
                return

        if self.state == 'START':
            self.make_targets(self.occ, pose)
            self.target = None
            v, w = self.next_target(pose, t)  # only visit room viewpoints
        elif self.state == 'GOTO':
            v, w = self.tick_goto(pose, t)
        elif self.state == 'SPIN':
            v, w = self.tick_spin(pose, t)
        elif self.state == 'PROBE':
            v, w = self.tick_probe(pose, t)
        elif self.state == 'APPROACH':
            v, w = self.tick_approach(pose, t)
        elif self.state == 'MEASURE':
            v, w = self.tick_measure(pose, t)
        elif self.state == 'FIT_RETRY':
            v, w = self.tick_fit_retry(pose, t)
        else:
            v, w = 0.0, 0.0
        self.send(v, w)


def main(args=None):
    rclpy.init(args=args)

    task3 = Task3()

    try:
        rclpy.spin(task3)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        # ctrl+c while a message is being taken -> RuntimeError / ExternalShutdownException
        if rclpy.ok():
            raise
        task3.get_logger().info(f'shutdown ({type(e).__name__})')
    finally:
        try:
            task3.send(0.0, 0.0)     # (fails if ctrl+c already shut ros down - fine)
        except Exception:
            pass
        if task3.viewer is not None:
            task3.viewer.close()     # also closes the video file properly
        task3.destroy_node()
        # FIX: ctrl+c in launch -> rclpy already shut down -> "rcl_shutdown already called", exit code 1
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
