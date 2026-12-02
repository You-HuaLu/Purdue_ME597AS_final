#!/usr/bin/env python3

import rclpy
import math
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import numpy as np
from nav_msgs.msg import OccupancyGrid
from tf2_ros import TransformListener, Buffer, TransformException


class Task1(Node):
    """
    Environment mapping task.
    """
    def __init__(self):
        super().__init__('task1_node')
        self.ranges = None
        self.min_angle = None
        self.max_angle = None
        self.angle_increment = None
        self.min_range = None
        self.max_range = None
        self.front_dist = None
        self.last_scan_time = None
        self.last_odom_time = None
        self.move_start_time = None
        self.x = None
        self.y = None
        self.start_x = None
        self.start_y = None
        self.distance_traveled = 0.0
        self.yaw = None
        self.turn_start_yaw = None
        self.target_x = None
        self.target_y = None
        self.waypoints = [
            (0.5, 0.0),
            (0.5, 0.5),
            (1.0, 0.5)
        ]
        self.map_data = None
        self.map_width = None
        self.map_height = None
        self.map_resolution = None
        self.map_origin_x = None
        self.map_origin_y = None
        self.map_grid = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.waypoint_index = 0
        
        self.current_path = []
        self.path_index = 0
        self.current_goal = None
        self.full_path = []
        self.recovery_mode = False
        self.recovery_start_yaw = None
        self.has_frontiers = False
        self.recovery_count = 0
        self.max_recovery_count = 4
        
        self.nav_mode = 'test'
        
        #odometry subscriber
        self.odom_subscriber = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        
        # velocity publisher
        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        #laser scan subscriber
        self.scan_subscriber = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        
        self.timer = self.create_timer(0.1, self.timer_cb)
        
        self.map_subscriber = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)
        
    def timer_cb(self):
        
        if self.ranges is None:
            self.robot_move(0.0, 0.0)
            return
        
        if self.last_scan_time is None:
            self.robot_move(0.0, 0.0)
            return

        elapsed_time = (
            self.get_clock().now() - self.last_scan_time
        ).nanoseconds / 1e9
        
        if elapsed_time > 1.0:
            self.get_logger().warn('LiDAR timeout', throttle_duration_sec=1)
            self.robot_move(0.0, 0.0)
            return
        
        if self.last_odom_time is None:
            self.robot_move(0.0, 0.0)
            return
        
        odom_elapsed = (
            self.get_clock().now() - self.last_odom_time
        ).nanoseconds / 1e9
        
        if odom_elapsed > 1.0:
            self.get_logger().warn('Odometry timeout', throttle_duration_sec=1)
            self.robot_move(0.0, 0.0)
            return
        
        if self.nav_mode == 'explore':
            if self.recovery_mode:
                
                if self.current_goal is not None and self.current_path:
                    self.robot_move(0.0, 0.0)
                    self.recovery_mode = False
                    self.recovery_start_yaw = None
                    return
                
                self.perform_recovery_rotation()
                return
            if not self.check_front_obstacle():
                self.robot_move(0.0, 0.0)
                return
            
            if self.current_path and not self.check_current_path():
                self.robot_move(0.0, 0.0)
                self.get_logger().warn('Current path is invalid, waiting for replacing', throttle_duration_sec = 2)
                
                self.current_goal = None
                self.current_path = []
                self.full_path = []
                self.path_index = 0
                return
            if self.current_goal is not None and self.current_path:
                
                if not self.check_front_obstacle():
                    self.robot_move(0.0, 0.0)
                    return
                
                if self.path_index < len(self.current_path):
                    robot_pose = self.get_robot_pose_in_map()

                    if robot_pose is None:
                        self.robot_move(0.0, 0.0)
                        return

                    robot_x, robot_y, robot_yaw = robot_pose
                    target_x, target_y = self.current_path[self.path_index]

                    if not self.check_segment_passable(
                        robot_x, robot_y, target_x, target_y
                    ):
                        self.robot_move(0.0, 0.0)

                        self.get_logger().warn(
                            'Next path segment is unsafe, waiting for replanning',
                            throttle_duration_sec=2
                        )

                        self.current_goal = None
                        self.current_path = []
                        self.full_path = []
                        self.path_index = 0
                        return

                path_finished = self.follow_path()

                if path_finished:
                    self.reach_current_goal()
            else:
                self.robot_move(0.0, 0.0)
                
                if self.should_start_recovery():
                    self.recovery_mode = True
                    self.perform_recovery_rotation()

            return

        # # Step 1: Extract front sector (approximately +/- 15 degrees)
        # front_ranges = self.ranges[0:16] + self.ranges[345:360]

        # # Step 2: Filter invalid measurements
        # valid_front_ranges = [
        #     x for x in front_ranges
        #     if math.isfinite(x)
        #     and self.min_range <= x <= self.max_range
        # ]

        # # Step 3: Find the nearest obstacle
        # if len(valid_front_ranges) > 0:
        #     self.front_dist = min(valid_front_ranges)
        # else:
        #     self.front_dist = None

        # Step 4: Display the result
        if self.front_dist is not None:
            self.get_logger().info(
                f'Front distance: {self.front_dist:.2f} m',
                throttle_duration_sec=1
            )
        else:
            self.get_logger().info(
                'Invalid front distance',
                throttle_duration_sec=1
            )
            
        # cmd_vel = Twist()
        
        # if self.front_dist is not None and self.front_dist > 0.5:
        #     if self.move_start_time is None:
        #         self.move_start_time = self.get_clock().now()
            
        #     move_elapsed = (self.get_clock().now() - self.move_start_time).nanoseconds / 1e9
                
        #     if move_elapsed < 2.0:
        #         cmd_vel.linear.x = 0.1
        #         cmd_vel.angular.z = 0.0
        #     else:
        #         cmd_vel.linear.x = 0.0
        #         cmd_vel.angular.z = 0.0

        # self.vel_pub.publish(cmd_vel)
        # if self.front_dist is not None and self.front_dist > 0.5:
        #     if self.move_start_time is None:
        #         self.move_start_time = self.get_clock().now()
        #     move_elapsed = (
        #         self.get_clock().now() - self.move_start_time
        #     ).nanoseconds / 1e9
            
        #     if move_elapsed < 2.0:
        #         self.robot_move(0.1, 0.0)
        #     else:
        #         self.robot_move(0.0, 0.0)
        # else:
        #     self.robot_move(0.0, 0.0)
        
        if self.front_dist is None or self.front_dist <= 0.5:
            self.robot_move(0.0, 0.0)
            return

        if self.x is None or self.y is None:
            self.robot_move(0.0, 0.0)
            return

        # if self.target_x is None and self.target_y is None:
        #     self.target_x = self.x + 1.3
        #     self.target_y = self.y + 1.3

        # self.move_to_target(self.target_x, self.target_y)
        
        if self.waypoint_index >= len(self.waypoints):
            self.robot_move(0.0, 0.0)
            return

        target_x, target_y = self.waypoints[self.waypoint_index]
        reached = self.move_to_target(target_x, target_y)
        
        if reached:
            self.get_logger().info(f'Reached waypoint {self.waypoint_index + 1}: ({target_x}, {target_y})', throttle_duration_sec=1)
            self.waypoint_index += 1

    def robot_move(self, linear_speed, angular_speed):
        cmd_vel = Twist()
        cmd_vel.linear.x = linear_speed
        cmd_vel.angular.z = angular_speed
        self.vel_pub.publish(cmd_vel)

    def scan_callback(self, msg):
        # Store the latest LiDAR data
        self.ranges = msg.ranges
        self.min_angle = msg.angle_min
        self.max_angle = msg.angle_max
        self.angle_increment = msg.angle_increment
        self.min_range = msg.range_min
        self.max_range = msg.range_max
        self.last_scan_time = self.get_clock().now()
        
        front_ranges = self.ranges[0:16] + self.ranges[345:360]
        
        valid_front_ranges = [
            x for x in front_ranges
            if math.isfinite(x) and self.min_range <= x <= self.max_range
        ]
        
        if valid_front_ranges:
            self.front_dist = min(valid_front_ranges)
        else:
            self.front_dist = None

    def odom_callback(self, msg):
        # Store the initial position and orientation of the robot
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        qz= msg.pose.pose.orientation.z
        qw= msg.pose.pose.orientation.w
        self.last_odom_time = self.get_clock().now()
        # Convert quaternion to yaw angle
        self.yaw = 2 * math.atan2(qz , qw)
        
        #make sure start_x and start_y are initialized
        if self.start_x is None and self.start_y is None: 
            self.start_x = self.x
            self.start_y = self.y
            
        self.distance_traveled = math.sqrt((self.x - self.start_x) ** 2 + (self.y - self.start_y) ** 2)
        
        
        #logger info
        self.get_logger().info(f'Distance traveled: {self.distance_traveled:.2f} m', throttle_duration_sec=1)
        self.get_logger().info(f'Current position: x={self.x:.2f}, y={self.y:.2f}, yaw={math.degrees(self.yaw):.2f} deg', throttle_duration_sec=1)

    def move_to_target(self, target_x, target_y):
        if self.x is None or self.y is None or self.yaw is None:
            self.robot_move(0.0, 0.0)
            return False
        
        distance_error = math.sqrt((target_x - self.x) ** 2 + (target_y - self.y) ** 2)
        if distance_error < 0.05:
            self.robot_move(0.0, 0.0)
            return True
        
        target_yaw = math.atan2(target_y - self.y, target_x - self.x)
        yaw_error = target_yaw - self.yaw
        yaw_error = math.atan2(math.sin(yaw_error), math.cos(yaw_error))  # Normalize to [-pi, pi]
        
        # control gain
        kp_v= 0.5
        kp_w = 1.5
        v_max = 0.1
        w_max = 0.3
        linear_speed = kp_v * distance_error
        angular_speed = kp_w * yaw_error
        linear_speed = min(v_max, linear_speed)
        angular_speed = np.clip(angular_speed, -w_max, w_max)
        
        if abs(yaw_error) > math.radians(15):
            linear_speed = 0.0  # Stop moving forward if the yaw error is too large
            
        self.robot_move(linear_speed, angular_speed)
        return False

    def map_callback(self, msg):
        self.map_data = msg
        self.map_width = msg.info.width
        self.map_height = msg.info.height
        self.map_resolution = msg.info.resolution
        self.map_origin_x = msg.info.origin.position.x
        self.map_origin_y = msg.info.origin.position.y
        self.map_grid = np.array(msg.data).reshape((self.map_height, self.map_width))
        
        frontier_cells = self.find_frontier_cells()
        self.get_logger().info(f'Number of frontier cells: {len(frontier_cells)}', throttle_duration_sec=2)
        
        clusters = self.cluster_frontier_cells(frontier_cells)
        
        min_cluster_size = 5
        valid_clusters = [cluster for cluster in clusters if len(cluster) >= min_cluster_size]
        self.has_frontiers = len(valid_clusters) >0
        self.get_logger().info(f'Valid frontier clusters:{len(valid_clusters)}', throttle_duration_sec=2)
        
        centroids = self.get_frontier_centroids(valid_clusters)
        
        world_centroids = [self.map_to_world(centroid) for centroid in centroids]
        self.get_logger().info(f'First 3 world centroids: {world_centroids[:3]}', throttle_duration_sec=2)
        
        cluster_sizes = [len(cluster) for cluster in clusters]
        if cluster_sizes:
            self.get_logger().info(f'Largest cluster: {max(cluster_sizes)}, Smallest cluster: {min(cluster_sizes)}', throttle_duration_sec=2)
        self.get_logger().info(f'Number of frontier clusters: {len(clusters)}', throttle_duration_sec=2)
        
        repre_cells = [self.find_repre_cell(cluster) for cluster in valid_clusters]
        world_repre_cells = [self.map_to_world(cell) for cell in repre_cells]
        self.get_logger().info(f'First 3 representative world cells: {world_repre_cells[:3]}', throttle_duration_sec=2)
        
        # if repre_cells:
        #     repre_cell = repre_cells[0]

        #     safe_cells = self.find_safe_search_target(repre_cell, search_radius=10)

        #     safe_goal = self.select_closest_safe_cell(repre_cell, safe_cells)

        #     self.get_logger().info(f'Representative cell: {repre_cell}, Safe goal: {safe_goal}',throttle_duration_sec=2)
        
        safe_goals = []
        for repre_cell in repre_cells:
            safe_cells = self.find_safe_search_target(repre_cell, search_radius=10)
            safe_goal = self.select_closest_safe_cell(repre_cell, safe_cells)
            if safe_goal is not None:
                safe_goals.append(safe_goal)
                
        self.get_logger().info(f'Number of safe goals: {len(safe_goals)}', throttle_duration_sec=2)
        
        robot_pos = self.get_robot_position_in_map()
        if robot_pos is not None:
            robot_map_x, robot_map_y = robot_pos
            start_cell = self.world_2_map(robot_map_x, robot_map_y)
            self.get_logger().info(f'Robot map position: ({robot_map_x:.2f}, {robot_map_y:.2f}) m,'f'A* Start Cell: {start_cell}', throttle_duration_sec=2)
            
            if start_cell is not None and safe_goals:
                best_goal = None
                best_path = None
                best_cost = float('inf')

                for goal_cell in safe_goals:
                    path = self.astar(start_cell, goal_cell)
                    if path is not None:
                        cost = len(path) - 1
                        if cost < best_cost:
                            best_cost = cost
                            best_goal = goal_cell
                            best_path = path

                if best_goal is not None:
                    self.get_logger().info(f'Best goal: {best_goal}, Path cost: {best_cost} steps, 'f'Path length: {len(best_path)} cells',throttle_duration_sec=2)
                    world_path = [self.map_to_world(cell) for cell in best_path]
                    if self.current_goal is None:
                        self.simplified_path = self.simplify_path(best_path)
                        
                        self.current_goal = self.map_to_world(best_goal)
                        self.full_path = world_path
                        self.current_path = [self.map_to_world(cell) for cell in self.simplified_path]
                        self.path_index = 0
                    self.get_logger().info(f'First 5 world path cells: {world_path[:5]}', throttle_duration_sec=2)
                else:
                    self.get_logger().info('No reachable frontier goal found', throttle_duration_sec=2)
                    
        robot_pose = self.get_robot_pose_in_map()
        if robot_pose is not None:
            robot_x, robot_y, robot_yaw = robot_pose
            self.get_logger().info(f'Robot pose in map: x={robot_x:.2f}, y={robot_y:.2f}, yaw={math.degrees(robot_yaw):.2f} deg', throttle_duration_sec=2)
                
    def find_frontier_cells(self):
        if self.map_grid is None:
            return []
        
        frontier_cells = []
        for y in range(1, self.map_height - 1):
            for x in range(1, self.map_width - 1):
                if self.map_grid[y, x] == 0:  # Free space
                    neighbors = [
                        self.map_grid[y-1, x], self.map_grid[y+1, x],
                        self.map_grid[y, x-1], self.map_grid[y, x+1]
                    ]
                    if any(n == -1 for n in neighbors):  # Unknown neighbor
                        frontier_cells.append((x, y))
        return frontier_cells
    
    def cluster_frontier_cells(self, frontier_cells):
        frontier_cells = set(frontier_cells)
        visited = set()
        clusters = []  
        
        for cell in frontier_cells:
            if cell in visited:
                continue
            
            cluster = [cell]
            visited.add(cell)
            queue = [cell]
            
            while queue:
                current = queue.pop(0)
            
                for neighbor in self.find_neighbors(current):
                    if neighbor in frontier_cells and neighbor not in visited:
                        visited.add(neighbor)
                        cluster.append(neighbor)
                        queue.append(neighbor)
                        
            clusters.append(cluster)
        return clusters
        
    def find_neighbors(self, cell):
        x, y = cell
        neighbors = [
            (x+1, y), (x-1, y),
            (x, y+1), (x, y-1)
        ]
        neighbors = [
            (nx, ny) for nx, ny in neighbors
            if 0 <= nx < self.map_width and 0 <= ny < self.map_height
        ]
        return neighbors

    def get_frontier_centroids(self, clusters):
        centroids = []
        for cluster in clusters:
            if len(cluster) == 0:
                continue
            x_coords = [cell[0] for cell in cluster]
            y_coords = [cell[1] for cell in cluster]
            centroid_x = sum(x_coords) / len(cluster)
            centroid_y = sum(y_coords) / len(cluster)
            centroids.append((centroid_x, centroid_y))
        return centroids
    
    def map_to_world(self, cell):
        if self.map_resolution is None or self.map_origin_x is None or self.map_origin_y is None:
            return None
        
        x_cell, y_cell = cell
        world_x = self.map_origin_x + (x_cell + 0.5) * self.map_resolution
        world_y = self.map_origin_y + (y_cell + 0.5) * self.map_resolution
        return (world_x, world_y)

    def find_repre_cell(self, cluster):
        if len(cluster) == 0:
            return None
        x_coords = [cell[0] for cell in cluster]
        y_coords = [cell[1] for cell in cluster]
        centroid_x = sum(x_coords) / len(cluster)
        centroid_y = sum(y_coords) / len(cluster)
        
        dist_cells = [(cell, math.sqrt((cell[0] - centroid_x) ** 2 + (cell[1] - centroid_y) ** 2)) for cell in cluster]
        repre_cell = min(dist_cells, key=lambda x: x[1])[0]
        return repre_cell
    
    def check_cell_passable(self, cell, safety_distance=0.25):
        if self.map_grid is None or self.map_resolution is None:
            return False

        x, y = cell
        radius_cell = math.ceil(safety_distance / self.map_resolution)

        for dx in range(-radius_cell, radius_cell + 1):
            for dy in range(-radius_cell, radius_cell + 1):

                if dx**2 + dy**2 > radius_cell**2:
                    continue

                nx, ny = x + dx, y + dy

                if not (0 <= nx < self.map_width and 0 <= ny < self.map_height):
                    return False

                if self.map_grid[ny, nx] != 0:
                    return False

        return True
    
    def find_safe_search_target(self, repre_cell, search_radius=5):
        x, y = repre_cell
        safe_cells = []
        
        for dx in range(-search_radius, search_radius + 1):
            for dy in range(-search_radius, search_radius + 1):
                nx, ny = x + dx, y + dy
                
                if not (0 <= nx < self.map_width and 0 <= ny < self.map_height):
                    continue
                
                if self.check_cell_passable((nx, ny)):
                    safe_cells.append((nx, ny))

        return safe_cells if safe_cells else None
    
    def select_closest_safe_cell(self, repre_cell, safe_cells):
        if not safe_cells:
            return None

        closest_cell = min(
            safe_cells,
            key=lambda cell: math.sqrt(
                (cell[0] - repre_cell[0]) ** 2 +
                (cell[1] - repre_cell[1]) ** 2
            )
        )

        return closest_cell
    
    def get_robot_position_in_map(self):
        # transform = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        # robot_x = transform.transform.translation.x
        # robot_y = transform.transform.translation.y
        # return robot_x, robot_y
        try:
            transform = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            robot_x = transform.transform.translation.x
            robot_y = transform.transform.translation.y
            return (robot_x, robot_y)
        except TransformException as e:
            self.get_logger().warn(f'Transform lookup failed: {e}', throttle_duration_sec=1)
            return None
        
    def world_2_map(self, world_x, world_y):
        if self.map_resolution is None or self.map_origin_x is None or self.map_origin_y is None:
            return None
        
        map_x = math.floor((world_x - self.map_origin_x) / self.map_resolution)
        map_y = math.floor((world_y - self.map_origin_y) / self.map_resolution)
        
        if 0 <= map_x < self.map_width and 0 <= map_y < self.map_height:
            return (map_x, map_y)
        else:
            return None
    
    def astar(self, start_cell, goal_cell):
        # if start_cell is None or goal_cell is None:
        #     return None
        # if not self.check_cell_passable(start_cell) or not self.check_cell_passable(goal_cell):
        #     return None
        # if self.map_grid is None:
        #     return None


        
        if self.map_grid is None:
            return None
        if start_cell is None or goal_cell is None:
            return None
        sx, sy = start_cell
        
        if not (0 <= sx < self.map_width and 0 <= sy < self.map_height):
            return None
        
        if not self.check_cell_passable(start_cell):
            return None
        if not self.check_cell_passable(goal_cell):
            return None
        
        if start_cell == goal_cell:
            return [start_cell]
        
        open_set = set()
        closed_set = set()
        came_from = {}
        
        g_score = {start_cell: 0}
        f_score = {start_cell: self.heuristic(start_cell, goal_cell)}
        
        open_set.add(start_cell)
        
        while open_set:
            current = min(open_set, key=lambda cell: f_score.get(cell, float('inf')))
            
            if current == goal_cell:
                return self.reconstruct_path(came_from, current)
            
            open_set.remove(current)
            closed_set.add(current)
            
            for neighbor in self.find_neighbors(current):
                if neighbor in closed_set or not self.check_cell_passable(neighbor):
                    continue
                
                tentative_g_score = g_score[current] + 1
                
                # if neighbor not in open_set:
                #     open_set.add(neighbor)
                # elif tentative_g_score >= g_score.get(neighbor, float('inf')):
                #     continue
                
                if tentative_g_score < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = g_score[neighbor] + self.heuristic(neighbor, goal_cell)
                    open_set.add(neighbor)
        return None
    
    def heuristic(self, cell, goal_cell):
        x1, y1 = cell
        x2, y2 = goal_cell
        h = abs(x1 - x2) + abs(y1 - y2)
        return h
    
    def reconstruct_path(self, came_from, current):
        total_path = [current]
        while current in came_from:
            current = came_from[current]
            total_path.append(current)
        total_path.reverse()
        return total_path
    
    def simplify_path(self, path):
        if path is None or len(path) <= 2:
            return path

        simplified = [path[0]]

        for i in range(1, len(path) - 1):
            prev_x, prev_y = path[i - 1]
            curr_x, curr_y = path[i]
            next_x, next_y = path[i + 1]

            direction_1 = (
                curr_x - prev_x,
                curr_y - prev_y
            )

            direction_2 = (
                next_x - curr_x,
                next_y - curr_y
            )

            if direction_1 != direction_2:
                simplified.append(path[i])

        simplified.append(path[-1])
        return simplified
    
    def get_robot_pose_in_map(self):
        try:
            transform = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
            
            robot_x = transform.transform.translation.x
            robot_y = transform.transform.translation.y
            
            qz = transform.transform.rotation.z
            qw = transform.transform.rotation.w
            robot_yaw = 2 * math.atan2(qz, qw)
            return (robot_x, robot_y, robot_yaw)
        
        except TransformException as e:
            self.get_logger().warn(f'Transform lookup failed: {e}', throttle_duration_sec=1)
            return None
    
    def move_to_map_target(self, target_x, target_y):
        robot_pose = self.get_robot_pose_in_map()
        if robot_pose is None:
            self.robot_move(0.0, 0.0)
            return False
        
        robot_x, robot_y, robot_yaw = robot_pose
        distance_error = math.sqrt((target_x - robot_x) ** 2 + (target_y - robot_y) ** 2)
        
        if distance_error < 0.05:
            self.robot_move(0.0, 0.0)
            return True
        
        target_yaw = math.atan2(target_y - robot_y, target_x - robot_x)
        yaw_error = target_yaw - robot_yaw
        yaw_error = math.atan2(math.sin(yaw_error), math.cos(yaw_error))
        
        kp_v = 0.5
        kp_w = 1.5
        v_max = 0.1
        w_max = 0.3
        
        linear_speed = kp_v * distance_error
        angular_speed = kp_w * yaw_error
        
        linear_speed = min(v_max, linear_speed)
        angular_speed = np.clip(angular_speed, -w_max, w_max)
        
        if abs(yaw_error) > math.radians(15):
            linear_speed = 0.0
            
        self.robot_move(linear_speed, angular_speed)
        return False
    
    def follow_path(self):
        if not self.current_path:
            self.robot_move(0.0, 0.0)
            return False
        
        if self.path_index >= len(self.current_path):
            self.robot_move(0.0, 0.0)
            return True
        
        target_x, target_y = self.current_path[self.path_index]
        reached = self.move_to_map_target(target_x, target_y)
        
        if reached:
            self.path_index += 1
        return self.path_index >= len(self.current_path)
    
    def reach_current_goal(self):
        self.robot_move(0.0, 0.0)
        self.get_logger().info(f'Finished current goal: {self.current_goal}')
        
        self.current_goal = None
        self.current_path = []
        self.full_path = []
        self.path_index = 0
        self.recovery_count = 0
        
    def check_front_obstacle(self):
        if self.front_dist is None:
            return False
        
        if self.front_dist <= 0.35:
            self.robot_move(0.0, 0.0)
            self.get_logger().warn('Obstacle detected in front, distance: {:.2f} m'.format(self.front_dist))
            return False
        return True
    
    def check_current_path(self):
        if not self.full_path:
            return False

        robot_pos = self.get_robot_position_in_map()
        if robot_pos is None:
            return False

        robot_x, robot_y = robot_pos

        closest_index = min(
            range(len(self.full_path)),
            key=lambda i: (
                (self.full_path[i][0] - robot_x) ** 2
                + (self.full_path[i][1] - robot_y) ** 2
            )
        )

        start_index = max(0, closest_index - 2)

        for i in range(start_index, len(self.full_path)):
            world_x, world_y = self.full_path[i]
            cell = self.world_2_map(world_x, world_y)

            if cell is None:
                return False

            if not self.check_cell_passable(cell):
                return False

        return True
    
    def check_segment_passable(self, start_x, start_y, end_x, end_y):
        if self.map_grid is None or self.map_resolution is None:
            return False

        distance = math.hypot(end_x - start_x, end_y - start_y)

        step_size = self.map_resolution / 2.0
        num_steps = max(1, math.ceil(distance / step_size))

        for i in range(num_steps + 1):
            t = i / num_steps

            x = start_x + t * (end_x - start_x)
            y = start_y + t * (end_y - start_y)

            cell = self.world_2_map(x, y)

            if cell is None:
                return False

            if not self.check_cell_passable(cell):
                return False

        return True
    
    def abort_recovery(self, reason):
        self.robot_move(0.0, 0.0)

        self.get_logger().warn(
            f'Recovery aborted: {reason}',
            throttle_duration_sec=2
        )

        self.recovery_mode = False
        self.recovery_start_yaw = None

        # Count failed attempts to prevent infinite recovery loops
        self.recovery_count += 1
    
    def perform_recovery_rotation(self):
        if self.yaw is None:
            self.abort_recovery('Odometry yaw unavailable')
            return False

        robot_pos = self.get_robot_position_in_map()
        if robot_pos is None:
            self.abort_recovery('Map transform unavailable')
            return False

        robot_cell = self.world_2_map(*robot_pos)

        if robot_cell is None or not self.check_cell_passable(robot_cell):
            self.abort_recovery('Insufficient clearance for rotation')
            return False

        # Record the initial orientation
        if self.recovery_start_yaw is None:
            self.recovery_start_yaw = self.yaw

        # Calculate the rotation angle
        angle_rotated = math.atan2(
            math.sin(self.yaw - self.recovery_start_yaw),
            math.cos(self.yaw - self.recovery_start_yaw)
        )

        target_angle = math.radians(90)

        if angle_rotated >= target_angle - math.radians(3):
            self.robot_move(0.0, 0.0)
            self.recovery_start_yaw = None
            self.recovery_mode = False
            self.recovery_count +=1
            return True

        # Rotate counterclockwise
        self.robot_move(0.0, 0.2)
        return False
    
    def should_start_recovery(self):
        if self.map_grid is None:
            return False

        if not self.has_frontiers:
            return False

        if self.current_goal is not None or self.current_path:
            return False

        if self.recovery_mode:
            return False

        if self.recovery_count >= self.max_recovery_count:
            return False

        return True
    
def main(args=None):
    rclpy.init(args=args)

    task1 = Task1()

    try:
        rclpy.spin(task1)
    except KeyboardInterrupt:
        pass
    finally:
        task1.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
