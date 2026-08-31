#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from visualization_msgs.msg import Marker, MarkerArray
from object_detector.msg import ObjectInfo
from std_msgs.msg import String, Int32, Float32
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseStamped, Point
from ublox_msgs.msg import NavPVT

from scipy.interpolate import CubicSpline
from pathlib import Path
import numpy as np
import argparse
import time
import json
import copy
import cv2
import math

from mission.msg import PathInfo

import warnings
warnings.simplefilter('ignore', np.RankWarning)

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, WARP_SIZE

RDDF_FILE_PATH = '/home/siewoo/catkin_ws/src/control/stier/paths/2024-11-20_17-59.txt'
GOAL_DISTANCE = 4
BASE_SPEED = 2
ROI = {'x':(0, 5), 'y':(-1, 1), 'z':(-0.4, 5)}

# Callback Functions

def callback_deg(data):
    global steering_angle
    steering_angle = data.data

def callback_section(msg):
    global section
    section = msg.data

def callback_idx(msg):
    global current_idx
    current_idx = msg.data

def callback_gps(msg):
    global cur_position_x, cur_position_y
    cur_position_x = msg.pose.position.x
    cur_position_y = msg.pose.position.y

def callback_hd(msg):
    global cur_hd
    cur_hd = msg.heading*math.pi/180.0*1e-5 #radian 

def callback_pointcloud(data):
    global pointcloud_msg
    pointcloud_msg = data

def callback_gps_speed(data):
    global gps_speed
    gps_speed = data.data

def callback_ob(msg):
    global obstacles

    obstacle_list = []

    cx = msg.centerX
    cy = msg.centerY
    lenx = msg.lengthX
    leny = msg.lengthY

    for i in range(msg.objectCounts):
        delta_x = int(lenx[i] // 0.75 + 5)
        delta_y = int(leny[i] // 0.75 + 5)
        x_gap = np.linspace(cx[i] - lenx[i] / 2, cx[i] + lenx[i] / 2, num=delta_x)
        y_gap = np.linspace(cy[i] - leny[i] / 2, cy[i] + leny[i] / 2, num=delta_y)
        for j in range(delta_y):
            ob_minx = (cx[i] - lenx[i] / 2, y_gap[j])
            ob_maxx = (cx[i] + lenx[i] / 2, y_gap[j])
            obstacle_list.append(ob_minx)
            obstacle_list.append(ob_maxx)
        for j in range(delta_x):
            ob_miny = (x_gap[j], cy[i] - leny[i] / 2)
            ob_maxy = (x_gap[j], cy[i] + leny[i] / 2)
            obstacle_list.append(ob_miny)
            obstacle_list.append(ob_maxy)
        
        # 장애물을 앞뒤로 연장
        pt1 = (cx[i] - lenx[i] / 2 - 1.2, cy[i])
        obstacle_list.append(pt1)
        pt2 = (cx[i] - lenx[i] / 2 - 1.2, cy[i] + leny[i] / 4)
        obstacle_list.append(pt2)
        pt3 = (cx[i] - lenx[i] / 2 - 1.2, cy[i] - leny[i] / 4)
        obstacle_list.append(pt3)
        pt4 = (cx[i] - lenx[i] / 2 - 0.6, cy[i] - leny[i] / 2)
        obstacle_list.append(pt4)
        pt5 = (cx[i] - lenx[i] / 2 - 0.6, cy[i] + leny[i] / 2)
        obstacle_list.append(pt5)

    obstacles = obstacle_list  # 글로벌 변수 업데이트

class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.lenx = 0
        self.leny = 0
        self.parent = None
        self.cost = 0.0

class RRTStar:
    def __init__(self, start, goal, dist_to_connect=0.5, num_of_cand_node=7, path_len=20, arrive_dis=0.3, angle=28):
        self.start = start  # Node 객체
        self.goal = goal  # Node 객체
        self.dist_to_connect = dist_to_connect
        self.num_of_cand_node = num_of_cand_node
        self.path_len = path_len
        self.arrive = arrive_dis
        self.angle = math.radians(angle)
        self.start.parent = Node(-dist_to_connect, 0)
        self.parent_cand = [self.start]
        self.path = np.zeros((self.path_len, 1), dtype=object)
        self.obstacle_list = []
        self.lane_list = []
        self.combined_ob = []
        self.offset = 1
        self.lane_offset = 0.1
        self.min_dis_ob = 0.75
        self.parent = self.start

    def update_obstacles(self, obstacle_list):
        self.obstacle_list = obstacle_list
        self.update_combined_ob()

    def update_combined_ob(self):
        self.combined_ob = self.obstacle_list + self.lane_list

    def generate_random_node(self, node):
        obs = self.combined_ob
        cand_nodes = []
        t = math.atan2((node.y - node.parent.y), (node.x - node.parent.x))
        theta = t
        for i in range(self.num_of_cand_node):
            i_theta = self.angle * (i - ((self.num_of_cand_node - 1) / 2)) / ((self.num_of_cand_node - 1) / 2) + theta
            s = self.dist_to_connect

            cand_node = Node(node.x + s * math.cos(i_theta), node.y + s * math.sin(i_theta))
            cand_node.parent = node
            if any(np.hypot(cand_node.x - ob.x, cand_node.y - ob.y) < self.min_dis_ob for ob in obs):
                continue
            cand_nodes.append(cand_node)

        dis = [math.hypot(node.x - self.goal.x, node.y - self.goal.y) for node in cand_nodes]
        pairs = sorted(zip(cand_nodes, dis), key=lambda x: x[1])

        return pairs

    def find_path(self):
        for i in range(self.path_len):
            node = None

            if not self.parent_cand:
                # 부모 후보가 없으면 종료
                break

            for parent_node in self.parent_cand:
                pairs = self.generate_random_node(parent_node)
                nodes = [pair[0] for pair in pairs]

                if len(nodes) == 0:
                    continue
                else:
                    node = nodes[0]
                    break

            if node is None:
                # 노드를 찾을 수 없으면 종료
                break

            self.parent_cand = nodes

            dist_to_goal = math.hypot(self.goal.x - node.x, self.goal.y - node.y)

            if dist_to_goal < self.arrive + 1e-6:
                self.path[i][0] = node
                self.parent = node
                break
            else:
                if i == self.path_len - 1:
                    self.path[i][0] = node
                    self.parent = node
                    break
                else:
                    self.path[i][0] = node
                    self.parent = node

        path = []
        current_node = self.parent

        while current_node is not None:
            path.append((current_node.x, current_node.y))
            current_node = current_node.parent

        path.reverse()

        self.parent = self.start
        self.parent_cand = [self.start]

        return path

    def final_path(self):
        path = self.find_path()
        if not path or len(path) < 2:
            return None

        x = np.array([a[0] for a in path])
        y = np.array([a[1] for a in path])

        x_int = np.linspace(x[0], x[-1], num=20)
        try:
            cubic = CubicSpline(x, y)
            y_cubic = cubic(x_int)
        except ValueError:
            y_cubic = np.zeros(len(x_int))

        smoothed_path = list(zip(x_int, y_cubic))
        return smoothed_path



def calculate_goal_point():  # 추가 필요
    global current_idx, cur_hd, cur_position_x, cur_position_y, gps_speed

    if gps_speed < 1.0:
        return Node(5, 0)

    for i in range(current_idx, len(rddf_coords)):
        x = rddf_coords[i][0]
        y = rddf_coords[i][1]

        delta_x = x - cur_position_x
        delta_y = y - cur_position_y

        new_x = delta_x*math.cos(cur_hd) - delta_y*math.sin(cur_hd)
        new_y = delta_x*math.sin(cur_hd) + delta_y*math.cos(cur_hd)
        new_coord = (new_y, -new_x)
        
        if util.calculate_distance((0,0), new_coord) > 5:
            return Node(new_coord[0], new_coord[1])



def publish_path(waypoint, path_pub):
    x_points = [pt[0] for pt in waypoint]
    y_points = [pt[1] for pt in waypoint]

    path_msg = PathInfo()
    path_msg.cnt = len(x_points)
    path_msg.x = x_points
    path_msg.y = y_points

    path_pub.publish(path_msg)

def clear_markers(pub, namespace=''):
    # 이전 마커 삭제 함수
    marker_array = MarkerArray()
    marker = Marker()
    marker.header.frame_id = "velodyne"
    marker.header.stamp = rospy.Time.now()
    marker.ns = namespace
    marker.action = Marker.DELETEALL
    marker_array.markers.append(marker)
    pub.publish(marker_array)

def rddf_file_to_utm():
    rddf = open(RDDF_FILE_PATH, 'r')
    utm_coords = [tuple(map(float, line.strip().split('\t'))) for line in rddf.readlines()]
    
    return utm_coords

def wait_for_data():
    global section, current_idx, cur_position_x, cur_position_y, cur_hd, pointcloud_msg

    while not rospy.is_shutdown():
        if not None in [section, current_idx, cur_position_x, cur_position_y, cur_hd, pointcloud_msg]:
            return

        print('wait for subscribe data...')
        time.sleep(0.1)

def decide_speed():
    global pointcloud_msg

    objPoints = np.array([[x, y] for x, y, z in pc2.read_points(pointcloud_msg, field_names=("x", "y", "z"), skip_nans=True) 
        if ROI['x'][0]< x <ROI['x'][1] and ROI['y'][0] < y < ROI['y'][1] and ROI['z'][0] < z < ROI['z'][1]])

    # print(len(objPoints))

    if len(objPoints) > 10:
        speed = 3
        ld = 5
    else:
        speed = 3
        ld = 5

    return speed, ld



if __name__ == '__main__':
    rospy.init_node('gps_rrt', anonymous=True)

    rddf_coords = rddf_file_to_utm()

    obstacles = list()
    section = None
    current_idx = None
    cur_position_x = None
    cur_position_y = None
    cur_hd = None
    pointcloud_msg = None
    steering_angle = 0
    gps_speed = 0

    # ROS Publisher
    waypoint_vis_pub = rospy.Publisher("/waypoint_vis_pub", MarkerArray, queue_size=1)
    obstacle_vis_pub = rospy.Publisher("/obstacle_vis_pub", MarkerArray, queue_size=1)
    lane_vis_pub = rospy.Publisher("/lane_vis_pub", MarkerArray, queue_size=1)
    path_pub = rospy.Publisher("/local_path", PathInfo, queue_size=1)
    vel_pub = rospy.Publisher("/missionKPH", Float32, queue_size=1)
    deg_pub = rospy.Publisher("/missionDeg", Float32, queue_size=1)
    ld_pub = rospy.Publisher('/lidar_pp_ld', Int32, queue_size=1)

    # ROS Subscriber
    rospy.Subscriber('/object_info', ObjectInfo, callback_ob)
    rospy.Subscriber("/section", Int32, callback_section)
    rospy.Subscriber('/lidarDeg', Float32, callback_deg)
    rospy.Subscriber('/current_idx', Int32, callback_idx)
    rospy.Subscriber('/utm', PoseStamped, callback_gps)
    rospy.Subscriber('/gps_speed', Float32, callback_gps_speed)
    rospy.Subscriber('/ublox_position_receiver/navpvt', NavPVT, callback_hd)
    rospy.Subscriber('/velodyne_points', PointCloud2, callback_pointcloud)

    wait_for_data()
    print('Start!')
    while not rospy.is_shutdown():
        if section != 2:
            print('Not GPS RRT Section')
            time.sleep(0.1)
            continue

        current_obstacle_list = copy.deepcopy(obstacles)
        obstacle_nodes = [Node(x, y) for x, y in current_obstacle_list]
        
        # Calculate Goal Point
        goal_node = calculate_goal_point()
        start_node = Node(0.0, 0.0)

        if goal_node is None:
            print('No Path!')
            break

        rrt_star = RRTStar(start_node, goal_node)
        rrt_star.update_obstacles(obstacle_nodes)

        # Calculate Path
        path = rrt_star.final_path()

        if path is not None:
            # Path Visualization
            clear_markers(waypoint_vis_pub, namespace='waypoint')
            ob = util.visualization_marker_array(path, (0, 255, 0), 0.2, 0.2, 0.2, 'cube', 0.5)
            waypoint_vis_pub.publish(ob)

            publish_path(path, path_pub)  # Publish Path
        else:
            print('RRT* 알고리즘으로 유효한 경로를 찾지 못했습니다.')

        ### Visualization

        # Obstacle Visualization
        clear_markers(obstacle_vis_pub, namespace='obstacle')
        ob = util.visualization_marker_array(current_obstacle_list, (255, 0, 0), 0.3, 0.3, 0.3, 'cube', 0.5)
        obstacle_vis_pub.publish(ob)

        # Publish
        speed, ld_value = decide_speed()
        vel_pub.publish(speed*4)
        deg_pub.publish(steering_angle)
        ld_pub.publish(7)

        time.sleep(0.1)
