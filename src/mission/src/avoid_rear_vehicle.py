#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from visualization_msgs.msg import Marker, MarkerArray
from object_detector.msg import ObjectInfo
from std_msgs.msg import String, Int32, Float32
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import Image, PointCloud2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, Point
from ublox_msgs.msg import NavPVT

from ultralytics import YOLO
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
from rrt_star import Node, RRTStar
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, WARP_SIZE

XM_PER_PIXEL = 3.1 / 420
YM_PER_PIXEL = 6.5 / 720
CAR_OFFSET = 1.9

VEHICLE_INDEXES = [0, 1, 2, 3, 4, 5]
FIRST_ROI = [7.2, 15]
SECOND_ROI = [3, 7]
LANE_WIDTH = 3.1
RDDF_FILE_PATH = '/home/siewoo/catkin_ws/src/control/stier/paths/2024-11-17_01-01.txt'
# ROI = {'x':(0, 5), 'y':(-1.4, 1.4), 'z':(-0.4, 5)}

# Callback Functions

def callback_deg(data):
    global steering_angle
    steering_angle = data.data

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



class Track:
    def __init__(self, id, current_point, last_time):
        self.id = id
        self.current_point = current_point
        self.last_time = last_time
        self.first_closed = False
        self.second_closed = False

    def check_is_old(self):
        return time.time() - self.last_time >= 5
    
    def update_values(self, point):
        self.current_point = point
        self.last_time = time.time()

        current_distance = util.calculate_distance((0,0), self.current_point)
        if not self.first_closed and not self.second_closed:
            if FIRST_ROI[0] <= current_distance <= FIRST_ROI[1]:
                self.first_closed = True

        if self.first_closed and not self.second_closed:
            if SECOND_ROI[0] <= current_distance <= SECOND_ROI[1]:
                self.second_closed = True

    def check_avoid(self):
        return self.first_closed and self.second_closed


def publish_path(waypoint, path_pub):
    x_points = [pt[0] for pt in waypoint]
    y_points = [pt[1] for pt in waypoint]

    path_msg = PathInfo()
    path_msg.cnt = len(x_points)
    path_msg.x = x_points
    path_msg.y = y_points

    path_pub.publish(path_msg)

def convert_point_bevcam2lidar(x_points, y_points):
    x_points = np.array(x_points)
    y_points = np.array(y_points)

    x_points = -(x_points - WARP_SIZE/2)
    x_points *= XM_PER_PIXEL
    y_points *= YM_PER_PIXEL
    x_points, y_points = y_points, x_points
    x_points += CAR_OFFSET

    lidar_coords = [pt for pt in zip(x_points, y_points)]
    # print(lidar_coords)

    return lidar_coords


def calculate_vision_points(boxes):
    x_list = list()
    y_list = list()

    for box in boxes:
        box = [int(pt) for pt in box]
        start = (box[0], box[1])
        end = (box[2], box[3])  

        pixel_coord = [[int((start[0]+end[0])/2), int(end[1]-CUT_ROAD_RATIO*IMAGE_HEIGHT)]]
        points = np.array(pixel_coord, dtype=np.float32)
        points = points.reshape(-1, 1, 2)
        transformed_points = cv2.perspectiveTransform(points, M).reshape(-1, 2)[0]
        transformed_points[1] = -(transformed_points[1] - WARP_SIZE)
        x_list.append(transformed_points[0])
        y_list.append(transformed_points[1])

    est_coord_list = convert_point_bevcam2lidar(x_list, y_list)

    return est_coord_list

def remove_old_data(track_list):
    for key in list(track_list.keys()):
        if track_list[key].check_is_old():
            del track_list[key]

    return track_list

def control_avoid_start():
    global obstacles, current_idx, cur_hd, cur_position_x, cur_position_y

    def calculate_goal_point():
        global current_idx, cur_hd, cur_position_x, cur_position_y

        for i in range(current_idx, len(rddf_coords)):
            x = rddf_coords[i][0]
            y = rddf_coords[i][1]

            delta_x = x - cur_position_x
            delta_y = y - cur_position_y

            new_x = delta_x*math.cos(cur_hd) - delta_y*math.sin(cur_hd)
            new_y = delta_x*math.sin(cur_hd) + delta_y*math.cos(cur_hd)
            new_coord = (new_y, -new_x)

            if i == current_idx:
                current_idx_coord = new_coord
            
            if util.calculate_distance((0,0), new_coord) > 5:
                goal_coord_temp = new_coord
                break

        print(goal_coord_temp,current_idx_coord)
        slope = (goal_coord_temp[1] - current_idx_coord[1]) / (goal_coord_temp[0] - current_idx_coord[0])
        slope = util.calculate_perpendicular_slope(slope)
        offset_x, offset_y = util.compute_coordinate_offset(slope, 1.8)
        if slope < 0:
            offset_x *= -1
            offset_y *= -1

        goal_coord = (goal_coord_temp[0]+offset_x, goal_coord_temp[1]+offset_y)
        return Node(goal_coord[0], goal_coord[1])


    current_obstacle_list = copy.deepcopy(obstacles)
    obstacle_nodes = [Node(x, y) for x, y in current_obstacle_list]

    goal_node = calculate_goal_point()
    start_node = Node(0.0, 0.0)

    rrt_star = RRTStar(start_node, goal_node)
    rrt_star.update_obstacles(obstacle_nodes)

    # Calculate Path
    path = rrt_star.final_path()

    if path is not None:
        # Path Visualization
        ob = util.visualization_marker_array(path, (0, 255, 0), 0.2, 0.2, 0.2, 'cube', 0.5)
        waypoint_vis_pub.publish(ob)

        publish_path(path, path_pub)  # Publish Path
    else:
        print('RRT* 알고리즘으로 유효한 경로를 찾지 못했습니다.')

    # 
    x = rddf_coords[current_idx][0]
    y = rddf_coords[current_idx][1]

    delta_x = x - cur_position_x
    delta_y = y - cur_position_y

    new_x = delta_x*math.cos(cur_hd) - delta_y*math.sin(cur_hd)
    new_y = delta_x*math.sin(cur_hd) + delta_y*math.cos(cur_hd)
    current_idx_coord = (new_y, -new_x)

    distance_from_current_idx_coord = util.calculate_distance((0,0), current_idx_coord)
    if distance_from_current_idx_coord < 0.5:
        speed_value = 5
        ld_value = 7
    elif distance_from_current_idx_coord < 1.4:
        speed_value = 4
        ld_value = 2
    else:
        speed_value = 0
        ld_value = 3

    ob = util.visualization_marker_array(current_obstacle_list, (255, 0, 0), 0.3, 0.3, 0.3, 'cube', 0.5)
    obstacle_vis_pub.publish(ob)

    return speed_value, ld_value

def control_avoid_finish():
    global obstacles, current_idx, cur_hd, cur_position_x, cur_position_y

    def calculate_goal_point():
        global current_idx, cur_hd, cur_position_x, cur_position_y, gps_speed

        if gps_speed < 1.0:
            return Node(5, -2)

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


    current_obstacle_list = copy.deepcopy(obstacles)
    obstacle_nodes = [Node(x, y) for x, y in current_obstacle_list]

    goal_node = calculate_goal_point()
    start_node = Node(0.0, 0.0)

    rrt_star = RRTStar(start_node, goal_node)
    rrt_star.update_obstacles(obstacle_nodes)

    # Calculate Path
    path = rrt_star.final_path()

    if path is not None:
        # Path Visualization
        ob = util.visualization_marker_array(path, (0, 255, 0), 0.2, 0.2, 0.2, 'cube', 0.5)
        waypoint_vis_pub.publish(ob)

        publish_path(path, path_pub)  # Publish Path
    else:
        print('RRT* 알고리즘으로 유효한 경로를 찾지 못했습니다.')

    ob = util.visualization_marker_array(current_obstacle_list, (255, 0, 0), 0.3, 0.3, 0.3, 'cube', 0.5)
    obstacle_vis_pub.publish(ob)


def rddf_file_to_utm():
    rddf = open(RDDF_FILE_PATH, 'r')
    utm_coords = [tuple(map(float, line.strip().split('\t'))) for line in rddf.readlines()]
    
    return utm_coords


if __name__ == '__main__':
    rospy.init_node('AvoidRearVehicle', anonymous=True)

    src = np.float32([[547, 138], [45, 425], [780, 138], [1250, 425]])
    dst = np.float32([[150, 0], [150, 720], [570, 0], [570, 720]])
    M = cv2.getPerspectiveTransform(src, dst)

    # Variables
    bridge = CvBridge()
    track_list = dict()
    previous_avoid = False
    avoid_finish_time = None
    current_idx = None
    cur_position_x = None
    cur_position_y = None
    cur_hd = None
    steering_angle = 0
    gps_speed = 0

    rddf_coords = rddf_file_to_utm()

    model = YOLO('/home/siewoo/catkin_ws/ModelFiles/CarHumanYOLOv9c_1280.pt')
    model.predict(np.zeros((720, 1280, 3)), verbose=False)

    # ROS Publisher
    waypoint_vis_pub = rospy.Publisher("/waypoint_vis_pub", MarkerArray, queue_size=1)
    obstacle_vis_pub = rospy.Publisher("/obstacle_vis_pub", MarkerArray, queue_size=1)
    avoid_rear_vehicle_pub = rospy.Publisher('/avoid_rear_vehicle', Int32, queue_size=1)
    path_pub = rospy.Publisher("/local_path", PathInfo, queue_size=1)
    vel_pub = rospy.Publisher("/missionKPH", Float32, queue_size=1)
    deg_pub = rospy.Publisher("/missionDeg", Float32, queue_size=1)
    ld_pub = rospy.Publisher('/lidar_pp_ld', Int32, queue_size=1)

    # ROS Subscriber
    rospy.Subscriber('/object_info', ObjectInfo, callback_ob)
    rospy.Subscriber('/lidarDeg', Float32, callback_deg)
    rospy.Subscriber('/current_idx', Int32, callback_idx)
    rospy.Subscriber('/gps_speed', Float32, callback_gps_speed)
    rospy.Subscriber('/utm', PoseStamped, callback_gps)
    rospy.Subscriber('/ublox_position_receiver/navpvt', NavPVT, callback_hd)
    

    print('Start!')
    while not rospy.is_shutdown():
        is_avoid = False

        image_msg = rospy.wait_for_message('/usb_cam3/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        result = model.track(frame, persist=True)[0]
        boxes = result.boxes.xyxy
        try:
            ids = [int(id) for id in result.boxes.id]
        except TypeError:
            ids = list()
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf * 100) for conf in result.boxes.conf]
        vision_points = calculate_vision_points(boxes)

        if len(boxes) != len(ids):
            continue

        for i in range(len(boxes)):
            if classes[i] not in VEHICLE_INDEXES:
                continue

            if ids[i] not in list(track_list.keys()):
                track_list[ids[i]] = Track(ids[i], vision_points[i], time.time())
                continue

            track_list[ids[i]].update_values(vision_points[i])

        if any([track_data.check_avoid() for track_data in list(track_list.values())]):
            is_avoid = True

        avoid_pub_value = 0

        if is_avoid:  # Avoid Start
            print('후방 차량 인식!')
            avoid_pub_value = 1
            avoid_finish_time = None
            speed_value, ld_value = control_avoid_start()

            vel_pub.publish(speed_value*4)
            deg_pub.publish(steering_angle)
            ld_pub.publish(ld_value)

        elif not is_avoid and previous_avoid or avoid_finish_time is not None:  # Avoid Finiish
            print('Avoid Finish!')
            avoid_pub_value = 1

            if avoid_finish_time is None:
                avoid_finish_time = time.time()

            control_avoid_finish()
            vel_pub.publish(5*4)
            deg_pub.publish(steering_angle)
            ld_pub.publish(7)

            if time.time() - avoid_finish_time > 2:
                avoid_finish_time = None
    

        avoid_rear_vehicle_pub.publish(avoid_pub_value)
        remove_old_data(track_list)
        previous_avoid = is_avoid
        # print(track_list)

