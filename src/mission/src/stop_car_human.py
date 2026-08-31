#!/usr/bin/env python3
# -- coding: utf-8 --

# Lane Section 1, Tunnel Section 9

import rospy
from std_msgs.msg import Float32, String, Int32, Bool
from visualization_msgs.msg import MarkerArray
from object_detector.msg import ObjectInfo
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from ultralytics import YOLO
from pathlib import Path
import numpy as np
import argparse
import json
import time
import copy
import math
import cv2

import warnings
warnings.simplefilter('ignore', np.RankWarning)

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, CAR_OFFSET, WARP_SIZE

STOP_DISTANCE = 4
CAR_IDX = [0, 1]
HUMAN_IDX = 6

# Callback Functions

def callback_section(msg):
    global section, road_width
    section = msg.data

def callback_obstacle(msg):
    global obstacles

    obstacle_list = []

    cx = msg.centerX
    cy = msg.centerY

    for i in range(msg.objectCounts):
        center_x = cx[i]
        center_y = cy[i]

        obstacle_list.append((center_x, center_y))

    obstacles = obstacle_list


def wait_for_data():
    global section

    while not rospy.is_shutdown():
        if not None in [section]:
            return

        print('wait for subscribe data...')
        time.sleep(0.1)

def detect_car():
    pass

def detect_human(boxes, human_idxes, current_obstacle_list):
    is_stop = False

    x_list = list()
    y_list = list()
    for i in human_idxes:
        box = [int(pt) for pt in boxes[i]]
        start = (box[0], box[1])
        end = (box[2], box[3])

        pixel_coord = [[int((start[0]+end[0])/2), int(end[1]-CUT_ROAD_RATIO*IMAGE_HEIGHT)]]
        points = np.array(pixel_coord, dtype=np.float32)
        points = points.reshape(-1, 1, 2)
        transformed_points = cv2.perspectiveTransform(points, M).reshape(-1, 2)[0]
        transformed_points[1] = -(transformed_points[1] - WARP_SIZE)
        x_list.append(transformed_points[0])
        y_list.append(transformed_points[1])

    human_points = list()

    est_coord_list = util.convert_point_bevcam2lidar(x_list, y_list)
    for est_coord in est_coord_list:
        est_coord = np.array(est_coord)
        distance_list = np.linalg.norm(current_obstacle_list - est_coord, axis=1)
        distance_min_idx = np.argmin(distance_list)
        if distance_list[distance_min_idx] <= 1:
            human_points.append(current_obstacle_list[distance_min_idx])

    if len(human_points) > 0:
        distance_list = [util.calculate_distance((0,0), pt) for pt in human_points]
        if min(distance_list) <= STOP_DISTANCE:
            is_stop = True

    return human_points, is_stop



if __name__ == '__main__':
    rospy.init_node('StopCarHuman', anonymous=True)

    # Variables
    src, dst, M = util.get_camera_bev_parameters()
    section = None
    is_stop_car = False
    is_stop_human = False
    obstacles = list()
    bridge = CvBridge()

    model = YOLO('{}/catkin_ws/ModelFiles/CarHumanYOLOv9c_1280.pt'.format(Path.home()))
    model.predict(np.zeros((720, 1280, 3)), verbose=False)

    # ROS Publisher
    stop_pub = rospy.Publisher('/obstacle_stop', Int32, queue_size=1)
    human_vis_pub = rospy.Publisher('/human_vis_pub', MarkerArray, queue_size=1)
    
    # ROS Subscriber
    rospy.Subscriber('/object_info', ObjectInfo, callback_obstacle)
    rospy.Subscriber("/section", Int32, callback_section)

    print('Started!!')
    while not rospy.is_shutdown():

        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        current_obstacle_list = copy.deepcopy(obstacles)
        if len(current_obstacle_list) == 0:
            time.sleep(0.1)
            print('No Obstacle')
            continue

        result = model.predict(frame, verbose=False)[0]
        boxes = result.boxes.xyxy
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf*100) for conf in result.boxes.conf]

        car_idxes = list()
        human_idxes = list()
        for i, class_ in enumerate(classes):
            if class_ in CAR_IDX and confs[i]>=50:
                car_idxes.append(i)
            if class_ == HUMAN_IDX and confs[i]>=50:
                human_idxes.append(i)

        # Car


        # Human
        if len(human_idxes) > 0:
            human_points, is_stop_human = detect_human(boxes, human_idxes, current_obstacle_list)
        else:
            human_points = list()
            is_stop_human = False

        if is_stop_car or is_stop_human:
            is_stop = True
        else:
            is_stop = False

        stop_pub.publish(is_stop)
        if is_stop:
            print('Stop!!')

        ### Visuallization

        # Car Visualization

        # Human Visualization
        ob = util.visualization_marker_array(human_points, (230, 192, 134), 0.5, 0.5, 0.5)
        human_vis_pub.publish(ob)
