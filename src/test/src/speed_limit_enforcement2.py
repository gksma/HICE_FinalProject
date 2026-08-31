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

def callback_gps_speed(data):
    global gps_speed
    gps_speed = data.data

def callback_draw_frame(data):
    global draw_frame
    image_msg = data
    draw_frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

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



class Track:
    def __init__(self, id, current_point, last_time):
        self.id = id
        self.current_point = current_point
        self.previous_point = None
        self.last_time = last_time
        self.relative_speed = None

    def check_is_old(self):
        return time.time() - self.last_time >= 5
    
    def update_values(self, point):
        self.previous_point = self.current_point
        self.current_point = point

        if util.calculate_distance((0,0), self.previous_point) > util.calculate_distance((0,0), self.current_point):
            is_closer = True
        else:
            is_closer = False

        current_time = time.time()
        time_diff = current_time - self.last_time
        distance_diff = util.calculate_distance(self.previous_point, self.current_point)

        self.relative_speed = distance_diff / time_diff
        if is_closer:
            self.relative_speed *= -1
        self.relative_speed *= 3.6
        
        self.last_time = current_time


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

    est_coord_list = util.convert_point_bevcam2lidar(x_list, y_list)

    return est_coord_list

def remove_old_data(track_list):
    for key in list(track_list.keys()):
        if track_list[key].check_is_old():
            del track_list[key]

    return track_list


if __name__ == '__main__':
    rospy.init_node('SpeedLimitEnforcement', anonymous=True)

    src, dst, M = util.get_camera_bev_parameters()

    # Camera and LIDAR parameters
    rvec = np.array([[-0.05578533, -0.99827818, -0.01812908],
    [ 0.14790644,  0.00969451, -0.98895384],
    [ 0.9874268,  -0.05785053,  0.14711096]]
    )

    tvec = np.array([[ 0.01902152],
    [ 0.04891112],
    [-0.01215745]])

    cameraMatrix = np.array([[759.63868072,   0.,         633.25037   ],
    [  0.,         763.35336903, 367.11064456],
    [  0.,           0.,           1.        ]]
    )


    # Variables
    bridge = CvBridge()
    track_list = dict()
    gps_speed = 0
    pointcloud_msg = None
    draw_frame = np.zeros((720, 1280, 3))


    model = YOLO('/home/siewoo/catkin_ws/ModelFiles/CarHumanYOLOv9c_1280.pt')
    model.predict(np.zeros((720, 1280, 3)), verbose=False)

    # ROS Publisher


    # ROS Subscriber
    rospy.Subscriber('/object_info', ObjectInfo, callback_obstacle)
    # rospy.Subscriber('/usb_cam2/image_raw', Image, callback_draw_frame)
    

    print('Start!')
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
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
            if classes[i] not in VEHICLE_INDEXES or confs[i]<50:
                continue

            if ids[i] not in list(track_list.keys()):
                track_list[ids[i]] = Track(ids[i], vision_points[i], time.time())
                continue

            track_list[ids[i]].update_values(vision_points[i])

        image_msg = rospy.wait_for_message('/usb_cam2/image_raw', Image)
        frame2 = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        result = model.track(frame2, persist=True)[0]
        boxes = result.boxes.xyxy
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf * 100) for conf in result.boxes.conf]
        for i, box in enumerate(boxes):
            if classes[i] not in VEHICLE_INDEXES or confs[i]<50:
                continue
    
            box = [int(pt) for pt in box]
            start = (box[0], box[1])
            end = (box[2], box[3])

            frame2 = cv2.rectangle(frame2, start, end, (255,255,255), 3)



            

        for idx in track_list:
            print(idx, track_list[idx].relative_speed)


        # objPoints = np.array([[x, y, z] for x, y, z in pc2.read_points(pointcloud_msg, field_names=("x", "y", "z"), skip_nans=True) if x > 0])
        # img_points, _ = cv2.projectPoints(
        #     objPoints, rvec, tvec, cameraMatrix,
        #     np.array([0, 0, 0, 0], dtype=float))
        

        # for i in range(len(img_points)):
        #     try:
        #         x, y = int(img_points[i][0][0]), int(img_points[i][0][1])
        #         if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:  # 좌표가 이미지 범위 내에 있는지 확인
        #             cv2.circle(frame, (x+35, y), 1, (255, 0, 255), 1)
        #     except Exception as e:
        #         rospy.logerr(f"Error drawing circle at img_points[{i}]: {img_points[i]}, Error: {e}")

        remove_old_data(track_list)

        cv2.imshow('draw_frame', frame2)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            exit()

