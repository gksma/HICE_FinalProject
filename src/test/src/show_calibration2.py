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

def callback_vlp(data):
    global pointcloud_msg
    pointcloud_msg = data

def callback_obstacle(msg):
    global obstacles

    obstacle_list = []

    cx = msg.centerX
    cy = msg.centerY
    cz = msg.centerZ

    for i in range(msg.objectCounts):
        center_x = cx[i]
        center_y = cy[i]
        center_z = cz[i]

        obstacle_list.append((center_x, center_y, center_z))

    obstacles = obstacle_list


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
    rospy.Subscriber('/velodyne_points', PointCloud2, callback_vlp)
    # rospy.Subscriber('/usb_cam2/image_raw', Image, callback_draw_frame)
    

    print('Start!')
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam2/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        result = model.predict(frame, verbose=False)[0]
        boxes = result.boxes.xyxy
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf * 100) for conf in result.boxes.conf]

        for i in range(len(boxes)):
            if classes[i] not in VEHICLE_INDEXES or confs[i]<50:
                continue

            box = [int(pt) for pt in boxes[i]]
            start = (box[0], box[1])
            end = (box[2], box[3])  

            cv2.rectangle(frame, start, end, (255,255,255), 2)

        objPoints = np.array([[x, y, z] for x, y, z in pc2.read_points(pointcloud_msg, field_names=("x", "y", "z"), skip_nans=True) if x > 0])
        img_points, _ = cv2.projectPoints(
            objPoints, rvec, tvec, cameraMatrix,
            np.array([0, 0, 0, 0], dtype=float))
        
        # 모든 PointCloud 표시
        for i in range(len(img_points)):
            try:
                x, y = int(img_points[i][0][0]), int(img_points[i][0][1])
                if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:  # 좌표가 이미지 범위 내에 있는지 확인
                    cv2.circle(frame, (x+35, y), 1, (255, 0, 255), 1)
            except Exception as e:
                rospy.logerr(f"Error drawing circle at img_points[{i}]: {img_points[i]}, Error: {e}")

        for box in boxes:
            box = [int(pt) for pt in box]

            width = box[2] - box[0]
            height = box[3] - box[1]

            start = (int(box[0]+width*0.2), int(box[1]+height*0.2))
            end =  (int(box[2]-width*0.2), int(box[3]-height*0.2))

            cv2.rectangle(frame, start, end, (0,255,0), 2)

            image_points_x = list()
            image_points_y = list()
            lidar_points_x = list()
            lidar_points_y = list()
            for i in range(len(img_points)):
                x, y = int(img_points[i][0][0]), int(img_points[i][0][1])
                if start[0] <= x <= end[0] and start[1] <= y <= end[1]:
                    image_points_x.append(x)
                    image_points_y.append(y)
                    lidar_points_x.append(objPoints[i][0])
                    lidar_points_y.append(objPoints[i][1])

            if len(lidar_points_x) != 0:
                image_x = int(sum(image_points_x) / len(image_points_x))
                image_y = int(sum(image_points_y) / len(image_points_y))
                x = sum(lidar_points_x) / len(lidar_points_x)
                y = sum(lidar_points_y) / len(lidar_points_y)
                cv2.circle(frame, (image_x, image_y), 3, (0,255,0), 3)
                cv2.putText(frame, '({}, {})'.format(x,y), (int(box[0]+20), int(box[1]-20)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

        




        cv2.imshow('frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            exit()

