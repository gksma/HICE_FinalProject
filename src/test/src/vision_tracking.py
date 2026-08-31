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
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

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
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, WARP_SIZE

RDDF_FILE_PATH = '/home/siewoo/catkin_ws/src/control/stier/paths/2024-11-17_01-01.txt'
GOAL_DISTANCE = 4
BASE_SPEED = 5
ROI = {'x':(0, 5), 'y':(-1, 1), 'z':(-0.4, 5)}

# Callback Functions


if __name__ == '__main__':
    rospy.init_node('vision_tracking', anonymous=True)

    obstacles = list()
    section = None
    current_idx = None
    cur_position_x = None
    cur_position_y = None
    cur_hd = None
    pointcloud_msg = None
    steering_angle = 0
    gps_speed = 0
    model = YOLO('/home/siewoo/catkin_ws/ModelFiles/CarHumanYOLOv9c_1280.pt')

    # ROS Publisher

    # ROS Subscriber

    print('Start!')
    bridge = CvBridge()
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image, 5)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        result = model.track(frame, persist=True)[0]
        boxes = result.boxes.xyxy
        ids = result.boxes.id
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf * 100) for conf in result.boxes.conf]

        print(result)