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

from paddleocr import PaddleOCR
from ultralytics import YOLO
from pathlib import Path
import numpy as np
import argparse
import time
import json
import copy
import cv2
import math
from datetime import datetime, timedelta
from twilio.rest import Client
import mysql.connector
import re

import logging
logging.disable(logging.DEBUG)
logging.disable(logging.WARNING)


import warnings
warnings.simplefilter('ignore', np.RankWarning)

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, WARP_SIZE

VEHICLE_INDEXES = [0, 1, 2, 3, 4, 5]
STOP_CRITERIA_DISTANCE = 5  # 차량이 정지해있다고 판단하는 기준 거리 값
SEND_MESSGAE_TIME = 10

# Callback Functions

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

def callback_ocr(data):
    global ocr_data
    ocr_data = data.data


class Vehicle:
    def __init__(self, license_plate, current_point, current_time):
        self.license_plate = license_plate
        self.point = current_point
        self.first_time = current_time
        self.last_time = current_time
        self.first_send_time = None
        self.second_send_time = None
        self.phone_number = self.get_phone_number()
    
    def process(self, point):
        current_time = time.time()
        self.last_time = current_time
        
        distance = util.calculate_distance(self.point, point)
        
        if self.first_send_time is None:
            if current_time - self.first_time >= convert_min2sec(SEND_MESSGAE_TIME) and distance <= STOP_CRITERIA_DISTANCE:
                self.first_send_time = current_time
                self.send_message(1)

        if self.first_send_time is not None and self.second_send_time is None:
            if current_time - self.first_send_time >= convert_min2sec(SEND_MESSGAE_TIME) and distance <= STOP_CRITERIA_DISTANCE:
                self.second_send_time = current_time
                self.send_message(2)
        

    def check_is_old(self):
        return time.time() - self.last_time >= convert_min2sec(30)

    def send_message(self, message_type):
        current_time = datetime.now()

        if message_type == 1:
            crackdown_time = current_time + timedelta(minutes=SEND_MESSGAE_TIME)
            crackdown_time_str = crackdown_time.strftime('%H시 %M분')
            send_text = '{} 차량, 어린이 보호 구역 불법 주정차로 10분 뒤인 {}에 과태료 부과 예정이니 이동 주차 바랍니다'.format(self.license_plate, crackdown_time_str)

        elif message_type == 2:
            crackdown_time_str = current_time.strftime('%H시 %M분')
            send_text = '{} 차량, 10분 이상 어린이 보호 구역 불법 주정차로 {}에 과태료 부과 되었습니다.'.format(self.license_plate, crackdown_time_str)

        client.messages.create(
            from_='+12248145240',
            to=self.phone_number,
            body=send_text
            )  # Send Message
        
    def get_phone_number(self):
        cursor = parking_db.cursor()
        cursor.execute("SELECT * FROM parking")

        phone_number = None
        for data in cursor:
            if data[0] == self.license_plate:
                phone_number = '+82' + data[1].replace('-', '')[1:]
                break

        return phone_number

    
def convert_image2utm(box, obj_points, img_points):
    global cur_position_x, cur_position_y, cur_hd, pointcloud_msg

    def lidar_to_utm(lidar_x, lidar_y):
        global cur_position_x, cur_position_y, cur_hd

        lidar_coord_x = -lidar_y
        lidar_coord_y = lidar_x

        rotated_x = lidar_coord_x * math.cos(-cur_hd) - lidar_coord_y * math.sin(-cur_hd)
        rotated_y = lidar_coord_x * math.sin(-cur_hd) + lidar_coord_y * math.cos(-cur_hd)

        utm_x = rotated_x + cur_position_x
        utm_y = rotated_y + cur_position_y

        return utm_x, utm_y
    
    width = box[2] - box[0]
    height = box[3] - box[1]

    start = (int(box[0]+width*0.2), int(box[1]+height*0.2))
    end =  (int(box[2]-width*0.2), int(box[3]-height*0.2))

    lidar_points_x = list()
    lidar_points_y = list()
    for i in range(len(img_points)):
        x, y = int(img_points[i][0][0]), int(img_points[i][0][1])
        if start[0] <= x <= end[0] and start[1] <= y <= end[1]:
            lidar_points_x.append(obj_points[i][0])
            lidar_points_y.append(obj_points[i][1])

    if len(lidar_points_x) != 0:
        x = sum(lidar_points_x) / len(lidar_points_x)
        y = sum(lidar_points_y) / len(lidar_points_y)

        return lidar_to_utm(x, y)
    else:
        return None
    
def convert_min2sec(value):
    return value * 60


def remove_old_data(vehicle_tracker):
    for key in list(vehicle_tracker.keys()):
        if vehicle_tracker[key].check_is_old():
            del vehicle_tracker[key]

    return vehicle_tracker

def wait_for_data():
    global cur_position_x, cur_position_y, cur_hd, pointcloud_msg

    while not rospy.is_shutdown():
        if not None in [cur_position_x, cur_position_y, cur_hd, pointcloud_msg]:
            return

        print('wait for subscribe data...')
        time.sleep(0.1)



if __name__ == '__main__':
    rospy.init_node('ParkingCrackdown', anonymous=True)
    
    # Variables
    bridge = CvBridge()
    cur_position_x = None
    cur_position_y = None
    cur_hd = None
    pointcloud_msg = None
    send_finish = False
    ocr_data = '[]'
    vehicle_tracker = dict()
    pattern = r'\d{2,3}[가-힣]\d{4}'

    parking_db = mysql.connector.connect(
        host="3.35.236.90",
        user="siewoo",
        password="011037",
        database="parking"
        )  # DataBase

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

    ocr = PaddleOCR(use_angle_cls=True, lang='korean')
    car_model = YOLO('{}/catkin_ws/ModelFiles/CarHumanYOLOv9c_1280.pt'.format(Path.home()))
    car_model.predict(np.zeros((720, 1280, 3)), verbose=False)

    # Twilio Settings
    account_sid = 'your key'
    auth_token = 'your token'
    client = Client(account_sid, auth_token)

    # ROS Publisher

    # ROS Subscriber
    rospy.Subscriber('/utm', PoseStamped, callback_gps)
    rospy.Subscriber('/ublox_position_receiver/navpvt', NavPVT, callback_hd)
    rospy.Subscriber('/velodyne_points', PointCloud2, callback_pointcloud)
    rospy.Subscriber('/parking_ocr', String, callback_ocr)

    wait_for_data()
    print('Start!!')
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam2/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        result = car_model.predict(frame, conf=0.5, verbose=False)[0]
        boxes = result.boxes.xyxy
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf * 100) for conf in result.boxes.conf]

        objPoints = np.array([[x, y, z] for x, y, z in pc2.read_points(pointcloud_msg, field_names=("x", "y", "z"), skip_nans=True) if x > 0])
        img_points, _ = cv2.projectPoints(
            objPoints, rvec, tvec, cameraMatrix,
            np.array([0, 0, 0, 0], dtype=float))

        ocr_list = json.loads(ocr_data)

        for i in range(len(boxes)):
            if classes[i] not in VEHICLE_INDEXES:
                continue

            box = boxes[i]
            start = (box[0], box[1])
            end = (box[2], box[3])

            license_plate = None
            for data in ocr_list:
                center = data['center']
                text = data['text']
                score = data['score']
                if start[0]<=center[0]<=end[0] and start[1]<=center[1]<=end[1]:
                    match = re.search(pattern, text)
                    if match:
                        license_plate = text
                        break

            if license_plate is None:
                continue

            # print('license_plate :', license_plate, score)

            vehicle_utm_coord = convert_image2utm(box, objPoints, img_points)
            # print('vehicle_utm_coord :', vehicle_utm_coord)
            if vehicle_utm_coord is not None:
                if license_plate not in vehicle_tracker.keys():
                    vehicle_tracker[license_plate] = Vehicle(license_plate, vehicle_utm_coord, time.time())
                else:
                    vehicle_tracker[license_plate].process(vehicle_utm_coord)


        remove_old_data(vehicle_tracker) 


