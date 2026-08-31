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

def callback_pointcloud(data):
    global pointcloud_msg
    pointcloud_msg = data

def callback_ocr(data):
    global ocr_data
    ocr_data = data.data


class Vehicle:
    def __init__(self, license_plate, current_time):
        self.license_plate = license_plate
        self.first_time = current_time
        self.last_time = current_time
        self.first_send_time = None
        self.second_send_time = None
        self.phone_number = self.get_phone_number()
        print(self.license_plate, self.phone_number)
    
    def process(self):
        current_time = time.time()
        self.last_time = current_time
        
        if self.first_send_time is None:
            print('first :', current_time - self.first_time)
            if current_time - self.first_time >= convert_min2sec(SEND_MESSGAE_TIME):
                self.first_send_time = current_time
                self.send_message(1)

        if self.first_send_time is not None and self.second_send_time is None:
            print('second :',  current_time - self.first_send_time)
            if current_time - self.first_send_time >= convert_min2sec(SEND_MESSGAE_TIME):
                self.second_send_time = current_time
                self.send_message(2)
        

    def check_is_old(self):
        return time.time() - self.last_time >= convert_min2sec(30)

    def send_message(self, message_type):
        current_time = datetime.now()

        if message_type == 1:
            crackdown_time = current_time + timedelta(minutes=SEND_MESSGAE_TIME)
            crackdown_time_str = crackdown_time.strftime('%H시 %M분')
            send_text = '{} 차량, 어린이 보호 구역 불법 주정차로 {}분 뒤인 {}에 과태료 부과 예정이니 이동 주차 바랍니다'.format(self.license_plate, SEND_MESSGAE_TIME, crackdown_time_str)

        elif message_type == 2:
            crackdown_time_str = current_time.strftime('%H시 %M분')
            send_text = '{} 차량, {}분 이상 어린이 보호 구역 불법 주정차로 {}에 과태료 부과 되었습니다.'.format(self.license_plate, SEND_MESSGAE_TIME, crackdown_time_str)

        client.messages.create(
            from_='+12248145240',
            to=self.phone_number,
            body=send_text
            )  # Send Message
        
    def get_phone_number(self):
        cursor = parking_db.cursor(buffered=True)
        cursor.execute("SELECT * FROM parking")

        phone_number = None
        for data in cursor:
            if data[0] == self.license_plate:
                phone_number = '+82' + data[1].replace('-', '')[1:]
                break

        return phone_number

    
 
def convert_min2sec(value):
    return value * 60

def remove_old_data(vehicle_tracker):
    for key in list(vehicle_tracker.keys()):
        if vehicle_tracker[key].check_is_old():
            del vehicle_tracker[key]

    return vehicle_tracker




if __name__ == '__main__':
    rospy.init_node('ParkingCrackdownInside', anonymous=True)
    
    # Variables
    bridge = CvBridge()
    ocr_data = '[]'
    vehicle_tracker = dict()
    pattern = r'\d{2,3}[가-힣]\d{4}'

    parking_db = mysql.connector.connect(
        host="3.38.247.220",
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
    account_sid = 'YOUR KEY'
    auth_token = 'YOUR TOKEN'
    client = Client(account_sid, auth_token)

    # ROS Publisher

    # ROS Subscriber
    rospy.Subscriber('/parking_ocr', String, callback_ocr)


    print('Start!!')
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam2/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        result = car_model.predict(frame, conf=0.5, verbose=False)[0]
        boxes = result.boxes.xyxy
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf * 100) for conf in result.boxes.conf]

        ocr_list = json.loads(ocr_data)

        license_plate = None
        for data in ocr_list:
            center = data['center']
            text = data['text']
            score = data['score']

            print(text)

            match = re.search(pattern, text)
            if match:
                license_plate = text
                break


        if license_plate is None:
            continue

        if license_plate not in vehicle_tracker.keys():
            vehicle_tracker[license_plate] = Vehicle(license_plate, time.time())
        else:
            vehicle_tracker[license_plate].process()


        remove_old_data(vehicle_tracker) 


