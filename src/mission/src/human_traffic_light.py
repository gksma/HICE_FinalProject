#!/usr/bin/env python3
# -- coding: utf-8 --

import rospy
from std_msgs.msg import Float32, String, Int32, Bool
from visualization_msgs.msg import MarkerArray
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
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, CAR_OFFSET

idx_to_class = {0:'off', 1:'red', 2:'green'}
idx_to_color = {0:(0,0,0), 1:(0,0,255), 2:(0,255,0)}

# Callback Functions

def callback_current_idx(data):
    global current_idx    
    current_idx = data.data

def check_light_index():
    global current_idx
    return 40 < current_idx <= 55



if __name__ == '__main__':
    rospy.init_node('HumanTrafficLight', anonymous=True)

    # Variables
    bridge = CvBridge()
    current_idx = 0
    red_light_detected = False
    green_light_count = 0
    is_stop = True

    light_model = YOLO('{}/catkin_ws/ModelFiles/HumanLight_YOLOv10m_640.pt'.format(Path.home()))
    light_model.track(np.zeros((720, 1280, 3)), verbose=False)

    # ROS Publisher
    light_stop_pub = rospy.Publisher('/light_stop', Int32, queue_size=1)
    
    # ROS Subscriber
    rospy.Subscriber('/current_idx', Int32, callback_current_idx)

    while not rospy.is_shutdown():


        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        # if not check_light_index():
        #     print('Not Light Index')
        #     cv2.imshow('frame', frame)
        #     if cv2.waitKey(1) & 0xFF == ord('q'):
        #         break
        #     continue

        result = light_model.predict(frame, verbose=True, conf=0.1)[0]
        boxes = result.boxes.xyxy
        classes = [int(pt) for pt in result.boxes.cls]
        confs = [int(conf * 100) for conf in result.boxes.conf]


        for i in range(len(boxes)):
            box = [int(pt) for pt in boxes[i]]
            start = (box[0], box[1])
            end = (box[2], box[3])
            class_ = classes[i]

            if class_ == 1:
                red_light_detected = True
                green_light_count = 0
            if class_ == 2 and red_light_detected:
                green_light_count += 1

            color = idx_to_color[class_]

            cv2.rectangle(frame, start, end, color, 3)
            cv2.putText(frame, idx_to_class[class_], (box[0], box[3]+15), cv2.FONT_HERSHEY_DUPLEX, 0.7, color)
            # cv2.putText(frame, '({}%)'.format(confs[i]), (box[0], box[3]+40), cv2.FONT_HERSHEY_DUPLEX, 0.7, color)

        if green_light_count >= 5:
            is_stop = False
        
        light_stop_pub.publish(int(is_stop))
        

        # if red_light_detected and green_light_detected:
        #     light_stop_pub.publish(0)
        # else:
        #     light_stop_pub.publish(1)

        cv2.imshow('frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break