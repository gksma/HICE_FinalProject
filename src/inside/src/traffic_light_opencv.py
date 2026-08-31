#!/usr/bin/env python3
# -- coding: utf-8 --

# Lane Section 1, Tunnel Section 9

import rospy
from std_msgs.msg import Int8, String
from visualization_msgs.msg import MarkerArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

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

# Callback Functions

def callback_activate(data):
    global is_activate
    is_activate = bool(data.data)
    # print('is_activate :', is_activate)


def detect_traffic_lights(frame):
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 마스크 생성
    mask_red = cv2.inRange(hsv_frame, lower_red, upper_red)
    mask_green = cv2.inRange(hsv_frame, lower_green, upper_green)

    # 각 색상에 대해 원형 검출
    lights = []
    for color, mask in [("Red", mask_red), ("Green", mask_green)]:
        gray_frame = cv2.medianBlur(mask, 5)
        circles = cv2.HoughCircles(gray_frame, cv2.HOUGH_GRADIENT, dp=1,
                                   minDist=20, param1=50, param2=15,
                                   minRadius=1, maxRadius=300)
        
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :]:
                lights.append((color, (i[0], i[1]), i[2]))

    # print('lights :', lights)

    return lights




if __name__ == '__main__':
    rospy.init_node('TrafficLightOpenCV', anonymous=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--vis', action='store_true')
    args = parser.parse_args(rospy.myargv()[1:])

    # Variables
    bridge = CvBridge()
    is_activate = False
    previous_light_color = None

    lower_red = np.array([0, 157, 128])
    upper_red = np.array([11, 255, 255])
    lower_green = np.array([38, 123, 108])
    upper_green = np.array([127, 255, 255])
    

    # ROS Publisher
    light_color_pub = rospy.Publisher('/light_color', String, queue_size=1)
    

    # ROS Subscriber
    rospy.Subscriber('/light_activate', Int8, callback_activate)


    while not rospy.is_shutdown():
        # if not is_activate:
        #     print('Light Not Activated')
        #     previous_light_color = None
        #     time.sleep(0.1)
        #     continue

        image_msg = rospy.wait_for_message('/usb_cam2/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        # 신호등 검출
        detected_lights = detect_traffic_lights(frame)
        light_colors = list()

        # 결과 표시
        for color, center, radius in detected_lights:
            light_colors.append(color)
            cv2.circle(frame, center, radius, (255, 0, 255), 3)
            cv2.putText(frame, color, (center[0] - 20, center[1] - radius - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
        light_colors = list(set(light_colors))
        light_color = None
        if 'Green' in light_colors:
            light_color = 'Green'
        elif 'Red' in light_colors:
            light_color = 'Red'

        if light_color is None:
            if previous_light_color is None:
                continue
            else:
                light_color = previous_light_color

        previous_light_color = light_color
        light_color_pub.publish(light_color)
        print('light_color :', light_color)
        
        if args.vis:
            cv2.imshow('frame', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break