#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy

from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from std_msgs.msg import Int32, Int8, String

from ultralytics import YOLO
from pathlib import Path
import argparse
import cv2
import numpy as np
import sys
import time

import sys
sys.path.append('{}/catkin_ws/src/mission/src'.format(Path.home()))
import mission_utils as util
from mission_utils import CUT_ROAD_RATIO, IMAGE_HEIGHT, YM_PER_PIXEL, WARP_SIZE, CAR_OFFSET

def callback_light_color(data):
    global light_color
    light_color = data.data



def warp_image(img, src, dst, size):
    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)
    warp_img = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR)

    return warp_img, M, Minv



if __name__ == '__main__':
    rospy.init_node('StopLine', anonymous=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--vis', action='store_true')
    args = parser.parse_args(rospy.myargv()[1:])

    # Variables
    # src, dst, M = util.get_camera_bev_parameters()
    src = np.float32([[368, 50], [142, 575], [894, 50], [1102, 572]])
    dst = np.float32([[50, 0], [50, 720], [670, 0], [670, 720]])
    lower = np.array([0, 0, 136])
    upper = np.array([179, 32, 255])
    bridge = CvBridge()
    is_stop = False
    light_color = None

    # ROS Publisher
    stop_pub = rospy.Publisher('/light_stop', Int32, queue_size=1)
    light_activate_pub = rospy.Publisher('/light_activate', Int8, queue_size=1)

    # ROS Subscriber
    rospy.Subscriber('/light_color', String, callback_light_color)


    print('Start!')
    while not rospy.is_shutdown():
        is_stop = False
        stop_line_y_meter = None

        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')

        # HSV Transformation
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        frame = cv2.inRange(frame, lower, upper)

        lane_img = frame[int(CUT_ROAD_RATIO * IMAGE_HEIGHT):, :]
        warp_img, _, _ = warp_image(lane_img, src, dst, (WARP_SIZE, WARP_SIZE))

        show_image = cv2.merge([warp_img, warp_img, warp_img])

        histogram = np.sum(warp_img, axis=1) / 255.0
        histogram = histogram[::-1]
        if max(histogram) > 350:
            # y = np.argmax(histogram)
            index_above_300 = np.where(histogram > 300)[0].tolist()
            y = min(index_above_300)
            stop_line_y_meter = y * YM_PER_PIXEL + CAR_OFFSET

            #print(stop_line_y_pixel)
            cv2.line(show_image, (0, WARP_SIZE-y), (WARP_SIZE, WARP_SIZE-y), color=(0, 255, 0), thickness=5)
            cv2.putText(show_image, 'Stopline : {:5.2f}m'.format(stop_line_y_meter), (10, 30), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,255,0))

            print('Stopline : {:5.2f}m'.format(stop_line_y_meter))

        else:
            print('Stopline : None')

        light_activate = False
        if stop_line_y_meter is not None and 0.4 <= stop_line_y_meter <= 1.4:
            light_activate = True
        light_activate_pub.publish(int(light_activate))
        print(light_activate)

        if not light_activate:
            light_color = None

        # print('light_activate :', light_activate)
        # print('light_color :', light_color)

        if light_color is not None and stop_line_y_meter is not None:
            if light_color == 'Red' and stop_line_y_meter <= 1.0:
                is_stop = True

        stop_pub.publish(int(is_stop))

        if args.vis:
            cv2.imshow('frame', frame)
            cv2.imshow('show_image',show_image)
            if cv2.waitKey(25) == ord('q'):
                sys.exit()



