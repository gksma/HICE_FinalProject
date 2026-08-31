#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy

from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from std_msgs.msg import Float32MultiArray, Int32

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
    lower = np.array([0, 0, 153])
    upper = np.array([179, 17, 255])
    bridge = CvBridge()
    is_stop = False

    # ROS Publisher
    stop_pub = rospy.Publisher('/light_stop', Int32, queue_size=1)

    # ROS Subscriber


    print('Start!')
    while not rospy.is_shutdown():
        is_stop = False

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
        if max(histogram) > 500:
            y = np.argmax(histogram)
            stop_line_y_meter = y * YM_PER_PIXEL + CAR_OFFSET

            #print(stop_line_y_pixel)
            cv2.line(show_image, (0, WARP_SIZE-y), (WARP_SIZE, WARP_SIZE-y), color=(0, 255, 0), thickness=5)
            cv2.putText(show_image, 'Stopline : {:5.2f}m'.format(stop_line_y_meter), (10, 30), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0,255,0))

            print('Stopline : {:5.2f}m'.format(stop_line_y_meter))

            if stop_line_y_meter < 0.8:
                is_stop = True

        else:
            print('Stopline : None')

        if is_stop:
            stop_start_time = time.time()

            while not rospy.is_shutdown():
                current_time = time.time()
                if current_time - stop_start_time < 3:
                    stop_pub.publish(1)
                elif current_time - stop_start_time < 10:
                    stop_pub.publish(0)
                else:
                    break

                time.sleep(0.1)

        else:
            stop_pub.publish(0)

        if args.vis:
            cv2.imshow('frame', frame)
            cv2.imshow('show_image',show_image)
            if cv2.waitKey(25) == ord('q'):
                sys.exit()



