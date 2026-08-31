#!/usr/bin/env python
# -*- coding: utf-8 -*-
# 시작할 때 차선 내부에 장애물이 한개도 인식되지 않으면 바로 finished로 들어가서 코드가 동작하지 않을 수 있음

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import time
import cv2
import os

import sys
sys.path.append('/home/siewoo/catkin_ws/src/mission/src')
from mission_utils import *


if __name__ == '__main__':
    rospy.init_node('video_writer', anonymous=True)

    folder_name = '/home/siewoo/catkin_ws/src/test/src/out'
    idx = 0

    bridge = CvBridge()
    while True:
        image_msg = rospy.wait_for_message("/usb_cam2/image_raw", Image)
        frame = bridge.imgmsg_to_cv2(image_msg, "bgr8")

        cv2.imwrite(os.path.join(folder_name, '{:05d}.png'.format(idx)), frame)
        idx += 1

        cv2.imshow('frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

