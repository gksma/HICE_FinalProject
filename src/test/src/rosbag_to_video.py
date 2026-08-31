#!/usr/bin/env python
# -*- coding: utf-8 -*-
# 시작할 때 차선 내부에 장애물이 한개도 인식되지 않으면 바로 finished로 들어가서 코드가 동작하지 않을 수 있음

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import time
import cv2

import sys
sys.path.append('/home/siewoo/catkin_ws/src/mission/src')
from mission_utils import *


if __name__ == '__main__':
    rospy.init_node('video_writer', anonymous=True)
    
    output_filename = '/home/siewoo/output_video.mp4'
    frame_width = 1280
    frame_height = 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # mp4 포맷 코덱
    video_writer = cv2.VideoWriter(output_filename, fourcc, 20.0, (frame_width, frame_height))

    bridge = CvBridge()
    while True:
        image_msg = rospy.wait_for_message("/usb_cam2/image_raw", Image)
        frame = bridge.imgmsg_to_cv2(image_msg, "bgr8")

        video_writer.write(frame)
        cv2.imshow('frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


    video_writer.release()