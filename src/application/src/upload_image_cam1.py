#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import threading
import requests
import socket
import struct
import time
import cv2

SERVER_IP = '3.38.247.220'
SERVER_PORT = 5000

def send_image(byte_im):
    # EC2 서버로 이미지 전송
    files = {'file': ('image_cam1.jpg', byte_im, 'image/jpeg')}
    response = requests.post(url, files=files)

if __name__ == '__main__':
    rospy.init_node('upload_image_cam1', anonymous=True)

    url = 'http://{}:{}/upload_image_cam1'.format(SERVER_IP, SERVER_PORT)
    # print('접속 완료')

    bridge = CvBridge()
    while not rospy.is_shutdown():
        image_msg = rospy.wait_for_message('/usb_cam1/image_raw', Image)
        frame = bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')
        frame = cv2.resize(frame, (640, 360))

        _, img_encoded = cv2.imencode('.jpg', frame)
        byte_im = img_encoded.tobytes()

        threading.Thread(target=send_image, args=(byte_im,)).start()
        time.sleep(0.1)
        
        # cv2.imshow('frame', frame)
        # if cv2.waitKey(25) == ord('q'):
        #     break